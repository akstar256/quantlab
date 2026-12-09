import CoreAI
import CoreAILanguageModels
import Foundation
import Tokenizers

/// Result of a single-model or dual-model live comparison run in 24 GB Unified Memory.
public struct LogitDiffRunResult: Codable, Sendable, Equatable {
    public var prompt: String
    public var baselineName: String
    public var candidateName: String
    public var baselineOutputText: String
    public var candidateOutputText: String
    public var baselinePrefillMs: Double
    public var candidatePrefillMs: Double
    public var baselineDecodeTokensPerSec: Double
    public var candidateDecodeTokensPerSec: Double
    public var peakUnifiedMemoryMB: Double
    public var steps: [TokenDiffStep]

    public var meanKLDivergence: Double {
        guard !steps.isEmpty else { return 0 }
        return steps.map(\.klDivergence).reduce(0, +) / Double(steps.count)
    }

    public var maxKLDivergence: Double {
        steps.map(\.klDivergence).max() ?? 0
    }

    public var meanCosineSimilarity: Double {
        guard !steps.isEmpty else { return 1 }
        return steps.map(\.cosineSimilarity).reduce(0, +) / Double(steps.count)
    }

    public var tokenAgreementRate: Double {
        guard !steps.isEmpty else { return 1 }
        let matched = steps.filter { !$0.tokensDiverged }.count
        return Double(matched) / Double(steps.count)
    }
}

/// Streaming progress updates during live dual-model inference & logit diffing.
public enum LogitDiffEvent: Sendable {
    case status(String)
    case baselineToken(String)
    case candidateToken(String)
    case diffStep(TokenDiffStep)
    case memoryUpdated(UnifiedMemorySnapshot)
    case completed(LogitDiffRunResult)
}

/// Process-wide non-reentrant async FIFO mutex serializing CoreAI inference and model lifecycle operations.
actor CoreAIExecutionGate {
    static let shared = CoreAIExecutionGate()

    private var isLocked = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func acquire() async {
        if !isLocked {
            isLocked = true
            return
        }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    func release() {
        if let next = waiters.first {
            waiters.removeFirst()
            next.resume()
        } else {
            isLocked = false
        }
    }
}

/// Dual-model Core AI inference & token-by-token logit-diff actor.
public actor LogitDiffEngine {
    private struct LoadedSequentialSlot {
        var path: String
        var bundle: LanguageModelBundle
        var tokenizer: any Tokenizer
        var engine: any InferenceEngine
    }

    private struct LoadedPipelinedSlot {
        var path: String
        var bundle: LanguageModelBundle
        var tokenizer: any Tokenizer
        var engine: any InferenceEngine
    }

    private var baselineSeq: LoadedSequentialSlot?
    private var candidateSeq: LoadedSequentialSlot?
    private var baselineFast: LoadedPipelinedSlot?
    private var candidateFast: LoadedPipelinedSlot?

    public init() {}

    public func unloadAll() async {
        await CoreAIExecutionGate.shared.acquire()
        baselineSeq = nil
        candidateSeq = nil
        baselineFast = nil
        candidateFast = nil
        await CoreAIExecutionGate.shared.release()
    }

    /// Runs live side-by-side generation (pipelined GPU throughput) AND teacher-forced logit diff (sequential).
    public func runComparison(
        prompt: String,
        baselinePath: String?,
        candidatePath: String,
        maxTokens: Int = 24
    ) -> AsyncThrowingStream<LogitDiffEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                await CoreAIExecutionGate.shared.acquire()
                do {
                    try Task.checkCancellation()
                    let resolvedBaselinePath = baselinePath ?? candidatePath
                    let baselineName = URL(fileURLWithPath: resolvedBaselinePath).lastPathComponent
                    let candidateName = URL(fileURLWithPath: candidatePath).lastPathComponent

                    var peakMemoryMB = UnifiedMemoryMonitor.currentSnapshot().processFootprintMB

                    func sampleMemory() {
                        let snap = UnifiedMemoryMonitor.currentSnapshot()
                        peakMemoryMB = max(peakMemoryMB, snap.processFootprintMB)
                        continuation.yield(.memoryUpdated(snap))
                    }

                    // 1. Load & measure GPU pipelined throughput + free-running generation
                    continuation.yield(.status("Loading pipelined GPU engine for \(baselineName)…"))
                    let baseFast = try await self.loadPipelined(path: resolvedBaselinePath, isBaseline: true)
                    sampleMemory()

                    let promptTokens = Self.encodePrompt(prompt, tokenizer: baseFast.tokenizer)
                    continuation.yield(.status("Streaming baseline output (\(baselineName))…"))
                    let baseGen = try await Self.measurePipelinedGeneration(
                        engine: baseFast.engine,
                        tokenizer: baseFast.tokenizer,
                        promptTokens: promptTokens,
                        maxTokens: maxTokens
                    ) { chunk in
                        continuation.yield(.baselineToken(chunk))
                    }
                    sampleMemory()

                    continuation.yield(.status("Loading pipelined GPU engine for \(candidateName)…"))
                    let candFast = try await self.loadPipelined(path: candidatePath, isBaseline: false)
                    sampleMemory()

                    continuation.yield(.status("Streaming candidate output (\(candidateName))…"))
                    let candTokens = Self.encodePrompt(prompt, tokenizer: candFast.tokenizer)
                    let candGen = try await Self.measurePipelinedGeneration(
                        engine: candFast.engine,
                        tokenizer: candFast.tokenizer,
                        promptTokens: candTokens,
                        maxTokens: maxTokens
                    ) { chunk in
                        continuation.yield(.candidateToken(chunk))
                    }
                    sampleMemory()

                    // Release pipelined engines before loading sequential engines if memory is tight
                    // (both 0.6B models easily coexist in 24 GB Unified Memory, but keep sequential clean)
                    let logitStepsCount = min(maxTokens, 20)
                    continuation.yield(.status("Extracting FP16 baseline logits (\(logitStepsCount) steps)…"))
                    let baseSeq = try await self.loadSequential(path: resolvedBaselinePath, isBaseline: true)
                    try await baseSeq.engine.reset()
                    sampleMemory()

                    let baseSeqPromptTokens = Self.encodePrompt(prompt, tokenizer: baseSeq.tokenizer)
                    let baseSequence = try await baseSeq.engine.generate(
                        with: baseSeqPromptTokens,
                        samplingConfiguration: .greedy,
                        inferenceOptions: .sampleWithLogits(maxTokens: logitStepsCount)
                    )

                    var baselineTokenIDs: [Int32] = []
                    var baselineLogitsPerStep: [[Float]] = []

                    for try await stepOutput in baseSequence {
                        if Task.isCancelled { throw CancellationError() }
                        baselineTokenIDs.append(stepOutput.tokenId)
                        let floatLogits = (stepOutput.logits ?? []).map { Float($0) }
                        baselineLogitsPerStep.append(floatLogits)
                    }
                    sampleMemory()

                    continuation.yield(.status("Evaluating candidate logits along baseline trajectory…"))
                    let candSeq = try await self.loadSequential(path: candidatePath, isBaseline: false)
                    try await candSeq.engine.reset()
                    sampleMemory()

                    let candSeqPromptTokens = Self.encodePrompt(prompt, tokenizer: candSeq.tokenizer)
                    let candSequence = try await candSeq.engine.generate(
                        with: candSeqPromptTokens,
                        samplingConfiguration: .greedy,
                        inferenceOptions: .eval(
                            maxTokens: baselineTokenIDs.count,
                            forcedContinuation: baselineTokenIDs
                        )
                    )

                    var diffSteps: [TokenDiffStep] = []
                    var stepIndex = 0
                    for try await candOutput in candSequence {
                        if Task.isCancelled { throw CancellationError() }
                        guard stepIndex < baselineLogitsPerStep.count else { break }

                        let bLogits = baselineLogitsPerStep[stepIndex]
                        let cLogits = (candOutput.logits ?? []).map { Float($0) }
                        let bTokenID = baselineTokenIDs[stepIndex]
                        let cTokenID = Self.argmaxTokenID(cLogits) ?? bTokenID

                        let kl = QuantizationMath.klDivergence(baselineLogits: bLogits, candidateLogits: cLogits)
                        let cos = QuantizationMath.cosineSimilarity(bLogits, cLogits)
                        let bEnt = QuantizationMath.entropy(logits: bLogits)
                        let cEnt = QuantizationMath.entropy(logits: cLogits)

                        let shifts = QuantizationMath.topKProbabilityShifts(
                            baselineLogits: bLogits,
                            candidateLogits: cLogits,
                            k: 5
                        ) { tokID in
                            Self.decodeSingleToken(tokID, tokenizer: baseSeq.tokenizer)
                        }

                        let step = TokenDiffStep(
                            stepIndex: stepIndex,
                            baselineTokenID: bTokenID,
                            baselineTokenText: Self.decodeSingleToken(bTokenID, tokenizer: baseSeq.tokenizer),
                            candidateTokenID: cTokenID,
                            candidateTokenText: Self.decodeSingleToken(cTokenID, tokenizer: candSeq.tokenizer),
                            klDivergence: kl,
                            cosineSimilarity: cos,
                            baselineEntropy: bEnt,
                            candidateEntropy: cEnt,
                            topShifts: shifts
                        )
                        diffSteps.append(step)
                        continuation.yield(.diffStep(step))
                        stepIndex += 1
                    }
                    sampleMemory()

                    let result = LogitDiffRunResult(
                        prompt: prompt,
                        baselineName: baselineName,
                        candidateName: candidateName,
                        baselineOutputText: baseGen.text,
                        candidateOutputText: candGen.text,
                        baselinePrefillMs: baseGen.prefillMs,
                        candidatePrefillMs: candGen.prefillMs,
                        baselineDecodeTokensPerSec: baseGen.decodeTokPerSec,
                        candidateDecodeTokensPerSec: candGen.decodeTokPerSec,
                        peakUnifiedMemoryMB: peakMemoryMB,
                        steps: diffSteps
                    )

                    await CoreAIExecutionGate.shared.release()
                    continuation.yield(.status("Comparison complete"))
                    continuation.yield(.completed(result))
                    continuation.finish()
                } catch {
                    await CoreAIExecutionGate.shared.release()
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    // MARK: - Helpers

    private func loadSequential(path: String, isBaseline: Bool) async throws -> LoadedSequentialSlot {
        if isBaseline, let existing = baselineSeq, existing.path == path {
            return existing
        }
        if !isBaseline, let existing = candidateSeq, existing.path == path {
            return existing
        }
        let url = URL(fileURLWithPath: path, isDirectory: true)
        let bundle = try LanguageModelBundle(at: url)
        let tokenizer = try await bundle.loadTokenizer()
        let runner = CoreAIRunner(bundle: bundle, variant: "coreai-sequential")
        let engine = try await runner.makeInferenceEngine()
        let slot = LoadedSequentialSlot(path: path, bundle: bundle, tokenizer: tokenizer, engine: engine)
        if isBaseline { baselineSeq = slot } else { candidateSeq = slot }
        return slot
    }

    private func loadPipelined(path: String, isBaseline: Bool) async throws -> LoadedPipelinedSlot {
        if isBaseline, let existing = baselineFast, existing.path == path {
            return existing
        }
        if !isBaseline, let existing = candidateFast, existing.path == path {
            return existing
        }
        let url = URL(fileURLWithPath: path, isDirectory: true)
        let bundle = try LanguageModelBundle(at: url)
        let tokenizer = try await bundle.loadTokenizer()
        let runner = CoreAIRunner(bundle: bundle)
        let engine = try await runner.makeInferenceEngine()
        let slot = LoadedPipelinedSlot(path: path, bundle: bundle, tokenizer: tokenizer, engine: engine)
        if isBaseline { baselineFast = slot } else { candidateFast = slot }
        return slot
    }

    private struct GenerationTimingResult {
        var text: String
        var prefillMs: Double
        var decodeTokPerSec: Double
    }

    private static func measurePipelinedGeneration(
        engine: any InferenceEngine,
        tokenizer: any Tokenizer,
        promptTokens: [Int32],
        maxTokens: Int,
        onChunk: (String) -> Void
    ) async throws -> GenerationTimingResult {
        try await engine.reset()
        let start = ContinuousClock.now
        var firstTokenTime: ContinuousClock.Instant?
        var generatedIDs: [Int] = []
        var previousText = ""

        let sequence = try await engine.generate(
            with: promptTokens,
            samplingConfiguration: .greedy,
            inferenceOptions: .extend(maxTokens: maxTokens)
        )

        for try await output in sequence {
            if Task.isCancelled { throw CancellationError() }
            if firstTokenTime == nil {
                firstTokenTime = .now
            }
            if let eos = tokenizer.eosTokenId, Int(output.tokenId) == eos {
                break
            }
            generatedIDs.append(Int(output.tokenId))
            let decoded = tokenizer.decode(tokens: generatedIDs, skipSpecialTokens: true)
            if decoded.count > previousText.count {
                let delta = String(decoded.dropFirst(previousText.count))
                onChunk(delta)
                previousText = decoded
            }
        }

        let end = ContinuousClock.now
        let prefillDuration = start.duration(to: firstTokenTime ?? end)
        let prefillMs = durationMilliseconds(prefillDuration)

        let decodeTokenCount = max(0, generatedIDs.count - 1)
        let decodeDuration = (firstTokenTime ?? start).duration(to: end)
        let decodeSeconds = max(durationMilliseconds(decodeDuration) / 1000.0, 0.001)
        let tokPerSec = decodeTokenCount > 0
            ? Double(decodeTokenCount) / decodeSeconds
            : (generatedIDs.isEmpty ? 0.0 : 1000.0 / max(prefillMs, 1.0))

        return GenerationTimingResult(
            text: previousText,
            prefillMs: prefillMs,
            decodeTokPerSec: tokPerSec
        )
    }

    private static func encodePrompt(_ prompt: String, tokenizer: any Tokenizer) -> [Int32] {
        let messages: [[String: String]] = [
            ["role": "user", "content": prompt]
        ]
        if let encoded = try? tokenizer.applyChatTemplate(messages: messages) {
            return encoded.map { Int32($0) }
        }
        return tokenizer.encode(text: prompt).map { Int32($0) }
    }

    private static func decodeSingleToken(_ tokenID: Int32, tokenizer: any Tokenizer) -> String {
        let text = tokenizer.decode(tokens: [Int(tokenID)], skipSpecialTokens: false)
        return text.isEmpty ? "#\(tokenID)" : text
    }

    private static func argmaxTokenID(_ logits: [Float]) -> Int32? {
        guard !logits.isEmpty else { return nil }
        var bestIndex = 0
        var bestVal = -Float.greatestFiniteMagnitude
        for i in logits.indices {
            if logits[i] > bestVal {
                bestVal = logits[i]
                bestIndex = i
            }
        }
        return Int32(bestIndex)
    }

    private static func durationMilliseconds(_ d: Duration) -> Double {
        let comps = d.components
        return Double(comps.seconds) * 1000.0 + Double(comps.attoseconds) / 1e15
    }
}
