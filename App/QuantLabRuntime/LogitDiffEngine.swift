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

                    self.releaseAllSlots()

                    // Single-model fast path (used for baseline-only & cross-family throughput measurement)
                    let stdBaseline = URL(fileURLWithPath: resolvedBaselinePath).standardizedFileURL.path
                    let stdCandidate = URL(fileURLWithPath: candidatePath).standardizedFileURL.path
                    if stdBaseline == stdCandidate {
                        let singleGen: GenerationTimingResult = try await {
                            continuation.yield(.status("Loading pipelined GPU engine for \(candidateName)…"))
                            let fast = try await self.loadPipelined(path: candidatePath, isBaseline: false)
                            sampleMemory()

                            let promptTokens = Self.encodePrompt(prompt, tokenizer: fast.tokenizer)
                            continuation.yield(.status("Measuring throughput (\(candidateName))…"))
                            let gen = try await Self.measurePipelinedGeneration(
                                engine: fast.engine,
                                tokenizer: fast.tokenizer,
                                promptTokens: promptTokens,
                                maxTokens: maxTokens
                            ) { chunk in
                                continuation.yield(.candidateToken(chunk))
                            }
                            return gen
                        }()
                        self.releaseAllSlots()
                        sampleMemory()

                        let result = LogitDiffRunResult(
                            prompt: prompt,
                            baselineName: baselineName,
                            candidateName: candidateName,
                            baselineOutputText: singleGen.text,
                            candidateOutputText: singleGen.text,
                            baselinePrefillMs: singleGen.prefillMs,
                            candidatePrefillMs: singleGen.prefillMs,
                            baselineDecodeTokensPerSec: singleGen.decodeTokPerSec,
                            candidateDecodeTokensPerSec: singleGen.decodeTokPerSec,
                            peakUnifiedMemoryMB: peakMemoryMB,
                            steps: []
                        )

                        await CoreAIExecutionGate.shared.release()
                        continuation.yield(.status("Throughput measurement complete"))
                        continuation.yield(.completed(result))
                        continuation.finish()
                        return
                    }

                    // 1. Load & measure GPU pipelined throughput + free-running generation (Baseline)
                    let baseGen: GenerationTimingResult = try await {
                        continuation.yield(.status("Loading pipelined GPU engine for \(baselineName)…"))
                        let baseFast = try await self.loadPipelined(path: resolvedBaselinePath, isBaseline: true)
                        sampleMemory()

                        let promptTokens = Self.encodePrompt(prompt, tokenizer: baseFast.tokenizer)
                        continuation.yield(.status("Streaming baseline output (\(baselineName))…"))
                        let gen = try await Self.measurePipelinedGeneration(
                            engine: baseFast.engine,
                            tokenizer: baseFast.tokenizer,
                            promptTokens: promptTokens,
                            maxTokens: maxTokens
                        ) { chunk in
                            continuation.yield(.baselineToken(chunk))
                        }
                        return gen
                    }()
                    self.releaseBaselineFast()
                    sampleMemory()

                    // 2. Load & measure GPU pipelined throughput + free-running generation (Candidate)
                    let candGen: GenerationTimingResult = try await {
                        continuation.yield(.status("Loading pipelined GPU engine for \(candidateName)…"))
                        let candFast = try await self.loadPipelined(path: candidatePath, isBaseline: false)
                        sampleMemory()

                        continuation.yield(.status("Streaming candidate output (\(candidateName))…"))
                        let candTokens = Self.encodePrompt(prompt, tokenizer: candFast.tokenizer)
                        let gen = try await Self.measurePipelinedGeneration(
                            engine: candFast.engine,
                            tokenizer: candFast.tokenizer,
                            promptTokens: candTokens,
                            maxTokens: maxTokens
                        ) { chunk in
                            continuation.yield(.candidateToken(chunk))
                        }
                        return gen
                    }()
                    self.releaseCandidateFast()
                    sampleMemory()

                    // 3. Extract teacher-forced trajectory & logits from sequential baseline engine
                    let logitStepsCount = min(maxTokens, 20)
                    let (baseTokenizer, baselineTokenIDs, baselineLogitsPerStep): (any Tokenizer, [Int32], [[Float]]) = try await {
                        continuation.yield(.status("Extracting baseline logits (\(logitStepsCount) steps)…"))
                        let baseSeq = try await self.loadSequential(path: resolvedBaselinePath, isBaseline: true)
                        try await baseSeq.engine.reset()
                        sampleMemory()

                        let baseSeqPromptTokens = Self.encodePrompt(prompt, tokenizer: baseSeq.tokenizer)
                        let baseSequence = try await baseSeq.engine.generate(
                            with: baseSeqPromptTokens,
                            samplingConfiguration: .greedy,
                            inferenceOptions: .sampleWithLogits(maxTokens: logitStepsCount)
                        )

                        var collectedIDs: [Int32] = []
                        var collectedLogits: [[Float]] = []

                        for try await stepOutput in baseSequence {
                            if Task.isCancelled { throw CancellationError() }
                            collectedIDs.append(stepOutput.tokenId)
                            let floatLogits = (stepOutput.logits ?? []).map { Float($0) }
                            collectedLogits.append(floatLogits)
                        }
                        return (baseSeq.tokenizer, collectedIDs, collectedLogits)
                    }()
                    self.releaseBaselineSeq()
                    sampleMemory()

                    // 4. Evaluate candidate logits along baseline trajectory
                    let diffSteps: [TokenDiffStep] = try await {
                        continuation.yield(.status("Evaluating candidate logits along baseline trajectory…"))
                        let candSeq = try await self.loadSequential(path: candidatePath, isBaseline: false)
                        try await candSeq.engine.reset()
                        sampleMemory()

                        let baselineVocabCount = baselineLogitsPerStep.first?.count ?? 0
                        let candMetadataVocabCount = Self.readMetadataVocabSize(at: candidatePath)
                        if let candMetadataVocabCount,
                           baselineVocabCount > 0,
                           candMetadataVocabCount > 0,
                           baselineVocabCount != candMetadataVocabCount {
                            throw NSError(
                                domain: "LogitDiffEngine",
                                code: 2,
                                userInfo: [
                                    NSLocalizedDescriptionKey:
                                        "Baseline and Candidate have different vocabulary sizes (\(baselineVocabCount) vs. \(candMetadataVocabCount)). Select a Baseline and Candidate from the same model family."
                                ]
                            )
                        }

                        let maxValidTokenID = candMetadataVocabCount ?? (baselineVocabCount > 0 ? baselineVocabCount : nil)
                        let fallbackTokenID = Self.clampedFallbackTokenID(
                            eosTokenID: candSeq.tokenizer.eosTokenId,
                            maxVocabCount: maxValidTokenID
                        )
                        let safeForcedTokens = Self.sanitizedForcedTokens(
                            baselineTokenIDs,
                            maxVocabCount: maxValidTokenID,
                            fallbackTokenID: fallbackTokenID
                        )

                        let candSeqPromptTokens = Self.encodePrompt(prompt, tokenizer: candSeq.tokenizer)
                        let candSequence = try await candSeq.engine.generate(
                            with: candSeqPromptTokens,
                            samplingConfiguration: .greedy,
                            inferenceOptions: .eval(
                                maxTokens: safeForcedTokens.count,
                                forcedContinuation: safeForcedTokens
                            )
                        )

                        var collectedSteps: [TokenDiffStep] = []
                        var stepIndex = 0
                        for try await candOutput in candSequence {
                            if Task.isCancelled { throw CancellationError() }
                            guard stepIndex < baselineLogitsPerStep.count else { break }

                            let bLogits = baselineLogitsPerStep[stepIndex]
                            let cLogits = (candOutput.logits ?? []).map { Float($0) }
                            guard !bLogits.isEmpty, bLogits.count == cLogits.count else {
                                throw NSError(
                                    domain: "LogitDiffEngine",
                                    code: 2,
                                    userInfo: [
                                        NSLocalizedDescriptionKey:
                                            "Baseline and Candidate have different vocabulary sizes (\(bLogits.count) vs. \(cLogits.count)). Select a Baseline and Candidate from the same model family."
                                    ]
                                )
                            }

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
                                Self.decodeSingleToken(tokID, tokenizer: baseTokenizer)
                            }

                            let step = TokenDiffStep(
                                stepIndex: stepIndex,
                                baselineTokenID: bTokenID,
                                baselineTokenText: Self.decodeSingleToken(bTokenID, tokenizer: baseTokenizer),
                                candidateTokenID: cTokenID,
                                candidateTokenText: Self.decodeSingleToken(cTokenID, tokenizer: candSeq.tokenizer),
                                klDivergence: kl,
                                cosineSimilarity: cos,
                                baselineEntropy: bEnt,
                                candidateEntropy: cEnt,
                                topShifts: shifts
                            )
                            collectedSteps.append(step)
                            continuation.yield(.diffStep(step))
                            stepIndex += 1
                        }
                        return collectedSteps
                    }()
                    sampleMemory()

                    let peakBytes = Int64(peakMemoryMB * 1_048_576.0)
                    let halfPhysicalMemory = Int64(ProcessInfo.processInfo.physicalMemory / 2)
                    if peakBytes > halfPhysicalMemory {
                        self.releaseCandidateSeq()
                    }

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
                    self.releaseAllSlots()
                    await CoreAIExecutionGate.shared.release()
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    private func releaseBaselineFast() {
        baselineFast = nil
    }

    private func releaseCandidateFast() {
        candidateFast = nil
    }

    private func releaseBaselineSeq() {
        baselineSeq = nil
    }

    private func releaseCandidateSeq() {
        candidateSeq = nil
    }

    private func releaseAllSlots() {
        baselineSeq = nil
        candidateSeq = nil
        baselineFast = nil
        candidateFast = nil
    }

    private static func readMetadataVocabSize(at bundleDirectoryPath: String) -> Int? {
        let metaURL = URL(fileURLWithPath: bundleDirectoryPath, isDirectory: true)
            .appendingPathComponent("metadata.json")
        guard let data = try? Data(contentsOf: metaURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let language = json["language"] as? [String: Any],
              let vocab = (language["vocab_size"] as? NSNumber)?.intValue,
              vocab > 0 else {
            return nil
        }
        return vocab
    }

    private static func clampedFallbackTokenID(eosTokenID: Int?, maxVocabCount: Int?) -> Int32 {
        let raw = max(0, eosTokenID ?? 0)
        if let maxVocabCount, maxVocabCount > 0 {
            return Int32(min(raw, maxVocabCount - 1))
        }
        return Int32(raw)
    }

    private static func sanitizedForcedTokens(
        _ tokenIDs: [Int32],
        maxVocabCount: Int?,
        fallbackTokenID: Int32
    ) -> [Int32] {
        tokenIDs.map { tid in
            if tid < 0 {
                return fallbackTokenID
            }
            if let maxVocabCount, maxVocabCount > 0, Int(tid) >= maxVocabCount {
                return fallbackTokenID
            }
            return tid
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
