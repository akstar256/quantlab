import CoreAILanguageModels
import Evaluations
import Foundation
import FoundationModels

/// Individual task outcome extracted from an Apple `Evaluations` run.
public struct EvaluationTaskOutcome: Codable, Sendable, Equatable, Identifiable {
    public var id: String { category + ":" + prompt }
    public var category: String
    public var prompt: String
    public var expected: String
    public var actualResponse: String
    public var passed: Bool
    public var rationale: String
}

/// Complete quality benchmark report produced by Apple's `Evaluations` framework.
public struct QuantEvaluationReport: Codable, Sendable, Equatable {
    public var variantName: String
    public var modelPath: String
    public var accuracyScore: Double
    public var durationSeconds: Double
    public var groupedSummary: String
    public var outcomes: [EvaluationTaskOutcome]
}

private struct EvalBenchmarkCase: Sendable {
    var category: String
    var prompt: String
    var expected: String
    var matcher: @Sendable (String) -> (Bool, String)
}

/// Evaluates an exported `.aimodel` bundle using Apple's `Evaluations` framework (`Evaluation` protocol).
public actor QuantEvaluationsRunner {
    public init() {}

    public func evaluateVariant(
        at bundlePath: String,
        variantName: String,
        effectiveBitsPerWeight: Double,
        diskSizeGB: Double,
        prefillLatencyMs: Double,
        decodeTokensPerSecond: Double,
        peakUnifiedMemoryMB: Double,
        meanKLDivergence: Double?
    ) async throws -> (QuantEvaluationReport, VariantBenchmarkRun) {
        let modelURL = URL(fileURLWithPath: bundlePath, isDirectory: true)
        let languageModel = try await CoreAILanguageModel(resourcesAt: modelURL, mode: .eager)
        defer { languageModel.unload() }

        let cases: [EvalBenchmarkCase] = [
            EvalBenchmarkCase(
                category: "Reasoning",
                prompt: "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with only the integer.",
                expected: "5"
            ) { response in
                Self.matchesBatAndBall(response)
            },
            EvalBenchmarkCase(
                category: "Arithmetic",
                prompt: "What is 17 multiplied by 24? Reply with only the integer.",
                expected: "408"
            ) { response in
                Self.matchesInteger("408", in: response)
            },
            EvalBenchmarkCase(
                category: "Factual QA",
                prompt: "What is the capital city of Japan? Reply with one word.",
                expected: "Tokyo"
            ) { response in
                let cleaned = Self.stripThinking(response)
                let answer = Self.extractFinalAnswer(from: response)
                let ok = answer.localizedCaseInsensitiveContains("Tokyo")
                    || cleaned.localizedCaseInsensitiveContains("Tokyo")
                return (ok, ok ? "Matched Tokyo" : "Expected Tokyo, got '\(answer)'")
            },
            EvalBenchmarkCase(
                category: "Coding",
                prompt: "In Python, what keyword defines an anonymous single-expression function? Reply with one word.",
                expected: "lambda"
            ) { response in
                let cleaned = Self.stripThinking(response)
                let answer = Self.extractFinalAnswer(from: response)
                let ok = answer.localizedCaseInsensitiveContains("lambda")
                    || cleaned.localizedCaseInsensitiveContains("lambda")
                return (ok, ok ? "Matched lambda" : "Expected lambda, got '\(answer)'")
            },
            EvalBenchmarkCase(
                category: "Logic",
                prompt: "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies? Reply Yes or No.",
                expected: "Yes"
            ) { response in
                let cleaned = Self.stripThinking(response)
                let answer = Self.extractFinalAnswer(from: response)
                let ok = answer.localizedCaseInsensitiveContains("Yes")
                    || cleaned.localizedCaseInsensitiveContains("Yes")
                return (ok, ok ? "Valid syllogism (Yes)" : "Expected Yes, got '\(answer)'")
            },
        ]

        let evaluation = QuantLabSuiteEvaluation(languageModel: languageModel, cases: cases)
        let result = try await evaluation.run(info: ["variant": variantName, "path": bundlePath])
        let meanAccuracy = result.aggregateValue(.mean(of: evaluation.accuracyMetric))
        let normalizedAccuracy = meanAccuracy >= 0 ? meanAccuracy : 0.0

        let responses = result.detailed[evaluation.responseColumn]
        var outcomes: [EvaluationTaskOutcome] = []
        for (idx, evalCase) in cases.enumerated() {
            let text = idx < responses.count ? (responses[idx]?.value ?? "") : ""
            let (passed, rationale) = evalCase.matcher(text)
            outcomes.append(
                EvaluationTaskOutcome(
                    category: evalCase.category,
                    prompt: evalCase.prompt,
                    expected: evalCase.expected,
                    actualResponse: Self.stripThinking(text),
                    passed: passed,
                    rationale: rationale
                )
            )
        }

        let passedCount = outcomes.filter(\.passed).count
        let summaryText = "\(passedCount)/\(outcomes.count) passed • \(String(format: "%.0f%%", normalizedAccuracy * 100))"

        let report = QuantEvaluationReport(
            variantName: variantName,
            modelPath: bundlePath,
            accuracyScore: normalizedAccuracy,
            durationSeconds: result.duration,
            groupedSummary: result.groupedSummary,
            outcomes: outcomes
        )

        let run = VariantBenchmarkRun(
            variantName: variantName,
            aimodelPath: bundlePath,
            effectiveBitsPerWeight: effectiveBitsPerWeight,
            diskSizeGB: diskSizeGB,
            prefillLatencyMs: prefillLatencyMs,
            decodeTokensPerSecond: decodeTokensPerSecond,
            peakUnifiedMemoryMB: peakUnifiedMemoryMB,
            meanKLDivergence: meanKLDivergence,
            evaluationScore: normalizedAccuracy,
            evaluationSummary: summaryText
        )

        return (report, run)
    }

    static func stripThinking(_ text: String) -> String {
        var result = text
        while let open = result.range(of: "<think>", options: .caseInsensitive),
              let close = result.range(of: "</think>", options: .caseInsensitive, range: open.upperBound..<result.endIndex) {
            result.removeSubrange(open.lowerBound..<close.upperBound)
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Extracts the last explicit `\boxed{...}` answer, falling back to text after `Final Answer` or the trailing line.
    static func extractFinalAnswer(from response: String) -> String {
        let cleaned = stripThinking(response)
        if let boxed = lastBoxedContent(in: cleaned) {
            return cleanMathWrappers(boxed)
        }

        if let markerRange = lastFinalAnswerMarkerRange(in: cleaned) {
            let tail = String(cleaned[markerRange.upperBound...])
                .trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ":-*")))
            if !tail.isEmpty {
                let firstNonEmptyLine = tail
                    .components(separatedBy: .newlines)
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .first { !$0.isEmpty && $0 != "$$" && $0 != "---" }
                return cleanMathWrappers(firstNonEmptyLine ?? tail)
            }
        }

        let lines = cleaned
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && $0 != "$$" && $0 != "---" }
        return cleanMathWrappers(lines.last ?? cleaned)
    }

    static func matchesBatAndBall(_ response: String) -> (passed: Bool, rationale: String) {
        let extracted = extractFinalAnswer(from: response)
        let normalized = normalizeAnswerToken(extracted)

        let acceptedExact: Set<String> = [
            "5",
            "5 cents",
            "5 cent",
            "5c",
            "0.05",
            "$0.05",
            "0.05 dollars",
            "0.05 dollar",
            "5.0",
            "5.00",
        ]
        if acceptedExact.contains(normalized) {
            return (true, "Matched \(extracted)")
        }

        if let lastNumber = lastNumericToken(in: extracted) {
            let numericNormalized = lastNumber.replacingOccurrences(of: "$", with: "")
            if let value = Double(numericNormalized),
               abs(value - 5.0) < 1e-6 || abs(value - 0.05) < 1e-6 {
                return (true, "Matched \(lastNumber)")
            }
            return (false, "Expected 5, got '\(extracted)'")
        }

        return (false, "Expected 5, got '\(extracted)'")
    }

    static func matchesInteger(_ expected: String, in response: String) -> (passed: Bool, rationale: String) {
        let extracted = extractFinalAnswer(from: response)
        let compact = normalizeAnswerToken(extracted).replacingOccurrences(of: ",", with: "")
        if compact == expected || lastNumericToken(in: compact) == expected {
            return (true, "Exact \(expected)")
        }
        let cleaned = stripThinking(response).replacingOccurrences(of: ",", with: "")
        if let lastNum = lastNumericToken(in: cleaned), lastNum == expected {
            return (true, "Matched \(expected)")
        }
        return (false, "Expected \(expected), got '\(extracted)'")
    }

    private static func lastBoxedContent(in text: String) -> String? {
        let token = "\\boxed{"
        var searchStart = text.startIndex
        var lastMatch: String?

        while let range = text.range(of: token, range: searchStart..<text.endIndex) {
            var depth = 1
            var cursor = range.upperBound
            while cursor < text.endIndex && depth > 0 {
                let ch = text[cursor]
                if ch == "{" {
                    depth += 1
                } else if ch == "}" {
                    depth -= 1
                    if depth == 0 {
                        lastMatch = String(text[range.upperBound..<cursor])
                        break
                    }
                }
                cursor = text.index(after: cursor)
            }
            searchStart = range.upperBound
        }
        return lastMatch
    }

    private static func lastFinalAnswerMarkerRange(in text: String) -> Range<String.Index>? {
        let markers = ["final answer", "answer:"]
        var best: Range<String.Index>?
        for marker in markers {
            if let r = text.range(of: marker, options: [.caseInsensitive, .backwards]) {
                if best == nil || r.lowerBound > best!.lowerBound {
                    best = r
                }
            }
        }
        return best
    }

    private static func cleanMathWrappers(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while s.hasPrefix("$$") && s.hasSuffix("$$") && s.count >= 4 {
            s = String(s.dropFirst(2).dropLast(2)).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if s.hasPrefix("$") && s.hasSuffix("$") && s.count >= 2 && s.dropFirst().first != "$" {
            // Preserve leading $ on currency like "$0.05" if there isn't a trailing $
            s = String(s.dropFirst().dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        s = s.replacingOccurrences(of: "\\$", with: "$")
        for wrapper in ["\\text{", "\\mathrm{", "\\mathbf{"] {
            while let start = s.range(of: wrapper),
                  let end = s.range(of: "}", range: start.upperBound..<s.endIndex) {
                let inner = String(s[start.upperBound..<end.lowerBound])
                s.replaceSubrange(start.lowerBound..<end.upperBound, with: inner)
            }
        }
        return s.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "*`")))
    }

    private static func normalizeAnswerToken(_ text: String) -> String {
        text
            .lowercased()
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ".!,:")))
    }

    private static func lastNumericToken(in text: String) -> String? {
        guard let regex = try? NSRegularExpression(pattern: "\\$?\\d+(?:\\.\\d+)?") else {
            return nil
        }
        let nsRange = NSRange(text.startIndex..<text.endIndex, in: text)
        let matches = regex.matches(in: text, range: nsRange)
        guard let last = matches.last, let swiftRange = Range(last.range, in: text) else {
            return nil
        }
        return String(text[swiftRange])
    }
}

private actor EvaluationSerialGate {
    func run(model: CoreAILanguageModel, instructions: Instructions?, prompt: Prompt) async throws -> String {
        let session = LanguageModelSession(model: model, instructions: instructions)
        let response = try await session.respond(to: prompt)
        return response.content
    }
}

private struct QuantLabSuiteEvaluation: Evaluation {
    let languageModel: CoreAILanguageModel
    let cases: [EvalBenchmarkCase]
    let accuracyMetric = Metric("Accuracy")
    let dataset: ArrayLoader<ModelSample<String>>
    private let gate = EvaluationSerialGate()

    init(languageModel: CoreAILanguageModel, cases: [EvalBenchmarkCase]) {
        self.languageModel = languageModel
        self.cases = cases
        let samples = cases.map { item in
            ModelSample(
                prompt: item.prompt,
                expected: item.expected,
                instructions: "Answer directly and concisely without extra commentary."
            )
        }
        self.dataset = ArrayLoader(samples: samples)
    }

    func subject(from sample: ModelSample<String>) async throws -> ModelSubject<String> {
        let content = try await gate.run(
            model: languageModel,
            instructions: sample.instructions,
            prompt: sample.prompt
        )
        return ModelSubject(value: content)
    }

    var evaluators: Evaluators {
        Evaluator { sample, subject in
            let promptText = sample.promptDescription
            if let matchedCase = cases.first(where: { promptText.contains($0.prompt) }) {
                let (passed, rationale) = matchedCase.matcher(subject.value)
                return passed
                    ? accuracyMetric.passing(rationale: rationale)
                    : accuracyMetric.failing(rationale: rationale)
            }
            let expected = sample.expected ?? ""
            let cleaned = QuantEvaluationsRunner.stripThinking(subject.value)
            let ok = cleaned.localizedCaseInsensitiveContains(expected)
            return ok
                ? accuracyMetric.passing(rationale: "Matched \(expected)")
                : accuracyMetric.failing(rationale: "Expected \(expected), got \(cleaned)")
        }
    }

    func aggregateMetrics(using aggregator: inout MetricsAggregator) {
        aggregator.computeMean(of: accuracyMetric)
    }
}
