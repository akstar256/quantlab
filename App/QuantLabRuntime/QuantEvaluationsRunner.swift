import CoreAILanguageModels
import Evaluations
import Foundation
import FoundationModels

public extension EvalQuestionItem {
    /// Expanded 15-question built-in evaluation suite (3 questions across each of 5 categories).
    static let builtInSuite15: [EvalQuestionItem] = [
        // MARK: Reasoning (3)
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000001")!,
            category: "Reasoning",
            prompt: "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with only the integer.",
            expected: "5",
            matchMode: .numeric
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000002")!,
            category: "Reasoning",
            prompt: "In a lake, there is a patch of lily pads. Every day, the patch doubles in size. If it takes 48 days for the patch to cover the entire lake, how many days would it take for the patch to cover half of the lake? Reply with only the integer.",
            expected: "47",
            matchMode: .numeric
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000003")!,
            category: "Reasoning",
            prompt: "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets? Reply with only the integer.",
            expected: "5",
            matchMode: .numeric
        ),

        // MARK: Arithmetic (3)
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000004")!,
            category: "Arithmetic",
            prompt: "What is 17 multiplied by 24? Reply with only the integer.",
            expected: "408",
            matchMode: .numeric
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000005")!,
            category: "Arithmetic",
            prompt: "What is (38 * 14) - 119? Reply with only the integer.",
            expected: "413",
            matchMode: .numeric
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000006")!,
            category: "Arithmetic",
            prompt: "What is (144 / 12) + (19 * 3)? Reply with only the integer.",
            expected: "69",
            matchMode: .numeric
        ),

        // MARK: Factual QA (3)
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000007")!,
            category: "Factual QA",
            prompt: "What is the capital city of Japan? Reply with one word.",
            expected: "Tokyo",
            matchMode: .contains
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000008")!,
            category: "Factual QA",
            prompt: "What is the chemical symbol for Tungsten? Reply with only the symbol.",
            expected: "W",
            matchMode: .exact
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000009")!,
            category: "Factual QA",
            prompt: "What is the largest planet in our solar system? Reply with one word.",
            expected: "Jupiter",
            matchMode: .contains
        ),

        // MARK: Coding (3)
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000010")!,
            category: "Coding",
            prompt: "In Python, what keyword defines an anonymous single-expression function? Reply with one word.",
            expected: "lambda",
            matchMode: .contains
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000011")!,
            category: "Coding",
            prompt: "What is the worst-case time complexity of binary search on a sorted array of n elements? Reply in Big-O notation.",
            expected: "O(log n)",
            matchMode: .contains
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000012")!,
            category: "Coding",
            prompt: "What HTTP status code means \"Not Found\"? Reply with only the 3-digit integer.",
            expected: "404",
            matchMode: .numeric
        ),

        // MARK: Logic (3)
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000013")!,
            category: "Logic",
            prompt: "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies? Reply Yes or No.",
            expected: "Yes",
            matchMode: .exact
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000014")!,
            category: "Logic",
            prompt: "All cats are mammals. Some mammals are black. Are all cats definitely black? Reply Yes or No.",
            expected: "No",
            matchMode: .exact
        ),
        EvalQuestionItem(
            id: UUID(uuidString: "10000000-0000-0000-0000-000000000015")!,
            category: "Logic",
            prompt: "If it rains, the ground gets wet. The ground is completely dry. Did it rain? Reply Yes or No.",
            expected: "No",
            matchMode: .exact
        ),
    ]
}

/// Individual task outcome extracted from an Apple `Evaluations` run.
public struct EvaluationTaskOutcome: Codable, Sendable, Equatable, Identifiable {
    public var id: UUID
    public var category: String
    public var prompt: String
    public var expected: String
    public var actualResponse: String
    public var passed: Bool
    public var rationale: String
    public var wasTruncatedInThinking: Bool

    public init(
        id: UUID = UUID(),
        category: String,
        prompt: String,
        expected: String,
        actualResponse: String,
        passed: Bool,
        rationale: String,
        wasTruncatedInThinking: Bool = false
    ) {
        self.id = id
        self.category = category
        self.prompt = prompt
        self.expected = expected
        self.actualResponse = actualResponse
        self.passed = passed
        self.rationale = rationale
        self.wasTruncatedInThinking = wasTruncatedInThinking
    }

    private enum CodingKeys: String, CodingKey {
        case id, category, prompt, expected, actualResponse, passed, rationale, wasTruncatedInThinking
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = (try? container.decodeIfPresent(UUID.self, forKey: .id)) ?? UUID()
        self.category = try container.decode(String.self, forKey: .category)
        self.prompt = try container.decode(String.self, forKey: .prompt)
        self.expected = try container.decode(String.self, forKey: .expected)
        self.actualResponse = try container.decode(String.self, forKey: .actualResponse)
        self.passed = try container.decode(Bool.self, forKey: .passed)
        self.rationale = try container.decode(String.self, forKey: .rationale)
        self.wasTruncatedInThinking = (try? container.decodeIfPresent(Bool.self, forKey: .wasTruncatedInThinking)) ?? false
    }
}

/// Complete quality benchmark report produced by Apple's `Evaluations` framework.
public struct QuantEvaluationReport: Codable, Sendable, Equatable {
    public var variantName: String
    public var modelPath: String
    public var suiteName: String
    public var questionCount: Int
    public var accuracyScore: Double
    public var durationSeconds: Double
    public var groupedSummary: String
    public var outcomes: [EvaluationTaskOutcome]

    public var truncatedCount: Int {
        outcomes.filter(\.wasTruncatedInThinking).count
    }

    public var truncationRate: Double {
        outcomes.isEmpty ? 0.0 : Double(truncatedCount) / Double(outcomes.count)
    }

    public var nonTruncatedAccuracy: Double? {
        let nonTruncated = outcomes.filter { !$0.wasTruncatedInThinking }
        guard !nonTruncated.isEmpty else { return nil }
        let passed = nonTruncated.filter(\.passed).count
        return Double(passed) / Double(nonTruncated.count)
    }

    public init(
        variantName: String,
        modelPath: String,
        suiteName: String = "Built-in",
        questionCount: Int? = nil,
        accuracyScore: Double,
        durationSeconds: Double,
        groupedSummary: String,
        outcomes: [EvaluationTaskOutcome]
    ) {
        self.variantName = variantName
        self.modelPath = modelPath
        self.suiteName = suiteName
        self.questionCount = questionCount ?? outcomes.count
        self.accuracyScore = accuracyScore
        self.durationSeconds = durationSeconds
        self.groupedSummary = groupedSummary
        self.outcomes = outcomes
    }

    private enum CodingKeys: String, CodingKey {
        case variantName, modelPath, suiteName, questionCount, accuracyScore, durationSeconds, groupedSummary, outcomes
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.variantName = try container.decode(String.self, forKey: .variantName)
        self.modelPath = try container.decode(String.self, forKey: .modelPath)
        let outcomes = try container.decode([EvaluationTaskOutcome].self, forKey: .outcomes)
        self.outcomes = outcomes
        self.suiteName = try container.decodeIfPresent(String.self, forKey: .suiteName) ?? "Built-in"
        self.questionCount = try container.decodeIfPresent(Int.self, forKey: .questionCount) ?? outcomes.count
        self.accuracyScore = try container.decode(Double.self, forKey: .accuracyScore)
        self.durationSeconds = try container.decode(Double.self, forKey: .durationSeconds)
        self.groupedSummary = try container.decode(String.self, forKey: .groupedSummary)
    }
}

/// Evaluates an exported `.aimodel` bundle using Apple's `Evaluations` framework (`Evaluation` protocol).
public actor QuantEvaluationsRunner {
    static let generationErrorPrefix = "__QUANTLAB_EVAL_ERROR__:"

    public init() {}

    public func evaluateVariant(
        at bundlePath: String,
        variantName: String,
        effectiveBitsPerWeight: Double,
        diskSizeGB: Double,
        prefillLatencyMs: Double,
        decodeTokensPerSecond: Double,
        peakUnifiedMemoryMB: Double,
        meanKLDivergence: Double?,
        items: [EvalQuestionItem] = EvalQuestionItem.builtInSuite15,
        suiteName: String = "Built-in"
    ) async throws -> (QuantEvaluationReport, VariantBenchmarkRun) {
        guard !items.isEmpty else {
            throw NSError(
                domain: "QuantEvaluationsRunner",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Cannot run Apple Evaluations with an empty test suite."]
            )
        }
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: bundlePath, isDirectory: &isDir), isDir.boolValue else {
            throw NSError(
                domain: "QuantEvaluationsRunner",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Model bundle directory does not exist at \(bundlePath)."]
            )
        }

        await CoreAIExecutionGate.shared.acquire()
        do {
            try Task.checkCancellation()

            let modelURL = URL(fileURLWithPath: bundlePath, isDirectory: true)
            let languageModel = try await CoreAILanguageModel(resourcesAt: modelURL)
            let evaluation = QuantLabSuiteEvaluation(languageModel: languageModel, items: items)

            let durationSeconds: Double
            let groupedSummary: String
            let responseTexts: [String]
            do {
                let rawResult = try await evaluation.run(info: ["variant": variantName, "path": bundlePath, "suite": suiteName])
                await evaluation.waitUntilIdle()
                languageModel.unload()
                durationSeconds = rawResult.duration
                groupedSummary = rawResult.groupedSummary
                let col = rawResult.detailed[evaluation.responseColumn]
                responseTexts = (0..<items.count).map { idx in
                    idx < col.count ? (col[idx]?.value ?? "") : ""
                }
            } catch {
                await evaluation.waitUntilIdle()
                languageModel.unload()
                throw error
            }
            await CoreAIExecutionGate.shared.release()

            var outcomes: [EvaluationTaskOutcome] = []
            outcomes.reserveCapacity(items.count)

            for (idx, evalItem) in items.enumerated() {
                let text = idx < responseTexts.count ? responseTexts[idx] : ""
                let (passed, rationale) = Self.grade(item: evalItem, response: text)
                let displayResponse: String
                let wasTruncatedInThinking: Bool
                if text.hasPrefix(Self.generationErrorPrefix) {
                    displayResponse = ""
                    wasTruncatedInThinking = false
                } else {
                    let (cleaned, truncated) = Self.stripThinkingWithStatus(text)
                    if truncated && cleaned.isEmpty {
                        displayResponse = "[Truncated inside <think>]"
                        wasTruncatedInThinking = true
                    } else {
                        displayResponse = cleaned
                        wasTruncatedInThinking = false
                    }
                }
                outcomes.append(
                    EvaluationTaskOutcome(
                        category: evalItem.category,
                        prompt: evalItem.prompt,
                        expected: evalItem.expected,
                        actualResponse: displayResponse,
                        passed: passed,
                        rationale: rationale,
                        wasTruncatedInThinking: wasTruncatedInThinking
                    )
                )
            }

            let passedCount = outcomes.filter(\.passed).count
            let truncatedCount = outcomes.filter(\.wasTruncatedInThinking).count
            let accuracyScore = outcomes.isEmpty ? 0.0 : Double(passedCount) / Double(outcomes.count)
            let summaryText = "\(passedCount)/\(outcomes.count) passed • \(String(format: "%.0f%%", accuracyScore * 100))"

            let report = QuantEvaluationReport(
                variantName: variantName,
                modelPath: bundlePath,
                suiteName: suiteName,
                questionCount: items.count,
                accuracyScore: accuracyScore,
                durationSeconds: durationSeconds,
                groupedSummary: groupedSummary,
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
                evaluationScore: accuracyScore,
                evaluationSummary: summaryText,
                suiteName: suiteName,
                questionCount: items.count,
                truncatedCount: truncatedCount
            )

            return (report, run)
        } catch {
            await CoreAIExecutionGate.shared.release()
            throw error
        }
    }

    // MARK: - Generalized Grading & Answer Extraction

    public static func grade(item: EvalQuestionItem, response: String) -> (passed: Bool, rationale: String) {
        if response.hasPrefix(generationErrorPrefix) {
            let detail = String(response.dropFirst(generationErrorPrefix.count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return (false, detail.isEmpty ? "Generation error" : "Generation error: \(detail)")
        }

        let (cleaned, truncatedInThinking) = stripThinkingWithStatus(response)
        if truncatedInThinking && cleaned.isEmpty {
            return (false, "Truncated inside <think> (hit token limit)")
        }

        let mode: EvalMatchMode
        if item.matchMode == .auto {
            mode = parseNumericValue(item.expected) != nil ? .numeric : .contains
        } else {
            mode = item.matchMode
        }

        switch mode {
        case .numeric:
            if item.expected.trimmingCharacters(in: .whitespacesAndNewlines) == "5",
               item.prompt.localizedCaseInsensitiveContains("bat and a ball") {
                return matchesBatAndBall(cleaned)
            }
            return matchesNumeric(item.expected, in: cleaned)

        case .exact:
            let extracted = extractFinalAnswer(from: cleaned)
            let normExtracted = normalizeExactAnswer(extracted)
            let normExpected = normalizeExactAnswer(item.expected)
            if normExpected == "yes" || normExpected == "no" {
                let verdict = extractYesNoVerdict(from: extracted)
                let ok = (verdict == normExpected)
                return (ok, ok ? "Exact \(item.expected)" : "Expected \(item.expected), got '\(extracted)'")
            }
            let ok = !normExpected.isEmpty && normExtracted == normExpected
            return (ok, ok ? "Exact \(item.expected)" : "Expected \(item.expected), got '\(extracted)'")

        case .contains, .auto:
            let extracted = extractFinalAnswer(from: cleaned)
            let expectedTrimmed = item.expected.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !expectedTrimmed.isEmpty else {
                return (false, "Empty expected answer")
            }

            if expectedTrimmed.count <= 2 {
                let ok = containsStandaloneToken(expectedTrimmed, in: extracted)
                    || containsStandaloneToken(expectedTrimmed, in: cleaned)
                return (ok, ok ? "Matched \(item.expected)" : "Expected \(item.expected), got '\(extracted)'")
            }

            let directMatch = extracted.localizedCaseInsensitiveContains(expectedTrimmed)
                || cleaned.localizedCaseInsensitiveContains(expectedTrimmed)
            let normExpectedMath = normalizeMathNotation(expectedTrimmed)
            let mathMatch = !normExpectedMath.isEmpty && (
                normalizeMathNotation(extracted).contains(normExpectedMath)
                    || normalizeMathNotation(cleaned).contains(normExpectedMath)
            )
            let ok = directMatch || mathMatch
            return (ok, ok ? "Matched \(item.expected)" : "Expected \(item.expected), got '\(extracted)'")
        }
    }

    static func stripThinking(_ text: String) -> String {
        stripThinkingWithStatus(text).cleaned
    }

    static func stripThinkingWithStatus(_ text: String) -> (cleaned: String, truncatedInThinking: Bool) {
        var result = text
        let tagPairs: [(open: String, close: String)] = [
            ("<think>", "</think>"),
            ("<thought>", "</thought>"),
            ("<|thought|>", "<|/thought|>"),
        ]

        for (openTag, closeTag) in tagPairs {
            while let open = result.range(of: openTag, options: .caseInsensitive),
                  let close = result.range(of: closeTag, options: .caseInsensitive, range: open.upperBound..<result.endIndex) {
                result.removeSubrange(open.lowerBound..<close.upperBound)
            }
        }

        var truncatedInThinking = false
        let openingTags = tagPairs.map(\.open)
        if let earliestOpen = openingTags
            .compactMap({ result.range(of: $0, options: .caseInsensitive) })
            .min(by: { $0.lowerBound < $1.lowerBound }) {
            result.removeSubrange(earliestOpen.lowerBound..<result.endIndex)
            truncatedInThinking = true
        }

        return (result.trimmingCharacters(in: .whitespacesAndNewlines), truncatedInThinking)
    }

    /// Extracts the last explicit `\boxed{...}` answer, falling back to `####`, `Final Answer`, or the trailing line.
    static func extractFinalAnswer(from response: String) -> String {
        let cleaned = stripThinking(response)
        if let boxed = lastBoxedContent(in: cleaned) {
            return cleanMathWrappers(boxed)
        }

        if let gsmRange = cleaned.range(of: "####", options: .backwards) {
            let tail = String(cleaned[gsmRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !tail.isEmpty {
                let firstNonEmptyLine = tail
                    .components(separatedBy: .newlines)
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .first { !$0.isEmpty && $0 != "$$" && $0 != "---" }
                return cleanMathWrappers(firstNonEmptyLine ?? tail)
            }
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

    static func matchesNumeric(_ expected: String, in response: String) -> (passed: Bool, rationale: String) {
        let extracted = extractFinalAnswer(from: response)
        let expectedTrimmed = expected.trimmingCharacters(in: .whitespacesAndNewlines)

        guard let expectedValue = parseNumericValue(expectedTrimmed) else {
            return matchesInteger(expectedTrimmed, in: response)
        }

        let extractedCompact = extracted.replacingOccurrences(of: ",", with: "")
        if let extractedNumToken = lastNumericToken(in: extractedCompact),
           let gotValue = parseNumericValue(extractedNumToken) {
            if abs(gotValue - expectedValue) < 1e-6 {
                return (true, "Exact \(expectedTrimmed)")
            }
            return (false, "Expected \(expectedTrimmed), got '\(extracted)'")
        }

        let cleanedCompact = stripThinking(response).replacingOccurrences(of: ",", with: "")
        if let trailingToken = lastNumericToken(in: cleanedCompact),
           let gotValue = parseNumericValue(trailingToken),
           abs(gotValue - expectedValue) < 1e-6 {
            return (true, "Matched \(expectedTrimmed)")
        }

        return (false, "Expected \(expectedTrimmed), got '\(extracted)'")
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

    static func parseNumericValue(_ text: String) -> Double? {
        let cleaned = text
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: ",", with: "")
            .replacingOccurrences(of: "$", with: "")
        guard !cleaned.isEmpty else { return nil }
        return Double(cleaned)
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
            s = String(s.dropFirst().dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        s = s.replacingOccurrences(of: "\\$", with: "$")
        for wrapper in ["\\text{", "\\mathrm{", "\\mathbf{", "\\mathcal{"] {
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

    private static func normalizeExactAnswer(_ text: String) -> String {
        text
            .lowercased()
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ".!?,:;\"'`*")))
    }

    static func extractYesNoVerdict(from raw: String) -> String? {
        var text = raw
            .replacingOccurrences(of: "*", with: "")
            .replacingOccurrences(of: "`", with: "")
            .replacingOccurrences(of: "_", with: "")
            .trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "\"'")))
        guard !text.isEmpty else { return nil }

        let hasYes = containsStandaloneToken("yes", in: text)
        let hasNo = containsStandaloneToken("no", in: text)
        if hasYes && hasNo {
            return nil
        }

        let leadInPrefixes = [
            "the final answer is",
            "the answer is",
            "final answer",
            "answer is",
            "answer",
            "verdict",
        ]

        var strippedLeadIn = true
        while strippedLeadIn {
            strippedLeadIn = false
            let lower = text.lowercased()
            for prefix in leadInPrefixes {
                guard lower.hasPrefix(prefix) else { continue }
                let afterPrefixIndex = text.index(text.startIndex, offsetBy: prefix.count)
                if afterPrefixIndex < text.endIndex {
                    let nextChar = text[afterPrefixIndex]
                    guard !nextChar.isLetter && !nextChar.isNumber else { continue }
                }
                text = String(text[afterPrefixIndex...])
                    .trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ":,-–—\"'")))
                strippedLeadIn = true
                break
            }
        }

        guard let regex = try? NSRegularExpression(pattern: "^(yes|no)\\b", options: [.caseInsensitive]) else {
            return nil
        }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let matchRange = Range(match.range(at: 1), in: text) else {
            return nil
        }
        return text[matchRange].lowercased()
    }

    private static func normalizeMathNotation(_ text: String) -> String {
        cleanMathWrappers(text)
            .lowercased()
            .replacingOccurrences(of: "\\", with: "")
            .replacingOccurrences(of: "\\s+", with: "", options: .regularExpression)
            .replacingOccurrences(of: "log(n)", with: "logn")
    }

    private static func containsStandaloneToken(_ token: String, in text: String) -> Bool {
        let escaped = NSRegularExpression.escapedPattern(for: token)
        guard let regex = try? NSRegularExpression(pattern: "\\b\(escaped)\\b", options: [.caseInsensitive]) else {
            return text.localizedCaseInsensitiveContains(token)
        }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return regex.firstMatch(in: text, range: range) != nil
    }

    private static func lastNumericToken(in text: String) -> String? {
        guard let regex = try? NSRegularExpression(pattern: "-?\\$?\\d+(?:\\.\\d+)?") else {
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
    private var isLocked = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    private func acquire() async {
        if !isLocked {
            isLocked = true
            return
        }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    private func release() {
        if let next = waiters.first {
            waiters.removeFirst()
            next.resume()
        } else {
            isLocked = false
        }
    }

    func waitUntilIdle() async {
        await acquire()
        release()
    }

    func run(
        model: CoreAILanguageModel,
        instructions: Instructions?,
        prompt: Prompt
    ) async throws -> String {
        await acquire()
        defer { release() }

        try Task.checkCancellation()

        let options = GenerationOptions(samplingMode: .greedy, temperature: 0.0, maximumResponseTokens: 2048)
        let session = LanguageModelSession(model: model, instructions: instructions)
        session.transcriptErrorHandlingPolicy = .preserveTranscript
        var latestContent = ""
        var latestReasoning = ""
        do {
            let stream = session.streamResponse(to: prompt, options: options)
            for try await snapshot in stream {
                try Task.checkCancellation()
                latestContent = snapshot.content
                let reasoning = Self.extractReasoningText(from: snapshot.transcriptEntries)
                if !reasoning.isEmpty {
                    latestReasoning = reasoning
                }
            }
            if latestContent.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let transcriptReasoning = Self.extractReasoningText(from: session.transcript)
                let finalReasoning = latestReasoning.isEmpty ? transcriptReasoning : latestReasoning
                if !finalReasoning.isEmpty {
                    return "<think>\n\(finalReasoning)"
                }
            }
            return latestContent
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            if Task.isCancelled {
                throw CancellationError()
            }
            if !latestContent.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return latestContent
            }
            let transcriptReasoning = Self.extractReasoningText(from: session.transcript)
            let finalReasoning = latestReasoning.isEmpty ? transcriptReasoning : latestReasoning
            if !finalReasoning.isEmpty {
                return "<think>\n\(finalReasoning)"
            }
            return "\(QuantEvaluationsRunner.generationErrorPrefix)\(error.localizedDescription)"
        }
    }

    private static func extractReasoningText<S: Sequence>(from entries: S) -> String where S.Element == Transcript.Entry {
        var parts: [String] = []
        for entry in entries {
            if case .reasoning(let reasoning) = entry {
                for segment in reasoning.segments {
                    if case .text(let textSegment) = segment {
                        parts.append(textSegment.content)
                    }
                }
            }
        }
        return parts.joined().trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

private struct QuantLabSuiteEvaluation: Evaluation {
    let languageModel: CoreAILanguageModel
    let items: [EvalQuestionItem]
    let accuracyMetric = Metric("Accuracy")
    let dataset: ArrayLoader<ModelSample<String>>
    private let gate = EvaluationSerialGate()

    init(languageModel: CoreAILanguageModel, items: [EvalQuestionItem]) {
        self.languageModel = languageModel
        self.items = items
        let samples = items.map { item in
            ModelSample(
                prompt: item.prompt,
                expected: item.expected,
                instructions: "Answer directly with only the final answer. Do not write step-by-step explanations."
            )
        }
        self.dataset = ArrayLoader(samples: samples)
    }

    func waitUntilIdle() async {
        await gate.waitUntilIdle()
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
            let sortedMatches = items.sorted { $0.prompt.count > $1.prompt.count }
            if let matchedItem = sortedMatches.first(where: {
                promptText.contains($0.prompt) && (sample.expected == nil || $0.expected == sample.expected)
            }) ?? sortedMatches.first(where: { promptText.contains($0.prompt) }) {
                let (passed, rationale) = QuantEvaluationsRunner.grade(item: matchedItem, response: subject.value)
                return passed
                    ? accuracyMetric.passing(rationale: rationale)
                    : accuracyMetric.failing(rationale: rationale)
            }
            let expected = sample.expected ?? ""
            let fallbackItem = EvalQuestionItem(category: "Eval", prompt: promptText, expected: expected, matchMode: .auto)
            let (ok, rationale) = QuantEvaluationsRunner.grade(item: fallbackItem, response: subject.value)
            return ok
                ? accuracyMetric.passing(rationale: rationale)
                : accuracyMetric.failing(rationale: rationale)
        }
    }

    func aggregateMetrics(using aggregator: inout MetricsAggregator) {
        aggregator.computeMean(of: accuracyMetric)
    }
}
