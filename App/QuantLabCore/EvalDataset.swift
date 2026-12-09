import Foundation

/// Grading rule applied when comparing a model response against an expected answer.
public enum EvalMatchMode: String, Codable, Sendable, CaseIterable, Identifiable, Hashable {
    case auto
    case numeric
    case contains
    case exact

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .auto: "Auto"
        case .numeric: "Numeric"
        case .contains: "Contains"
        case .exact: "Exact"
        }
    }
}

/// A single evaluation prompt, ground-truth expectation, and matching strategy.
public struct EvalQuestionItem: Codable, Sendable, Equatable, Identifiable, Hashable {
    public var id: UUID
    public var category: String
    public var prompt: String
    public var expected: String
    public var matchMode: EvalMatchMode

    public init(
        id: UUID = UUID(),
        category: String,
        prompt: String,
        expected: String,
        matchMode: EvalMatchMode = .auto
    ) {
        self.id = id
        self.category = category
        self.prompt = prompt
        self.expected = expected
        self.matchMode = matchMode
    }

    private enum CodingKeys: String, CodingKey {
        case id
        case category
        case prompt
        case expected
        case matchMode
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        self.category = try container.decodeIfPresent(String.self, forKey: .category) ?? "Custom"
        self.prompt = try container.decode(String.self, forKey: .prompt)
        self.expected = try container.decode(String.self, forKey: .expected)
        self.matchMode = try container.decodeIfPresent(EvalMatchMode.self, forKey: .matchMode) ?? .auto
    }
}

/// Active evaluation dataset source selected in the Pareto & Evals tab.
public enum EvalSuiteSource: Codable, Sendable, Equatable, Hashable {
    case builtIn15
    case customEditor
    case importedJSONL(filePath: String, fileName: String)

    public var displayName: String {
        switch self {
        case .builtIn15:
            return "Built-in"
        case .customEditor:
            return "Custom Test Set"
        case .importedJSONL(_, let fileName):
            return fileName
        }
    }
}

/// Result returned when parsing a `.jsonl` evaluation dataset.
public enum EvalJSONLParseOutcome: Sendable, Equatable {
    case parsed([EvalQuestionItem], skippedLines: Int)
    case needsFieldMapping(availableKeys: [String], sampleValues: [String: String])
}

/// Parses and encodes `.jsonl` evaluation datasets with alias auto-detection and GSM8K answer normalization.
public enum EvalJSONLParser {
    public enum ParseError: LocalizedError, Sendable, Equatable {
        case emptyInput
        case invalidJSONObject(line: Int, detail: String)
        case insufficientScalarKeys(line: Int, count: Int)
        case noValidQuestionsFound(skippedLines: Int)
        case missingMappedKey(String)

        public var errorDescription: String? {
            switch self {
            case .emptyInput:
                return "The .jsonl file is empty."
            case .invalidJSONObject(let line, let detail):
                return "Line \(line) is not a valid JSON object (\(detail)). Each line in a .jsonl file must be a JSON object {...}."
            case .insufficientScalarKeys(let line, let count):
                return "Line \(line) only has \(count) scalar field(s); at least 2 fields (question and answer) are required."
            case .noValidQuestionsFound(let skipped):
                return "No valid evaluation questions could be parsed (\(skipped) line(s) skipped due to empty prompt or answer)."
            case .missingMappedKey(let key):
                return "Selected field '\(key)' was not found in the JSONL records."
            }
        }
    }

    private static let questionAliases: [String] = [
        "prompt", "question", "query", "input", "instruction", "problem"
    ]
    private static let answerAliases: [String] = [
        "expected", "answer", "target", "output", "ground_truth", "solution", "label"
    ]
    private static let categoryAliases: [String] = [
        "category", "subject", "task", "domain"
    ]
    private static let matchModeAliases: [String] = [
        "match_mode", "matchmode"
    ]

    public static func parse(
        text: String,
        questionKey: String? = nil,
        answerKey: String? = nil,
        categoryKey: String? = nil
    ) throws -> EvalJSONLParseOutcome {
        let rawLines = text.components(separatedBy: .newlines)
        var parsedRows: [(lineNumber: Int, object: [String: Any])] = []

        for (index, rawLine) in rawLines.enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }

            let lineNumber = index + 1
            let data = Data(trimmed.utf8)
            let jsonObject: Any
            do {
                jsonObject = try JSONSerialization.jsonObject(with: data, options: [])
            } catch {
                throw ParseError.invalidJSONObject(line: lineNumber, detail: error.localizedDescription)
            }

            guard let dictionary = jsonObject as? [String: Any] else {
                throw ParseError.invalidJSONObject(line: lineNumber, detail: "expected a JSON object")
            }
            parsedRows.append((lineNumber, dictionary))
        }

        guard let firstRow = parsedRows.first else {
            throw ParseError.emptyInput
        }

        let scalarKeys = extractScalarKeys(from: firstRow.object)

        let resolvedQuestionKey: String
        let resolvedAnswerKey: String
        let resolvedCategoryKey: String?

        if let explicitQ = questionKey?.trimmingCharacters(in: .whitespacesAndNewlines),
           let explicitA = answerKey?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicitQ.isEmpty,
           !explicitA.isEmpty {
            guard let matchedQ = findActualKey(matching: explicitQ, in: firstRow.object) else {
                throw ParseError.missingMappedKey(explicitQ)
            }
            guard let matchedA = findActualKey(matching: explicitA, in: firstRow.object) else {
                throw ParseError.missingMappedKey(explicitA)
            }
            resolvedQuestionKey = matchedQ
            resolvedAnswerKey = matchedA
            if let explicitC = categoryKey?.trimmingCharacters(in: .whitespacesAndNewlines), !explicitC.isEmpty {
                resolvedCategoryKey = findActualKey(matching: explicitC, in: firstRow.object)
            } else {
                resolvedCategoryKey = nil
            }
        } else {
            let autoQ = findAliasKey(aliases: questionAliases, in: firstRow.object)
            let autoA = findAliasKey(aliases: answerAliases, in: firstRow.object)
            let autoC = findAliasKey(aliases: categoryAliases, in: firstRow.object)

            guard let qKey = autoQ, let aKey = autoA else {
                if scalarKeys.count < 2 {
                    throw ParseError.insufficientScalarKeys(line: firstRow.lineNumber, count: scalarKeys.count)
                }
                var samples: [String: String] = [:]
                for key in scalarKeys {
                    if let val = stringifyScalar(firstRow.object[key]) {
                        samples[key] = val
                    }
                }
                return .needsFieldMapping(availableKeys: scalarKeys, sampleValues: samples)
            }
            resolvedQuestionKey = qKey
            resolvedAnswerKey = aKey
            resolvedCategoryKey = autoC
        }

        var items: [EvalQuestionItem] = []
        var skippedLines = 0

        for (_, object) in parsedRows {
            let promptRaw = lookupScalar(key: resolvedQuestionKey, in: object)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            var expectedRaw = lookupScalar(key: resolvedAnswerKey, in: object)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

            guard !promptRaw.isEmpty, !expectedRaw.isEmpty else {
                skippedLines += 1
                continue
            }

            if let gsmRange = expectedRaw.range(of: "####", options: .backwards) {
                let afterMarker = String(expectedRaw[gsmRange.upperBound...])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !afterMarker.isEmpty {
                    expectedRaw = afterMarker
                }
            }

            let categoryValue: String
            if let catKey = resolvedCategoryKey,
               let catText = lookupScalar(key: catKey, in: object)?
                .trimmingCharacters(in: .whitespacesAndNewlines),
               !catText.isEmpty {
                categoryValue = catText
            } else {
                categoryValue = "Custom"
            }

            let matchMode: EvalMatchMode
            if let modeKey = findAliasKey(aliases: matchModeAliases, in: object),
               let modeRaw = lookupScalar(key: modeKey, in: object)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased(),
               let parsedMode = EvalMatchMode(rawValue: modeRaw) {
                matchMode = parsedMode
            } else {
                matchMode = .auto
            }

            items.append(
                EvalQuestionItem(
                    category: categoryValue,
                    prompt: promptRaw,
                    expected: expectedRaw,
                    matchMode: matchMode
                )
            )
        }

        guard !items.isEmpty else {
            throw ParseError.noValidQuestionsFound(skippedLines: skippedLines)
        }

        return .parsed(items, skippedLines: skippedLines)
    }

    public static func encodeToJSONL(_ items: [EvalQuestionItem]) throws -> String {
        var lines: [String] = []
        lines.reserveCapacity(items.count)

        for item in items {
            var dict: [String: Any] = [
                "category": item.category,
                "prompt": item.prompt,
                "expected": item.expected,
            ]
            if item.matchMode != .auto {
                dict["match_mode"] = item.matchMode.rawValue
            }
            let data = try JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys])
            if let line = String(data: data, encoding: .utf8) {
                lines.append(line)
            }
        }
        return lines.joined(separator: "\n")
    }

    // MARK: - Private Helpers

    private static func extractScalarKeys(from object: [String: Any]) -> [String] {
        object.keys
            .filter { stringifyScalar(object[$0]) != nil }
            .sorted { $0.localizedCaseInsensitiveCompare($1) == .orderedAscending }
    }

    private static func findAliasKey(aliases: [String], in object: [String: Any]) -> String? {
        for alias in aliases {
            if let exact = object.keys.first(where: { $0.lowercased() == alias }) {
                return exact
            }
        }
        return nil
    }

    private static func findActualKey(matching target: String, in object: [String: Any]) -> String? {
        if object[target] != nil {
            return target
        }
        return object.keys.first { $0.lowercased() == target.lowercased() }
    }

    private static func lookupScalar(key: String, in object: [String: Any]) -> String? {
        if let value = object[key] {
            return stringifyScalar(value)
        }
        if let actual = object.keys.first(where: { $0.lowercased() == key.lowercased() }),
           let value = object[actual] {
            return stringifyScalar(value)
        }
        return nil
    }

    private static func stringifyScalar(_ value: Any?) -> String? {
        guard let value, !(value is NSNull) else { return nil }
        if let str = value as? String {
            return str
        }
        if let number = value as? NSNumber {
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                return number.boolValue ? "true" : "false"
            }
            return number.stringValue
        }
        return nil
    }
}
