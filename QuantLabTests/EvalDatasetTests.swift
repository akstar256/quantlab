import Foundation
import Testing
@testable import QuantLab

@Suite("Eval Dataset, JSONL Parser & Generalized Grader Tests")
struct EvalDatasetTests {

    @Test("builtInSuite15 has 15 questions with 3 per category across all 5 categories")
    func builtInSuite15Structure() {
        let suite = EvalQuestionItem.builtInSuite15
        #expect(suite.count == 15)

        let expectedCategories = ["Reasoning", "Arithmetic", "Factual QA", "Coding", "Logic"]
        let countsByCategory = Dictionary(grouping: suite, by: \.category).mapValues(\.count)
        #expect(Set(countsByCategory.keys) == Set(expectedCategories))
        for category in expectedCategories {
            #expect(countsByCategory[category] == 3)
        }
    }

    @Test("Grader handles boxed numbers, Big-O spacing, exact symbols, Yes/No, and GSM8K answers")
    func graderTrickyOutputs() {
        let lilyPad = EvalQuestionItem(
            category: "Reasoning",
            prompt: "Lily pad doubling",
            expected: "47",
            matchMode: .numeric
        )
        #expect(QuantEvaluationsRunner.grade(item: lilyPad, response: "<think>2^48 / 2 = 2^47</think>The lake is half covered on day \\boxed{47}.").passed)
        #expect(!QuantEvaluationsRunner.grade(item: lilyPad, response: "Final Answer: \\boxed{24}").passed)

        let bigO = EvalQuestionItem(
            category: "Coding",
            prompt: "Binary search complexity",
            expected: "O(log n)",
            matchMode: .contains
        )
        #expect(QuantEvaluationsRunner.grade(item: bigO, response: "The worst-case complexity is O(log(n)).").passed)
        #expect(!QuantEvaluationsRunner.grade(item: bigO, response: "The worst-case complexity is O(n log n).").passed)

        let tungsten = EvalQuestionItem(
            category: "Factual QA",
            prompt: "Chemical symbol for Tungsten",
            expected: "W",
            matchMode: .exact
        )
        #expect(QuantEvaluationsRunner.grade(item: tungsten, response: "W").passed)
        #expect(QuantEvaluationsRunner.grade(item: tungsten, response: "\\boxed{W}").passed)
        #expect(!QuantEvaluationsRunner.grade(item: tungsten, response: "Water").passed)

        let logicNo = EvalQuestionItem(
            category: "Logic",
            prompt: "All cats are mammals...",
            expected: "No",
            matchMode: .exact
        )
        #expect(QuantEvaluationsRunner.grade(item: logicNo, response: "No.").passed)
        #expect(!QuantEvaluationsRunner.grade(item: logicNo, response: "Yes").passed)
        #expect(!QuantEvaluationsRunner.grade(item: logicNo, response: "I don't know").passed)

        let gsmItem = EvalQuestionItem(
            category: "Custom",
            prompt: "How many apples?",
            expected: "42",
            matchMode: .auto
        )
        #expect(QuantEvaluationsRunner.grade(item: gsmItem, response: "First 20 + 22 = 42.\n#### 42").passed)
        #expect(!QuantEvaluationsRunner.grade(item: gsmItem, response: "First 42, actually 40.\n#### 40").passed)

        // Unclosed <think> tags must not leak reasoning text and must surface a clear cutoff rationale
        let unclosedThink = "<think>\nLet's reason step by step. Maybe 47? Or 24?"
        let (unclosedPassed, unclosedRationale) = QuantEvaluationsRunner.grade(item: lilyPad, response: unclosedThink)
        #expect(!unclosedPassed)
        #expect(unclosedRationale.contains("Truncated inside <think>"))
        #expect(QuantEvaluationsRunner.stripThinking(unclosedThink).isEmpty)

        // Gemma-style <thought>...</thought> and <|thought|>...<|/thought|> blocks
        let gemmaThoughtClosed = "<thought>Let's calculate 2^48 / 2 = 2^47.</thought>The answer is 47."
        let closedStatus = QuantEvaluationsRunner.stripThinkingWithStatus(gemmaThoughtClosed)
        #expect(!closedStatus.truncatedInThinking)
        #expect(closedStatus.cleaned == "The answer is 47.")
        #expect(QuantEvaluationsRunner.grade(item: lilyPad, response: gemmaThoughtClosed).passed)

        let gemmaPipeThoughtClosed = "<|thought|>Step 1: 48 - 1 = 47.<|/thought|>47"
        let pipeClosedStatus = QuantEvaluationsRunner.stripThinkingWithStatus(gemmaPipeThoughtClosed)
        #expect(!pipeClosedStatus.truncatedInThinking)
        #expect(pipeClosedStatus.cleaned == "47")
        #expect(QuantEvaluationsRunner.grade(item: lilyPad, response: gemmaPipeThoughtClosed).passed)

        let gemmaPipeThoughtUnclosed = "<|thought|>Still thinking about 47 or 48 without closing..."
        let pipeUnclosedStatus = QuantEvaluationsRunner.stripThinkingWithStatus(gemmaPipeThoughtUnclosed)
        #expect(pipeUnclosedStatus.truncatedInThinking)
        #expect(pipeUnclosedStatus.cleaned.isEmpty)

        // Per-sample generation error sentinel must produce a clear failure rationale
        let (errPassed, errRationale) = QuantEvaluationsRunner.grade(
            item: lilyPad,
            response: "__QUANTLAB_EVAL_ERROR__:Context limit exceeded"
        )
        #expect(!errPassed)
        #expect(errRationale.contains("Generation error: Context limit exceeded"))
    }

    @Test("Duplicate prompts in outcomes produce distinct UUIDs and accuracy matches passedCount / outcomes.count")
    func duplicateOutcomesAndAccuracyConsistency() {
        let duplicatePrompt = "What is 2 + 2?"
        let outcomes: [EvaluationTaskOutcome] = [
            EvaluationTaskOutcome(category: "Math", prompt: duplicatePrompt, expected: "4", actualResponse: "4", passed: true, rationale: "Exact 4"),
            EvaluationTaskOutcome(category: "Math", prompt: duplicatePrompt, expected: "4", actualResponse: "[Truncated inside <think>]", passed: false, rationale: "Truncated inside <think> (hit token limit)"),
            EvaluationTaskOutcome(category: "Math", prompt: "What is 3 + 3?", expected: "6", actualResponse: "", passed: false, rationale: "Expected 6, got ''"),
        ]

        #expect(Set(outcomes.map(\.id)).count == 3)

        let passedCount = outcomes.filter(\.passed).count
        let expectedScore = Double(passedCount) / Double(outcomes.count)
        let report = QuantEvaluationReport(
            variantName: "test_variant",
            modelPath: "/tmp/test.aimodel",
            suiteName: EvalSuiteSource.builtIn15.displayName,
            accuracyScore: expectedScore,
            durationSeconds: 1.0,
            groupedSummary: "",
            outcomes: outcomes
        )
        #expect(report.suiteName == "Built-in")
        #expect(report.questionCount == 3)
        #expect(abs(report.accuracyScore - (1.0 / 3.0)) < 1e-9)
    }

    @Test("EvalJSONLParser auto-detects canonical, GSM8K, and instruction schemas")
    func parserAutoDetectionAndGSM8K() throws {
        let canonical = """
        {"category":"Math","prompt":"What is 2+2?","expected":4,"match_mode":"numeric"}
        {"category":"Fact","prompt":"Capital of France?","expected":"Paris"}
        """
        let canonicalOutcome = try EvalJSONLParser.parse(text: canonical)
        guard case .parsed(let canonicalItems, let canonicalSkipped) = canonicalOutcome else {
            Issue.record("Expected canonical JSONL to auto-parse")
            return
        }
        #expect(canonicalSkipped == 0)
        #expect(canonicalItems.count == 2)
        #expect(canonicalItems[0].expected == "4")
        #expect(canonicalItems[0].matchMode == .numeric)
        #expect(canonicalItems[1].category == "Fact")
        #expect(canonicalItems[1].matchMode == .auto)

        let gsm8k = """
        {"question":"Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether?","answer":"Natalia sold 48/2 = 24 clips in May.\\nNatalia sold 48+24 = 72 clips altogether.\\n#### 72"}
        """
        let gsmOutcome = try EvalJSONLParser.parse(text: gsm8k)
        guard case .parsed(let gsmItems, _) = gsmOutcome else {
            Issue.record("Expected GSM8K JSONL to auto-parse")
            return
        }
        #expect(gsmItems.count == 1)
        #expect(gsmItems[0].category == "Custom")
        #expect(gsmItems[0].expected == "72")

        let instruction = """
        {"instruction":"Translate yes to Spanish","output":"si","domain":"Language"}
        """
        let instructionOutcome = try EvalJSONLParser.parse(text: instruction)
        guard case .parsed(let instItems, _) = instructionOutcome else {
            Issue.record("Expected instruction/output JSONL to auto-parse")
            return
        }
        #expect(instItems.count == 1)
        #expect(instItems[0].category == "Language")
        #expect(instItems[0].prompt == "Translate yes to Spanish")
        #expect(instItems[0].expected == "si")
    }

    @Test("EvalJSONLParser requests field mapping for unrecognized keys and parses after mapping")
    func parserManualFieldMapping() throws {
        let customKeysText = """
        {"q": "2+2", "a": 4, "grp": "Math"}
        {"q": "3*3", "a": 9, "grp": "Math"}
        """
        let firstOutcome = try EvalJSONLParser.parse(text: customKeysText)
        guard case .needsFieldMapping(let keys, let samples) = firstOutcome else {
            Issue.record("Expected .needsFieldMapping for non-standard keys q/a")
            return
        }
        #expect(Set(keys) == Set(["q", "a", "grp"]))
        #expect(samples["q"] == "2+2")
        #expect(samples["a"] == "4")

        let mappedOutcome = try EvalJSONLParser.parse(
            text: customKeysText,
            questionKey: "q",
            answerKey: "a",
            categoryKey: "grp"
        )
        guard case .parsed(let items, let skipped) = mappedOutcome else {
            Issue.record("Expected parsed items after manual mapping")
            return
        }
        #expect(skipped == 0)
        #expect(items.count == 2)
        #expect(items[0].category == "Math")
        #expect(items[0].prompt == "2+2")
        #expect(items[0].expected == "4")
        #expect(items[1].expected == "9")
    }

    @Test("EvalJSONLParser throws descriptive errors on invalid text and round-trips encoded JSONL")
    func parserErrorsAndRoundTrip() throws {
        #expect(throws: EvalJSONLParser.ParseError.self) {
            try EvalJSONLParser.parse(text: "not valid json\nstill broken")
        }

        let sourceItems = [
            EvalQuestionItem(category: "Reasoning", prompt: "What is 6 * 7?", expected: "42", matchMode: .numeric),
            EvalQuestionItem(category: "Logic", prompt: "Is 5 > 3?", expected: "Yes", matchMode: .exact),
            EvalQuestionItem(category: "Custom", prompt: "Capital of Italy?", expected: "Rome", matchMode: .auto),
        ]
        let encoded = try EvalJSONLParser.encodeToJSONL(sourceItems)
        let reparsedOutcome = try EvalJSONLParser.parse(text: encoded)
        guard case .parsed(let reparsed, let skipped) = reparsedOutcome else {
            Issue.record("Expected round-tripped JSONL to parse")
            return
        }
        #expect(skipped == 0)
        #expect(reparsed.count == sourceItems.count)
        for (lhs, rhs) in zip(sourceItems, reparsed) {
            #expect(lhs.category == rhs.category)
            #expect(lhs.prompt == rhs.prompt)
            #expect(lhs.expected == rhs.expected)
            #expect(lhs.matchMode == rhs.matchMode)
        }
    }

    @MainActor
    @Test("QuantLabDocument decodes legacy payloads missing evalSuiteSource and writes custom-eval.jsonl")
    func documentBackwardCompatibilityAndCustomJSONLWrapper() async throws {
        let arch = ModelArchitectureProfile.qwen3_0_6B
        let recipe = CompressionRecipe.makePreset(.mixedFourEightBit, numLayers: arch.numLayers)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]

        // Legacy layer-specs.json without evalSuiteSource / customEvalItems / importedEvalItems
        struct LegacyPayload: Encodable {
            var schemaVersion: Int
            var architecture: ModelArchitectureProfile
            var recipe: CompressionRecipe
            var baselineAssetPath: String?
            var candidateAssetPath: String?
            var hfCheckpointPath: String?
            var discoveredAssets: [ModelAssetDescriptor]
        }

        let legacy = LegacyPayload(
            schemaVersion: 1,
            architecture: arch,
            recipe: recipe,
            baselineAssetPath: nil,
            candidateAssetPath: nil,
            hfCheckpointPath: nil,
            discoveredAssets: []
        )

        let legacyWrapper = FileWrapper(directoryWithFileWrappers: [:])
        let specsFile = FileWrapper(regularFileWithContents: try encoder.encode(legacy))
        specsFile.preferredFilename = "layer-specs.json"
        legacyWrapper.addFileWrapper(specsFile)

        let decodedLegacy = try QuantLabDocument.decodeSnapshot(from: legacyWrapper)
        #expect(decodedLegacy.payload.evalSuiteSource == .builtIn15)
        #expect(decodedLegacy.payload.customEvalItems.isEmpty)
        #expect(decodedLegacy.payload.importedEvalItems.isEmpty)

        // Round-trip document with customEvalItems writes custom-eval.jsonl inside package wrapper
        let doc = QuantLabDocument()
        let undoManager = UndoManager()
        let customItems = [
            EvalQuestionItem(category: "Custom", prompt: "2 + 3?", expected: "5", matchMode: .numeric)
        ]
        doc.setCustomEvalItems(customItems, undoManager: undoManager)

        let snapshot = try await doc.snapshot(contentType: .quantlabExperiment)
        let savedWrapper = try QuantLabDocument.encodeSnapshot(snapshot)
        #expect(savedWrapper.fileWrappers?["custom-eval.jsonl"] != nil)

        let reloaded = try QuantLabDocument.decodeSnapshot(from: savedWrapper)
        #expect(reloaded.payload.evalSuiteSource == .customEditor)
        #expect(reloaded.payload.customEvalItems.count == 1)
        #expect(reloaded.payload.customEvalItems.first?.prompt == "2 + 3?")
    }

    @Test("QuantEvaluationReport tracks think-loop truncation rate, non-truncated accuracy, and decodes legacy JSON")
    func truncationMetricsAndLegacyOutcomeDecoding() throws {
        let outcomes = [
            EvaluationTaskOutcome(
                category: "Reasoning",
                prompt: "P1",
                expected: "5",
                actualResponse: "[Truncated inside <think>]",
                passed: false,
                rationale: "Truncated inside <think> (hit token limit)",
                wasTruncatedInThinking: true
            ),
            EvaluationTaskOutcome(
                category: "Arithmetic",
                prompt: "P2",
                expected: "42",
                actualResponse: "42",
                passed: true,
                rationale: "Exact match",
                wasTruncatedInThinking: false
            ),
            EvaluationTaskOutcome(
                category: "Logic",
                prompt: "P3",
                expected: "No",
                actualResponse: "Yes",
                passed: false,
                rationale: "Expected No",
                wasTruncatedInThinking: false
            ),
        ]

        let report = QuantEvaluationReport(
            variantName: "qwen3_4bit",
            modelPath: "/tmp/q4.aimodel",
            suiteName: "Built-in",
            accuracyScore: 1.0 / 3.0,
            durationSeconds: 12.0,
            groupedSummary: "",
            outcomes: outcomes
        )
        #expect(report.truncatedCount == 1)
        #expect(abs(report.truncationRate - (1.0 / 3.0)) < 1e-9)
        let nonTruncAcc = try #require(report.nonTruncatedAccuracy)
        #expect(abs(nonTruncAcc - 0.5) < 1e-9)

        let allTruncated = QuantEvaluationReport(
            variantName: "qwen3_2bit",
            modelPath: "/tmp/q2.aimodel",
            accuracyScore: 0.0,
            durationSeconds: 4.0,
            groupedSummary: "",
            outcomes: [outcomes[0]]
        )
        #expect(allTruncated.truncatedCount == 1)
        #expect(abs(allTruncated.truncationRate - 1.0) < 1e-9)
        #expect(allTruncated.nonTruncatedAccuracy == nil)

        // Legacy EvaluationTaskOutcome JSON missing id & wasTruncatedInThinking
        let legacyOutcomeJSON = """
        {"category":"Math","prompt":"1+1","expected":"2","actualResponse":"2","passed":true,"rationale":"ok"}
        """
        let decodedOutcome = try JSONDecoder().decode(EvaluationTaskOutcome.self, from: Data(legacyOutcomeJSON.utf8))
        #expect(decodedOutcome.wasTruncatedInThinking == false)
        #expect(decodedOutcome.passed)

        // Legacy VariantBenchmarkRun JSON missing suiteName, questionCount, truncatedCount
        let legacyRunJSON = """
        {"id":"00000000-0000-0000-0000-000000000001","variantName":"fp16","aimodelPath":"/tmp/fp16","timestamp":0,"effectiveBitsPerWeight":16.0,"diskSizeGB":1.1,"prefillLatencyMs":20.0,"decodeTokensPerSecond":80.0,"peakUnifiedMemoryMB":1200.0}
        """
        let decodedRun = try JSONDecoder().decode(VariantBenchmarkRun.self, from: Data(legacyRunJSON.utf8))
        #expect(decodedRun.truncatedCount == nil)
        #expect(decodedRun.suiteName == nil)
    }
}
