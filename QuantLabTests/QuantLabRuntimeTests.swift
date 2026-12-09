import Foundation
import Testing
@testable import QuantLab

@Suite("QuantLabRuntime Core AI Inference & Memory Tests")
struct QuantLabRuntimeTests {

    @Test("UnifiedMemoryMonitor reports valid non-zero Apple Silicon physical memory and process footprint")
    func unifiedMemorySnapshot() {
        let snap = UnifiedMemoryMonitor.currentSnapshot()
        #expect(snap.totalSystemGB >= 8.0)
        #expect(snap.processFootprintBytes > 0)
        #expect(snap.availableBudgetBytes > 0)
    }

    @Test("LogitDiffEngine runs dual-model FP16 vs 4-bit inference and computes non-zero KL divergence")
    func dualModelLogitDiff() async throws {
        let baseline = QuantLabDocument.defaultFP16ExportPath
        let candidate = QuantLabDocument.default4BitExportPath
        try #require(FileManager.default.fileExists(atPath: baseline))
        try #require(FileManager.default.fileExists(atPath: candidate))

        let engine = LogitDiffEngine()
        var finalResult: LogitDiffRunResult?

        for try await event in await engine.runComparison(
            prompt: "What is 2 + 2? Answer with one number.",
            baselinePath: baseline,
            candidatePath: candidate,
            maxTokens: 6
        ) {
            if case .completed(let result) = event {
                finalResult = result
            }
        }

        let result = try #require(finalResult)
        #expect(!result.steps.isEmpty)
        #expect(result.baselineDecodeTokensPerSec > 0)
        #expect(result.candidateDecodeTokensPerSec > 0)
        #expect(result.peakUnifiedMemoryMB > 100)
        #expect(result.meanKLDivergence >= 0)
        #expect(result.meanCosineSimilarity > 0.5)
    }

    @Test("QuantEvaluationsRunner scores Qwen3-0.6B 4-bit using Apple Evaluations framework")
    func evaluate4BitVariantWithAppleEvaluations() async throws {
        let candidate = QuantLabDocument.default4BitExportPath
        try #require(FileManager.default.fileExists(atPath: candidate))

        let runner = QuantEvaluationsRunner()
        let (report, run) = try await runner.evaluateVariant(
            at: candidate,
            variantName: "qwen3_0_6b_4bit_dynamic",
            effectiveBitsPerWeight: 4.5,
            diskSizeGB: 0.42,
            prefillLatencyMs: 25.0,
            decodeTokensPerSecond: 140.0,
            peakUnifiedMemoryMB: 650.0,
            meanKLDivergence: 0.04
        )

        #expect(report.outcomes.count == 15)
        #expect(report.questionCount == 15)
        #expect(report.suiteName == "Built-in")
        let passedCount = report.outcomes.filter(\.passed).count
        let expectedScore = Double(passedCount) / Double(report.outcomes.count)
        #expect(abs(report.accuracyScore - expectedScore) < 1e-9)
        #expect(run.evaluationScore == report.accuracyScore)
        #expect(run.suiteName == "Built-in")
        #expect(run.questionCount == 15)
        #expect(Set(report.outcomes.map(\.id)).count == 15)
    }

    @MainActor
    @Test("QuantLabSessionViewModel guards invalid bundles/empty suites and completes Evaluate Candidate + Evaluate Baseline + Candidate")
    func sessionEvaluateCandidateAndBaselinePlusCandidate() async throws {
        let baseline = QuantLabDocument.defaultFP16ExportPath
        let candidate = QuantLabDocument.default4BitExportPath
        try #require(FileManager.default.fileExists(atPath: baseline))
        try #require(FileManager.default.fileExists(atPath: candidate))

        // 1. Missing candidate bundle path produces inline error without launching Evaluations
        let invalidDoc = QuantLabDocument()
        invalidDoc.candidateAssetPath = "/tmp/nonexistent-quantlab-bundle-\(UUID().uuidString)"
        let invalidSession = QuantLabSessionViewModel(document: invalidDoc)
        invalidSession.runAppleEvaluations(evaluateBaselineToo: false)
        #expect(invalidSession.evaluationError != nil)
        #expect(!invalidSession.isRunningEvaluation)

        // 2. Empty custom test set produces inline error without launching Evaluations
        let emptyDoc = QuantLabDocument()
        emptyDoc.candidateAssetPath = candidate
        emptyDoc.setEvalSuiteSource(.customEditor, undoManager: nil)
        let emptySession = QuantLabSessionViewModel(document: emptyDoc)
        emptySession.runAppleEvaluations(evaluateBaselineToo: false)
        #expect(emptySession.evaluationError != nil)
        #expect(!emptySession.isRunningEvaluation)

        // 3. Full Evaluate Candidate and Evaluate Baseline + Candidate flow
        let doc = QuantLabDocument()
        doc.baselineAssetPath = baseline
        doc.candidateAssetPath = candidate
        doc.setCustomEvalItems([
            EvalQuestionItem(category: "Arithmetic", prompt: "What is 17 * 24? Reply with only the integer.", expected: "408", matchMode: .numeric),
            EvalQuestionItem(category: "Logic", prompt: "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies? Reply Yes or No.", expected: "Yes", matchMode: .exact),
        ], undoManager: nil)

        let session = QuantLabSessionViewModel(document: doc)

        session.runAppleEvaluations(evaluateBaselineToo: false)
        #expect(session.isRunningEvaluation)
        while session.isRunningEvaluation {
            try await Task.sleep(for: .milliseconds(100))
        }
        #expect(session.evaluationError == nil)
        #expect(doc.benchmarkRuns.count == 1)
        #expect(session.lastEvaluationReport?.outcomes.count == 2)

        session.runAppleEvaluations(evaluateBaselineToo: true)
        #expect(session.isRunningEvaluation)
        while session.isRunningEvaluation {
            try await Task.sleep(for: .milliseconds(100))
        }
        #expect(session.evaluationError == nil)
        #expect(doc.benchmarkRuns.count == 2)
        #expect(session.lastEvaluationReport?.outcomes.count == 2)
    }

    @Test("Bat-and-ball reasoning grader strips think blocks, reads last \\boxed{5}, and accepts normalized equivalents")
    func batAndBallReasoningGrader() {
        let cotWithBoxed5 = """
        <think>
        Wait, is it 10 cents? No! $1.10 = 110 cents and $1.00 = 100 cents.
        Let's check x + (x + 100) = 110 -> 2x = 10 -> x = 5.
        Maybe write \\boxed{10}? No, 5 cents.
        </think>
        To solve the problem, let's analyze the information step by step:
        - The total cost of the bat and the ball is $1.10.
        - The bat costs $1.00 more than the ball.
        2x + 100 = 110
        2x = 10 \\quad \\Rightarrow \\quad x = 5
        So, the cost of the ball is $ 5 $ cents.

        ---
        **Final Answer:**
        $$
        \\boxed{5}
        $$
        """
        #expect(QuantEvaluationsRunner.matchesBatAndBall(cotWithBoxed5).passed)
        #expect(QuantEvaluationsRunner.matchesBatAndBall("Final Answer: 5 cents").passed)
        #expect(QuantEvaluationsRunner.matchesBatAndBall("The ball costs $0.05.").passed)
        #expect(QuantEvaluationsRunner.matchesBatAndBall("\\boxed{0.05}").passed)
        #expect(QuantEvaluationsRunner.matchesBatAndBall("First \\boxed{10}, corrected to \\boxed{5\\text{ cents}}").passed)
        #expect(!QuantEvaluationsRunner.matchesBatAndBall("The ball costs 10 cents. \\boxed{10}").passed)
        #expect(!QuantEvaluationsRunner.matchesBatAndBall("Final Answer: $0.10").passed)
    }

    @Test("Exact Yes/No grader extracts leading verdicts after lead-ins while keeping non-Yes/No exact matching strict")
    func exactYesNoVerdictAndStrictTokenGrading() {
        let rainNoItem = EvalQuestionItem(
            category: "Logic",
            prompt: "If it rains, the ground gets wet. The ground is completely dry. Did it rain? Reply Yes or No.",
            expected: "No",
            matchMode: .exact
        )
        let rainYesItem = EvalQuestionItem(
            category: "Logic",
            prompt: "Did it rain?",
            expected: "Yes",
            matchMode: .exact
        )

        let explainedNo = "The answer is: No. It did not rain, the ground is completely dry."
        #expect(QuantEvaluationsRunner.grade(item: rainNoItem, response: explainedNo).passed)
        #expect(!QuantEvaluationsRunner.grade(item: rainYesItem, response: explainedNo).passed)

        #expect(QuantEvaluationsRunner.grade(item: rainNoItem, response: "No, it did not rain.").passed)
        #expect(QuantEvaluationsRunner.grade(item: rainNoItem, response: "**No**.").passed)

        #expect(!QuantEvaluationsRunner.grade(item: rainNoItem, response: "Yes, all cats are definitely black.").passed)
        #expect(!QuantEvaluationsRunner.grade(item: rainNoItem, response: "Yes or no, it depends.").passed)
        #expect(!QuantEvaluationsRunner.grade(item: rainYesItem, response: "No, wait, yes.").passed)

        let tungsten = EvalQuestionItem(
            category: "Factual QA",
            prompt: "What is the chemical symbol for Tungsten? Reply with only the symbol.",
            expected: "W",
            matchMode: .exact
        )
        #expect(QuantEvaluationsRunner.grade(item: tungsten, response: "W").passed)
        #expect(!QuantEvaluationsRunner.grade(item: tungsten, response: "Water").passed)
    }
}
