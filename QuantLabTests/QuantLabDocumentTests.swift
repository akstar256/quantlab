import Foundation
import Testing
import UniformTypeIdentifiers
@testable import QuantLab

@Suite("QuantLabDocument Package & Undo Tests")
struct QuantLabDocumentTests {

    @MainActor
    @Test("Document snapshot round-trips all package files through FileWrapper")
    func packageRoundTrip() async throws {
        let doc = QuantLabDocument()
        let undoManager = UndoManager()

        doc.setLayerFormat(.fp16, forLayer: 5, role: .qProj, undoManager: undoManager)
        doc.addBenchmarkRun(
            VariantBenchmarkRun(
                variantName: "qwen3_0_6b_4bit_dynamic",
                aimodelPath: QuantLabDocument.default4BitExportPath,
                effectiveBitsPerWeight: 4.5,
                diskSizeGB: 0.42,
                prefillLatencyMs: 28.4,
                decodeTokensPerSecond: 148.2,
                peakUnifiedMemoryMB: 620.0,
                meanKLDivergence: 0.041,
                evaluationScore: 0.85,
                evaluationSummary: "4/5 tasks passed"
            ),
            undoManager: undoManager
        )

        let snapshot = try await doc.snapshot(contentType: .quantlabExperiment)
        let wrapper = try QuantLabDocument.encodeSnapshot(snapshot)

        #expect(wrapper.isDirectory)
        let children = try #require(wrapper.fileWrappers)
        #expect(children["layer-specs.json"] != nil)
        #expect(children["recipe.yaml"] != nil)
        #expect(children["benchmark-runs.json"] != nil)
        #expect(children["eval-summary.json"] != nil)

        let decodedSnapshot = try QuantLabDocument.decodeSnapshot(from: wrapper)
        let reopened = QuantLabDocument()
        try await reopened.apply(snapshot: decodedSnapshot, previous: nil)

        #expect(reopened.recipe.format(forLayer: 5, role: .qProj) == .fp16)
        #expect(reopened.benchmarkRuns.count == 1)
        #expect(reopened.benchmarkRuns.first?.variantName == "qwen3_0_6b_4bit_dynamic")
        #expect(reopened.evalSummary.bestParetoVariantName == "qwen3_0_6b_4bit_dynamic")
        #expect(reopened.generatedYAML == doc.generatedYAML)
    }

    @MainActor
    @Test("Undo and redo restore layer bit-width mutations for autosave tracking")
    func undoRedoMutations() {
        let doc = QuantLabDocument()
        let undoManager = UndoManager()
        undoManager.groupsByEvent = false

        let originalFormat = doc.recipe.format(forLayer: 12, role: .downProj)
        #expect(originalFormat == .int4PerBlock(blockSize: 32))

        undoManager.beginUndoGrouping()
        doc.setLayerFormat(.int8, forLayer: 12, role: .downProj, undoManager: undoManager)
        undoManager.endUndoGrouping()

        #expect(doc.recipe.format(forLayer: 12, role: .downProj) == .int8)
        #expect(undoManager.canUndo)

        undoManager.undo()
        #expect(doc.recipe.format(forLayer: 12, role: .downProj) == originalFormat)
        #expect(undoManager.canRedo)

        undoManager.redo()
        #expect(doc.recipe.format(forLayer: 12, role: .downProj) == .int8)
    }

    @MainActor
    @Test("Pre-wires local Qwen3-0.6B exports and HuggingFace cache when present")
    func quickOpenDetection() {
        let doc = QuantLabDocument()
        #expect(doc.candidateAssetPath == QuantLabDocument.default4BitExportPath)
        #expect(doc.baselineAssetPath == QuantLabDocument.defaultFP16ExportPath)
        #expect(doc.hfCheckpointPath != nil)
    }

    @MainActor
    @Test("Duplicate model+recipe benchmark runs replace in place while distinct variants remain separate")
    func benchmarkDeduplicationAndDelete() {
        let doc = QuantLabDocument()
        let undoManager = UndoManager()

        let run1 = VariantBenchmarkRun(
            variantName: "qwen3_0_6b_4bit_dynamic",
            aimodelPath: QuantLabDocument.default4BitExportPath,
            effectiveBitsPerWeight: 4.5,
            diskSizeGB: 0.31,
            prefillLatencyMs: 24.0,
            decodeTokensPerSecond: 192.0,
            peakUnifiedMemoryMB: 620.0,
            meanKLDivergence: 0.099,
            evaluationScore: 0.80
        )
        let run2Updated = VariantBenchmarkRun(
            variantName: "qwen3_0_6b_4bit_dynamic",
            aimodelPath: QuantLabDocument.default4BitExportPath,
            effectiveBitsPerWeight: 4.5,
            diskSizeGB: 0.31,
            prefillLatencyMs: 22.0,
            decodeTokensPerSecond: 197.5,
            peakUnifiedMemoryMB: 615.0,
            meanKLDivergence: 0.098,
            evaluationScore: 1.0
        )
        let run3Baseline = VariantBenchmarkRun(
            variantName: "qwen3_0_6b_dynamic",
            aimodelPath: QuantLabDocument.defaultFP16ExportPath,
            effectiveBitsPerWeight: 16.0,
            diskSizeGB: 1.11,
            prefillLatencyMs: 32.0,
            decodeTokensPerSecond: 84.0,
            peakUnifiedMemoryMB: 1320.0,
            meanKLDivergence: 0.0,
            evaluationScore: 1.0
        )

        doc.addBenchmarkRun(run1, undoManager: undoManager)
        doc.addBenchmarkRun(run2Updated, undoManager: undoManager)
        doc.addBenchmarkRun(run3Baseline, undoManager: undoManager)

        #expect(doc.benchmarkRuns.count == 2)
        #expect(doc.benchmarkRuns.first?.id == run2Updated.id)
        #expect(doc.benchmarkRuns.first?.evaluationScore == 1.0)

        doc.deleteBenchmarkRun(id: run2Updated.id, undoManager: undoManager)
        #expect(doc.benchmarkRuns.count == 1)
        #expect(doc.benchmarkRuns.first?.id == run3Baseline.id)
    }

    @MainActor
    @Test("KV Cache format and pipeline stage stay synchronized")
    func kvCacheStateConsistency() {
        let doc = QuantLabDocument()
        let undoManager = UndoManager()

        doc.setKVFormat(.fp8, undoManager: undoManager)
        #expect(doc.recipe.kvCacheFormat == .fp8)
        #expect(doc.recipe.executionMode == .graph)
        #expect(doc.recipe.stages.first(where: { $0.kind == .kvCacheQuantization })?.isEnabled == true)

        doc.setStageEnabled(.kvCacheQuantization, isEnabled: false, undoManager: undoManager)
        #expect(doc.recipe.kvCacheFormat == .none)
    }

    @MainActor
    @Test("Cancelling export resets progress state and appends log message immediately")
    func cancelExportResetsUIStateImmediately() {
        let doc = QuantLabDocument()
        let session = QuantLabSessionViewModel(document: doc)
        defer { session.stopBackgroundPolling() }

        session.isExporting = true
        session.exportPhase = .quantizing
        session.exportProgress = 0.42
        session.exportLogs = ["Wrote recipe YAML"]

        session.cancelExport()

        #expect(session.isExporting == false)
        #expect(session.exportPhase == .cancelled)
        #expect(session.exportPhase?.rawValue == "Export cancelled")
        #expect(session.exportProgress == 0)
        #expect(session.exportLogs.last == "Cancelled by user.")
    }
}
