import Foundation
import Observation
import SwiftUI
import UniformTypeIdentifiers

/// JSON payload for core configuration stored in `layer-specs.json` inside `.quantlab` packages.
public struct QuantLabLayerSpecsPayload: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var architecture: ModelArchitectureProfile
    public var recipe: CompressionRecipe
    public var baselineAssetPath: String?
    public var candidateAssetPath: String?
    public var hfCheckpointPath: String?
    public var discoveredAssets: [ModelAssetDescriptor]

    public init(
        schemaVersion: Int = 1,
        architecture: ModelArchitectureProfile,
        recipe: CompressionRecipe,
        baselineAssetPath: String?,
        candidateAssetPath: String?,
        hfCheckpointPath: String?,
        discoveredAssets: [ModelAssetDescriptor]
    ) {
        self.schemaVersion = schemaVersion
        self.architecture = architecture
        self.recipe = recipe
        self.baselineAssetPath = baselineAssetPath
        self.candidateAssetPath = candidateAssetPath
        self.hfCheckpointPath = hfCheckpointPath
        self.discoveredAssets = discoveredAssets
    }
}

/// Summary record stored in `eval-summary.json` inside `.quantlab` packages.
public struct QuantLabEvalSummary: Codable, Sendable, Equatable {
    public var updatedAt: Date
    public var totalVariantsTested: Int
    public var bestParetoVariantName: String?
    public var bestEvaluationScore: Double?
    public var notes: String

    public init(
        updatedAt: Date = Date(),
        totalVariantsTested: Int = 0,
        bestParetoVariantName: String? = nil,
        bestEvaluationScore: Double? = nil,
        notes: String = ""
    ) {
        self.updatedAt = updatedAt
        self.totalVariantsTested = totalVariantsTested
        self.bestParetoVariantName = bestParetoVariantName
        self.bestEvaluationScore = bestEvaluationScore
        self.notes = notes
    }
}

/// Sendable snapshot exchanged across actor boundaries by macOS 27 `DocumentReader` / `DocumentWriter`.
public struct QuantLabDocumentSnapshot: Sendable {
    var payload: QuantLabLayerSpecsPayload
    var weightReport: WeightInspectionReport?
    var benchmarkRuns: [VariantBenchmarkRun]
    var evalSummary: QuantLabEvalSummary
    var yamlText: String
}

/// macOS 27 `Document` package (`.quantlab`) holding recipe, layer stats, benchmarks, and evals.
@Observable
public final class QuantLabDocument: Document {
    public static let readableContentTypes: [UTType] = [.quantlabExperiment]
    public static let writableContentTypes: [UTType] = [.quantlabExperiment]

    public static let defaultExportsDirectory = (NSHomeDirectory() as NSString)
        .appendingPathComponent("Downloads/coreai-models/exports")
    public static let default4BitExportPath = (NSHomeDirectory() as NSString)
        .appendingPathComponent("Downloads/coreai-models/exports/qwen3_0_6b_4bit_dynamic")
    public static let defaultFP16ExportPath = (NSHomeDirectory() as NSString)
        .appendingPathComponent("Downloads/coreai-models/exports/qwen3_0_6b_dynamic")

    public var architecture: ModelArchitectureProfile
    public var recipe: CompressionRecipe
    public var baselineAssetPath: String?
    public var candidateAssetPath: String?
    public var hfCheckpointPath: String?
    public var discoveredAssets: [ModelAssetDescriptor]
    public var weightReport: WeightInspectionReport?
    public var benchmarkRuns: [VariantBenchmarkRun]
    public var evalSummary: QuantLabEvalSummary

    public init() {
        let arch = ModelArchitectureProfile.qwen3_0_6B
        self.architecture = arch
        self.recipe = CompressionRecipe.makePreset(.mixedFourEightBit, numLayers: arch.numLayers)

        let fm = FileManager.default
        self.baselineAssetPath = fm.fileExists(atPath: Self.defaultFP16ExportPath)
            ? Self.defaultFP16ExportPath
            : nil
        self.candidateAssetPath = fm.fileExists(atPath: Self.default4BitExportPath)
            ? Self.default4BitExportPath
            : nil
        self.hfCheckpointPath = Self.detectCachedQwenCheckpointPath()
        self.discoveredAssets = []
        self.weightReport = nil
        self.benchmarkRuns = []
        self.evalSummary = QuantLabEvalSummary()
    }

    public static func detectCachedQwenCheckpointPath() -> String? {
        let snapshotsRoot = (NSHomeDirectory() as NSString)
            .appendingPathComponent(".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots")
        let fm = FileManager.default
        guard let children = try? fm.contentsOfDirectory(atPath: snapshotsRoot) else {
            return nil
        }
        for child in children.sorted() {
            let candidate = (snapshotsRoot as NSString).appendingPathComponent(child)
            let weightsPath = (candidate as NSString).appendingPathComponent("model.safetensors")
            if fm.fileExists(atPath: weightsPath) {
                return candidate
            }
        }
        return nil
    }

    public var generatedYAML: String {
        CoreAIOptYAMLGenerator.generateYAML(for: recipe, numLayers: architecture.numLayers)
    }

    public var memoryEstimate: RecipeMemoryEstimate {
        RecipeMemoryEstimate.estimate(recipe: recipe, architecture: architecture)
    }

    // MARK: - Document Protocol

    public func reader(configuration: sending ReadConfiguration) -> sending FileWrapperDocumentReader<QuantLabDocumentSnapshot> {
        FileWrapperDocumentReader(configuration) { fileWrapper in
            try Self.decodeSnapshot(from: fileWrapper)
        }
    }

    public func writer(configuration: sending WriteConfiguration) -> sending FileWrapperDocumentWriter<QuantLabDocumentSnapshot> {
        FileWrapperDocumentWriter(configuration) { snapshot, _ in
            try Self.encodeSnapshot(snapshot)
        }
    }

    @MainActor
    public func snapshot(contentType: UTType) async throws -> sending QuantLabDocumentSnapshot {
        let payload = QuantLabLayerSpecsPayload(
            architecture: architecture,
            recipe: recipe,
            baselineAssetPath: baselineAssetPath,
            candidateAssetPath: candidateAssetPath,
            hfCheckpointPath: hfCheckpointPath,
            discoveredAssets: discoveredAssets
        )
        return QuantLabDocumentSnapshot(
            payload: payload,
            weightReport: weightReport,
            benchmarkRuns: benchmarkRuns,
            evalSummary: evalSummary,
            yamlText: generatedYAML
        )
    }

    @MainActor
    public func apply(snapshot: QuantLabDocumentSnapshot, previous: QuantLabDocumentSnapshot?) async throws {
        architecture = snapshot.payload.architecture
        recipe = snapshot.payload.recipe
        baselineAssetPath = snapshot.payload.baselineAssetPath
        candidateAssetPath = snapshot.payload.candidateAssetPath
        hfCheckpointPath = snapshot.payload.hfCheckpointPath
        discoveredAssets = snapshot.payload.discoveredAssets
        weightReport = snapshot.weightReport
        benchmarkRuns = snapshot.benchmarkRuns
        evalSummary = snapshot.evalSummary
    }

    // MARK: - Package Serialization Helpers

    static func decodeSnapshot(from wrapper: FileWrapper) throws -> QuantLabDocumentSnapshot {
        guard wrapper.isDirectory, let children = wrapper.fileWrappers else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        guard let specsData = children["layer-specs.json"]?.regularFileContents else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let payload = try decoder.decode(QuantLabLayerSpecsPayload.self, from: specsData)

        let weightReport: WeightInspectionReport? = try children["weight-stats.json"]?.regularFileContents.map {
            try decoder.decode(WeightInspectionReport.self, from: $0)
        }

        let benchmarkRuns: [VariantBenchmarkRun] = try children["benchmark-runs.json"]?.regularFileContents.map {
            try decoder.decode([VariantBenchmarkRun].self, from: $0)
        } ?? []

        let evalSummary: QuantLabEvalSummary = try children["eval-summary.json"]?.regularFileContents.map {
            try decoder.decode(QuantLabEvalSummary.self, from: $0)
        } ?? QuantLabEvalSummary()

        let yamlText = children["recipe.yaml"]?.regularFileContents
            .flatMap { String(data: $0, encoding: .utf8) }
            ?? CoreAIOptYAMLGenerator.generateYAML(for: payload.recipe, numLayers: payload.architecture.numLayers)

        return QuantLabDocumentSnapshot(
            payload: payload,
            weightReport: weightReport,
            benchmarkRuns: benchmarkRuns,
            evalSummary: evalSummary,
            yamlText: yamlText
        )
    }

    static func encodeSnapshot(_ snapshot: QuantLabDocumentSnapshot) throws -> FileWrapper {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601

        let directory = FileWrapper(directoryWithFileWrappers: [:])

        let specsWrapper = FileWrapper(regularFileWithContents: try encoder.encode(snapshot.payload))
        specsWrapper.preferredFilename = "layer-specs.json"
        directory.addFileWrapper(specsWrapper)

        let yamlWrapper = FileWrapper(regularFileWithContents: Data(snapshot.yamlText.utf8))
        yamlWrapper.preferredFilename = "recipe.yaml"
        directory.addFileWrapper(yamlWrapper)

        if let weightReport = snapshot.weightReport {
            let weightWrapper = FileWrapper(regularFileWithContents: try encoder.encode(weightReport))
            weightWrapper.preferredFilename = "weight-stats.json"
            directory.addFileWrapper(weightWrapper)
        }

        let runsWrapper = FileWrapper(regularFileWithContents: try encoder.encode(snapshot.benchmarkRuns))
        runsWrapper.preferredFilename = "benchmark-runs.json"
        directory.addFileWrapper(runsWrapper)

        let evalWrapper = FileWrapper(regularFileWithContents: try encoder.encode(snapshot.evalSummary))
        evalWrapper.preferredFilename = "eval-summary.json"
        directory.addFileWrapper(evalWrapper)

        return directory
    }

    // MARK: - Undo-Registered Mutations (Required for Autosave & ⌘Z)

    @MainActor
    public func applyRecipe(_ newRecipe: CompressionRecipe, undoManager: UndoManager?, actionName: String = "Edit Recipe") {
        let oldRecipe = recipe
        guard oldRecipe != newRecipe else { return }
        recipe = newRecipe
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.applyRecipe(oldRecipe, undoManager: undoManager, actionName: actionName)
            }
        }
        undoManager?.setActionName(actionName)
    }

    @MainActor
    public func applyPreset(_ preset: RecipePresetKind, undoManager: UndoManager?) {
        let updated = CompressionRecipe.makePreset(preset, numLayers: architecture.numLayers)
        applyRecipe(updated, undoManager: undoManager, actionName: "Apply \(preset.displayName)")
    }

    @MainActor
    public func setLayerFormat(
        _ format: QuantizationBitFormat,
        forLayer layerIndex: Int,
        role: TransformerModuleRole? = nil,
        undoManager: UndoManager?
    ) {
        var next = recipe
        next.setFormat(format, forLayer: layerIndex, role: role)
        let targetName = role?.shortLabel ?? "Layer \(layerIndex)"
        applyRecipe(next, undoManager: undoManager, actionName: "Set \(targetName) to \(format.displayName)")
    }

    @MainActor
    public func setLayerRangeFormat(
        _ format: QuantizationBitFormat,
        layers: [Int],
        roles: [TransformerModuleRole] = TransformerModuleRole.allCases,
        undoManager: UndoManager?
    ) {
        var next = recipe
        for layerIndex in layers {
            for role in roles {
                next.setFormat(format, forLayer: layerIndex, role: role)
            }
        }
        applyRecipe(next, undoManager: undoManager, actionName: "Brush \(layers.count) Layers to \(format.displayName)")
    }

    @MainActor
    public func moveStages(fromOffsets source: IndexSet, toOffset destination: Int, undoManager: UndoManager?) {
        var next = recipe
        next.stages.move(fromOffsets: source, toOffset: destination)
        applyRecipe(next, undoManager: undoManager, actionName: "Reorder Pipeline")
    }

    @MainActor
    public func reorderStage(id: String, toIndex: Int, undoManager: UndoManager?) {
        guard let fromIndex = recipe.stages.firstIndex(where: { $0.id == id }) else { return }
        var next = recipe
        let item = next.stages.remove(at: fromIndex)
        let clamped = max(0, min(next.stages.count, toIndex))
        next.stages.insert(item, at: clamped)
        applyRecipe(next, undoManager: undoManager, actionName: "Reorder Pipeline Stage")
    }

    @MainActor
    public func setStageEnabled(_ kind: CompressionPipelineStage.Kind, isEnabled: Bool, undoManager: UndoManager?) {
        guard let idx = recipe.stages.firstIndex(where: { $0.kind == kind }) else { return }
        var next = recipe
        next.stages[idx].isEnabled = isEnabled
        if kind == .kvCacheQuantization && isEnabled && next.kvCacheFormat == .none {
            next.kvCacheFormat = .int8
            next.executionMode = .graph
        } else if kind == .kvCacheQuantization && !isEnabled {
            next.kvCacheFormat = .none
        }
        applyRecipe(next, undoManager: undoManager, actionName: isEnabled ? "Enable \(kind.title)" : "Disable \(kind.title)")
    }

    @MainActor
    public func setKVFormat(_ kvFormat: KVCacheQuantFormat, undoManager: UndoManager?) {
        var next = recipe
        next.kvCacheFormat = kvFormat
        if let idx = next.stages.firstIndex(where: { $0.kind == .kvCacheQuantization }) {
            next.stages[idx].isEnabled = (kvFormat != .none)
        }
        if kvFormat != .none {
            next.executionMode = .graph
        }
        applyRecipe(next, undoManager: undoManager, actionName: "Set KV Cache to \(kvFormat.displayName)")
    }

    @MainActor
    public func setBaselineAssetPath(_ path: String?, undoManager: UndoManager?) {
        let old = baselineAssetPath
        guard old != path else { return }
        baselineAssetPath = path
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.setBaselineAssetPath(old, undoManager: undoManager)
            }
        }
        undoManager?.setActionName("Select Baseline Model")
    }

    @MainActor
    public func setCandidateAssetPath(_ path: String?, undoManager: UndoManager?) {
        let old = candidateAssetPath
        guard old != path else { return }
        candidateAssetPath = path
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.setCandidateAssetPath(old, undoManager: undoManager)
            }
        }
        undoManager?.setActionName("Select Candidate Model")
    }

    @MainActor
    public func setWeightReport(_ report: WeightInspectionReport, undoManager: UndoManager?) {
        let old = weightReport
        let oldArch = architecture
        weightReport = report
        architecture = report.architecture
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                if let old {
                    target.setWeightReport(old, undoManager: undoManager)
                } else {
                    target.weightReport = nil
                    target.architecture = oldArch
                }
            }
        }
        undoManager?.setActionName("Inspect Model Weights")
    }

    @MainActor
    public func addBenchmarkRun(_ run: VariantBenchmarkRun, undoManager: UndoManager?) {
        let oldRuns = benchmarkRuns
        let oldSummary = evalSummary
        if let existingIndex = benchmarkRuns.firstIndex(where: { existing in
            existing.aimodelPath == run.aimodelPath
                && existing.variantName == run.variantName
                && abs(existing.effectiveBitsPerWeight - run.effectiveBitsPerWeight) < 0.01
        }) {
            benchmarkRuns[existingIndex] = run
        } else {
            benchmarkRuns.append(run)
        }
        recomputeEvalSummary()
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreBenchmarkState(runs: oldRuns, summary: oldSummary, undoManager: undoManager)
            }
        }
        undoManager?.setActionName("Record Benchmark Run")
    }

    @MainActor
    public func deleteBenchmarkRun(id: UUID, undoManager: UndoManager?) {
        let oldRuns = benchmarkRuns
        let oldSummary = evalSummary
        benchmarkRuns.removeAll { $0.id == id }
        recomputeEvalSummary()
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreBenchmarkState(runs: oldRuns, summary: oldSummary, undoManager: undoManager)
            }
        }
        undoManager?.setActionName("Delete Benchmark Run")
    }

    @MainActor
    private func restoreBenchmarkState(
        runs: [VariantBenchmarkRun],
        summary: QuantLabEvalSummary,
        undoManager: UndoManager?
    ) {
        let currentRuns = benchmarkRuns
        let currentSummary = evalSummary
        benchmarkRuns = runs
        evalSummary = summary
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreBenchmarkState(runs: currentRuns, summary: currentSummary, undoManager: undoManager)
            }
        }
    }

    @MainActor
    private func recomputeEvalSummary() {
        let scored = benchmarkRuns.filter { $0.evaluationScore != nil }
        let best = scored.max { ($0.evaluationScore ?? 0) < ($1.evaluationScore ?? 0) }
        evalSummary = QuantLabEvalSummary(
            updatedAt: Date(),
            totalVariantsTested: benchmarkRuns.count,
            bestParetoVariantName: best?.variantName ?? benchmarkRuns.last?.variantName,
            bestEvaluationScore: best?.evaluationScore,
            notes: "Updated across \(benchmarkRuns.count) variant runs."
        )
    }
}
