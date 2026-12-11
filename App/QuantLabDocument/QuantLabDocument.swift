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
    public var evalSuiteSource: EvalSuiteSource
    public var customEvalItems: [EvalQuestionItem]
    public var importedEvalItems: [EvalQuestionItem]

    public init(
        schemaVersion: Int = 1,
        architecture: ModelArchitectureProfile,
        recipe: CompressionRecipe,
        baselineAssetPath: String?,
        candidateAssetPath: String?,
        hfCheckpointPath: String?,
        discoveredAssets: [ModelAssetDescriptor],
        evalSuiteSource: EvalSuiteSource = .builtIn15,
        customEvalItems: [EvalQuestionItem] = [],
        importedEvalItems: [EvalQuestionItem] = []
    ) {
        self.schemaVersion = schemaVersion
        self.architecture = architecture
        self.recipe = recipe
        self.baselineAssetPath = baselineAssetPath
        self.candidateAssetPath = candidateAssetPath
        self.hfCheckpointPath = hfCheckpointPath
        self.discoveredAssets = discoveredAssets
        self.evalSuiteSource = evalSuiteSource
        self.customEvalItems = customEvalItems
        self.importedEvalItems = importedEvalItems
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion
        case architecture
        case recipe
        case baselineAssetPath
        case candidateAssetPath
        case hfCheckpointPath
        case discoveredAssets
        case evalSuiteSource
        case customEvalItems
        case importedEvalItems
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.schemaVersion = try container.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        self.architecture = try container.decode(ModelArchitectureProfile.self, forKey: .architecture)
        self.recipe = try container.decode(CompressionRecipe.self, forKey: .recipe)
        self.baselineAssetPath = try container.decodeIfPresent(String.self, forKey: .baselineAssetPath)
        self.candidateAssetPath = try container.decodeIfPresent(String.self, forKey: .candidateAssetPath)
        self.hfCheckpointPath = try container.decodeIfPresent(String.self, forKey: .hfCheckpointPath)
        self.discoveredAssets = try container.decodeIfPresent([ModelAssetDescriptor].self, forKey: .discoveredAssets) ?? []
        self.evalSuiteSource = try container.decodeIfPresent(EvalSuiteSource.self, forKey: .evalSuiteSource) ?? .builtIn15
        self.customEvalItems = try container.decodeIfPresent([EvalQuestionItem].self, forKey: .customEvalItems) ?? []
        self.importedEvalItems = try container.decodeIfPresent([EvalQuestionItem].self, forKey: .importedEvalItems) ?? []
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

    public static let lastCheckpointDefaultsKey = "QuantLab.lastCheckpointPath"

    public var architecture: ModelArchitectureProfile
    public var recipe: CompressionRecipe
    public var baselineAssetPath: String?
    public var candidateAssetPath: String?
    public var hfCheckpointPath: String?
    public var discoveredAssets: [ModelAssetDescriptor]
    public var evalSuiteSource: EvalSuiteSource
    public var customEvalItems: [EvalQuestionItem]
    public var importedEvalItems: [EvalQuestionItem]
    public var weightReport: WeightInspectionReport?
    public var benchmarkRuns: [VariantBenchmarkRun]
    public var evalSummary: QuantLabEvalSummary

    public init() {
        let fm = FileManager.default
        let persistedPath = UserDefaults.standard.string(forKey: Self.lastCheckpointDefaultsKey)
        var isDir: ObjCBool = false
        let resolvedCheckpointPath: String?
        if let persistedPath,
           !persistedPath.isEmpty,
           fm.fileExists(atPath: persistedPath, isDirectory: &isDir),
           isDir.boolValue {
            resolvedCheckpointPath = persistedPath
        } else {
            resolvedCheckpointPath = Self.detectCachedQwenCheckpointPath()
        }

        let arch = resolvedCheckpointPath.flatMap { Self.readArchitecture(fromCheckpointPath: $0) }
            ?? ModelArchitectureProfile.qwen3_0_6B
        self.architecture = arch
        self.recipe = CompressionRecipe.makePreset(.mixedFourEightBit, numLayers: arch.numLayers)

        self.baselineAssetPath = fm.fileExists(atPath: Self.defaultFP16ExportPath)
            ? Self.defaultFP16ExportPath
            : nil
        self.candidateAssetPath = fm.fileExists(atPath: Self.default4BitExportPath)
            ? Self.default4BitExportPath
            : nil
        self.hfCheckpointPath = resolvedCheckpointPath
        self.discoveredAssets = []
        self.evalSuiteSource = .builtIn15
        self.customEvalItems = []
        self.importedEvalItems = []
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

    public static func inferModelID(fromCheckpointPath path: String) -> String {
        let url = URL(fileURLWithPath: path, isDirectory: true)
        for component in url.pathComponents {
            if component.hasPrefix("models--") {
                let slug = String(component.dropFirst("models--".count))
                if let separator = slug.range(of: "--") {
                    let org = slug[..<separator.lowerBound]
                    let repo = slug[separator.upperBound...]
                    if !org.isEmpty && !repo.isEmpty {
                        return "\(org)/\(repo)"
                    }
                }
            }
        }

        let last = url.lastPathComponent
        if last.count >= 8 && last.allSatisfy(\.isHexDigit) {
            let parent = url.deletingLastPathComponent()
            if parent.lastPathComponent == "snapshots" {
                let grandparent = parent.deletingLastPathComponent()
                if !grandparent.lastPathComponent.isEmpty && grandparent.lastPathComponent != "/" {
                    return grandparent.lastPathComponent
                }
            }
            if !parent.lastPathComponent.isEmpty && parent.lastPathComponent != "/" {
                return parent.lastPathComponent
            }
        }
        return last
    }

    public static func readArchitecture(fromCheckpointPath path: String) -> ModelArchitectureProfile? {
        let configURL = URL(fileURLWithPath: path, isDirectory: true).appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }

        let textConfig = (cfg["text_config"] as? [String: Any]) ?? cfg

        func intValue(_ key: String) -> Int? {
            (textConfig[key] as? NSNumber)?.intValue ?? (cfg[key] as? NSNumber)?.intValue
        }

        guard let numLayers = intValue("num_hidden_layers"),
              let hiddenSize = intValue("hidden_size"),
              numLayers > 0,
              hiddenSize > 0 else {
            return nil
        }

        let intermediateSize = intValue("intermediate_size") ?? (hiddenSize * 4)
        let numAttentionHeads = max(1, intValue("num_attention_heads") ?? max(1, hiddenSize / 128))
        let numKVHeads = max(1, intValue("num_key_value_heads") ?? numAttentionHeads)
        let headDim = max(1, intValue("head_dim") ?? (hiddenSize / numAttentionHeads))
        let vocabSize = max(1, intValue("vocab_size") ?? 32_000)
        let maxContextLength = max(1, intValue("max_position_embeddings") ?? 8192)
        let tieWordEmbeddings = (textConfig["tie_word_embeddings"] as? Bool)
            ?? (cfg["tie_word_embeddings"] as? Bool)
            ?? true
        let archName = (cfg["architectures"] as? [String])?.first ?? "CausalLM"
        let modelID = inferModelID(fromCheckpointPath: path)

        return ModelArchitectureProfile(
            modelID: modelID,
            architectureName: archName,
            hiddenSize: hiddenSize,
            intermediateSize: intermediateSize,
            numLayers: numLayers,
            numAttentionHeads: numAttentionHeads,
            numKVHeads: numKVHeads,
            headDim: headDim,
            vocabSize: vocabSize,
            maxContextLength: maxContextLength,
            tieWordEmbeddings: tieWordEmbeddings
        )
    }

    public var generatedYAML: String {
        CoreAIOptYAMLGenerator.generateYAML(
            for: recipe,
            numLayers: architecture.numLayers,
            architectureName: architecture.architectureName,
            modelID: architecture.modelID
        )
    }

    public var memoryEstimate: RecipeMemoryEstimate {
        RecipeMemoryEstimate.estimate(
            recipe: recipe,
            architecture: architecture,
            contextLength: recipe.maxContextLength ?? 2048
        )
    }

    public var activeEvalItems: [EvalQuestionItem] {
        switch evalSuiteSource {
        case .builtIn15:
            return EvalQuestionItem.builtInSuite15
        case .customEditor:
            return customEvalItems
        case .importedJSONL:
            return importedEvalItems
        }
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
            discoveredAssets: discoveredAssets,
            evalSuiteSource: evalSuiteSource,
            customEvalItems: customEvalItems,
            importedEvalItems: importedEvalItems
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
        evalSuiteSource = snapshot.payload.evalSuiteSource
        customEvalItems = snapshot.payload.customEvalItems
        importedEvalItems = snapshot.payload.importedEvalItems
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
        let rawPayload = try decoder.decode(QuantLabLayerSpecsPayload.self, from: specsData)
        var payload = rawPayload
        if payload.customEvalItems.isEmpty,
           let customData = children["custom-eval.jsonl"]?.regularFileContents,
           let customText = String(data: customData, encoding: .utf8),
           case .parsed(let parsedItems, _) = try EvalJSONLParser.parse(text: customText) {
            payload.customEvalItems = parsedItems
        }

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
            ?? CoreAIOptYAMLGenerator.generateYAML(
                for: payload.recipe,
                numLayers: payload.architecture.numLayers,
                architectureName: payload.architecture.architectureName,
                modelID: payload.architecture.modelID
            )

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

        if !snapshot.payload.customEvalItems.isEmpty {
            let customJSONL = try EvalJSONLParser.encodeToJSONL(snapshot.payload.customEvalItems)
            let customWrapper = FileWrapper(regularFileWithContents: Data(customJSONL.utf8))
            customWrapper.preferredFilename = "custom-eval.jsonl"
            directory.addFileWrapper(customWrapper)
        }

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
    public func setCheckpointPath(_ path: String, undoManager: UndoManager?) {
        let oldPath = hfCheckpointPath
        let oldArch = architecture
        let oldRecipe = recipe
        let oldReport = weightReport

        hfCheckpointPath = path
        if let updatedArch = Self.readArchitecture(fromCheckpointPath: path) {
            architecture = updatedArch
            var prunedRecipe = recipe
            let validKeys = prunedRecipe.layerSpecs.keys.filter { $0 >= 0 && $0 < updatedArch.numLayers }
            if validKeys.count != prunedRecipe.layerSpecs.count {
                var nextSpecs: [Int: LayerCompressionSpec] = [:]
                for key in validKeys {
                    nextSpecs[key] = prunedRecipe.layerSpecs[key]
                }
                prunedRecipe.layerSpecs = nextSpecs
                recipe = prunedRecipe
            }
        }
        if oldPath != path {
            weightReport = nil
        }

        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreCheckpointState(
                    path: oldPath,
                    architecture: oldArch,
                    recipe: oldRecipe,
                    weightReport: oldReport,
                    undoManager: undoManager
                )
            }
        }
        undoManager?.setActionName("Select Weights Checkpoint")
    }

    @MainActor
    private func restoreCheckpointState(
        path: String?,
        architecture: ModelArchitectureProfile,
        recipe: CompressionRecipe,
        weightReport: WeightInspectionReport?,
        undoManager: UndoManager?
    ) {
        let currentPath = hfCheckpointPath
        let currentArch = self.architecture
        let currentRecipe = self.recipe
        let currentReport = self.weightReport

        hfCheckpointPath = path
        self.architecture = architecture
        self.recipe = recipe
        self.weightReport = weightReport

        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreCheckpointState(
                    path: currentPath,
                    architecture: currentArch,
                    recipe: currentRecipe,
                    weightReport: currentReport,
                    undoManager: undoManager
                )
            }
        }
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
    public func setEvalSuiteSource(_ source: EvalSuiteSource, undoManager: UndoManager?) {
        let old = evalSuiteSource
        guard old != source else { return }
        evalSuiteSource = source
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.setEvalSuiteSource(old, undoManager: undoManager)
            }
        }
        undoManager?.setActionName("Select Eval Suite")
    }

    @MainActor
    public func setCustomEvalItems(_ items: [EvalQuestionItem], undoManager: UndoManager?) {
        let oldItems = customEvalItems
        let oldSource = evalSuiteSource
        customEvalItems = items
        evalSuiteSource = .customEditor
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreCustomEvalState(items: oldItems, source: oldSource, undoManager: undoManager)
            }
        }
        undoManager?.setActionName("Update Custom Test Set")
    }

    @MainActor
    private func restoreCustomEvalState(
        items: [EvalQuestionItem],
        source: EvalSuiteSource,
        undoManager: UndoManager?
    ) {
        let currentItems = customEvalItems
        let currentSource = evalSuiteSource
        customEvalItems = items
        evalSuiteSource = source
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreCustomEvalState(items: currentItems, source: currentSource, undoManager: undoManager)
            }
        }
    }

    @MainActor
    public func setImportedEvalSuite(
        items: [EvalQuestionItem],
        filePath: String,
        fileName: String,
        undoManager: UndoManager?
    ) {
        let oldItems = importedEvalItems
        let oldSource = evalSuiteSource
        importedEvalItems = items
        evalSuiteSource = .importedJSONL(filePath: filePath, fileName: fileName)
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreImportedEvalState(items: oldItems, source: oldSource, undoManager: undoManager)
            }
        }
        undoManager?.setActionName("Import JSONL Test Suite")
    }

    @MainActor
    private func restoreImportedEvalState(
        items: [EvalQuestionItem],
        source: EvalSuiteSource,
        undoManager: UndoManager?
    ) {
        let currentItems = importedEvalItems
        let currentSource = evalSuiteSource
        importedEvalItems = items
        evalSuiteSource = source
        undoManager?.registerUndo(withTarget: self) { target in
            MainActor.assumeIsolated {
                target.restoreImportedEvalState(items: currentItems, source: currentSource, undoManager: undoManager)
            }
        }
    }

    @MainActor
    public func addBenchmarkRun(_ run: VariantBenchmarkRun, undoManager: UndoManager?) {
        let oldRuns = benchmarkRuns
        let oldSummary = evalSummary
        if let existingIndex = benchmarkRuns.firstIndex(where: { existing in
            existing.aimodelPath == run.aimodelPath
                && existing.variantName == run.variantName
                && existing.suiteName == run.suiteName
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
