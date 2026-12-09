import Foundation
import Observation
import SwiftUI

/// Primary workspace tabs inside the center cockpit stage.
public enum CockpitStageTab: String, CaseIterable, Identifiable, Sendable {
    case topography
    case logitDiff
    case pareto

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .topography: "Layer Topography"
        case .logitDiff: "Logit Diff Arena"
        case .pareto: "Pareto & Evals"
        }
    }

    public var systemImage: String {
        switch self {
        case .topography: "square.grid.3x3.topleft.filled"
        case .logitDiff: "waveform.path.ecg"
        case .pareto: "chart.xyaxis.line"
        }
    }
}

/// Main-actor session coordinator connecting `QuantLabDocument` to inspection, export, live Core AI diffing, and Apple `Evaluations`.
@Observable
@MainActor
public final class QuantLabSessionViewModel {
    public var document: QuantLabDocument
    public weak var undoManager: UndoManager?

    // MARK: - Navigation & Selection
    public var selectedTab: CockpitStageTab = .topography
    public var selectedLayer: Int = 0
    public var selectedRole: TransformerModuleRole = .qProj
    public var brushEnabled: Bool = false
    public var brushFormat: QuantizationBitFormat = .int8
    public var selectedDiffStepIndex: Int = 0
    public var selectedBenchmarkID: UUID?

    // MARK: - Live Telemetry
    public var liveMemory: UnifiedMemorySnapshot = UnifiedMemoryMonitor.currentSnapshot()
    public var isDiscoveringAssets: Bool = false
    public var assetInspectOutput: String = ""
    public var showingAssetInspectSheet: Bool = false

    // MARK: - Weight Inspection State
    public var isInspectingWeights: Bool = false
    public var inspectionCompleted: Int = 0
    public var inspectionTotal: Int = 0
    public var inspectionCurrentLayer: Int = 0
    public var inspectionError: String?

    // MARK: - Live Logit Diff State
    public var promptText: String = "Explain in one crisp sentence why block-wise 4-bit quantization preserves transformer attention."
    public var maxComparisonTokens: Int = 24
    public var isRunningLogitDiff: Bool = false
    public var logitDiffStatus: String = "Ready"
    public var baselineStreamText: String = ""
    public var candidateStreamText: String = ""
    public var liveDiffSteps: [TokenDiffStep] = []
    public var lastDiffResult: LogitDiffRunResult?
    public var logitDiffError: String?

    // MARK: - Apple Evaluations State
    public var isRunningEvaluation: Bool = false
    public var evaluationStatus: String = "Idle"
    public var lastEvaluationReport: QuantEvaluationReport?
    public var evaluationError: String?

    // MARK: - Compression Export & AOT Compile State
    public var exportVariantName: String = "qwen3_0_6b_quantlab"
    public var runAOTAfterExport: Bool = true
    public var isExporting: Bool = false
    public var exportPhase: ExportPipelinePhase?
    public var exportProgress: Double = 0
    public var exportLogs: [String] = []
    public var exportError: String?

    // MARK: - Workers & Tasks
    private let inspectorWorker = WeightInspectorWorker()
    private let exportWorker = CompressionExportWorker()
    private let logitDiffEngine = LogitDiffEngine()
    private let evaluationsRunner = QuantEvaluationsRunner()

    private var memoryPollingTask: Task<Void, Never>?
    private var inspectionTask: Task<Void, Never>?
    private var logitDiffTask: Task<Void, Never>?
    private var evaluationTask: Task<Void, Never>?
    private var exportTask: Task<Void, Never>?
    private var activeExportID: UUID?

    public init(document: QuantLabDocument) {
        self.document = document
        self.selectedBenchmarkID = document.benchmarkRuns.last?.id
        startMemoryPolling()
    }

    public func stopBackgroundPolling() {
        memoryPollingTask?.cancel()
        memoryPollingTask = nil
    }

    public func startMemoryPolling() {
        guard memoryPollingTask == nil else { return }
        memoryPollingTask = Task { [weak self] in
            while !Task.isCancelled {
                self?.liveMemory = UnifiedMemoryMonitor.currentSnapshot()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    // MARK: - Computed Helpers

    public var activeDiffSteps: [TokenDiffStep] {
        liveDiffSteps.isEmpty ? (lastDiffResult?.steps ?? []) : liveDiffSteps
    }

    public var selectedModuleStats: ModuleWeightStats? {
        document.weightReport?.stats(layer: selectedLayer, role: selectedRole)
    }

    public var selectedModuleFormat: QuantizationBitFormat {
        document.recipe.format(forLayer: selectedLayer, role: selectedRole)
    }

    public var baselineAssetDescriptor: ModelAssetDescriptor? {
        guard let path = document.baselineAssetPath else { return nil }
        return document.discoveredAssets.first { $0.bundleDirectoryPath == path || $0.aimodelPath == path }
    }

    public var candidateAssetDescriptor: ModelAssetDescriptor? {
        guard let path = document.candidateAssetPath else { return nil }
        return document.discoveredAssets.first { $0.bundleDirectoryPath == path || $0.aimodelPath == path }
    }

    // MARK: - Asset Discovery & `coreai-build inspect`

    public func refreshDiscoveredAssets() async {
        isDiscoveringAssets = true
        defer { isDiscoveringAssets = false }

        let found = await AssetDiscoveryService.shared.discoverAssets(in: QuantLabDocument.defaultExportsDirectory)
        var combined = found

        for existingPath in [document.baselineAssetPath, document.candidateAssetPath].compactMap({ $0 }) {
            if !combined.contains(where: { $0.bundleDirectoryPath == existingPath || $0.aimodelPath == existingPath }),
               let desc = try? await AssetDiscoveryService.shared.inspectAsset(at: existingPath) {
                combined.append(desc)
            }
        }

        document.discoveredAssets = combined

        if document.baselineAssetPath == nil {
            if let fp16 = combined.first(where: { $0.compressionLabel.lowercased() == "fp16" || $0.displayName.contains("dynamic") && !$0.displayName.contains("4bit") }) {
                document.baselineAssetPath = fp16.bundleDirectoryPath
            } else if let first = combined.first {
                document.baselineAssetPath = first.bundleDirectoryPath
            }
        }

        if document.candidateAssetPath == nil {
            if let q4 = combined.first(where: { $0.displayName.contains("4bit") || $0.compressionLabel.contains("4") }) {
                document.candidateAssetPath = q4.bundleDirectoryPath
            } else if let last = combined.last {
                document.candidateAssetPath = last.bundleDirectoryPath
            }
        }
    }

    public func registerCustomAsset(at url: URL, asBaseline: Bool) async {
        do {
            let desc = try await AssetDiscoveryService.shared.inspectAsset(at: url.path)
            if !document.discoveredAssets.contains(where: { $0.bundleDirectoryPath == desc.bundleDirectoryPath }) {
                document.discoveredAssets.append(desc)
            }
            if asBaseline {
                document.setBaselineAssetPath(desc.bundleDirectoryPath, undoManager: undoManager)
            } else {
                document.setCandidateAssetPath(desc.bundleDirectoryPath, undoManager: undoManager)
            }
        } catch {
            if asBaseline {
                document.setBaselineAssetPath(url.path, undoManager: undoManager)
            } else {
                document.setCandidateAssetPath(url.path, undoManager: undoManager)
            }
        }
    }

    public func inspectCandidateAssetWithCoreAIBuild() async {
        guard let targetPath = candidateAssetDescriptor?.aimodelPath ?? document.candidateAssetPath ?? baselineAssetDescriptor?.aimodelPath else {
            assetInspectOutput = "No .aimodel asset selected."
            showingAssetInspectSheet = true
            return
        }
        let resolvedAimodel: String
        if targetPath.hasSuffix(".aimodel") {
            resolvedAimodel = targetPath
        } else if let desc = try? await AssetDiscoveryService.shared.inspectAsset(at: targetPath) {
            resolvedAimodel = desc.aimodelPath
        } else {
            resolvedAimodel = targetPath
        }

        do {
            let report = try await AssetDiscoveryService.shared.runCoreAIBuildInspect(aimodelPath: resolvedAimodel)
            assetInspectOutput = report
        } catch {
            assetInspectOutput = "coreai-build inspect failed: \(error.localizedDescription)"
        }
        showingAssetInspectSheet = true
    }

    // MARK: - Weight Inspection

    public func runWeightInspection() {
        guard !isInspectingWeights else { return }
        guard let checkpoint = document.hfCheckpointPath ?? QuantLabDocument.detectCachedQwenCheckpointPath() else {
            inspectionError = "No HuggingFace safetensors checkpoint directory selected."
            return
        }
        document.hfCheckpointPath = checkpoint
        isInspectingWeights = true
        inspectionCompleted = 0
        inspectionTotal = document.architecture.numLayers * TransformerModuleRole.allCases.count
        inspectionCurrentLayer = 0
        inspectionError = nil

        inspectionTask?.cancel()
        inspectionTask = Task { [weak self] in
            guard let self else { return }
            do {
                let stream = await inspectorWorker.inspectCheckpoint(
                    at: checkpoint,
                    modelID: document.architecture.modelID
                )
                for try await event in stream {
                    switch event {
                    case .progress(let completed, let total, let layer):
                        self.inspectionCompleted = completed
                        self.inspectionTotal = total
                        self.inspectionCurrentLayer = layer
                    case .completed(let report):
                        self.document.setWeightReport(report, undoManager: self.undoManager)
                    }
                }
            } catch is CancellationError {
                self.inspectionError = nil
            } catch {
                self.inspectionError = error.localizedDescription
            }
            self.isInspectingWeights = false
        }
    }

    public func cancelWeightInspection() {
        inspectionTask?.cancel()
        isInspectingWeights = false
    }

    // MARK: - Recipe Editing & Brushing

    public func protectHighKurtosisLayers(threshold: Double = 3.0) {
        guard let report = document.weightReport else { return }
        var next = document.recipe
        var changedCount = 0
        for stats in report.modules where stats.excessKurtosis >= threshold {
            next.setFormat(.int8, forLayer: stats.layerIndex, role: stats.role)
            changedCount += 1
        }
        if changedCount > 0 {
            document.applyRecipe(next, undoManager: undoManager, actionName: "Protect \(changedCount) High-Kurtosis Modules")
        }
    }

    public func resetAllLayerOverrides() {
        var next = document.recipe
        next.layerSpecs.removeAll()
        document.applyRecipe(next, undoManager: undoManager, actionName: "Reset Layer Overrides")
    }

    // MARK: - Live Logit Diff Arena

    public func runLogitDiffComparison() {
        guard !isRunningLogitDiff else { return }
        guard let candidate = document.candidateAssetPath else {
            logitDiffError = "Select a candidate .aimodel bundle in the sidebar before running comparison."
            return
        }

        isRunningLogitDiff = true
        logitDiffStatus = "Starting Core AI comparison…"
        baselineStreamText = ""
        candidateStreamText = ""
        liveDiffSteps = []
        selectedDiffStepIndex = 0
        logitDiffError = nil

        let prompt = promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "What is 17 multiplied by 24?"
            : promptText
        let baseline = document.baselineAssetPath
        let maxTokens = maxComparisonTokens

        logitDiffTask?.cancel()
        logitDiffTask = Task { [weak self] in
            guard let self else { return }
            do {
                let stream = await logitDiffEngine.runComparison(
                    prompt: prompt,
                    baselinePath: baseline,
                    candidatePath: candidate,
                    maxTokens: maxTokens
                )
                for try await event in stream {
                    switch event {
                    case .status(let msg):
                        self.logitDiffStatus = msg
                    case .baselineToken(let chunk):
                        self.baselineStreamText += chunk
                    case .candidateToken(let chunk):
                        self.candidateStreamText += chunk
                    case .diffStep(let step):
                        self.liveDiffSteps.append(step)
                        if self.liveDiffSteps.count == 1 {
                            self.selectedDiffStepIndex = 0
                        }
                    case .memoryUpdated(let snap):
                        self.liveMemory = snap
                    case .completed(let result):
                        self.lastDiffResult = result
                        self.logitDiffStatus = String(
                            format: "Done • Mean KL %.4f • Cosine %.4f",
                            result.meanKLDivergence,
                            result.meanCosineSimilarity
                        )
                    }
                }
            } catch is CancellationError {
                self.logitDiffStatus = "Cancelled"
            } catch {
                self.logitDiffError = error.localizedDescription
                self.logitDiffStatus = "Failed"
            }
            self.isRunningLogitDiff = false
        }
    }

    public func cancelLogitDiff() {
        logitDiffTask?.cancel()
        isRunningLogitDiff = false
        logitDiffStatus = "Cancelled"
    }

    // MARK: - Apple Evaluations & Pareto Recording

    public func runAppleEvaluations(evaluateBaselineToo: Bool = false) {
        guard !isRunningEvaluation else { return }
        guard let candidatePath = document.candidateAssetPath else {
            evaluationError = "Select a candidate .aimodel bundle first."
            return
        }
        var candidateIsDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: candidatePath, isDirectory: &candidateIsDir),
              candidateIsDir.boolValue else {
            evaluationError = "Selected candidate bundle does not exist on disk."
            return
        }
        if evaluateBaselineToo, let baselinePath = document.baselineAssetPath {
            var baseIsDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: baselinePath, isDirectory: &baseIsDir),
                  baseIsDir.boolValue else {
                evaluationError = "Selected baseline bundle does not exist on disk."
                return
            }
        }
        let activeItems = document.activeEvalItems
        let suiteName = document.evalSuiteSource.displayName
        guard !activeItems.isEmpty else {
            evaluationError = "The selected test suite (\(suiteName)) has no questions."
            return
        }

        if isRunningLogitDiff {
            cancelLogitDiff()
        }

        isRunningEvaluation = true
        evaluationError = nil
        evaluationStatus = "Preparing \(suiteName) (\(activeItems.count) Qs)…"

        evaluationTask?.cancel()
        evaluationTask = Task { [weak self] in
            guard let self else { return }
            do {
                await self.logitDiffEngine.unloadAll()

                if evaluateBaselineToo, let baselinePath = self.document.baselineAssetPath {
                    self.evaluationStatus = "Evaluating FP16 Baseline on \(suiteName) (\(activeItems.count) Qs)…"
                    let baseDesc = try? await AssetDiscoveryService.shared.inspectAsset(at: baselinePath)
                    let baseDiff = try await self.measureThroughput(baselinePath: baselinePath, candidatePath: baselinePath)
                    await self.logitDiffEngine.unloadAll()

                    let (_, baseRun) = try await self.evaluationsRunner.evaluateVariant(
                        at: baselinePath,
                        variantName: baseDesc?.displayName ?? "FP16 Baseline",
                        effectiveBitsPerWeight: 16.0,
                        diskSizeGB: baseDesc?.diskSizeGB ?? 1.2,
                        prefillLatencyMs: baseDiff.baselinePrefillMs,
                        decodeTokensPerSecond: baseDiff.baselineDecodeTokensPerSec,
                        peakUnifiedMemoryMB: baseDiff.peakUnifiedMemoryMB,
                        meanKLDivergence: 0.0,
                        items: activeItems,
                        suiteName: suiteName
                    )
                    self.document.addBenchmarkRun(baseRun, undoManager: self.undoManager)
                    self.selectedBenchmarkID = baseRun.id
                }

                self.evaluationStatus = "Evaluating Candidate on \(suiteName) (\(activeItems.count) Qs)…"
                let candDesc = try? await AssetDiscoveryService.shared.inspectAsset(at: candidatePath)
                let diffMetrics: LogitDiffRunResult
                if let last = self.lastDiffResult,
                   last.candidateName == URL(fileURLWithPath: candidatePath).lastPathComponent {
                    diffMetrics = last
                } else {
                    diffMetrics = try await self.measureThroughput(
                        baselinePath: self.document.baselineAssetPath,
                        candidatePath: candidatePath
                    )
                    await self.logitDiffEngine.unloadAll()
                }

                let estimatedBPW: Double
                if candidatePath == QuantLabDocument.defaultFP16ExportPath || (candDesc?.compressionLabel.lowercased() == "fp16") {
                    estimatedBPW = 16.0
                } else if candidatePath == QuantLabDocument.default4BitExportPath {
                    estimatedBPW = 4.5
                } else {
                    estimatedBPW = self.document.memoryEstimate.effectiveBitsPerWeight
                }

                let (report, run) = try await self.evaluationsRunner.evaluateVariant(
                    at: candidatePath,
                    variantName: candDesc?.displayName ?? URL(fileURLWithPath: candidatePath).lastPathComponent,
                    effectiveBitsPerWeight: estimatedBPW,
                    diskSizeGB: candDesc?.diskSizeGB ?? self.document.memoryEstimate.estimatedWeightGB,
                    prefillLatencyMs: diffMetrics.candidatePrefillMs,
                    decodeTokensPerSecond: diffMetrics.candidateDecodeTokensPerSec,
                    peakUnifiedMemoryMB: diffMetrics.peakUnifiedMemoryMB,
                    meanKLDivergence: diffMetrics.meanKLDivergence,
                    items: activeItems,
                    suiteName: suiteName
                )

                self.lastEvaluationReport = report
                self.document.addBenchmarkRun(run, undoManager: self.undoManager)
                self.selectedBenchmarkID = run.id

                let passedCount = report.outcomes.filter(\.passed).count
                let totalCount = report.outcomes.count
                let pct = Int((report.accuracyScore * 100).rounded())
                self.evaluationStatus = String(
                    format: "Completed: %d/%d passed (%d%%) • %.1f tok/s",
                    passedCount,
                    totalCount,
                    pct,
                    run.decodeTokensPerSecond
                )
            } catch is CancellationError {
                self.evaluationStatus = "Cancelled"
            } catch {
                self.evaluationError = error.localizedDescription
                self.evaluationStatus = "Failed"
            }
            self.isRunningEvaluation = false
        }
    }

    private func measureThroughput(baselinePath: String?, candidatePath: String) async throws -> LogitDiffRunResult {
        let stream = await logitDiffEngine.runComparison(
            prompt: "Compute 17 * 24.",
            baselinePath: baselinePath,
            candidatePath: candidatePath,
            maxTokens: 12
        )
        var finalResult: LogitDiffRunResult?
        for try await event in stream {
            if case .completed(let res) = event {
                finalResult = res
            }
        }
        guard let finalResult else {
            throw NSError(domain: "QuantLabSession", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to collect comparison throughput."])
        }
        return finalResult
    }

    public func cancelEvaluation() {
        evaluationTask?.cancel()
        isRunningEvaluation = false
        evaluationStatus = "Cancelled"
    }

    // MARK: - Compression Export & AOT Compile

    public func runCompressionExport() {
        guard !isExporting else { return }
        let name = exportVariantName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "qwen3_quantlab_export"
            : exportVariantName

        isExporting = true
        exportPhase = .preparingYAML
        exportProgress = 0.02
        exportLogs = []
        exportError = nil

        let recipe = document.recipe
        let arch = document.architecture
        let shouldAOT = runAOTAfterExport && (recipe.stages.first(where: { $0.kind == .aotCompile })?.isEnabled ?? true)

        let runID = UUID()
        activeExportID = runID

        exportTask?.cancel()
        exportTask = Task { [weak self] in
            guard let self else { return }
            do {
                let stream = await exportWorker.exportRecipe(
                    recipe,
                    architecture: arch,
                    outputName: name,
                    outputDirectory: QuantLabDocument.defaultExportsDirectory,
                    runAOTCompile: shouldAOT
                )
                for try await event in stream {
                    guard self.activeExportID == runID, !Task.isCancelled else { break }
                    switch event {
                    case .stageChanged(let phase, let progress):
                        self.exportPhase = phase
                        self.exportProgress = progress
                    case .logLine(let line):
                        self.exportLogs.append(line)
                        if self.exportLogs.count > 250 {
                            self.exportLogs.removeFirst(self.exportLogs.count - 250)
                        }
                    case .completed(let descriptor):
                        if !self.document.discoveredAssets.contains(where: { $0.bundleDirectoryPath == descriptor.bundleDirectoryPath }) {
                            self.document.discoveredAssets.append(descriptor)
                        }
                        self.document.setCandidateAssetPath(descriptor.bundleDirectoryPath, undoManager: self.undoManager)
                        self.exportPhase = .finished
                        self.exportProgress = 1.0
                    }
                }
            } catch is CancellationError {
                if self.activeExportID == runID {
                    self.exportPhase = .cancelled
                    self.exportProgress = 0
                    if self.exportLogs.last != "Cancelled by user." {
                        self.exportLogs.append("Cancelled by user.")
                    }
                }
            } catch {
                if self.activeExportID == runID {
                    if Task.isCancelled {
                        self.exportPhase = .cancelled
                        self.exportProgress = 0
                        if self.exportLogs.last != "Cancelled by user." {
                            self.exportLogs.append("Cancelled by user.")
                        }
                    } else {
                        self.exportError = error.localizedDescription
                    }
                }
            }
            if self.activeExportID == runID {
                self.isExporting = false
                self.activeExportID = nil
            }
        }
    }

    public func cancelExport() {
        guard isExporting else { return }
        activeExportID = nil
        exportTask?.cancel()
        exportTask = nil
        isExporting = false
        exportPhase = .cancelled
        exportProgress = 0
        exportError = nil
        if exportLogs.last != "Cancelled by user." {
            exportLogs.append("Cancelled by user.")
        }
    }
}
