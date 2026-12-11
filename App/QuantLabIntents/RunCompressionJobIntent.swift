import AppIntents
import Foundation

/// Background GPU-capable LongRunningIntent that prepares a compression recipe and evaluates the exported `.aimodel`.
public struct RunCompressionJobIntent: AppIntent, LongRunningIntent, CancellableIntent {
    public static let title: LocalizedStringResource = "Run QuantLab Compression Check"
    public static let description = IntentDescription("Prepares a coreai-opt YAML recipe and optionally evaluates the candidate .aimodel bundle.")
    public static var supportedModes: IntentModes { .background }

    @Parameter(title: "Recipe Preset", default: .mixedFourEightBit)
    public var preset: QuantLabExperimentPresetEnum

    @Parameter(title: "Run Apple Evaluations", default: false)
    public var runEvaluations: Bool

    public init() {}

    public init(preset: QuantLabExperimentPresetEnum, runEvaluations: Bool = false) {
        self.preset = preset
        self.runEvaluations = runEvaluations
    }

    public func perform() async throws -> some ReturnsValue<ExperimentEntity> & ShowsSnippetIntent & ProvidesDialog {
        let arch = ModelArchitectureProfile.qwen3_0_6B
        let recipe = CompressionRecipe.makePreset(preset.recipeKind, numLayers: arch.numLayers)
        let estimate = RecipeMemoryEstimate.estimate(recipe: recipe, architecture: arch)
        let yaml = CoreAIOptYAMLGenerator.generateYAML(
            for: recipe,
            numLayers: arch.numLayers,
            architectureName: arch.architectureName,
            modelID: arch.modelID
        )

        progress.localizedDescription = "Preparing \(recipe.name)…"
        progress.totalUnitCount = 100
        progress.completedUnitCount = 10

        let resultSummary: String = try await performBackgroundTask(options: .requiresGPU) {
            progress.completedUnitCount = 30
            let assets = await AssetDiscoveryService.shared.discoverAssets(in: QuantLabDocument.defaultExportsDirectory)
            progress.completedUnitCount = 55

            if runEvaluations, let candidate = assets.first(where: { $0.displayName.contains("4bit") }) ?? assets.first {
                progress.localizedDescription = "Running Apple Evaluations on \(candidate.displayName)…"
                let runner = QuantEvaluationsRunner()
                let (report, _) = try await runner.evaluateVariant(
                    at: candidate.bundleDirectoryPath,
                    variantName: candidate.displayName,
                    effectiveBitsPerWeight: estimate.effectiveBitsPerWeight,
                    diskSizeGB: candidate.diskSizeGB,
                    prefillLatencyMs: 0,
                    decodeTokensPerSecond: 0,
                    peakUnifiedMemoryMB: UnifiedMemoryMonitor.currentSnapshot().processFootprintMB,
                    meanKLDivergence: nil
                )
                progress.completedUnitCount = 100
                return String(format: "%.0f%% Evaluations accuracy on %@", report.accuracyScore * 100, candidate.displayName)
            }

            progress.completedUnitCount = 100
            return "Generated \(yaml.split(separator: "\n").count)-line coreai-opt YAML (\(String(format: "%.2f", estimate.effectiveBitsPerWeight)) bpw)"
        } onCancel: { _ in
            // Task cancellation automatically unwinds subprocess / evaluation work.
        }

        let entity = ExperimentEntity(
            id: "preset:\(preset.rawValue)",
            name: recipe.name,
            compressionLabel: preset.recipeKind.displayName,
            effectiveBPW: estimate.effectiveBitsPerWeight,
            diskSizeGB: estimate.estimatedWeightGB
        )

        return .result(
            value: entity,
            dialog: IntentDialog("\(recipe.name): \(resultSummary)."),
            snippetIntent: BenchmarkSummarySnippetIntent(
                preset: preset,
                statusText: resultSummary
            )
        )
    }
}
