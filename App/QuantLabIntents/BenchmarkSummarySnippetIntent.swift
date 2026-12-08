import AppIntents
import SwiftUI

/// Interactive control intent invoked inside `BenchmarkSummarySnippetView` to refresh bundle stats in place.
public struct RefreshBundleMetricsIntent: AppIntent {
    public static let title: LocalizedStringResource = "Refresh QuantLab Bundle Metrics"
    public static var isDiscoverable: Bool { false }

    @Parameter(title: "Preset")
    public var preset: QuantLabExperimentPresetEnum

    public init() {
        self.preset = .mixedFourEightBit
    }

    public init(preset: QuantLabExperimentPresetEnum) {
        self.preset = preset
    }

    public func perform() async throws -> some IntentResult {
        BenchmarkSummarySnippetIntent.reload()
        return .result()
    }
}

/// Main intent surfacing QuantLab's interactive compression summary snippet.
public struct ShowBenchmarkSummaryIntent: AppIntent {
    public static let title: LocalizedStringResource = "Show QuantLab Summary"
    public static let description = IntentDescription("Displays effective bits-per-weight, unified memory estimate, and discovered .aimodel bundles.")

    @Parameter(title: "Preset", default: .mixedFourEightBit)
    public var preset: QuantLabExperimentPresetEnum

    public init() {}

    public func perform() async throws -> some IntentResult & ShowsSnippetIntent & ProvidesDialog {
        let recipe = CompressionRecipe.makePreset(preset.recipeKind, numLayers: ModelArchitectureProfile.qwen3_0_6B.numLayers)
        let est = RecipeMemoryEstimate.estimate(recipe: recipe, architecture: .qwen3_0_6B)
        return .result(
            dialog: IntentDialog(
                "\(recipe.name): \(String(format: "%.2f", est.effectiveBitsPerWeight)) bpw, \(String(format: "%.2f", est.estimatedTotalRuntimeGB)) GB estimated unified memory."
            ),
            snippetIntent: BenchmarkSummarySnippetIntent(preset: preset, statusText: "Live recipe snapshot")
        )
    }
}

/// Interactive `SnippetIntent` displaying discovered `.aimodel` bundles and recipe footprint.
public struct BenchmarkSummarySnippetIntent: SnippetIntent {
    public static let title: LocalizedStringResource = "QuantLab Benchmark Summary"

    @Parameter(title: "Preset", default: .mixedFourEightBit)
    public var preset: QuantLabExperimentPresetEnum

    @Parameter(title: "Status", default: "Ready")
    public var statusText: String

    public init() {}

    public init(preset: QuantLabExperimentPresetEnum, statusText: String) {
        self.preset = preset
        self.statusText = statusText
    }

    public func perform() async throws -> some IntentResult & ShowsSnippetView {
        let arch = ModelArchitectureProfile.qwen3_0_6B
        let recipe = CompressionRecipe.makePreset(preset.recipeKind, numLayers: arch.numLayers)
        let estimate = RecipeMemoryEstimate.estimate(recipe: recipe, architecture: arch)
        let assets = await AssetDiscoveryService.shared.discoverAssets(in: QuantLabDocument.defaultExportsDirectory)
        let snapshot = UnifiedMemoryMonitor.currentSnapshot()

        return .result(
            view: BenchmarkSummarySnippetView(
                recipeName: recipe.name,
                effectiveBPW: estimate.effectiveBitsPerWeight,
                estimatedRuntimeGB: estimate.estimatedTotalRuntimeGB,
                systemMemoryGB: snapshot.totalSystemGB,
                assetSummaries: assets.map { "\($0.displayName) (\(String(format: "%.2f GB", $0.diskSizeGB)))" },
                statusText: statusText,
                preset: preset
            )
        )
    }
}

private struct BenchmarkSummarySnippetView: View {
    var recipeName: String
    var effectiveBPW: Double
    var estimatedRuntimeGB: Double
    var systemMemoryGB: Double
    var assetSummaries: [String]
    var statusText: String
    var preset: QuantLabExperimentPresetEnum

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label(recipeName, systemImage: "cpu")
                    .font(.headline)
                Spacer()
                Text(String(format: "%.2f bpw", effectiveBPW))
                    .font(.subheadline.weight(.semibold))
                    .monospacedDigit()
            }

            Text(String(format: "Est. Runtime: %.2f GB / %.0f GB Unified Memory", estimatedRuntimeGB, systemMemoryGB))
                .font(.caption)
                .foregroundStyle(.secondary)
                .monospacedDigit()

            if !assetSummaries.isEmpty {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(assetSummaries.prefix(3), id: \.self) { summary in
                        Text("• \(summary)")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                    }
                }
            }

            HStack {
                Text(statusText)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
                Button(intent: RefreshBundleMetricsIntent(preset: preset)) {
                    Label("Refresh", systemImage: "arrow.clockwise")
                }
                .controlSize(.small)
            }
        }
        .padding(12)
    }
}
