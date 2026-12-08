import AppIntents
import CoreSpotlight
import Foundation

/// AppEnum exposing QuantLab's core compression recipe presets to Shortcuts & Spotlight.
public enum QuantLabExperimentPresetEnum: String, AppEnum, Sendable {
    case fourBitMac = "4bit_mac"
    case mixedFourEightBit = "mixed_4_8_bit"
    case threeBitPalettized = "3bit_palettized"
    case fp4Mac = "fp4_mac"

    public static let typeDisplayRepresentation = TypeDisplayRepresentation(name: "Compression Preset")

    public static let caseDisplayRepresentations: [QuantLabExperimentPresetEnum: DisplayRepresentation] = [
        .fourBitMac: DisplayRepresentation(title: "4-bit Mac (Block 32)"),
        .mixedFourEightBit: DisplayRepresentation(title: "Mixed 4/8-bit Boundary Protected"),
        .threeBitPalettized: DisplayRepresentation(title: "3-bit Palettized (iOS/Compact)"),
        .fp4Mac: DisplayRepresentation(title: "FP4 + FP8 KV Cache"),
    ]

    public var recipeKind: RecipePresetKind {
        switch self {
        case .fourBitMac: .fourBitMac
        case .mixedFourEightBit: .mixedFourEightBit
        case .threeBitPalettized: .threeBitPalettized
        case .fp4Mac: .fp4Mac
        }
    }
}

/// Spotlight-indexed AppEntity representing QuantLab `.aimodel` bundles and recipe presets.
public struct ExperimentEntity: AppEntity, IndexedEntity, Sendable {
    public static let typeDisplayRepresentation = TypeDisplayRepresentation(name: "QuantLab Experiment")
    public static let defaultQuery = ExperimentEntityQuery()

    public var id: String

    @Property(title: "Name")
    public var name: String

    @Property(title: "Compression")
    public var compressionLabel: String

    @Property(title: "Effective BPW")
    public var effectiveBPW: Double

    @Property(title: "Disk Size (GB)")
    public var diskSizeGB: Double

    @ComputedProperty(indexingKey: \.title)
    public var spotlightTitle: String {
        "\(name) — \(compressionLabel)"
    }

    public var displayRepresentation: DisplayRepresentation {
        DisplayRepresentation(
            title: "\(name)",
            subtitle: "\(compressionLabel) • \(String(format: "%.2f", effectiveBPW)) bpw"
        )
    }

    public init(
        id: String,
        name: String,
        compressionLabel: String,
        effectiveBPW: Double,
        diskSizeGB: Double
    ) {
        self.id = id
        self.name = name
        self.compressionLabel = compressionLabel
        self.effectiveBPW = effectiveBPW
        self.diskSizeGB = diskSizeGB
    }
}

/// Spotlight & Shortcuts query for QuantLab experiments and `.aimodel` bundles.
public struct ExperimentEntityQuery: IndexedEntityQuery, EntityStringQuery {
    public init() {}

    public func entities(for identifiers: [ExperimentEntity.ID]) async throws -> [ExperimentEntity] {
        let all = await Self.loadAllEntities()
        let idSet = Set(identifiers)
        return all.filter { idSet.contains($0.id) }
    }

    public func entities(matching string: String) async throws -> [ExperimentEntity] {
        let all = await Self.loadAllEntities()
        let trimmed = string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return all }
        return all.filter {
            $0.name.localizedCaseInsensitiveContains(trimmed)
                || $0.compressionLabel.localizedCaseInsensitiveContains(trimmed)
        }
    }

    public func suggestedEntities() async throws -> [ExperimentEntity] {
        await Self.loadAllEntities()
    }

    public func reindexEntities(
        for identifiers: [ExperimentEntity.ID],
        indexDescription: CSSearchableIndexDescription
    ) async throws {
        let matched = try await entities(for: identifiers)
        try await CSSearchableIndex.default().indexAppEntities(matched)
    }

    public func reindexAllEntities(indexDescription: CSSearchableIndexDescription) async throws {
        let all = await Self.loadAllEntities()
        try await CSSearchableIndex.default().indexAppEntities(all)
    }

    static func loadAllEntities() async -> [ExperimentEntity] {
        let assets = await AssetDiscoveryService.shared.discoverAssets(in: QuantLabDocument.defaultExportsDirectory)
        var results: [ExperimentEntity] = assets.map { asset in
            let approxBPW: Double = asset.compressionLabel.lowercased() == "fp16"
                ? 16.0
                : (asset.displayName.contains("4bit") ? 4.5 : 8.0)
            return ExperimentEntity(
                id: asset.bundleDirectoryPath,
                name: asset.displayName,
                compressionLabel: asset.compressionLabel,
                effectiveBPW: approxBPW,
                diskSizeGB: asset.diskSizeGB
            )
        }

        for preset in [RecipePresetKind.fourBitMac, .mixedFourEightBit, .threeBitPalettized, .fp4Mac] {
            let recipe = CompressionRecipe.makePreset(preset, numLayers: ModelArchitectureProfile.qwen3_0_6B.numLayers)
            let est = RecipeMemoryEstimate.estimate(recipe: recipe, architecture: .qwen3_0_6B)
            results.append(
                ExperimentEntity(
                    id: "preset:\(preset.rawValue)",
                    name: recipe.name,
                    compressionLabel: preset.displayName,
                    effectiveBPW: est.effectiveBitsPerWeight,
                    diskSizeGB: est.estimatedWeightGB
                )
            )
        }
        return results
    }
}
