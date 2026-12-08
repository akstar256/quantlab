import Foundation

/// Per-module weight distribution statistics computed from HuggingFace `safetensors`.
public struct ModuleWeightStats: Codable, Sendable, Equatable, Identifiable {
    public var id: String { "\(layerIndex).\(role.rawValue)" }
    public var layerIndex: Int
    public var role: TransformerModuleRole
    public var tensorName: String
    public var shape: [Int]
    public var paramCount: Int
    public var minValue: Double
    public var maxValue: Double
    public var mean: Double
    public var stdDev: Double
    public var excessKurtosis: Double
    public var outlierFraction3Sigma: Double
    public var quantizationMSE4Bit: Double
    public var sensitivityScore: Double
    public var histogramMin: Double
    public var histogramMax: Double
    public var histogramBins: [Float]

    public init(
        layerIndex: Int,
        role: TransformerModuleRole,
        tensorName: String,
        shape: [Int],
        paramCount: Int,
        minValue: Double,
        maxValue: Double,
        mean: Double,
        stdDev: Double,
        excessKurtosis: Double,
        outlierFraction3Sigma: Double,
        quantizationMSE4Bit: Double,
        sensitivityScore: Double,
        histogramMin: Double,
        histogramMax: Double,
        histogramBins: [Float]
    ) {
        self.layerIndex = layerIndex
        self.role = role
        self.tensorName = tensorName
        self.shape = shape
        self.paramCount = paramCount
        self.minValue = minValue
        self.maxValue = maxValue
        self.mean = mean
        self.stdDev = stdDev
        self.excessKurtosis = excessKurtosis
        self.outlierFraction3Sigma = outlierFraction3Sigma
        self.quantizationMSE4Bit = quantizationMSE4Bit
        self.sensitivityScore = sensitivityScore
        self.histogramMin = histogramMin
        self.histogramMax = histogramMax
        self.histogramBins = histogramBins
    }
}

/// Aggregated statistics across all inspected layers of a model checkpoint.
public struct WeightInspectionReport: Codable, Sendable, Equatable {
    public var modelID: String
    public var checkpointPath: String
    public var inspectedAt: Date
    public var architecture: ModelArchitectureProfile
    public var modules: [ModuleWeightStats]

    public init(
        modelID: String,
        checkpointPath: String,
        inspectedAt: Date = Date(),
        architecture: ModelArchitectureProfile,
        modules: [ModuleWeightStats]
    ) {
        self.modelID = modelID
        self.checkpointPath = checkpointPath
        self.inspectedAt = inspectedAt
        self.architecture = architecture
        self.modules = modules
    }

    private enum CodingKeys: String, CodingKey {
        case modelID, checkpointPath, inspectedAt, architecture, modules
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelID = try container.decode(String.self, forKey: .modelID)
        checkpointPath = try container.decode(String.self, forKey: .checkpointPath)
        inspectedAt = try container.decodeIfPresent(Date.self, forKey: .inspectedAt) ?? Date()
        architecture = try container.decode(ModelArchitectureProfile.self, forKey: .architecture)
        modules = try container.decode([ModuleWeightStats].self, forKey: .modules)
    }

    public func stats(layer: Int, role: TransformerModuleRole) -> ModuleWeightStats? {
        modules.first { $0.layerIndex == layer && $0.role == role }
    }

    public var maxSensitivity: Double {
        modules.map(\.sensitivityScore).max() ?? 1.0
    }

    public var maxKurtosis: Double {
        modules.map(\.excessKurtosis).max() ?? 1.0
    }
}
