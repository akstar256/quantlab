import Foundation

/// Architecture parameters for a causal transformer model (e.g. Qwen3-0.6B).
public struct ModelArchitectureProfile: Codable, Sendable, Equatable {
    public var modelID: String
    public var architectureName: String
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numLayers: Int
    public var numAttentionHeads: Int
    public var numKVHeads: Int
    public var headDim: Int
    public var vocabSize: Int
    public var maxContextLength: Int
    public var tieWordEmbeddings: Bool

    public init(
        modelID: String,
        architectureName: String,
        hiddenSize: Int,
        intermediateSize: Int,
        numLayers: Int,
        numAttentionHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        vocabSize: Int,
        maxContextLength: Int,
        tieWordEmbeddings: Bool
    ) {
        self.modelID = modelID
        self.architectureName = architectureName
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.numLayers = numLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.vocabSize = vocabSize
        self.maxContextLength = maxContextLength
        self.tieWordEmbeddings = tieWordEmbeddings
    }

    public static let qwen3_0_6B = ModelArchitectureProfile(
        modelID: "Qwen/Qwen3-0.6B",
        architectureName: "Qwen3ForCausalLM",
        hiddenSize: 1024,
        intermediateSize: 3072,
        numLayers: 28,
        numAttentionHeads: 16,
        numKVHeads: 8,
        headDim: 128,
        vocabSize: 151_936,
        maxContextLength: 8192,
        tieWordEmbeddings: true
    )

    /// Exact parameter count for a given transformer module role inside one decoder layer.
    public func parameterCount(for role: TransformerModuleRole) -> Int {
        switch role {
        case .qProj:
            return hiddenSize * (numAttentionHeads * headDim)
        case .kProj:
            return hiddenSize * (numKVHeads * headDim)
        case .vProj:
            return hiddenSize * (numKVHeads * headDim)
        case .oProj:
            return (numAttentionHeads * headDim) * hiddenSize
        case .gateProj, .upProj, .downProj:
            return hiddenSize * intermediateSize
        }
    }

    public var perLayerParameterCount: Int {
        TransformerModuleRole.allCases.reduce(0) { $0 + parameterCount(for: $1) }
    }

    public var embeddingParameterCount: Int {
        vocabSize * hiddenSize
    }

    public var totalParameterCount: Int {
        embeddingParameterCount
            + (tieWordEmbeddings ? 0 : embeddingParameterCount)
            + numLayers * perLayerParameterCount
    }
}

/// Metadata parsed from an exported `.aimodel` directory and sibling `metadata.json`.
public struct ModelAssetDescriptor: Identifiable, Codable, Sendable, Equatable {
    public struct FunctionSignature: Codable, Sendable, Equatable, Identifiable {
        public var id: String { name }
        public var name: String
        public var inputs: [TensorDescriptorInfo]
        public var states: [TensorDescriptorInfo]
        public var outputs: [TensorDescriptorInfo]
    }

    public struct TensorDescriptorInfo: Codable, Sendable, Equatable, Identifiable {
        public var id: String { name }
        public var name: String
        public var scalarType: String
        public var shapeDescription: String
    }

    public struct StorageBreakdown: Codable, Sendable, Equatable, Identifiable {
        public var id: String { scalarType }
        public var scalarType: String
        public var elementCount: Int
    }

    public var id: String
    public var displayName: String
    public var bundleDirectoryPath: String
    public var aimodelPath: String
    public var hfModelID: String?
    public var compressionLabel: String
    public var vocabSize: Int
    public var maxContextLength: Int
    public var diskSizeBytes: Int64
    public var functions: [FunctionSignature]
    public var computeTypes: [String]
    public var storageBreakdowns: [StorageBreakdown]
    public var author: String?
    public var license: String?

    public init(
        id: String,
        displayName: String,
        bundleDirectoryPath: String,
        aimodelPath: String,
        hfModelID: String? = nil,
        compressionLabel: String,
        vocabSize: Int,
        maxContextLength: Int,
        diskSizeBytes: Int64,
        functions: [FunctionSignature] = [],
        computeTypes: [String] = [],
        storageBreakdowns: [StorageBreakdown] = [],
        author: String? = nil,
        license: String? = nil
    ) {
        self.id = id
        self.displayName = displayName
        self.bundleDirectoryPath = bundleDirectoryPath
        self.aimodelPath = aimodelPath
        self.hfModelID = hfModelID
        self.compressionLabel = compressionLabel
        self.vocabSize = vocabSize
        self.maxContextLength = maxContextLength
        self.diskSizeBytes = diskSizeBytes
        self.functions = functions
        self.computeTypes = computeTypes
        self.storageBreakdowns = storageBreakdowns
        self.author = author
        self.license = license
    }

    public var diskSizeGB: Double {
        Double(diskSizeBytes) / 1_073_741_824.0
    }

    public var diskSizeMB: Double {
        Double(diskSizeBytes) / 1_048_576.0
    }
}
