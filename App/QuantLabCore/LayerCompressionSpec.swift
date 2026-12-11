import Foundation

/// Transformer linear projection roles inside each decoder block.
public enum TransformerModuleRole: String, Codable, Sendable, CaseIterable, Identifiable {
    case qProj = "q_proj"
    case kProj = "k_proj"
    case vProj = "v_proj"
    case oProj = "o_proj"
    case gateProj = "gate_proj"
    case upProj = "up_proj"
    case downProj = "down_proj"

    public var id: String { rawValue }

    public var shortLabel: String {
        switch self {
        case .qProj: "Q"
        case .kProj: "K"
        case .vProj: "V"
        case .oProj: "O"
        case .gateProj: "Gate"
        case .upProj: "Up"
        case .downProj: "Down"
        }
    }

    public var subgroup: String {
        switch self {
        case .qProj, .kProj, .vProj, .oProj: "self_attn"
        case .gateProj, .upProj, .downProj: "mlp"
        }
    }

    /// On macOS Core AI Qwen3, Q/K/V projections are fused into `self_attn.qkv_proj`.
    public var macOSModuleName: String {
        switch self {
        case .qProj, .kProj, .vProj: "self_attn.qkv_proj"
        case .oProj: "self_attn.o_proj"
        case .gateProj: "mlp.gate_proj"
        case .upProj: "mlp.up_proj"
        case .downProj: "mlp.down_proj"
        }
    }

    public var iOSModulePath: String {
        "\(subgroup).\(rawValue)"
    }
}

/// Supported Core AI weight compression formats.
public enum QuantizationBitFormat: Codable, Sendable, Hashable, Identifiable {
    case fp16
    case int8
    case int4PerBlock(blockSize: Int)
    case fp4
    case palettized(bits: Int, groupSize: Int)

    public var id: String {
        switch self {
        case .fp16: "fp16"
        case .int8: "int8"
        case .int4PerBlock(let blockSize): "int4_b\(blockSize)"
        case .fp4: "fp4"
        case .palettized(let bits, let groupSize): "pal_\(bits)b_g\(groupSize)"
        }
    }

    public var displayName: String {
        switch self {
        case .fp16: "16-bit (Uncompressed)"
        case .int8: "INT8"
        case .int4PerBlock(let blockSize): "INT4 (b\(blockSize))"
        case .fp4: "FP4 (e2m1)"
        case .palettized(let bits, let groupSize):
            groupSize > 0 ? "\(bits)-bit Pal (g\(groupSize))" : "\(bits)-bit Pal"
        }
    }

    public var shortTag: String {
        switch self {
        case .fp16: "16"
        case .int8: "8"
        case .int4PerBlock: "4"
        case .fp4: "FP4"
        case .palettized(let bits, _): "P\(bits)"
        }
    }

    /// Precision rank used when merging Q/K/V projections onto fused `qkv_proj`.
    public var precisionRank: Double {
        effectiveBitsPerWeight
    }

    /// Effective bits per weight including block-scale or LUT metadata overhead.
    public var effectiveBitsPerWeight: Double {
        switch self {
        case .fp16:
            return 16.0
        case .int8:
            // Per-channel symmetric INT8 has one FP16 scale per output row (~0.015 BPW).
            return 8.015
        case .int4PerBlock(let blockSize):
            let clamped = max(1, blockSize)
            return 4.0 + (16.0 / Double(clamped))
        case .fp4:
            // FP4 e2m1 with e8m0 (8-bit) scale per block of 32.
            return 4.0 + (8.0 / 32.0)
        case .palettized(let bits, let groupSize):
            let clampedBits = max(1, min(8, bits))
            if groupSize <= 0 {
                return Double(clampedBits)
            }
            // Per-grouped-channel LUT: 2^bits FP16 entries amortized over group_size * 1024 channel elements.
            let lutOverhead = (Double(1 << clampedBits) * 16.0) / Double(groupSize * 1024)
            return Double(clampedBits) + lutOverhead
        }
    }

    public static let commonChoices: [QuantizationBitFormat] = [
        .fp16,
        .int8,
        .int4PerBlock(blockSize: 32),
        .int4PerBlock(blockSize: 16),
        .int4PerBlock(blockSize: 128),
        .fp4,
        .palettized(bits: 6, groupSize: 8),
        .palettized(bits: 4, groupSize: 8),
        .palettized(bits: 3, groupSize: 16),
        .palettized(bits: 2, groupSize: 16),
    ]
}

/// Target platform format for `coreai.llm.export` YAML generation.
public enum CompressionTargetPlatform: String, Codable, Sendable, CaseIterable, Identifiable {
    case macOS
    case iOS

    public var id: String { rawValue }
}

/// Core AI `coreai-opt` execution mode.
public enum CoreAIExecutionMode: String, Codable, Sendable, CaseIterable, Identifiable {
    case eager
    case graph

    public var id: String { rawValue }
}

/// Model compute precision passed to `coreai_models.llm.export --compute-precision`.
public enum CoreAIComputePrecision: String, Codable, Sendable, CaseIterable, Identifiable {
    case float16 = "float16"
    case bfloat16 = "bfloat16"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .float16: "FP16"
        case .bfloat16: "BF16"
        }
    }
}

/// KV-cache precision mode for macOS graph-mode exports.
public enum KVCacheQuantFormat: String, Codable, Sendable, CaseIterable, Identifiable {
    case none
    case int8
    case fp8 = "float8_e4m3fn"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .none: "FP16 (Uncompressed)"
        case .int8: "INT8 Per-Tensor"
        case .fp8: "FP8 (e4m3fn)"
        }
    }

    public var bytesPerElement: Double {
        switch self {
        case .none: 2.0
        case .int8, .fp8: 1.0
        }
    }
}

/// Module types that can be pinned to full precision for numerical stability.
public enum ExcludedModuleType: String, Codable, Sendable, CaseIterable, Identifiable, Hashable {
    case sdpa
    case rmsNorm
    case rope
    case embeddings

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .sdpa: "SDPA (Attention Kernel)"
        case .rmsNorm: "RMSNorm"
        case .rope: "RoPE (Rotary Embeddings)"
        case .embeddings: "Token Embeddings"
        }
    }
}

/// Reorderable compression pipeline stages displayed in the Left Pane.
public struct CompressionPipelineStage: Codable, Sendable, Identifiable, Hashable {
    public enum Kind: String, Codable, Sendable, CaseIterable {
        case outlierProtection
        case weightCompression
        case kvCacheQuantization
        case activationQuantization
        case aotCompile

        public var title: String {
            switch self {
            case .outlierProtection: "Outlier Channel Protection"
            case .weightCompression: "Mixed-Bit Weight Compression"
            case .kvCacheQuantization: "KV-Cache Quantization"
            case .activationQuantization: "FP8 Activation Calibration"
            case .aotCompile: "AOT Compile (coreai-build)"
            }
        }

        public var detail: String {
            switch self {
            case .outlierProtection: "Pin high-kurtosis blocks & norms to FP16/INT8"
            case .weightCompression: "Apply per-layer bit-width or K-means palette"
            case .kvCacheQuantization: "Compress mutable KV states in graph mode"
            case .activationQuantization: "Calibrate linear input scales (e4m3fn)"
            case .aotCompile: "Specialize Metal compute graph for Apple Silicon"
            }
        }

        public var systemImage: String {
            switch self {
            case .outlierProtection: "shield.lefthalf.filled"
            case .weightCompression: "square.grid.3x3.topleft.filled"
            case .kvCacheQuantization: "memorychip"
            case .activationQuantization: "waveform.path.ecg"
            case .aotCompile: "hammer"
            }
        }
    }

    public var id: String { kind.rawValue }
    public var kind: Kind
    public var isEnabled: Bool

    public init(kind: Kind, isEnabled: Bool = true) {
        self.kind = kind
        self.isEnabled = isEnabled
    }

    public static let defaultStages: [CompressionPipelineStage] = [
        CompressionPipelineStage(kind: .outlierProtection, isEnabled: true),
        CompressionPipelineStage(kind: .weightCompression, isEnabled: true),
        CompressionPipelineStage(kind: .kvCacheQuantization, isEnabled: false),
        CompressionPipelineStage(kind: .activationQuantization, isEnabled: false),
        CompressionPipelineStage(kind: .aotCompile, isEnabled: true),
    ]
}

/// Per-layer mixed-bit configuration.
public struct LayerCompressionSpec: Codable, Sendable, Equatable, Identifiable {
    public var id: Int { layerIndex }
    public var layerIndex: Int
    public var moduleFormats: [TransformerModuleRole: QuantizationBitFormat]

    public init(
        layerIndex: Int,
        moduleFormats: [TransformerModuleRole: QuantizationBitFormat] = [:]
    ) {
        self.layerIndex = layerIndex
        self.moduleFormats = moduleFormats
    }

    public func format(for role: TransformerModuleRole, fallback: QuantizationBitFormat) -> QuantizationBitFormat {
        moduleFormats[role] ?? fallback
    }
}

/// Named recipe presets matching coreai-models presets and research configurations.
public enum RecipePresetKind: String, Codable, Sendable, CaseIterable, Identifiable {
    case baselineBF16 = "baseline_bf16"
    case int8Mac = "int8_mac"
    case mixedFourEightBit = "mixed_4_8_bit"
    case fourBitMac = "4bit_mac"
    case fp4Mac = "fp4_mac"
    case threeBitPalettized = "3bit_palettized"
    case custom = "custom"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .baselineBF16: "Baseline (BF16)"
        case .int8Mac: "INT8 Mac"
        case .mixedFourEightBit: "Mixed 4/8-bit"
        case .fourBitMac: "4-bit Mac"
        case .fp4Mac: "FP4 + 8-bit KV"
        case .threeBitPalettized: "3-bit Palettized"
        case .custom: "Custom"
        }
    }
}

/// Complete compression recipe edited in QuantLab and serialized inside `.quantlab`.
public struct CompressionRecipe: Codable, Sendable, Equatable {
    public var name: String
    public var preset: RecipePresetKind
    public var targetPlatform: CompressionTargetPlatform
    public var executionMode: CoreAIExecutionMode
    public var computePrecision: CoreAIComputePrecision
    public var defaultWeightFormat: QuantizationBitFormat
    public var embeddingFormat: QuantizationBitFormat
    public var kvCacheFormat: KVCacheQuantFormat
    public var excludedModuleTypes: Set<ExcludedModuleType>
    public var layerSpecs: [Int: LayerCompressionSpec]
    public var stages: [CompressionPipelineStage]
    public var maxContextLength: Int?

    public var isUncompressedBaseline: Bool {
        guard defaultWeightFormat == .fp16 else { return false }
        let allOverridesFP16 = layerSpecs.values.allSatisfy { spec in
            spec.moduleFormats.values.allSatisfy { $0 == .fp16 }
        }
        guard allOverridesFP16 else { return false }

        let kvEnabled = stages.first(where: { $0.kind == .kvCacheQuantization })?.isEnabled ?? false
        let kvUncompressed = (kvCacheFormat == .none) || !kvEnabled
        let actEnabled = stages.first(where: { $0.kind == .activationQuantization })?.isEnabled ?? false
        return kvUncompressed && !actEnabled
    }

    public init(
        name: String,
        preset: RecipePresetKind,
        targetPlatform: CompressionTargetPlatform,
        executionMode: CoreAIExecutionMode,
        computePrecision: CoreAIComputePrecision = .float16,
        defaultWeightFormat: QuantizationBitFormat,
        embeddingFormat: QuantizationBitFormat,
        kvCacheFormat: KVCacheQuantFormat,
        excludedModuleTypes: Set<ExcludedModuleType>,
        layerSpecs: [Int: LayerCompressionSpec],
        stages: [CompressionPipelineStage],
        maxContextLength: Int? = nil
    ) {
        self.name = name
        self.preset = preset
        self.targetPlatform = targetPlatform
        self.executionMode = executionMode
        self.computePrecision = computePrecision
        self.defaultWeightFormat = defaultWeightFormat
        self.embeddingFormat = embeddingFormat
        self.kvCacheFormat = kvCacheFormat
        self.excludedModuleTypes = excludedModuleTypes
        self.layerSpecs = layerSpecs
        self.stages = stages
        self.maxContextLength = maxContextLength
    }

    private enum CodingKeys: String, CodingKey {
        case name
        case preset
        case targetPlatform
        case executionMode
        case computePrecision
        case defaultWeightFormat
        case embeddingFormat
        case kvCacheFormat
        case excludedModuleTypes
        case layerSpecs
        case stages
        case maxContextLength
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.name = try container.decode(String.self, forKey: .name)
        self.preset = try container.decode(RecipePresetKind.self, forKey: .preset)
        self.targetPlatform = try container.decode(CompressionTargetPlatform.self, forKey: .targetPlatform)
        self.executionMode = try container.decode(CoreAIExecutionMode.self, forKey: .executionMode)
        self.computePrecision = try container.decodeIfPresent(CoreAIComputePrecision.self, forKey: .computePrecision) ?? .float16
        self.defaultWeightFormat = try container.decode(QuantizationBitFormat.self, forKey: .defaultWeightFormat)
        self.embeddingFormat = try container.decode(QuantizationBitFormat.self, forKey: .embeddingFormat)
        self.kvCacheFormat = try container.decode(KVCacheQuantFormat.self, forKey: .kvCacheFormat)
        self.excludedModuleTypes = try container.decode(Set<ExcludedModuleType>.self, forKey: .excludedModuleTypes)
        self.layerSpecs = try container.decode([Int: LayerCompressionSpec].self, forKey: .layerSpecs)
        self.stages = try container.decode([CompressionPipelineStage].self, forKey: .stages)
        self.maxContextLength = try container.decodeIfPresent(Int.self, forKey: .maxContextLength)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(name, forKey: .name)
        try container.encode(preset, forKey: .preset)
        try container.encode(targetPlatform, forKey: .targetPlatform)
        try container.encode(executionMode, forKey: .executionMode)
        try container.encode(computePrecision, forKey: .computePrecision)
        try container.encode(defaultWeightFormat, forKey: .defaultWeightFormat)
        try container.encode(embeddingFormat, forKey: .embeddingFormat)
        try container.encode(kvCacheFormat, forKey: .kvCacheFormat)
        try container.encode(excludedModuleTypes, forKey: .excludedModuleTypes)
        try container.encode(layerSpecs, forKey: .layerSpecs)
        try container.encode(stages, forKey: .stages)
        try container.encodeIfPresent(maxContextLength, forKey: .maxContextLength)
    }

    public func format(forLayer layerIndex: Int, role: TransformerModuleRole) -> QuantizationBitFormat {
        layerSpecs[layerIndex]?.format(for: role, fallback: defaultWeightFormat) ?? defaultWeightFormat
    }

    public mutating func setFormat(
        _ format: QuantizationBitFormat,
        forLayer layerIndex: Int,
        role: TransformerModuleRole? = nil
    ) {
        preset = .custom
        var spec = layerSpecs[layerIndex] ?? LayerCompressionSpec(layerIndex: layerIndex)
        if let role {
            spec.moduleFormats[role] = format
        } else {
            for r in TransformerModuleRole.allCases {
                spec.moduleFormats[r] = format
            }
        }
        layerSpecs[layerIndex] = spec
    }

    public static func makePreset(
        _ preset: RecipePresetKind,
        numLayers: Int = 28
    ) -> CompressionRecipe {
        switch preset {
        case .baselineBF16:
            let stages: [CompressionPipelineStage] = [
                CompressionPipelineStage(kind: .outlierProtection, isEnabled: false),
                CompressionPipelineStage(kind: .weightCompression, isEnabled: false),
                CompressionPipelineStage(kind: .kvCacheQuantization, isEnabled: false),
                CompressionPipelineStage(kind: .activationQuantization, isEnabled: false),
                CompressionPipelineStage(kind: .aotCompile, isEnabled: true),
            ]
            return CompressionRecipe(
                name: "Uncompressed Baseline (BF16)",
                preset: .baselineBF16,
                targetPlatform: .macOS,
                executionMode: .eager,
                computePrecision: .bfloat16,
                defaultWeightFormat: .fp16,
                embeddingFormat: .fp16,
                kvCacheFormat: .none,
                excludedModuleTypes: [.sdpa, .rmsNorm, .rope, .embeddings],
                layerSpecs: [:],
                stages: stages
            )

        case .int8Mac:
            return CompressionRecipe(
                name: "INT8 Mac (Per-Channel)",
                preset: .int8Mac,
                targetPlatform: .macOS,
                executionMode: .eager,
                computePrecision: .float16,
                defaultWeightFormat: .int8,
                embeddingFormat: .int8,
                kvCacheFormat: .none,
                excludedModuleTypes: [.sdpa, .rmsNorm, .rope],
                layerSpecs: [:],
                stages: CompressionPipelineStage.defaultStages
            )

        case .fourBitMac:
            return CompressionRecipe(
                name: "Qwen3 4-bit Mac (Block 32)",
                preset: .fourBitMac,
                targetPlatform: .macOS,
                executionMode: .eager,
                defaultWeightFormat: .int4PerBlock(blockSize: 32),
                embeddingFormat: .int4PerBlock(blockSize: 32),
                kvCacheFormat: .none,
                excludedModuleTypes: [.sdpa, .rmsNorm, .rope],
                layerSpecs: [:],
                stages: CompressionPipelineStage.defaultStages
            )

        case .mixedFourEightBit:
            // Protect boundary and outlier-heavy layers (0, 1, 2, 15, 16, last) at INT8.
            let sensitiveLayers = Set([0, 1, 2, 15, 16, max(0, numLayers - 1)])
            var specs: [Int: LayerCompressionSpec] = [:]
            for idx in sensitiveLayers where idx < numLayers {
                var map: [TransformerModuleRole: QuantizationBitFormat] = [:]
                for role in TransformerModuleRole.allCases {
                    map[role] = .int8
                }
                specs[idx] = LayerCompressionSpec(layerIndex: idx, moduleFormats: map)
            }
            return CompressionRecipe(
                name: "Mixed 4/8-bit Boundary Protected",
                preset: .mixedFourEightBit,
                targetPlatform: .macOS,
                executionMode: .eager,
                defaultWeightFormat: .int4PerBlock(blockSize: 32),
                embeddingFormat: .int8,
                kvCacheFormat: .none,
                excludedModuleTypes: [.sdpa, .rmsNorm, .rope],
                layerSpecs: specs,
                stages: CompressionPipelineStage.defaultStages
            )

        case .threeBitPalettized:
            // Protect layer 0 & last layer in 6-bit palettized; rest in 3-bit palettized.
            var specs: [Int: LayerCompressionSpec] = [:]
            for idx in [0, max(0, numLayers - 1)] where idx < numLayers {
                var map: [TransformerModuleRole: QuantizationBitFormat] = [:]
                for role in TransformerModuleRole.allCases {
                    map[role] = .palettized(bits: 6, groupSize: 8)
                }
                specs[idx] = LayerCompressionSpec(layerIndex: idx, moduleFormats: map)
            }
            return CompressionRecipe(
                name: "3-bit Palettized (iOS/Compact)",
                preset: .threeBitPalettized,
                targetPlatform: .iOS,
                executionMode: .eager,
                defaultWeightFormat: .palettized(bits: 3, groupSize: 16),
                embeddingFormat: .fp16,
                kvCacheFormat: .none,
                excludedModuleTypes: [.sdpa, .rmsNorm, .rope, .embeddings],
                layerSpecs: specs,
                stages: CompressionPipelineStage.defaultStages
            )

        case .fp4Mac:
            var stages = CompressionPipelineStage.defaultStages
            if let kvIdx = stages.firstIndex(where: { $0.kind == .kvCacheQuantization }) {
                stages[kvIdx].isEnabled = true
            }
            if let actIdx = stages.firstIndex(where: { $0.kind == .activationQuantization }) {
                stages[actIdx].isEnabled = true
            }
            return CompressionRecipe(
                name: "FP4 Weights + FP8 KV Cache",
                preset: .fp4Mac,
                targetPlatform: .macOS,
                executionMode: .graph,
                defaultWeightFormat: .fp4,
                embeddingFormat: .fp4,
                kvCacheFormat: .fp8,
                excludedModuleTypes: [.sdpa, .rmsNorm, .rope],
                layerSpecs: [:],
                stages: stages
            )

        case .custom:
            return makePreset(.fourBitMac, numLayers: numLayers)
        }
    }
}

/// Real-time estimated footprint & bits-per-weight calculated from a recipe and architecture.
public struct RecipeMemoryEstimate: Codable, Sendable, Equatable {
    public var effectiveBitsPerWeight: Double
    public var estimatedWeightBytes: Int64
    public var estimatedKVCacheBytes: Int64
    public var runtimeOverheadBytes: Int64
    public var fp16BaselineBytes: Int64
    public var memoryBudgetBytes: Int64

    public var estimatedTotalRuntimeBytes: Int64 {
        estimatedWeightBytes + estimatedKVCacheBytes + runtimeOverheadBytes
    }

    public var compressionRatioVsFP16: Double {
        guard estimatedWeightBytes > 0 else { return 1.0 }
        return Double(fp16BaselineBytes) / Double(estimatedWeightBytes)
    }

    public var estimatedWeightGB: Double {
        Double(estimatedWeightBytes) / 1_073_741_824.0
    }

    public var estimatedTotalRuntimeGB: Double {
        Double(estimatedTotalRuntimeBytes) / 1_073_741_824.0
    }

    public var budgetUtilization: Double {
        guard memoryBudgetBytes > 0 else { return 0 }
        return Double(estimatedTotalRuntimeBytes) / Double(memoryBudgetBytes)
    }

    public var memoryBudgetGB: Int {
        max(1, Int((Double(memoryBudgetBytes) / 1_073_741_824.0).rounded()))
    }

    public var fitsBudget: Bool {
        estimatedTotalRuntimeBytes <= memoryBudgetBytes
    }

    public static func estimate(
        recipe: CompressionRecipe,
        architecture: ModelArchitectureProfile,
        contextLength: Int? = nil,
        unifiedMemoryBudgetBytes: Int64 = Int64(ProcessInfo.processInfo.physicalMemory)
    ) -> RecipeMemoryEstimate {
        let effectiveContextLength = max(1, contextLength ?? recipe.maxContextLength ?? 2048)
        var totalBits: Double = 0
        var totalParams = 0

        for layerIndex in 0..<architecture.numLayers {
            for role in TransformerModuleRole.allCases {
                let count = architecture.parameterCount(for: role)
                let format = recipe.format(forLayer: layerIndex, role: role)
                totalBits += Double(count) * format.effectiveBitsPerWeight
                totalParams += count
            }
        }

        let embedParams = architecture.embeddingParameterCount
            + (architecture.tieWordEmbeddings ? 0 : architecture.embeddingParameterCount)
        let embedFormat: QuantizationBitFormat = recipe.excludedModuleTypes.contains(.embeddings)
            ? .fp16
            : recipe.embeddingFormat
        totalBits += Double(embedParams) * embedFormat.effectiveBitsPerWeight
        totalParams += embedParams

        let effectiveBPW = totalParams > 0 ? totalBits / Double(totalParams) : 16.0
        let weightBytes = Int64((totalBits / 8.0).rounded())
        let fp16Bytes = Int64(totalParams) * 2

        // KV Cache: 2 (K & V) * numLayers * numKVHeads * headDim * effectiveContextLength * bytesPerElement
        let kvEnabled = recipe.stages.first(where: { $0.kind == .kvCacheQuantization })?.isEnabled ?? false
        let kvFormat = kvEnabled ? recipe.kvCacheFormat : .none
        let kvElements = 2 * architecture.numLayers * architecture.numKVHeads * architecture.headDim * effectiveContextLength
        let kvBytes = Int64((Double(kvElements) * kvFormat.bytesPerElement).rounded())

        // Metal activation buffers & graph scratch scales with model size (~8% of FP16 baseline, floor 180 MB)
        let scratchBytes: Int64 = max(180 * 1_048_576, Int64(Double(fp16Bytes) * 0.08))

        return RecipeMemoryEstimate(
            effectiveBitsPerWeight: effectiveBPW,
            estimatedWeightBytes: weightBytes,
            estimatedKVCacheBytes: kvBytes,
            runtimeOverheadBytes: scratchBytes,
            fp16BaselineBytes: fp16Bytes,
            memoryBudgetBytes: unifiedMemoryBudgetBytes
        )
    }
}
