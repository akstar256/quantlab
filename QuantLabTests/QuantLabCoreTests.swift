import Foundation
import Testing
@testable import QuantLab

@Suite("QuantLabCore Compression & Math Tests")
struct QuantLabCoreTests {

    @Test(
        "Effective BPW matches Core AI specifications",
        arguments: [
            (QuantizationBitFormat.fp16, 16.0, 0.001),
            (QuantizationBitFormat.int4PerBlock(blockSize: 32), 4.50, 0.001),
            (QuantizationBitFormat.fp4, 4.25, 0.001),
            (QuantizationBitFormat.int8, 8.015, 0.02),
            (QuantizationBitFormat.palettized(bits: 4, groupSize: 0), 4.0, 0.001),
        ]
    )
    func effectiveBitsPerWeight(
        format: QuantizationBitFormat,
        expectedBPW: Double,
        tolerance: Double
    ) {
        #expect(abs(format.effectiveBitsPerWeight - expectedBPW) <= tolerance)
    }

    @Test("Qwen3-0.6B architecture totals ~596M tied parameters and fits 24 GB unified memory")
    func qwen3MemoryEstimate() {
        let arch = ModelArchitectureProfile.qwen3_0_6B
        let total = arch.totalParameterCount
        #expect(total > 580_000_000 && total < 620_000_000)

        let fp16Recipe = CompressionRecipe(
            name: "FP16 Baseline",
            preset: .custom,
            targetPlatform: .macOS,
            executionMode: .eager,
            defaultWeightFormat: .fp16,
            embeddingFormat: .fp16,
            kvCacheFormat: .none,
            excludedModuleTypes: [.sdpa, .rmsNorm, .rope],
            layerSpecs: [:],
            stages: CompressionPipelineStage.defaultStages
        )
        let fp16Estimate = RecipeMemoryEstimate.estimate(recipe: fp16Recipe, architecture: arch)
        let fourBitEstimate = RecipeMemoryEstimate.estimate(
            recipe: .makePreset(.fourBitMac, numLayers: arch.numLayers),
            architecture: arch
        )

        #expect(abs(fp16Estimate.effectiveBitsPerWeight - 16.0) < 0.01)
        #expect(abs(fourBitEstimate.effectiveBitsPerWeight - 4.5) < 0.01)
        #expect(fourBitEstimate.compressionRatioVsFP16 > 3.4)
        #expect(fourBitEstimate.fitsBudget)
        #expect(fourBitEstimate.estimatedWeightBytes < fp16Estimate.estimatedWeightBytes / 3)
    }

    @Test("macOS YAML generator emits valid quantization_config with fused qkv_proj promotion and eager default for Mixed 4/8-bit")
    func macOSYAMLGeneration() {
        var recipe = CompressionRecipe.makePreset(.mixedFourEightBit, numLayers: 28)
        #expect(recipe.executionMode == .eager)
        #expect(recipe.kvCacheFormat == .none)
        #expect(recipe.stages.first(where: { $0.kind == .kvCacheQuantization })?.isEnabled == false)

        // Set only qProj in layer 10 to FP16 — fused qkv_proj must promote to FP16.
        recipe.setFormat(.fp16, forLayer: 10, role: .qProj)

        let yaml = CoreAIOptYAMLGenerator.generateYAML(for: recipe, numLayers: 28)
        #expect(yaml.contains("quantization_config:"))
        #expect(yaml.contains("execution_mode: eager"))
        #expect(yaml.contains("coreai_models.primitives.macos.sdpa.SDPA: null"))
        #expect(yaml.contains("self_attn\\.qkv_proj"))
        #expect(!yaml.contains("kv_cache_quant_configs:"))
    }

    @Test("macOS YAML generator emits kv_cache_quant_configs for explicit INT8 and FP8 KV-cache formats")
    func macOSExplicitKVCacheYAMLGeneration() {
        for kvFormat in [KVCacheQuantFormat.int8, .fp8] {
            var recipe = CompressionRecipe.makePreset(.mixedFourEightBit, numLayers: 28)
            recipe.executionMode = .graph
            recipe.kvCacheFormat = kvFormat
            if let kvIdx = recipe.stages.firstIndex(where: { $0.kind == .kvCacheQuantization }) {
                recipe.stages[kvIdx].isEnabled = true
            }

            let yaml = CoreAIOptYAMLGenerator.generateYAML(for: recipe, numLayers: 28)
            #expect(yaml.contains("execution_mode: graph"))
            #expect(yaml.contains("kv_cache_quant_configs:"))
            #expect(yaml.contains("mutable_cache_update_and_fetch:"))
            #expect(yaml.contains("dtype: \(kvFormat.rawValue)"))
            #expect(yaml.contains("coreai_models:\n  calibrate_activations: true"))
        }
    }

    @Test("iOS YAML generator emits kmeans_palettization_config without coreai_models block")
    func iOSPalettizationYAMLGeneration() {
        let recipe = CompressionRecipe.makePreset(.threeBitPalettized, numLayers: 28)
        let yaml = CoreAIOptYAMLGenerator.generateYAML(for: recipe, numLayers: 28)

        #expect(yaml.contains("kmeans_palettization_config:"))
        #expect(!yaml.contains("coreai_models:"))
        #expect(yaml.contains("n_bits: 3"))
        #expect(yaml.contains("extend\\.model\\.layers\\."))
        #expect(yaml.contains("torch.nn.modules.sparse.Embedding: null"))
    }

    @Test("KL divergence is zero for identical logits and positive for divergent logits")
    func klDivergenceAndCosineSimilarity() {
        let baseline: [Float] = [2.0, 1.0, 0.0, -1.0, -3.0]
        let sameKL = QuantizationMath.klDivergence(baselineLogits: baseline, candidateLogits: baseline)
        let sameCos = QuantizationMath.cosineSimilarity(baseline, baseline)
        let samePSNR = QuantizationMath.psnr(reference: baseline, candidate: baseline)

        #expect(abs(sameKL) < 1e-9)
        #expect(abs(sameCos - 1.0) < 1e-9)
        #expect(samePSNR >= 100.0)

        let perturbed: [Float] = [1.1, 2.2, 0.3, -0.5, -2.5]
        let diffKL = QuantizationMath.klDivergence(baselineLogits: baseline, candidateLogits: perturbed)
        let diffCos = QuantizationMath.cosineSimilarity(baseline, perturbed)
        let diffPSNR = QuantizationMath.psnr(reference: baseline, candidate: perturbed)

        #expect(diffKL > 0.05)
        #expect(diffCos < 0.99 && diffCos > 0.0)
        #expect(diffPSNR > 0.0 && diffPSNR < 40.0)
    }

    @Test("Top-K probability shifts sum consistently and stay sorted by baseline probability")
    func topKShiftsOrdering() {
        let baseline: [Float] = [0.2, 4.0, 1.5, 3.0, -2.0]
        let candidate: [Float] = [0.5, 2.5, 1.6, 3.4, -2.0]

        let shifts = QuantizationMath.topKProbabilityShifts(
            baselineLogits: baseline,
            candidateLogits: candidate,
            k: 3
        ) { "tok_\($0)" }

        #expect(shifts.count == 3)
        #expect(shifts[0].tokenID == 1)
        #expect(shifts[1].tokenID == 3)
        #expect(shifts[2].tokenID == 2)
        #expect(shifts[0].baselineProb > shifts[1].baselineProb)
        #expect(shifts[1].baselineProb > shifts[2].baselineProb)
        #expect(shifts[0].deltaProb < 0)
        #expect(shifts[1].deltaProb > 0)
    }
}
