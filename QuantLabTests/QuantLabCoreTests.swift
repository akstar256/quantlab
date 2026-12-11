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

        // Set only qProj in layer 10 to FP16 — fused qkv_proj must promote to FP16,
        // and unfused per-role q_proj must also emit for Gemma/Mistral-style modules.
        recipe.setFormat(.fp16, forLayer: 10, role: .qProj)

        let yaml = CoreAIOptYAMLGenerator.generateYAML(for: recipe, numLayers: 28)
        #expect(yaml.contains("quantization_config:"))
        #expect(yaml.contains("execution_mode: eager"))
        #expect(yaml.contains("coreai_models.primitives.macos.sdpa.SDPA: null"))
        #expect(yaml.contains("'model\\.layers\\.(10)\\.(self_attn\\.q_proj|self_attn\\.qkv_proj)':"))
        #expect(yaml.contains("self_attn\\.qkv_proj"))
        #expect(yaml.contains("self_attn\\.q_proj"))
        #expect(!yaml.contains("kv_cache_quant_configs:"))

        // Explicitly setting K/V overrides on layer 12 emits layer 12 in k_proj/v_proj/qkv_proj rules
        recipe.setFormat(.int8, forLayer: 12, role: .kProj)
        recipe.setFormat(.int8, forLayer: 12, role: .vProj)
        let qkvYAML = CoreAIOptYAMLGenerator.generateYAML(for: recipe, numLayers: 28)
        #expect(qkvYAML.contains("0|1|2|12|15|16|27"))
        #expect(qkvYAML.contains("self_attn\\.k_proj"))
        #expect(qkvYAML.contains("self_attn\\.v_proj"))
        #expect(qkvYAML.contains("self_attn\\.qkv_proj"))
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

    @Test("CompressionRecipe computePrecision defaults to FP16 on legacy JSON and supports BF16 round-trip")
    func computePrecisionAndBackwardCompatibility() throws {
        var recipe = CompressionRecipe.makePreset(.fourBitMac, numLayers: 28)
        #expect(recipe.computePrecision == .float16)

        recipe.computePrecision = .bfloat16
        #expect(recipe.computePrecision.rawValue == "bfloat16")
        let encoded = try JSONEncoder().encode(recipe)
        let decoded = try JSONDecoder().decode(CompressionRecipe.self, from: encoded)
        #expect(decoded.computePrecision == .bfloat16)

        // Legacy JSON object missing "computePrecision"
        var rawDict = try #require(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        rawDict.removeValue(forKey: "computePrecision")
        let legacyData = try JSONSerialization.data(withJSONObject: rawDict)
        let legacyDecoded = try JSONDecoder().decode(CompressionRecipe.self, from: legacyData)
        #expect(legacyDecoded.computePrecision == .float16)
    }

    @Test("PairedEvalComparison computes discordance counts, flip rate, net delta, and exact McNemar p-values without overflow")
    func pairedEvalComparisonAndMcNemar() throws {
        let baseOutcomes = [
            EvaluationTaskOutcome(category: "Math", prompt: "Q1", expected: "1", actualResponse: "1", passed: true, rationale: "ok"),
            EvaluationTaskOutcome(category: "Math", prompt: "Q2", expected: "2", actualResponse: "2", passed: true, rationale: "ok"),
            EvaluationTaskOutcome(category: "Math", prompt: "Q3", expected: "3", actualResponse: "0", passed: false, rationale: "miss"),
            EvaluationTaskOutcome(category: "Math", prompt: "Q4", expected: "4", actualResponse: "0", passed: false, rationale: "miss"),
        ]
        let candOutcomes = [
            EvaluationTaskOutcome(category: "Math", prompt: "Q1", expected: "1", actualResponse: "1", passed: true, rationale: "ok"),
            EvaluationTaskOutcome(category: "Math", prompt: "Q2", expected: "2", actualResponse: "9", passed: false, rationale: "regressed"),
            EvaluationTaskOutcome(category: "Math", prompt: "Q3", expected: "3", actualResponse: "3", passed: true, rationale: "improved"),
            EvaluationTaskOutcome(category: "Math", prompt: "Q4", expected: "4", actualResponse: "9", passed: false, rationale: "miss"),
        ]

        let baseline = QuantEvaluationReport(
            variantName: "fp16",
            modelPath: "/tmp/base",
            suiteName: "Built-in",
            accuracyScore: 0.5,
            durationSeconds: 1.0,
            groupedSummary: "",
            outcomes: baseOutcomes
        )
        let candidate = QuantEvaluationReport(
            variantName: "int4",
            modelPath: "/tmp/cand",
            suiteName: "Built-in",
            accuracyScore: 0.5,
            durationSeconds: 0.8,
            groupedSummary: "",
            outcomes: candOutcomes
        )

        let comparison = try #require(PairedEvalComparison(baseline: baseline, candidate: candidate))
        #expect(comparison.totalPaired == 4)
        #expect(comparison.bothPassed == 1)
        #expect(comparison.bothFailed == 1)
        #expect(comparison.regressions == 1)
        #expect(comparison.improvements == 1)
        #expect(abs(comparison.flipRate - 0.5) < 1e-9)
        #expect(abs(comparison.netAccuracyDelta) < 1e-9)
        #expect(comparison.perPromptStatus["Q1"] == .bothPassed)
        #expect(comparison.perPromptStatus["Q2"] == .regressed)
        #expect(comparison.perPromptStatus["Q3"] == .improved)
        #expect(comparison.perPromptStatus["Q4"] == .bothFailed)

        // McNemar exact two-sided binomial edge & large-sample checks
        #expect(abs(PairedEvalComparison.exactMcNemarPValue(regressions: 0, improvements: 0) - 1.0) < 1e-12)
        #expect(abs(PairedEvalComparison.exactMcNemarPValue(regressions: 1, improvements: 2) - 1.0) < 1e-12)

        let p10 = PairedEvalComparison.exactMcNemarPValue(regressions: 10, improvements: 0)
        #expect(abs(p10 - (1.0 / 512.0)) < 1e-9)
        #expect(p10 < 0.002)

        let p500Balanced = PairedEvalComparison.exactMcNemarPValue(regressions: 250, improvements: 250)
        #expect(p500Balanced.isFinite && p500Balanced <= 1.0 && p500Balanced > 0.9)

        let p500Skewed = PairedEvalComparison.exactMcNemarPValue(regressions: 300, improvements: 200)
        #expect(p500Skewed.isFinite && p500Skewed > 0.0 && p500Skewed < 1e-5)

        // Mismatched suite returns nil
        let otherSuite = QuantEvaluationReport(
            variantName: "int4",
            modelPath: "/tmp/cand",
            suiteName: "Custom Test Set",
            accuracyScore: 0.5,
            durationSeconds: 0.8,
            groupedSummary: "",
            outcomes: candOutcomes
        )
        #expect(PairedEvalComparison(baseline: baseline, candidate: otherSuite) == nil)
    }

    @Test("Baseline (BF16) and INT8 Mac presets configure precision, baseline detection, BPW, and YAML accurately")
    func baselineBF16AndInt8MacPresets() {
        let arch = ModelArchitectureProfile.qwen3_0_6B

        let bf16 = CompressionRecipe.makePreset(.baselineBF16, numLayers: arch.numLayers)
        #expect(bf16.computePrecision == .bfloat16)
        #expect(bf16.isUncompressedBaseline)
        #expect(bf16.stages.first(where: { $0.kind == .aotCompile })?.isEnabled == true)
        #expect(bf16.stages.first(where: { $0.kind == .weightCompression })?.isEnabled == false)
        let bf16Estimate = RecipeMemoryEstimate.estimate(recipe: bf16, architecture: arch)
        #expect(abs(bf16Estimate.effectiveBitsPerWeight - 16.0) < 0.001)
        #expect(QuantizationBitFormat.fp16.displayName == "16-bit (Uncompressed)")
        #expect(QuantizationBitFormat.fp16.id == "fp16")
        #expect(QuantizationBitFormat.fp16.shortTag == "16")

        var overridden = bf16
        overridden.setFormat(.int8, forLayer: 0, role: .qProj)
        #expect(!overridden.isUncompressedBaseline)

        let int8 = CompressionRecipe.makePreset(.int8Mac, numLayers: arch.numLayers)
        #expect(int8.defaultWeightFormat == .int8)
        #expect(int8.embeddingFormat == .int8)
        #expect(int8.computePrecision == .float16)
        #expect(!int8.isUncompressedBaseline)
        let int8Estimate = RecipeMemoryEstimate.estimate(recipe: int8, architecture: arch)
        #expect(abs(int8Estimate.effectiveBitsPerWeight - 8.015) < 0.02)

        let int8YAML = CoreAIOptYAMLGenerator.generateYAML(for: int8, numLayers: arch.numLayers)
        #expect(int8YAML.contains("dtype: int8"))
        #expect(int8YAML.contains("type: per_channel"))
    }

    @Test("inferModelID parses Hugging Face cache paths and plain local checkpoint directories")
    func checkpointModelIDInference() {
        let qwen4BPath = "/Users/example/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/abc123"
        #expect(QuantLabDocument.inferModelID(fromCheckpointPath: qwen4BPath) == "Qwen/Qwen3-4B")

        let llama3BPath = "/Users/example/.cache/huggingface/hub/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/def456"
        #expect(QuantLabDocument.inferModelID(fromCheckpointPath: llama3BPath) == "meta-llama/Llama-3.2-3B-Instruct")

        let localDir = "/tmp/my-local-qwen"
        #expect(QuantLabDocument.inferModelID(fromCheckpointPath: localDir) == "my-local-qwen")

        let localSnapshotHashDir = "/tmp/my-local-phi/snapshots/0123456789abcdef"
        #expect(QuantLabDocument.inferModelID(fromCheckpointPath: localSnapshotHashDir) == "my-local-phi")
    }

    @Test("RecipeMemoryEstimate supports 30B-class models within a 128 GB Unified Memory budget")
    func thirtyBillionModelOn128GBBudget() {
        let arch30B = ModelArchitectureProfile(
            modelID: "Qwen/Qwen3-30B-A3B",
            architectureName: "Qwen3ForCausalLM",
            hiddenSize: 5120,
            intermediateSize: 27648,
            numLayers: 64,
            numAttentionHeads: 40,
            numKVHeads: 8,
            headDim: 128,
            vocabSize: 151_936,
            maxContextLength: 32_768,
            tieWordEmbeddings: false
        )
        let fourBit = CompressionRecipe.makePreset(.fourBitMac, numLayers: arch30B.numLayers)
        let budget128GB: Int64 = 128 * 1_073_741_824
        let estimate = RecipeMemoryEstimate.estimate(
            recipe: fourBit,
            architecture: arch30B,
            unifiedMemoryBudgetBytes: budget128GB
        )

        #expect(estimate.memoryBudgetGB == 128)
        #expect(estimate.fitsBudget)
        #expect(estimate.estimatedWeightGB > 15.0 && estimate.estimatedWeightGB < 25.0)
        #expect(estimate.estimatedTotalRuntimeGB < 128.0)
    }

    @Test("setCheckpointPath reads config.json architecture, prunes out-of-range layer specs, and clears stale weightReport")
    @MainActor
    func setCheckpointPathSyncsArchitectureAndPrunesSpecs() throws {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("quantlab_ckpt_\(UUID().uuidString)", isDirectory: true)
        let checkpointDir = tempRoot
            .appendingPathComponent("models--Qwen--Qwen3-4B", isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent("a1b2c3d4", isDirectory: true)
        try fm.createDirectory(at: checkpointDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let config: [String: Any] = [
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 80,
            "vocab_size": 151_936,
            "max_position_embeddings": 32_768,
            "tie_word_embeddings": true
        ]
        let configData = try JSONSerialization.data(withJSONObject: config)
        try configData.write(to: checkpointDir.appendingPathComponent("config.json"))

        let doc = QuantLabDocument()
        doc.recipe.setFormat(.int8, forLayer: 2, role: .qProj)
        doc.recipe.setFormat(.int8, forLayer: 24, role: .downProj)
        doc.weightReport = WeightInspectionReport(
            modelID: "Qwen/Qwen3-0.6B",
            checkpointPath: "/tmp/old",
            architecture: .qwen3_0_6B,
            modules: []
        )

        doc.setCheckpointPath(checkpointDir.path, undoManager: nil)

        #expect(doc.architecture.modelID == "Qwen/Qwen3-4B")
        #expect(doc.architecture.numLayers == 16)
        #expect(doc.architecture.hiddenSize == 2560)
        #expect(doc.recipe.layerSpecs[2] != nil)
        #expect(doc.recipe.layerSpecs[24] == nil)
        #expect(doc.weightReport == nil)
    }

    @Test("readArchitecture parses nested text_config (Gemma 3/4 & VLM style) while preserving top-level architecture")
    func readArchitectureNestedTextConfig() throws {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("quantlab_vlm_\(UUID().uuidString)", isDirectory: true)
        let checkpointDir = tempRoot
            .appendingPathComponent("models--google--gemma-3-4b-it", isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent("deadbeef12", isDirectory: true)
        try fm.createDirectory(at: checkpointDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let config: [String: Any] = [
            "architectures": ["Gemma3ForConditionalGeneration"],
            "vision_config": [
                "hidden_size": 1152,
                "num_hidden_layers": 27
            ],
            "text_config": [
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "num_hidden_layers": 34,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 262_208,
                "max_position_embeddings": 131_072,
                "tie_word_embeddings": true
            ]
        ]
        let data = try JSONSerialization.data(withJSONObject: config)
        try data.write(to: checkpointDir.appendingPathComponent("config.json"))

        let arch = QuantLabDocument.readArchitecture(fromCheckpointPath: checkpointDir.path)
        let unwrapped = try #require(arch)

        #expect(unwrapped.modelID == "google/gemma-3-4b-it")
        #expect(unwrapped.architectureName == "Gemma3ForConditionalGeneration")
        #expect(unwrapped.numLayers == 34)
        #expect(unwrapped.hiddenSize == 2560)
        #expect(unwrapped.intermediateSize == 10240)
        #expect(unwrapped.numAttentionHeads == 8)
        #expect(unwrapped.numKVHeads == 4)
        #expect(unwrapped.headDim == 256)
        #expect(unwrapped.vocabSize == 262_208)
        #expect(unwrapped.maxContextLength == 131_072)
        #expect(unwrapped.tieWordEmbeddings == true)
    }

    @Test("baselineColumnTitle returns BF16 Baseline for qwen3_0_6b_bf16 even when compressionLabel is FP16 or none")
    @MainActor
    func bf16BaselineColumnTitleDetection() {
        #expect(
            LogitDiffArenaView.baselineColumnTitle(
                compressionLabel: "FP16",
                displayName: "qwen3_0_6b_bf16",
                bundlePath: "/exports/qwen3_0_6b_bf16"
            ) == "BF16 Baseline"
        )
        #expect(
            LogitDiffArenaView.baselineColumnTitle(
                compressionLabel: "none",
                displayName: "Reference Model",
                bundlePath: "/exports/qwen3_0_6b_bf16"
            ) == "BF16 Baseline"
        )
        #expect(
            LogitDiffArenaView.baselineColumnTitle(
                compressionLabel: "bfloat16",
                displayName: "baseline",
                bundlePath: "/exports/baseline"
            ) == "BF16 Baseline"
        )
        #expect(
            LogitDiffArenaView.baselineColumnTitle(
                compressionLabel: "FP16",
                displayName: "qwen3_0_6b_dynamic",
                bundlePath: "/exports/qwen3_0_6b_dynamic"
            ) == "FP16 Baseline"
        )
    }

    @Test("Qwen3.5 hybrid Gated DeltaNet YAML protects fragile GDN gates and emits linear_attn per-layer overrides")
    func qwen35HybridLinearAttentionYAMLGeneration() {
        var recipe = CompressionRecipe.makePreset(.fourBitMac, numLayers: 24)
        recipe.setFormat(.int8, forLayer: 4, role: .qProj)
        recipe.setFormat(.int8, forLayer: 8, role: .kProj)
        recipe.setFormat(.fp16, forLayer: 12, role: .oProj)

        let yaml = CoreAIOptYAMLGenerator.generateYAML(
            for: recipe,
            numLayers: 24,
            architectureName: "Qwen3_5ForConditionalGeneration"
        )

        #expect(yaml.contains("'.*linear_attn\\.(in_proj_a|in_proj_b|conv1d).*':"))
        #expect(yaml.contains("op_state_spec: null"))
        #expect(yaml.contains("op_input_spec: null"))
        #expect(yaml.contains("op_output_spec: null"))
        #expect(yaml.contains("linear_attn\\.in_proj_qkv"))
        #expect(yaml.contains("linear_attn\\.in_proj_z"))
        #expect(yaml.contains("linear_attn\\.out_proj"))
        #expect(yaml.contains("'model\\.layers\\.(4)\\.(linear_attn\\.in_proj_qkv|self_attn\\.q_proj)':"))
        #expect(yaml.contains("'model\\.layers\\.(4|8)\\.self_attn\\.qkv_proj':"))
        #expect(yaml.contains("'model\\.layers\\.(8)\\.(linear_attn\\.in_proj_z|self_attn\\.k_proj)':"))
        #expect(yaml.contains("'model\\.layers\\.(12)\\.(linear_attn\\.out_proj|self_attn\\.o_proj)':"))

        // Also detect via modelID variants (Qwen3.5 / 3.6 / 3.8 / Qwen3Next) and skip on standard Qwen3
        #expect(CoreAIOptYAMLGenerator.isHybridLinearAttentionArchitecture(modelID: "Qwen/Qwen3.5-9B"))
        #expect(CoreAIOptYAMLGenerator.isHybridLinearAttentionArchitecture(modelID: "Qwen/Qwen3.6-4B"))
        #expect(CoreAIOptYAMLGenerator.isHybridLinearAttentionArchitecture(modelID: "Qwen/Qwen3.8-4B"))
        #expect(CoreAIOptYAMLGenerator.isHybridLinearAttentionArchitecture(architectureName: "Qwen3NextForCausalLM"))
        #expect(!CoreAIOptYAMLGenerator.isHybridLinearAttentionArchitecture(architectureName: "Qwen3ForCausalLM", modelID: "Qwen/Qwen3-4B"))

        let standardYAML = CoreAIOptYAMLGenerator.generateYAML(
            for: recipe,
            numLayers: 24,
            architectureName: "Qwen3ForCausalLM",
            modelID: "Qwen/Qwen3-4B"
        )
        #expect(!standardYAML.contains("linear_attn"))
    }

    @Test("CompressionRecipe.maxContextLength decodes nil for legacy JSON and round-trips explicit cap")
    func recipeMaxContextLengthBackwardCompatibility() throws {
        // Legacy recipe JSON missing computePrecision and maxContextLength
        let legacyRecipe = CompressionRecipe.makePreset(.fourBitMac, numLayers: 28)
        let encoded = try JSONEncoder().encode(legacyRecipe)
        var raw = try #require(try JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        raw.removeValue(forKey: "computePrecision")
        raw.removeValue(forKey: "maxContextLength")
        let legacyData = try JSONSerialization.data(withJSONObject: raw)

        let decodedLegacy = try JSONDecoder().decode(CompressionRecipe.self, from: legacyData)
        #expect(decodedLegacy.computePrecision == .float16)
        #expect(decodedLegacy.maxContextLength == nil)

        var capped = legacyRecipe
        capped.maxContextLength = 8192
        let cappedData = try JSONEncoder().encode(capped)
        let decodedCapped = try JSONDecoder().decode(CompressionRecipe.self, from: cappedData)
        #expect(decodedCapped.maxContextLength == 8192)
    }

    @Test("RecipeMemoryEstimate scales KV cache and fitsBudget with recipe.maxContextLength")
    func memoryEstimateScalesWithContextLength() {
        var recipe4K = CompressionRecipe.makePreset(.fourBitMac, numLayers: 28)
        recipe4K.maxContextLength = 4096

        var recipe32K = recipe4K
        recipe32K.maxContextLength = 32768

        let arch = ModelArchitectureProfile.qwen3_0_6B
        let est4K = RecipeMemoryEstimate.estimate(recipe: recipe4K, architecture: arch)
        let est32K = RecipeMemoryEstimate.estimate(recipe: recipe32K, architecture: arch)

        #expect(est32K.estimatedKVCacheBytes == est4K.estimatedKVCacheBytes * 8)
        #expect(est32K.estimatedTotalRuntimeBytes > est4K.estimatedTotalRuntimeBytes)

        let tightBudget = (est4K.estimatedTotalRuntimeBytes + est32K.estimatedTotalRuntimeBytes) / 2
        let budget4K = RecipeMemoryEstimate.estimate(
            recipe: recipe4K,
            architecture: arch,
            unifiedMemoryBudgetBytes: tightBudget
        )
        let budget32K = RecipeMemoryEstimate.estimate(
            recipe: recipe32K,
            architecture: arch,
            unifiedMemoryBudgetBytes: tightBudget
        )
        #expect(budget4K.fitsBudget)
        #expect(!budget32K.fitsBudget)
    }

    @Test("UnifiedMemorySnapshot computes wired/system utilization fractions and decodes legacy JSON")
    func unifiedMemorySnapshotWiredAndLegacyDecoding() throws {
        let totalBytes: Int64 = 24 * 1_073_741_824
        let snap = UnifiedMemorySnapshot(
            processFootprintBytes: 2 * 1_073_741_824,
            availableBudgetBytes: 8 * 1_073_741_824,
            totalSystemBytes: totalBytes,
            wiredMemoryBytes: 6 * 1_073_741_824,
            systemUsedBytes: 18 * 1_073_741_824
        )
        #expect(abs(snap.wiredMemoryGB - 6.0) < 0.001)
        #expect(abs(snap.systemUsedGB - 18.0) < 0.001)
        #expect(abs(snap.wiredUtilizationFraction - 0.25) < 0.001)
        #expect(abs(snap.systemUtilizationFraction - 0.75) < 0.001)

        // Legacy JSON missing wiredMemoryBytes and systemUsedBytes
        let legacyJSON = """
        {"processFootprintBytes": 1073741824, "availableBudgetBytes": 8589934592, "totalSystemBytes": 25769803776}
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(UnifiedMemorySnapshot.self, from: legacyJSON)
        #expect(decoded.wiredMemoryBytes == 0)
        #expect(decoded.systemUsedBytes == 0)
        #expect(decoded.wiredUtilizationFraction == 0)
    }

    @Test("QuantLabSessionViewModel persists and restores exported BPW by bundle name")
    @MainActor
    func exportedBPWPersistenceRoundTrip() {
        let bundlePath = "/tmp/quantlab_test_bundle_\(UUID().uuidString)"
        let bundleKey = URL(fileURLWithPath: bundlePath).lastPathComponent
        defer {
            var dict = UserDefaults.standard.dictionary(forKey: QuantLabSessionViewModel.exportedBPWDefaultsKey) as? [String: Double] ?? [:]
            dict.removeValue(forKey: bundleKey)
            UserDefaults.standard.set(dict, forKey: QuantLabSessionViewModel.exportedBPWDefaultsKey)
        }

        QuantLabSessionViewModel.saveExportedBPW(5.78, forBundlePath: bundlePath)
        let loaded = QuantLabSessionViewModel.storedExportedBPW(forBundlePath: bundlePath)
        #expect(loaded != nil)
        #expect(abs((loaded ?? 0) - 5.78) < 0.0001)
    }
}
