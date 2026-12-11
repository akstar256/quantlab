import AppIntents
import Foundation
@testable import QuantLab
import Testing

@Suite("QuantLab App Intents & Export YAML Compatibility")
struct QuantLabIntentsTests {
    @Test("ExperimentEntityQuery discovers bundles and presets")
    func testExperimentEntityQuery() async throws {
        let query = ExperimentEntityQuery()
        let suggested = try await query.suggestedEntities()
        #expect(!suggested.isEmpty)
        #expect(suggested.contains { $0.id.hasPrefix("preset:") })

        let matched = try await query.entities(matching: "Mixed")
        #expect(matched.contains { $0.id == "preset:mixed_4_8_bit" })

        let fetched = try await query.entities(for: ["preset:4bit_mac"])
        #expect(fetched.count == 1)
        #expect(fetched.first?.effectiveBPW ?? 0 < 5.0)
    }

    @Test("RunCompressionJobIntent executes background recipe preparation")
    func testRunCompressionJobIntent() async throws {
        let intent = RunCompressionJobIntent(preset: .mixedFourEightBit, runEvaluations: false)
        _ = try await intent.perform()
    }

    @Test("ShowBenchmarkSummaryIntent and SnippetIntent render cleanly")
    func testSummaryAndSnippetIntents() async throws {
        let showIntent = ShowBenchmarkSummaryIntent()
        showIntent.preset = .fourBitMac
        _ = try await showIntent.perform()

        let snippet = BenchmarkSummarySnippetIntent(preset: .mixedFourEightBit, statusText: "Verified")
        _ = try await snippet.perform()
    }

    @Test("Generated macOS and iOS YAML parse cleanly with coreai_models.llm.export")
    func testYAMLCompatibilityWithCoreAIModels() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QuantLabYAMLTest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let macRecipe = CompressionRecipe.makePreset(.mixedFourEightBit, numLayers: 28)
        let macYAML = CoreAIOptYAMLGenerator.generateYAML(for: macRecipe, numLayers: 28)
        let macYAMLURL = tempDir.appendingPathComponent("macos_mixed.yaml")
        try macYAML.write(to: macYAMLURL, atomically: true, encoding: .utf8)

        let macHybridYAML = CoreAIOptYAMLGenerator.generateYAML(
            for: macRecipe,
            numLayers: 24,
            architectureName: "Qwen3_5ForConditionalGeneration",
            modelID: "Qwen/Qwen3.5-4B"
        )
        let macHybridURL = tempDir.appendingPathComponent("macos_qwen3_5.yaml")
        try macHybridYAML.write(to: macHybridURL, atomically: true, encoding: .utf8)

        let iosRecipe = CompressionRecipe.makePreset(.threeBitPalettized, numLayers: 28)
        let iosYAML = CoreAIOptYAMLGenerator.generateYAML(for: iosRecipe, numLayers: 28)
        let iosYAMLURL = tempDir.appendingPathComponent("ios_pal.yaml")
        try iosYAML.write(to: iosYAMLURL, atomically: true, encoding: .utf8)

        let iosHybridYAML = CoreAIOptYAMLGenerator.generateYAML(
            for: iosRecipe,
            numLayers: 24,
            architectureName: "Qwen3_5ForConditionalGeneration",
            modelID: "Qwen/Qwen3.5-4B"
        )
        let iosHybridURL = tempDir.appendingPathComponent("ios_qwen3_5.yaml")
        try iosHybridYAML.write(to: iosHybridURL, atomically: true, encoding: .utf8)

        let pythonCheck = """
        from pathlib import Path
        from coreai_models.llm.export import _load_compression_config_object
        mac_cfg = _load_compression_config_object(Path("\(macYAMLURL.path)"), "macOS")
        mac_hybrid_cfg = _load_compression_config_object(Path("\(macHybridURL.path)"), "macOS")
        ios_cfg = _load_compression_config_object(Path("\(iosYAMLURL.path)"), "iOS")
        ios_hybrid_cfg = _load_compression_config_object(Path("\(iosHybridURL.path)"), "iOS")
        assert mac_cfg is not None
        assert mac_hybrid_cfg is not None
        assert ios_cfg is not None
        assert ios_hybrid_cfg is not None
        print("OK", type(mac_cfg).__name__, type(mac_hybrid_cfg).__name__, type(ios_cfg).__name__, type(ios_hybrid_cfg).__name__)
        """

        let uvPath = FileManager.default.fileExists(atPath: "/opt/homebrew/bin/uv")
            ? "/opt/homebrew/bin/uv"
            : "/usr/local/bin/uv"
        let process = Process()
        process.executableURL = URL(fileURLWithPath: uvPath)
        process.arguments = ["run", "python", "-c", pythonCheck]
        process.currentDirectoryURL = URL(fileURLWithPath: CompressionExportWorker.coreAIModelsRepoPath)

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        process.waitUntilExit()

        let output = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        #expect(process.terminationStatus == 0, "coreai_models failed to parse YAML: \(output)")
        #expect(output.contains("OK"))
    }

    @Test("All Default Format, KV Cache, and Module Format combinations produce parseable coreai_models YAML")
    func testAllFormatAndKVCombinationsParseCleanly() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QuantLabMatrixYAMLTest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var manifest: [(file: String, platform: String)] = []

        // 1. Every Default Format on macOS + KV Cache options
        for fmt in QuantizationBitFormat.commonChoices {
            for kv in KVCacheQuantFormat.allCases {
                var recipe = CompressionRecipe.makePreset(.fourBitMac, numLayers: 28)
                recipe.defaultWeightFormat = fmt
                recipe.kvCacheFormat = kv
                if let idx = recipe.stages.firstIndex(where: { $0.kind == .kvCacheQuantization }) {
                    recipe.stages[idx].isEnabled = (kv != .none)
                }
                if kv != .none {
                    recipe.executionMode = .graph
                }
                // Apply a mixed Module Format override on fused QKV & MLP Gate
                recipe.setFormat(.fp16, forLayer: 0, role: .qProj)
                recipe.setFormat(.int8, forLayer: 27, role: .gateProj)

                let filename = "mac_\(fmt.id)_\(kv.id).yaml"
                let yaml = CoreAIOptYAMLGenerator.generateYAML(for: recipe, numLayers: 28)
                try yaml.write(to: tempDir.appendingPathComponent(filename), atomically: true, encoding: .utf8)
                manifest.append((filename, "macOS"))
            }
        }

        // 2. Every Default Format on iOS with Module Format overrides
        for fmt in QuantizationBitFormat.commonChoices {
            var recipe = CompressionRecipe.makePreset(.threeBitPalettized, numLayers: 28)
            recipe.defaultWeightFormat = fmt
            recipe.setFormat(.palettized(bits: 6, groupSize: 8), forLayer: 0, role: .qProj)
            recipe.setFormat(.fp16, forLayer: 27, role: .downProj)

            let filename = "ios_\(fmt.id).yaml"
            let yaml = CoreAIOptYAMLGenerator.generateYAML(for: recipe, numLayers: 28)
            try yaml.write(to: tempDir.appendingPathComponent(filename), atomically: true, encoding: .utf8)
            manifest.append((filename, "iOS"))
        }

        let checks = manifest.map { item in
            """
            try:
                cfg = _load_compression_config_object(Path("\(tempDir.appendingPathComponent(item.file).path)"), "\(item.platform)")
                assert cfg is not None
            except Exception as exc:
                failures.append(("\(item.file)", "\(item.platform)", f"{type(exc).__name__}: {exc}"))
            """
        }.joined(separator: "\n")

        let pythonScript = """
        from pathlib import Path
        from coreai_models.llm.export import _load_compression_config_object

        failures = []
        \(checks)
        if failures:
            for f in failures:
                print("FAIL:", f)
            raise SystemExit(1)
        print("ALL_PARSED_OK", \(manifest.count))
        """

        let uvPath = FileManager.default.fileExists(atPath: "/opt/homebrew/bin/uv")
            ? "/opt/homebrew/bin/uv"
            : "/usr/local/bin/uv"
        let process = Process()
        process.executableURL = URL(fileURLWithPath: uvPath)
        process.arguments = ["run", "python", "-c", pythonScript]
        process.currentDirectoryURL = URL(fileURLWithPath: CompressionExportWorker.coreAIModelsRepoPath)

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        process.waitUntilExit()

        let output = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        #expect(process.terminationStatus == 0, "YAML matrix check failed:\n\(output)")
        #expect(output.contains("ALL_PARSED_OK"))
    }
}
