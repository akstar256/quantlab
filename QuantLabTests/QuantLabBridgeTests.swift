import Foundation
import Testing
@testable import QuantLab

@Suite("QuantLabBridge Real Asset & Python Inspection Tests")
struct QuantLabBridgeTests {

    @Test("AssetDiscoveryService discovers and inspects Qwen3-0.6B .aimodel bundles via CoreAI.AIModelAsset")
    func discoverExportedModels() async throws {
        let assets = await AssetDiscoveryService.shared.discoverAssets(in: QuantLabDocument.defaultExportsDirectory)
        #expect(assets.count >= 2)

        let fourBit = try #require(assets.first { $0.displayName.contains("4bit") })
        #expect(fourBit.vocabSize == 151_936)
        #expect(fourBit.diskSizeBytes > 100_000_000)
        #expect(fourBit.functions.contains { $0.name == "main" })
        #expect(!fourBit.storageBreakdowns.isEmpty)
    }

    @Test("xcrun coreai-build inspect succeeds on qwen3_0_6b_4bit_dynamic.aimodel")
    func coreAIBuildInspect() async throws {
        let aimodel = "\(QuantLabDocument.default4BitExportPath)/qwen3_0_6b_4bit_dynamic.aimodel"
        let output = try await AssetDiscoveryService.shared.runCoreAIBuildInspect(aimodelPath: aimodel)
        #expect(output.contains("Function main"))
        #expect(output.contains("keyCache"))
        #expect(output.contains("logits"))
    }

    @Test("WeightInspectorWorker extracts real histograms & kurtosis from Qwen3-0.6B safetensors")
    func inspectQwenSafetensors() async throws {
        let checkpoint = try #require(QuantLabDocument.detectCachedQwenCheckpointPath())
        let worker = WeightInspectorWorker()
        var progressCount = 0
        var finalReport: WeightInspectionReport?

        for try await event in await worker.inspectCheckpoint(at: checkpoint, modelID: "Qwen/Qwen3-0.6B") {
            switch event {
            case .progress:
                progressCount += 1
            case .completed(let report):
                finalReport = report
            }
        }

        let report = try #require(finalReport)
        #expect(progressCount == 28)
        #expect(report.architecture.numLayers == 28)
        #expect(report.modules.count == 28 * 7)
        #expect(report.modules.allSatisfy { $0.histogramBins.count == 64 && $0.paramCount > 0 })
        #expect(report.maxSensitivity > 0)
    }

    @Test("coreai-build compile argument builder targets writable bundle directory and host arch on macOS only")
    func coreAIBuildCompileArgumentBuilder() {
        #expect(AssetDiscoveryService.mapMetalArchitectureToCoreAI("applegpu_g17g") == "h17g")
        #expect(AssetDiscoveryService.mapMetalArchitectureToCoreAI("applegpu_g15c") == "h15c")
        #expect(AssetDiscoveryService.mapMetalArchitectureToCoreAI("unknown_gpu") == nil)

        let macArgs = AssetDiscoveryService.buildCoreAIBuildCompileArguments(
            aimodelPath: "/tmp/exports/model/model.aimodel",
            platform: .macOS,
            outputDirectory: "/tmp/exports/model",
            hostArchitecture: "h17g"
        )
        #expect(macArgs == [
            "coreai-build", "compile", "/tmp/exports/model/model.aimodel",
            "--output", "/tmp/exports/model",
            "--platform", "macOS",
            "--architecture", "h17g",
        ])

        let iosArgs = AssetDiscoveryService.buildCoreAIBuildCompileArguments(
            aimodelPath: "/tmp/exports/model/model.aimodel",
            platform: .iOS,
            outputDirectory: "/tmp/exports/model",
            hostArchitecture: "h17g"
        )
        #expect(iosArgs == [
            "coreai-build", "compile", "/tmp/exports/model/model.aimodel",
            "--output", "/tmp/exports/model",
            "--platform", "iOS",
        ])
    }

    @Test("runCoreAIBuildCompile writes .aimodelc into writable bundle directory without read-only volume errors")
    func coreAIBuildCompileWritableBundleDir() async throws {
        let sourceAimodel = URL(fileURLWithPath: "\(QuantLabDocument.default4BitExportPath)/qwen3_0_6b_4bit_dynamic.aimodel")
        let tempBundleDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("quantlab-aot-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempBundleDir, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: tempBundleDir)
        }

        let linkedAimodel = tempBundleDir.appendingPathComponent("qwen3_0_6b_4bit_dynamic.aimodel")
        try FileManager.default.createSymbolicLink(at: linkedAimodel, withDestinationURL: sourceAimodel)

        let output = try await AssetDiscoveryService.shared.runCoreAIBuildCompile(
            aimodelPath: linkedAimodel.path,
            platform: .macOS
        )
        #expect(!output.localizedCaseInsensitiveContains("read only"))

        let children = try FileManager.default.contentsOfDirectory(atPath: tempBundleDir.path)
        #expect(children.contains { $0.hasSuffix(".aimodelc") })
    }
}
