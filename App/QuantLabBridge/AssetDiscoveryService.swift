import CoreAI
import Darwin
import Foundation
import Metal

/// Discovers and inspects `.aimodel` bundles using `CoreAI.AIModelAsset` and `xcrun coreai-build`.
public actor AssetDiscoveryService {
    public static let shared = AssetDiscoveryService()

    public init() {}

    /// Scans a root exports folder (e.g. `coreai-models/exports`) for model bundle directories.
    public func discoverAssets(in rootPath: String) async -> [ModelAssetDescriptor] {
        let fm = FileManager.default
        let rootURL = URL(fileURLWithPath: rootPath, isDirectory: true)
        guard let children = try? fm.contentsOfDirectory(
            at: rootURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        var descriptors: [ModelAssetDescriptor] = []
        let childNames = Set(children.map(\.lastPathComponent))
        for childURL in children.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            if childURL.pathExtension == "aimodel" {
                if let desc = try? await inspectAsset(bundleDirectoryURL: childURL.deletingLastPathComponent(), aimodelURL: childURL) {
                    descriptors.append(desc)
                }
                continue
            }
            if childURL.pathExtension == "aimodelc" {
                let stem = childURL.deletingPathExtension().lastPathComponent
                if !childNames.contains("\(stem).aimodel"),
                   let desc = try? await inspectAsset(bundleDirectoryURL: childURL.deletingLastPathComponent(), aimodelURL: childURL) {
                    descriptors.append(desc)
                }
                continue
            }

            let isDir = (try? childURL.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            guard isDir else { continue }

            // Look for `*.aimodel` first, falling back to `*.aimodelc` inside the export directory
            if let subItems = try? fm.contentsOfDirectory(at: childURL, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]),
               let aimodelURL = subItems.first(where: { $0.pathExtension == "aimodel" })
                ?? subItems.first(where: { $0.pathExtension == "aimodelc" }) {
                if let desc = try? await inspectAsset(bundleDirectoryURL: childURL, aimodelURL: aimodelURL) {
                    descriptors.append(desc)
                }
            }
        }
        return descriptors
    }

    /// Inspects a single export directory or `.aimodel`/`.aimodelc` URL using `AIModelAsset(contentsOf:)`.
    public func inspectAsset(at path: String) async throws -> ModelAssetDescriptor {
        let url = URL(fileURLWithPath: path)
        if url.pathExtension == "aimodel" || url.pathExtension == "aimodelc" {
            return try await inspectAsset(bundleDirectoryURL: url.deletingLastPathComponent(), aimodelURL: url)
        }
        let fm = FileManager.default
        let subItems = try fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
        guard let aimodelURL = subItems.first(where: { $0.pathExtension == "aimodel" })
            ?? subItems.first(where: { $0.pathExtension == "aimodelc" }) else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try await inspectAsset(bundleDirectoryURL: url, aimodelURL: aimodelURL)
    }

    private func inspectAsset(bundleDirectoryURL: URL, aimodelURL: URL) async throws -> ModelAssetDescriptor {
        let metadataURL = bundleDirectoryURL.appendingPathComponent("metadata.json")
        var displayName = bundleDirectoryURL.lastPathComponent
        var hfModelID: String?
        var compressionLabel = "fp16"
        var vocabSize = 151_936
        var maxContextLength = 8192

        if let data = try? Data(contentsOf: metadataURL),
           let parsed = try? JSONDecoder().decode(ExportMetadataJSON.self, from: data) {
            if let name = parsed.name { displayName = name }
            hfModelID = parsed.source?.hf_model_id
            if let v = parsed.language?.vocab_size { vocabSize = v }
            if let ctx = parsed.language?.max_context_length { maxContextLength = ctx }

            let rawCompression = parsed.compression?.trimmingCharacters(in: .whitespacesAndNewlines)
            let isUncompressed = (rawCompression == nil || rawCompression?.isEmpty == true || rawCompression?.lowercased() == "none")
            if isUncompressed {
                let rawMetaString = String(data: data, encoding: .utf8)?.lowercased() ?? ""
                let dirName = bundleDirectoryURL.lastPathComponent.lowercased()
                let nameLower = displayName.lowercased()
                if rawMetaString.contains("bf16")
                    || rawMetaString.contains("bfloat16")
                    || dirName.contains("bf16")
                    || dirName.contains("bfloat16")
                    || nameLower.contains("bf16")
                    || nameLower.contains("bfloat16") {
                    compressionLabel = "BF16"
                } else {
                    compressionLabel = "FP16"
                }
            } else if let rawCompression {
                compressionLabel = rawCompression
            }
        } else {
            let dirName = bundleDirectoryURL.lastPathComponent.lowercased()
            if dirName.contains("bf16") || dirName.contains("bfloat16") {
                compressionLabel = "BF16"
            }
        }

        let asset = try AIModelAsset(contentsOf: aimodelURL)
        let summary = try asset.summary(includingStatistics: true)
        let assetMetadata = asset.metadata

        let functions: [ModelAssetDescriptor.FunctionSignature] = summary?.functions.map { fn in
            ModelAssetDescriptor.FunctionSignature(
                name: fn.name,
                inputs: fn.inputs.map {
                    ModelAssetDescriptor.TensorDescriptorInfo(
                        name: $0.name,
                        scalarType: $0.typeName,
                        shapeDescription: $0.typeName
                    )
                },
                states: fn.states.map {
                    ModelAssetDescriptor.TensorDescriptorInfo(
                        name: $0.name,
                        scalarType: $0.typeName,
                        shapeDescription: $0.typeName
                    )
                },
                outputs: fn.outputs.map {
                    ModelAssetDescriptor.TensorDescriptorInfo(
                        name: $0.name,
                        scalarType: $0.typeName,
                        shapeDescription: $0.typeName
                    )
                }
            )
        } ?? []

        let storageBreakdowns: [ModelAssetDescriptor.StorageBreakdown] = summary?.storageTypes.map { st in
            ModelAssetDescriptor.StorageBreakdown(scalarType: st.typeName, elementCount: st.count)
        } ?? []

        let diskBytes = directorySize(at: aimodelURL)

        return ModelAssetDescriptor(
            id: bundleDirectoryURL.path,
            displayName: displayName,
            bundleDirectoryPath: bundleDirectoryURL.path,
            aimodelPath: aimodelURL.path,
            hfModelID: hfModelID,
            compressionLabel: compressionLabel,
            vocabSize: vocabSize,
            maxContextLength: maxContextLength,
            diskSizeBytes: diskBytes,
            functions: functions,
            computeTypes: summary?.computeTypes ?? [],
            storageBreakdowns: storageBreakdowns,
            author: assetMetadata.author.isEmpty ? nil : assetMetadata.author,
            license: assetMetadata.license.isEmpty ? nil : assetMetadata.license
        )
    }

    /// Runs `xcrun coreai-build inspect <aimodelPath>` and returns the raw structured report.
    public func runCoreAIBuildInspect(aimodelPath: String) async throws -> String {
        try await SubprocessRunner.runCapture(
            executablePath: "/usr/bin/xcrun",
            arguments: ["coreai-build", "inspect", aimodelPath]
        )
    }

    /// Maps the current Metal GPU architecture name (e.g. `applegpu_g17g`) to a `coreai-build` target (`h17g`).
    public nonisolated static func detectHostCoreAIArchitecture() -> String? {
        guard let rawName = MTLCreateSystemDefaultDevice()?.architecture.name else {
            return nil
        }
        return mapMetalArchitectureToCoreAI(rawName)
    }

    /// Converts Metal architecture names like `applegpu_g17g` into `coreai-build` architecture IDs like `h17g`.
    public nonisolated static func mapMetalArchitectureToCoreAI(_ metalArchitectureName: String) -> String? {
        let lowercased = metalArchitectureName.lowercased()
        let prefix = "applegpu_g"
        guard lowercased.hasPrefix(prefix) else { return nil }
        let suffix = String(lowercased.dropFirst(prefix.count))
        guard !suffix.isEmpty, suffix.range(of: #"^[0-9]+[a-z]+$"#, options: .regularExpression) != nil else {
            return nil
        }
        return "h\(suffix)"
    }

    /// Builds `xcrun` arguments for `coreai-build compile` targeting a writable bundle directory.
    public nonisolated static func buildCoreAIBuildCompileArguments(
        aimodelPath: String,
        platform: CompressionTargetPlatform,
        outputDirectory: String,
        hostArchitecture: String? = nil
    ) -> [String] {
        let platformFlag = platform == .macOS ? "macOS" : "iOS"
        var args = [
            "coreai-build",
            "compile",
            aimodelPath,
            "--output",
            outputDirectory,
            "--platform",
            platformFlag,
        ]
        if platform == .macOS, let hostArchitecture, !hostArchitecture.isEmpty {
            args += ["--architecture", hostArchitecture]
        }
        return args
    }

    /// Runs `xcrun coreai-build compile <aimodelPath> --output <bundleDir> --platform <macOS|iOS>` ahead of time.
    public func runCoreAIBuildCompile(
        aimodelPath: String,
        platform: CompressionTargetPlatform
    ) async throws -> String {
        let bundleDir = URL(fileURLWithPath: aimodelPath).deletingLastPathComponent().path
        let hostArch = platform == .macOS ? Self.detectHostCoreAIArchitecture() : nil
        let args = Self.buildCoreAIBuildCompileArguments(
            aimodelPath: aimodelPath,
            platform: platform,
            outputDirectory: bundleDir,
            hostArchitecture: hostArch
        )

        do {
            return try await SubprocessRunner.runCapture(
                executablePath: "/usr/bin/xcrun",
                arguments: args,
                workingDirectory: bundleDir
            )
        } catch {
            // If coreai-build does not recognize a newly released GPU target string, retry with all targets.
            if hostArch != nil, error.localizedDescription.contains("Unknown architecture") {
                let fallbackArgs = Self.buildCoreAIBuildCompileArguments(
                    aimodelPath: aimodelPath,
                    platform: platform,
                    outputDirectory: bundleDir,
                    hostArchitecture: nil
                )
                return try await SubprocessRunner.runCapture(
                    executablePath: "/usr/bin/xcrun",
                    arguments: fallbackArgs,
                    workingDirectory: bundleDir
                )
            }
            throw error
        }
    }

    private func directorySize(at url: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            if let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               values.isRegularFile == true,
               let size = values.fileSize {
                total += Int64(size)
            }
        }
        return total
    }
}

private struct ExportMetadataJSON: Decodable {
    struct Language: Decodable {
        var vocab_size: Int?
        var max_context_length: Int?
    }
    struct Source: Decodable {
        var hf_model_id: String?
    }
    var name: String?
    var compression: String?
    var language: Language?
    var source: Source?
}

enum SubprocessRunner {
    private final class Handle: @unchecked Sendable {
        private let lock = NSLock()
        private var process: Process?
        private var cancelled = false

        var isCancelled: Bool {
            lock.lock()
            defer { lock.unlock() }
            return cancelled
        }

        func register(_ process: Process) -> Bool {
            lock.lock()
            defer { lock.unlock() }
            self.process = process
            return cancelled
        }

        func cancel() {
            lock.lock()
            cancelled = true
            let proc = process
            lock.unlock()

            guard let proc else { return }
            let pid = proc.processIdentifier
            if pid > 0 {
                _ = Darwin.kill(-pid, SIGTERM)
            }
            if proc.isRunning {
                proc.terminate()
            }
        }
    }

    static func runCapture(executablePath: String, arguments: [String], workingDirectory: String? = nil) async throws -> String {
        let handle = Handle()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executablePath)
                process.arguments = arguments
                if let workingDirectory {
                    process.currentDirectoryURL = URL(fileURLWithPath: workingDirectory)
                }

                let pipe = Pipe()
                process.standardOutput = pipe
                process.standardError = pipe

                process.terminationHandler = { proc in
                    let data = pipe.fileHandleForReading.readDataToEndOfFile()
                    let output = String(data: data, encoding: .utf8) ?? ""
                    if handle.isCancelled || Task.isCancelled {
                        continuation.resume(throwing: CancellationError())
                    } else if proc.terminationStatus == 0 {
                        continuation.resume(returning: output)
                    } else {
                        continuation.resume(
                            throwing: NSError(
                                domain: "QuantLabBridge",
                                code: Int(proc.terminationStatus),
                                userInfo: [NSLocalizedDescriptionKey: output.isEmpty ? "Process exited with status \(proc.terminationStatus)" : output]
                            )
                        )
                    }
                }

                if handle.register(process) || Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }

                do {
                    try process.run()
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        } onCancel: {
            handle.cancel()
        }
    }
}
