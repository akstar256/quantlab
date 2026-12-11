import Darwin
import Foundation

/// Stages reported during `coreai.llm.export` + `coreai-build compile`.
public enum ExportPipelinePhase: String, Sendable {
    case preparingYAML = "Writing YAML config"
    case quantizing = "Quantizing / Palettizing"
    case tracing = "Tracing & Decomposing"
    case lowering = "Lowering to Core AI"
    case saving = "Saving .aimodel bundle"
    case compiling = "AOT Compiling (coreai-build)"
    case finished = "Completed"
    case cancelled = "Export cancelled"
}

/// Streaming events emitted by `CompressionExportWorker`.
public enum CompressionExportEvent: Sendable {
    case stageChanged(ExportPipelinePhase, progress: Double)
    case logLine(String)
    case completed(ModelAssetDescriptor)
}

private final class ExportProcessHandle: @unchecked Sendable {
    private let lock = NSLock()
    private var process: Process?
    private var isCancelled = false

    var wasCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isCancelled
    }

    /// Registers the process and returns `true` if cancellation already happened before launch.
    func register(_ process: Process) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        self.process = process
        return isCancelled
    }

    func cancel() {
        lock.lock()
        isCancelled = true
        let proc = process
        lock.unlock()

        guard let proc else { return }
        let pid = proc.processIdentifier
        if pid > 0 {
            let descendants = Self.descendantPIDs(of: pid)
            _ = Darwin.kill(-pid, SIGTERM)
            for childPID in descendants.reversed() {
                _ = Darwin.kill(childPID, SIGTERM)
            }
        }
        if proc.isRunning {
            proc.terminate()
        }
    }

    private static func descendantPIDs(of rootPID: pid_t) -> [pid_t] {
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_ALL, 0]
        var size = 0
        guard sysctl(&mib, UInt32(mib.count), nil, &size, nil, 0) == 0, size > 0 else {
            return []
        }

        let count = size / MemoryLayout<kinfo_proc>.stride
        var procs = Array(repeating: kinfo_proc(), count: count)
        guard sysctl(&mib, UInt32(mib.count), &procs, &size, nil, 0) == 0 else {
            return []
        }

        let actualCount = size / MemoryLayout<kinfo_proc>.stride
        var childrenByParent: [pid_t: [pid_t]] = [:]
        for index in 0..<actualCount {
            let info = procs[index]
            childrenByParent[info.kp_eproc.e_ppid, default: []].append(info.kp_proc.p_pid)
        }

        var result: [pid_t] = []
        var queue: [pid_t] = [rootPID]
        var visited: Set<pid_t> = [rootPID]
        while !queue.isEmpty {
            let current = queue.removeFirst()
            for child in childrenByParent[current] ?? [] where visited.insert(child).inserted {
                result.append(child)
                queue.append(child)
            }
        }
        return result
    }
}

/// Executes `coreai.llm.export` with generated YAML configs and optional `coreai-build compile`.
public actor CompressionExportWorker {
    public static let coreAIModelsRepoPath = (NSHomeDirectory() as NSString)
        .appendingPathComponent("Downloads/coreai-models")
    public static let uvExecutablePath = "/opt/homebrew/bin/uv"

    public init() {}

    public func exportRecipe(
        _ recipe: CompressionRecipe,
        architecture: ModelArchitectureProfile,
        checkpointPath: String? = nil,
        outputName: String,
        outputDirectory: String = QuantLabDocument.defaultExportsDirectory,
        runAOTCompile: Bool = true
    ) -> AsyncThrowingStream<CompressionExportEvent, Error> {
        AsyncThrowingStream { continuation in
            let workTask = Task {
                do {
                    try Task.checkCancellation()
                    continuation.yield(.stageChanged(.preparingYAML, progress: 0.05))
                    let uvPath = Self.resolveUVPath()
                    let platformArg = recipe.targetPlatform == .macOS ? "macOS" : "iOS"
                    let sanitizedName = outputName
                        .replacingOccurrences(of: " ", with: "_")
                        .replacingOccurrences(of: "/", with: "_")

                    let modelSourceArg: String = {
                        if architecture.modelID.contains("/") {
                            return architecture.modelID
                        }
                        if let checkpointPath, !checkpointPath.isEmpty {
                            return checkpointPath
                        }
                        return architecture.modelID
                    }()

                    var args: [String] = [
                        "run", "python", "-m", "coreai_models.llm.export",
                        modelSourceArg,
                        "--platform", platformArg,
                    ]

                    if recipe.isUncompressedBaseline {
                        continuation.yield(.logLine("Exporting uncompressed \(recipe.computePrecision.displayName) baseline (--compression none)"))
                        args.append(contentsOf: ["--compression", "none"])
                    } else {
                        let yaml = CoreAIOptYAMLGenerator.generateYAML(
                            for: recipe,
                            numLayers: architecture.numLayers,
                            architectureName: architecture.architectureName,
                            modelID: architecture.modelID
                        )
                        let tempDir = FileManager.default.temporaryDirectory
                            .appendingPathComponent("QuantLabExports", isDirectory: true)
                        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
                        let yamlURL = tempDir.appendingPathComponent("\(sanitizedName).yaml")
                        try yaml.write(to: yamlURL, atomically: true, encoding: .utf8)
                        continuation.yield(.logLine("Wrote recipe YAML to \(yamlURL.path)"))
                        args.append(contentsOf: ["--compression-config", yamlURL.path])
                    }

                    args.append(contentsOf: [
                        "--output-dir", outputDirectory,
                        "--output-name", sanitizedName,
                        "--compute-precision", recipe.computePrecision.rawValue,
                        "--overwrite",
                    ])

                    if let maxContext = recipe.maxContextLength {
                        args.append(contentsOf: ["--max-context-length", String(maxContext)])
                    } else if recipe.targetPlatform == .iOS {
                        args.append(contentsOf: ["--max-context-length", "4096"])
                    }

                    try Task.checkCancellation()
                    continuation.yield(.stageChanged(.quantizing, progress: 0.15))
                    try await self.runStreamingExport(
                        executable: uvPath,
                        arguments: args,
                        workingDirectory: Self.coreAIModelsRepoPath,
                        continuation: continuation
                    )

                    try Task.checkCancellation()
                    let exportedDir = URL(fileURLWithPath: outputDirectory, isDirectory: true)
                        .appendingPathComponent(sanitizedName, isDirectory: true)
                    let descriptor = try await AssetDiscoveryService.shared.inspectAsset(at: exportedDir.path)

                    if runAOTCompile {
                        try Task.checkCancellation()
                        continuation.yield(.stageChanged(.compiling, progress: 0.88))
                        let bundleDir = URL(fileURLWithPath: descriptor.aimodelPath).deletingLastPathComponent().path
                        let hostArch = recipe.targetPlatform == .macOS ? AssetDiscoveryService.detectHostCoreAIArchitecture() : nil
                        let compileArgs = AssetDiscoveryService.buildCoreAIBuildCompileArguments(
                            aimodelPath: descriptor.aimodelPath,
                            platform: recipe.targetPlatform,
                            outputDirectory: bundleDir,
                            hostArchitecture: hostArch
                        )
                        continuation.yield(.logLine("Running xcrun \(compileArgs.joined(separator: " "))"))
                        let compileOut = try await AssetDiscoveryService.shared.runCoreAIBuildCompile(
                            aimodelPath: descriptor.aimodelPath,
                            platform: recipe.targetPlatform
                        )
                        if !compileOut.isEmpty {
                            continuation.yield(.logLine(compileOut))
                        }
                    }

                    try Task.checkCancellation()
                    let finalDescriptor = try await AssetDiscoveryService.shared.inspectAsset(at: exportedDir.path)
                    continuation.yield(.stageChanged(.finished, progress: 1.0))
                    continuation.yield(.completed(finalDescriptor))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { _ in
                workTask.cancel()
            }
        }
    }

    private func runStreamingExport(
        executable: String,
        arguments: [String],
        workingDirectory: String,
        continuation: AsyncThrowingStream<CompressionExportEvent, Error>.Continuation
    ) async throws {
        let processHandle = ExportProcessHandle()

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executable)
                process.arguments = arguments
                process.currentDirectoryURL = URL(fileURLWithPath: workingDirectory)

                var env = ProcessInfo.processInfo.environment
                env["PYTHONUNBUFFERED"] = "1"
                process.environment = env

                let pipe = Pipe()
                process.standardOutput = pipe
                process.standardError = pipe

                DispatchQueue.global(qos: .userInitiated).async {
                    if processHandle.register(process) || Task.isCancelled {
                        done.resume(throwing: CancellationError())
                        return
                    }

                    do {
                        try process.run()
                    } catch {
                        done.resume(throwing: error)
                        return
                    }

                    if processHandle.wasCancelled || Task.isCancelled {
                        processHandle.cancel()
                    }

                    let handle = pipe.fileHandleForReading
                    var lineBuffer = Data()
                    var recentLines: [String] = []

                    func recordLine(_ rawLine: String) {
                        let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !trimmed.isEmpty else { return }
                        recentLines.append(trimmed)
                        if recentLines.count > 10 {
                            recentLines.removeFirst(recentLines.count - 10)
                        }
                        continuation.yield(.logLine(rawLine))
                        if let phase = Self.inferPhase(from: rawLine) {
                            continuation.yield(.stageChanged(phase.0, progress: phase.1))
                        }
                    }

                    while true {
                        if processHandle.wasCancelled || Task.isCancelled {
                            processHandle.cancel()
                            break
                        }
                        let data = handle.availableData
                        if data.isEmpty { break }
                        lineBuffer.append(data)
                        while let nl = lineBuffer.firstRange(of: Data([0x0A])) {
                            let row = lineBuffer.subdata(in: 0..<nl.lowerBound)
                            lineBuffer.removeSubrange(0...nl.lowerBound)
                            if let line = String(data: row, encoding: .utf8), !line.isEmpty {
                                recordLine(line)
                            }
                        }
                    }

                    if !lineBuffer.isEmpty,
                       let trailing = String(data: lineBuffer, encoding: .utf8),
                       !trailing.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        recordLine(trailing)
                    }

                    process.waitUntilExit()
                    if processHandle.wasCancelled || Task.isCancelled {
                        done.resume(throwing: CancellationError())
                    } else if process.terminationStatus == 0 {
                        done.resume()
                    } else {
                        let detail = Self.extractMeaningfulErrorLine(from: recentLines)
                        let message = if let detail {
                            "Export exited with code \(process.terminationStatus): \(detail)"
                        } else {
                            "Export exited with code \(process.terminationStatus)"
                        }
                        done.resume(
                            throwing: NSError(
                                domain: "CompressionExportWorker",
                                code: Int(process.terminationStatus),
                                userInfo: [NSLocalizedDescriptionKey: message]
                            )
                        )
                    }
                }
            }
        } onCancel: {
            processHandle.cancel()
        }
    }

    private static func extractMeaningfulErrorLine(from lines: [String]) -> String? {
        let errorMarkers = ["error:", "exception:", "401", "403", "httperror", "oserror", "valueerror", "runtimeerror", "keyerror", "filenotfounderror"]
        if let matched = lines.reversed().first(where: { line in
            let lower = line.lowercased()
            return errorMarkers.contains(where: { lower.contains($0) })
        }) {
            return matched
        }
        return lines.last
    }

    private static func inferPhase(from line: String) -> (ExportPipelinePhase, Double)? {
        let lower = line.lowercased()
        if lower.contains("quantiz") || lower.contains("palettiz") {
            return (.quantizing, 0.28)
        }
        if lower.contains("export") || lower.contains("decompos") || lower.contains("trace") {
            return (.tracing, 0.48)
        }
        if lower.contains("lower") || lower.contains("mlir") || lower.contains("coreai") {
            return (.lowering, 0.68)
        }
        if lower.contains("saving") || lower.contains("save_asset") || lower.contains(".aimodel") {
            return (.saving, 0.80)
        }
        return nil
    }

    private static func resolveUVPath() -> String {
        for path in ["/opt/homebrew/bin/uv", "/usr/local/bin/uv", "\(NSHomeDirectory())/.local/bin/uv"] {
            if FileManager.default.fileExists(atPath: path) {
                return path
            }
        }
        return "/usr/bin/env"
    }
}
