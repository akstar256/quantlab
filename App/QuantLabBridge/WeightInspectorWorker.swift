import Foundation

/// Events streamed by `WeightInspectorWorker` while scanning safetensors.
public enum WeightInspectionEvent: Sendable {
    case progress(completed: Int, total: Int, layer: Int)
    case completed(WeightInspectionReport)
}

/// Runs `inspect_weights.py` in `QuantLabEnv` to extract per-layer histograms, kurtosis, and 4-bit MSE.
public actor WeightInspectorWorker {
    public static let pythonExecutablePath = (NSHomeDirectory() as NSString)
        .appendingPathComponent("QuantLabEnv/.venv/bin/python")

    public init() {}

    public func inspectCheckpoint(
        at checkpointPath: String,
        modelID: String = "Qwen/Qwen3-0.6B"
    ) -> AsyncThrowingStream<WeightInspectionEvent, Error> {
        AsyncThrowingStream { continuation in
            let process = Process()
            let scriptURL = Self.resolveScriptURL()

            guard let scriptURL, FileManager.default.fileExists(atPath: scriptURL.path) else {
                continuation.finish(
                    throwing: NSError(
                        domain: "WeightInspectorWorker",
                        code: 1,
                        userInfo: [NSLocalizedDescriptionKey: "Could not locate bundled inspect_weights.py script."]
                    )
                )
                return
            }

            guard FileManager.default.fileExists(atPath: Self.pythonExecutablePath) else {
                continuation.finish(
                    throwing: NSError(
                        domain: "WeightInspectorWorker",
                        code: 2,
                        userInfo: [NSLocalizedDescriptionKey: "Python environment not found at \(Self.pythonExecutablePath)"]
                    )
                )
                return
            }

            process.executableURL = URL(fileURLWithPath: Self.pythonExecutablePath)
            process.arguments = [
                scriptURL.path,
                "--checkpoint", checkpointPath,
                "--model-id", modelID,
            ]

            let stdoutPipe = Pipe()
            let stderrPipe = Pipe()
            process.standardOutput = stdoutPipe
            process.standardError = stderrPipe

            continuation.onTermination = { _ in
                if process.isRunning {
                    process.terminate()
                }
            }

            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    try process.run()
                } catch {
                    continuation.finish(throwing: error)
                    return
                }

                let handle = stdoutPipe.fileHandleForReading
                var buffer = Data()
                var emittedReport = false
                var decodeFailureMessage: String?
                let decoder = JSONDecoder()
                decoder.dateDecodingStrategy = .iso8601

                func processLine(_ lineData: Data) {
                    guard !lineData.isEmpty else { return }
                    do {
                        let envelope = try decoder.decode(InspectorLineEnvelope.self, from: lineData)
                        if envelope.type == "progress",
                           let completed = envelope.completed,
                           let total = envelope.total,
                           let layer = envelope.layer {
                            continuation.yield(.progress(completed: completed, total: total, layer: layer))
                        } else if envelope.type == "report", let report = envelope.report {
                            emittedReport = true
                            continuation.yield(.completed(report))
                        }
                    } catch {
                        decodeFailureMessage = "JSON decode error: \(error)"
                    }
                }

                while true {
                    let chunk = handle.availableData
                    if chunk.isEmpty { break }
                    buffer.append(chunk)

                    while let newlineRange = buffer.firstRange(of: Data([0x0A])) {
                        let lineData = buffer.subdata(in: 0..<newlineRange.lowerBound)
                        buffer.removeSubrange(0...newlineRange.lowerBound)
                        processLine(lineData)
                    }
                }
                if !buffer.isEmpty {
                    processLine(buffer)
                }

                process.waitUntilExit()
                if process.terminationStatus == 0 && emittedReport {
                    continuation.finish()
                } else {
                    let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
                    let errText = String(data: errData, encoding: .utf8) ?? ""
                    let message = decodeFailureMessage ?? (errText.isEmpty ? "Inspection exited with status \(process.terminationStatus)" : errText)
                    continuation.finish(
                        throwing: NSError(
                            domain: "WeightInspectorWorker",
                            code: Int(process.terminationStatus),
                            userInfo: [NSLocalizedDescriptionKey: message]
                        )
                    )
                }
            }
        }
    }

    private static func resolveScriptURL() -> URL? {
        if let bundled = Bundle.main.url(forResource: "inspect_weights", withExtension: "py") {
            return bundled
        }
        // Fallback for unit tests running from source checkout
        let projectRelative = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // QuantLabBridge
            .deletingLastPathComponent() // App
            .appendingPathComponent("Resources/inspect_weights.py")
        if FileManager.default.fileExists(atPath: projectRelative.path) {
            return projectRelative
        }
        return nil
    }
}

private struct InspectorLineEnvelope: Decodable {
    var type: String
    var completed: Int?
    var total: Int?
    var layer: Int?
    var report: WeightInspectionReport?
}
