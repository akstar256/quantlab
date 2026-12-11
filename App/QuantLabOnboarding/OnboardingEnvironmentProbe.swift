import Foundation

/// Snapshot of local Apple Silicon hardware and Core AI toolchain availability.
public struct OnboardingEnvironmentSnapshot: Sendable, Equatable {
    public var chipName: String
    public var unifiedMemoryGB: Double
    public var coreAIBuildAvailable: Bool
    public var coreAIBuildPath: String?
    public var exportsDirectoryPath: String
    public var baselineBundleAvailable: Bool
    public var candidateBundleAvailable: Bool
    public var discoveredExportCount: Int
    public var discoveredBundleNames: [String]
    public var coreAIOptRepoAvailable: Bool
    public var uvBinaryAvailable: Bool

    public init(
        chipName: String,
        unifiedMemoryGB: Double,
        coreAIBuildAvailable: Bool,
        coreAIBuildPath: String?,
        exportsDirectoryPath: String,
        baselineBundleAvailable: Bool,
        candidateBundleAvailable: Bool,
        discoveredExportCount: Int,
        discoveredBundleNames: [String] = [],
        coreAIOptRepoAvailable: Bool,
        uvBinaryAvailable: Bool
    ) {
        self.chipName = chipName
        self.unifiedMemoryGB = unifiedMemoryGB
        self.coreAIBuildAvailable = coreAIBuildAvailable
        self.coreAIBuildPath = coreAIBuildPath
        self.exportsDirectoryPath = exportsDirectoryPath
        self.baselineBundleAvailable = baselineBundleAvailable
        self.candidateBundleAvailable = candidateBundleAvailable
        self.discoveredExportCount = discoveredExportCount
        self.discoveredBundleNames = discoveredBundleNames
        self.coreAIOptRepoAvailable = coreAIOptRepoAvailable
        self.uvBinaryAvailable = uvBinaryAvailable
    }

    public var formattedMemorySummary: String {
        String(format: "%.0f GB Unified", unifiedMemoryGB)
    }

    public var bothStarterBundlesAvailable: Bool {
        baselineBundleAvailable && candidateBundleAvailable
    }

    public var pythonExportReady: Bool {
        coreAIOptRepoAvailable && uvBinaryAvailable
    }

    public var isFullyReady: Bool {
        coreAIBuildAvailable && bothStarterBundlesAvailable && pythonExportReady
    }
}

/// Performs non-blocking background detection of Apple Silicon, `coreai-build`, `.aimodel` exports, and `coreai-opt`.
public actor OnboardingEnvironmentProbe {
    public static let shared = OnboardingEnvironmentProbe()

    public init() {}

    public func probe(
        exportsDirectory: String = QuantLabDocument.defaultExportsDirectory,
        baselinePath: String = QuantLabDocument.defaultFP16ExportPath,
        candidatePath: String = QuantLabDocument.default4BitExportPath,
        repoPath: String = CompressionExportWorker.coreAIModelsRepoPath
    ) async -> OnboardingEnvironmentSnapshot {
        let chipName = Self.detectChipBrand()
        let memoryGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
        let coreAIBuildPath = Self.findCoreAIBuildPath()

        let fm = FileManager.default
        let baselineExists = Self.containsAIModelBundle(atPath: baselinePath, fileManager: fm)
        let candidateExists = Self.containsAIModelBundle(atPath: candidatePath, fileManager: fm)
        let discoveredNames = Self.discoverAIModelBundleNames(inDirectory: exportsDirectory, fileManager: fm)
        let exportCount = discoveredNames.count
        let repoExists = fm.fileExists(atPath: repoPath)
        let uvExists = Self.findUVBinary(fileManager: fm) != nil

        return OnboardingEnvironmentSnapshot(
            chipName: chipName,
            unifiedMemoryGB: memoryGB,
            coreAIBuildAvailable: coreAIBuildPath != nil,
            coreAIBuildPath: coreAIBuildPath,
            exportsDirectoryPath: exportsDirectory,
            baselineBundleAvailable: baselineExists,
            candidateBundleAvailable: candidateExists,
            discoveredExportCount: exportCount,
            discoveredBundleNames: discoveredNames,
            coreAIOptRepoAvailable: repoExists,
            uvBinaryAvailable: uvExists
        )
    }

    nonisolated static func detectChipBrand() -> String {
        var size: Int = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        if size > 1 {
            var buffer = [UInt8](repeating: 0, count: size)
            if sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0) == 0 {
                let utf8Bytes = buffer.prefix { $0 != 0 }
                let brand = String(decoding: utf8Bytes, as: UTF8.self)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !brand.isEmpty {
                    return brand
                }
            }
        }
        return "Apple Silicon"
    }

    nonisolated static func findCoreAIBuildPath() -> String? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        process.arguments = ["--find", "coreai-build"]

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()

        do {
            try process.run()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else {
                return nil
            }
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            let path = String(data: data, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return (path?.isEmpty == false) ? path : nil
        } catch {
            return nil
        }
    }

    nonisolated static func findUVBinary(fileManager: FileManager = .default) -> String? {
        let candidates = [
            "/opt/homebrew/bin/uv",
            "/usr/local/bin/uv",
            (NSHomeDirectory() as NSString).appendingPathComponent(".local/bin/uv")
        ]
        return candidates.first { fileManager.isExecutableFile(atPath: $0) }
    }

    nonisolated static func containsAIModelBundle(atPath path: String, fileManager: FileManager = .default) -> Bool {
        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        if path.hasSuffix(".aimodel") {
            return true
        }
        guard let children = try? fileManager.contentsOfDirectory(atPath: path) else {
            return false
        }
        return children.contains { $0.hasSuffix(".aimodel") }
    }

    nonisolated static func discoverAIModelBundleNames(inDirectory directory: String, fileManager: FileManager = .default) -> [String] {
        guard let children = try? fileManager.contentsOfDirectory(atPath: directory) else {
            return []
        }
        var names: [String] = []
        for child in children.sorted() where !child.hasPrefix(".") {
            let full = (directory as NSString).appendingPathComponent(child)
            if containsAIModelBundle(atPath: full, fileManager: fileManager) {
                names.append(child)
            }
        }
        return names
    }

    nonisolated static func countAIModelBundles(inDirectory directory: String, fileManager: FileManager = .default) -> Int {
        discoverAIModelBundleNames(inDirectory: directory, fileManager: fileManager).count
    }
}
