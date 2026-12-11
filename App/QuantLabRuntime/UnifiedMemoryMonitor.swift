import Darwin
import Foundation

/// Snapshot of current Apple Silicon unified memory usage for this process and host.
public struct UnifiedMemorySnapshot: Codable, Sendable, Equatable {
    public var processFootprintBytes: Int64
    public var availableBudgetBytes: Int64
    public var totalSystemBytes: Int64
    public var wiredMemoryBytes: Int64
    public var systemUsedBytes: Int64

    public init(
        processFootprintBytes: Int64,
        availableBudgetBytes: Int64,
        totalSystemBytes: Int64,
        wiredMemoryBytes: Int64 = 0,
        systemUsedBytes: Int64 = 0
    ) {
        self.processFootprintBytes = processFootprintBytes
        self.availableBudgetBytes = availableBudgetBytes
        self.totalSystemBytes = totalSystemBytes
        self.wiredMemoryBytes = wiredMemoryBytes
        self.systemUsedBytes = systemUsedBytes
    }

    private enum CodingKeys: String, CodingKey {
        case processFootprintBytes
        case availableBudgetBytes
        case totalSystemBytes
        case wiredMemoryBytes
        case systemUsedBytes
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.processFootprintBytes = try container.decode(Int64.self, forKey: .processFootprintBytes)
        self.availableBudgetBytes = try container.decode(Int64.self, forKey: .availableBudgetBytes)
        self.totalSystemBytes = try container.decode(Int64.self, forKey: .totalSystemBytes)
        self.wiredMemoryBytes = try container.decodeIfPresent(Int64.self, forKey: .wiredMemoryBytes) ?? 0
        self.systemUsedBytes = try container.decodeIfPresent(Int64.self, forKey: .systemUsedBytes) ?? 0
    }

    public var processFootprintMB: Double {
        Double(processFootprintBytes) / 1_048_576.0
    }

    public var processFootprintGB: Double {
        Double(processFootprintBytes) / 1_073_741_824.0
    }

    public var wiredMemoryGB: Double {
        Double(wiredMemoryBytes) / 1_073_741_824.0
    }

    public var systemUsedGB: Double {
        Double(systemUsedBytes) / 1_073_741_824.0
    }

    public var totalSystemGB: Double {
        Double(totalSystemBytes) / 1_073_741_824.0
    }

    public var utilizationFraction: Double {
        guard totalSystemBytes > 0 else { return 0 }
        return min(1.0, Double(processFootprintBytes) / Double(totalSystemBytes))
    }

    public var wiredUtilizationFraction: Double {
        guard totalSystemBytes > 0 else { return 0 }
        return min(1.0, Double(wiredMemoryBytes) / Double(totalSystemBytes))
    }

    public var systemUtilizationFraction: Double {
        guard totalSystemBytes > 0 else { return 0 }
        return min(1.0, Double(systemUsedBytes) / Double(totalSystemBytes))
    }
}

/// Reads Mach `task_vm_info` (`phys_footprint`) and `host_statistics64` (`HOST_VM_INFO64`) directly.
public enum UnifiedMemoryMonitor {
    public static func currentSnapshot() -> UnifiedMemorySnapshot {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPointer in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPointer, &count)
            }
        }

        let footprint: Int64 = (result == KERN_SUCCESS) ? Int64(info.phys_footprint) : 0
        let total = Int64(ProcessInfo.processInfo.physicalMemory)
        let vmStats = queryHostVMStats()

        return UnifiedMemorySnapshot(
            processFootprintBytes: footprint,
            availableBudgetBytes: vmStats?.availableBytes ?? max(0, total - footprint),
            totalSystemBytes: total,
            wiredMemoryBytes: vmStats?.wiredBytes ?? 0,
            systemUsedBytes: vmStats?.systemUsedBytes ?? footprint
        )
    }

    private struct HostVMStats {
        var availableBytes: Int64
        var wiredBytes: Int64
        var systemUsedBytes: Int64
    }

    private static func queryHostVMStats() -> HostVMStats? {
        var vmStats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let hostResult = withUnsafeMutablePointer(to: &vmStats) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPointer in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, intPointer, &count)
            }
        }
        guard hostResult == KERN_SUCCESS else { return nil }
        var pageSize: vm_size_t = 16384
        host_page_size(mach_host_self(), &pageSize)
        let pageBytes = Int64(pageSize)
        let reclaimablePages = Int64(vmStats.free_count) + Int64(vmStats.inactive_count) + Int64(vmStats.purgeable_count)
        let wiredPages = Int64(vmStats.wire_count)
        let usedPages = Int64(vmStats.active_count) + wiredPages + Int64(vmStats.compressor_page_count)
        return HostVMStats(
            availableBytes: reclaimablePages * pageBytes,
            wiredBytes: wiredPages * pageBytes,
            systemUsedBytes: usedPages * pageBytes
        )
    }
}
