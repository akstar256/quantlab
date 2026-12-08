import Darwin
import Foundation

/// Snapshot of current Apple Silicon unified memory usage for this process and host.
public struct UnifiedMemorySnapshot: Codable, Sendable, Equatable {
    public var processFootprintBytes: Int64
    public var availableBudgetBytes: Int64
    public var totalSystemBytes: Int64

    public var processFootprintMB: Double {
        Double(processFootprintBytes) / 1_048_576.0
    }

    public var processFootprintGB: Double {
        Double(processFootprintBytes) / 1_073_741_824.0
    }

    public var totalSystemGB: Double {
        Double(totalSystemBytes) / 1_073_741_824.0
    }

    public var utilizationFraction: Double {
        guard totalSystemBytes > 0 else { return 0 }
        return min(1.0, Double(processFootprintBytes) / Double(totalSystemBytes))
    }
}

/// Reads Mach `task_vm_info` (`phys_footprint`) and `os_proc_available_memory` directly.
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
        let available = querySystemAvailableBytes() ?? max(0, total - footprint)

        return UnifiedMemorySnapshot(
            processFootprintBytes: footprint,
            availableBudgetBytes: available,
            totalSystemBytes: total
        )
    }

    private static func querySystemAvailableBytes() -> Int64? {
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
        let reclaimablePages = Int64(vmStats.free_count) + Int64(vmStats.inactive_count) + Int64(vmStats.purgeable_count)
        return reclaimablePages * Int64(pageSize)
    }
}
