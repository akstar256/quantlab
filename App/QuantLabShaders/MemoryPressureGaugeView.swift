import SwiftUI

/// Unified Memory Pressure gauge powered by SwiftUI `ShaderLibrary.memoryPressureCaustic`.
public struct MemoryPressureGaugeView: View {
    public var estimate: RecipeMemoryEstimate
    public var liveMemory: UnifiedMemorySnapshot

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var startDate = Date()

    public init(estimate: RecipeMemoryEstimate, liveMemory: UnifiedMemorySnapshot) {
        self.estimate = estimate
        self.liveMemory = liveMemory
    }

    public var body: some View {
        let budgetBytes = max(1, liveMemory.totalSystemBytes)
        let weightFraction = min(1.0, Double(estimate.estimatedWeightBytes) / Double(budgetBytes))
        let kvFraction = min(1.0 - weightFraction, Double(estimate.estimatedKVCacheBytes) / Double(budgetBytes))
        let liveBytes = max(liveMemory.processFootprintBytes, liveMemory.wiredMemoryBytes)
        let liveFraction = min(1.0, Double(liveBytes) / Double(budgetBytes))
        let totalFraction = max(liveFraction, weightFraction + kvFraction)

        VStack(alignment: .leading, spacing: 6) {
            VStack(alignment: .leading, spacing: 2) {
                Label("Unified Memory Budget", systemImage: "memorychip")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                Text(
                    String(
                        format: "%.2f GB est · %.1f GB wired / %.0f GB",
                        estimate.estimatedTotalRuntimeGB,
                        liveMemory.wiredMemoryGB,
                        liveMemory.totalSystemGB
                    )
                )
                .font(.caption2)
                .monospacedDigit()
                .foregroundStyle(.secondary)
                .contentTransition(.numericText())
            }

            TimelineView(.animation(minimumInterval: reduceMotion ? 1.0 : 1.0 / 60.0, paused: reduceMotion)) { context in
                let elapsed = Float(context.date.timeIntervalSince(startDate))
                let reduceMotionFlag: Float = reduceMotion ? 1.0 : 0.0
                GeometryReader { proxy in
                    let width = proxy.size.width
                    ZStack(alignment: .leading) {
                        Capsule()
                            .fill(Color.primary.opacity(0.08))

                        HStack(spacing: 1) {
                            Capsule()
                                .fill(Color(red: 0.17, green: 0.46, blue: 0.54))
                                .frame(width: max(4, width * weightFraction))

                            if kvFraction > 0.002 {
                                Rectangle()
                                    .fill(Color(red: 0.80, green: 0.52, blue: 0.16))
                                    .frame(width: max(2, width * kvFraction))
                            }
                        }
                        .clipShape(Capsule())
                        .visualEffect { content, geo in
                            content.colorEffect(
                                ShaderLibrary.memoryPressureCaustic(
                                    .float2(geo.size),
                                    .float(Float(totalFraction)),
                                    .float(elapsed),
                                    .float(reduceMotionFlag)
                                )
                            )
                        }

                        // Live Metal/process footprint tick mark
                        if liveFraction > 0.005 {
                            Rectangle()
                                .fill(.primary.opacity(0.8))
                                .frame(width: 2, height: 12)
                                .offset(x: max(0, min(width - 2, width * liveFraction)))
                        }
                    }
                }
                .frame(height: 10)
            }
        }
        .help(
            String(
                format: "Estimated runtime: %.2f GB · App footprint: %.2f GB · Wired (GPU/kernel): %.1f GB · System used: %.1f / %.0f GB",
                estimate.estimatedTotalRuntimeGB,
                liveMemory.processFootprintGB,
                liveMemory.wiredMemoryGB,
                liveMemory.systemUsedGB,
                liveMemory.totalSystemGB
            )
        )
        .accessibilityElement(children: .combine)
    }
}
