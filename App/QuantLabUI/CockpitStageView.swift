import SwiftUI

/// Center cockpit stage with numeric telemetry header, Liquid Glass tab switcher, and active analysis canvas.
public struct CockpitStageView: View {
    @Bindable public var document: QuantLabDocument
    @Bindable public var session: QuantLabSessionViewModel

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var tabNamespace

    public init(document: QuantLabDocument, session: QuantLabSessionViewModel) {
        self.document = document
        self.session = session
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            headerBar

            Group {
                switch session.selectedTab {
                case .topography:
                    LayerTopographyStageView(document: document, session: session)
                case .logitDiff:
                    ScrollView {
                        LogitDiffArenaView(document: document, session: session)
                    }
                case .pareto:
                    ScrollView {
                        ParetoFrontierView(document: document, session: session)
                    }
                }
            }
            .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(16)
        .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
    }

    private var headerBar: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) {
                stageSwitcher
                Spacer(minLength: 8)
                metricsRow
            }

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    stageSwitcher
                    Spacer(minLength: 4)
                    budgetPill
                }
                HStack(spacing: 8) {
                    metricPillsOnly
                    Spacer()
                }
            }
        }
    }

    @ViewBuilder
    private var metricsRow: some View {
        HStack(spacing: 8) {
            metricPillsOnly
            budgetPill
        }
    }

    @ViewBuilder
    private var metricPillsOnly: some View {
        let estimate = document.memoryEstimate
        metricPill(
            label: "Effective BPW",
            value: String(format: "%.2f", estimate.effectiveBitsPerWeight)
        )
        metricPill(
            label: "Est. Weights",
            value: String(format: "%.2f GB", estimate.estimatedWeightGB)
        )
        metricPill(
            label: "vs FP16",
            value: String(format: "%.2f×", estimate.compressionRatioVsFP16)
        )
    }

    private var budgetPill: some View {
        let estimate = document.memoryEstimate
        return HStack(spacing: 5) {
            Circle()
                .fill(estimate.fitsBudget ? Color.teal : Color.orange)
                .frame(width: 7, height: 7)
            Text(estimate.fitsBudget ? "Fits \(estimate.memoryBudgetGB) GB" : "Over \(estimate.memoryBudgetGB) GB")
                .font(.caption.weight(.medium))
                .fixedSize()
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.primary.opacity(0.05), in: Capsule())
    }

    private var stageSwitcher: some View {
        GlassEffectContainer(spacing: 6) {
            HStack(spacing: 4) {
                ForEach(CockpitStageTab.allCases) { tab in
                    let isSelected = (session.selectedTab == tab)
                    Button {
                        if reduceMotion {
                            session.selectedTab = tab
                        } else {
                            withAnimation(.snappy(duration: 0.24)) {
                                session.selectedTab = tab
                            }
                        }
                    } label: {
                        Label(tab.title, systemImage: tab.systemImage)
                            .font(.subheadline.weight(isSelected ? .semibold : .regular))
                            .lineLimit(1)
                            .fixedSize()
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(isSelected ? .primary : .secondary)
                    .glassEffect(
                        isSelected ? .regular.tint(Color.accentColor.opacity(0.22)).interactive() : .regular.interactive(),
                        in: Capsule()
                    )
                    .glassEffectID(tab.rawValue, in: tabNamespace)
                }
            }
        }
    }

    private func metricPill(label: String, value: String) -> some View {
        VStack(alignment: .trailing, spacing: 1) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            Text(value)
                .font(.subheadline.weight(.semibold))
                .monospacedDigit()
                .fixedSize()
                .contentTransition(.numericText())
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 4)
        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}
