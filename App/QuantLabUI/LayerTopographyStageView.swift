import SwiftUI

/// Tab 1: 120fps Metal weight sensitivity & outlier topography with click/brush bit-width painting.
public struct LayerTopographyStageView: View {
    @Bindable public var document: QuantLabDocument
    @Bindable public var session: QuantLabSessionViewModel

    @Environment(\.undoManager) private var undoManager
    @State private var hoveredCell: (layer: Int, role: TransformerModuleRole)?

    public init(document: QuantLabDocument, session: QuantLabSessionViewModel) {
        self.document = document
        self.session = session
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            controlsBar

            if let error = session.inspectionError {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
            }

            topographyMatrixCard

            summaryStrip
        }
        .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
    }

    private var controlsBar: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                inspectControl
                Divider().frame(height: 18)
                brushControls
                Spacer(minLength: 8)
                protectionButtons
            }

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    inspectControl
                    Spacer(minLength: 4)
                    protectionButtons
                }
                HStack(spacing: 8) {
                    brushControls
                    Spacer()
                }
            }
        }
    }

    @ViewBuilder
    private var inspectControl: some View {
        if session.isInspectingWeights {
            HStack(spacing: 8) {
                ProgressView(
                    value: Double(session.inspectionCompleted),
                    total: Double(max(1, session.inspectionTotal))
                )
                .frame(width: 110)
                Text("\(session.inspectionCompleted)/\(session.inspectionTotal) · L\(session.inspectionCurrentLayer)")
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .fixedSize()
                Button("Stop") {
                    session.cancelWeightInspection()
                }
                .controlSize(.small)
                .fixedSize()
            }
        } else {
            Button("Inspect Weights", systemImage: "waveform.and.magnifyingglass") {
                session.runWeightInspection()
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .fixedSize()
        }
    }

    @ViewBuilder
    private var brushControls: some View {
        Toggle("Brush Paint", systemImage: "paintbrush.pointed", isOn: $session.brushEnabled)
            .toggleStyle(.button)
            .controlSize(.small)
            .fixedSize()

        Picker("Brush Format", selection: $session.brushFormat) {
            ForEach(QuantizationBitFormat.commonChoices) { fmt in
                Text(fmt.displayName).tag(fmt)
            }
        }
        .labelsHidden()
        .frame(width: 150)
        .controlSize(.small)
        .disabled(!session.brushEnabled)
    }

    @ViewBuilder
    private var protectionButtons: some View {
        Button("Protect κ ≥ 3", systemImage: "shield.lefthalf.filled") {
            session.protectHighKurtosisLayers(threshold: 3.0)
        }
        .controlSize(.small)
        .fixedSize()
        .disabled(document.weightReport == nil)
        .help("Pin transformer modules with excess kurtosis ≥ 3.0 to INT8")

        Button("Reset Overrides", systemImage: "arrow.uturn.backward") {
            session.resetAllLayerOverrides()
        }
        .controlSize(.small)
        .fixedSize()
        .disabled(document.recipe.layerSpecs.isEmpty)
    }

    private var topographyMatrixCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .top, spacing: 12) {
                    matrixHeaderText
                    Spacer(minLength: 8)
                    legendBar
                }

                VStack(alignment: .leading, spacing: 6) {
                    matrixHeaderText
                    legendBar
                }
            }

            cellReadoutStrip

            HStack(alignment: .center, spacing: 8) {
                // Y-axis projection labels
                VStack(spacing: 0) {
                    ForEach(TransformerModuleRole.allCases) { role in
                        Text(role.shortLabel)
                            .font(.caption2.monospaced())
                            .foregroundStyle(session.selectedRole == role ? .primary : .secondary)
                            .frame(maxHeight: .infinity)
                    }
                }
                .frame(width: 36)

                WeightTopographyMetalView(
                    architecture: document.architecture,
                    recipe: document.recipe,
                    weightReport: document.weightReport,
                    selectedLayer: $session.selectedLayer,
                    selectedRole: $session.selectedRole,
                    onBrushCell: { layer, role in
                        if session.brushEnabled {
                            document.setLayerFormat(
                                session.brushFormat,
                                forLayer: layer,
                                role: role,
                                undoManager: undoManager
                            )
                        }
                    },
                    onHoverCell: { cell in
                        hoveredCell = cell
                    }
                )
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(Color.primary.opacity(0.12), lineWidth: 1)
                )
            }
            .frame(minHeight: 310, maxHeight: .infinity)

            // X-axis layer index markers
            HStack(spacing: 0) {
                Spacer().frame(width: 44)
                let last = max(0, document.architecture.numLayers - 1)
                let ticks = [0, last / 4, last / 2, (3 * last) / 4, last]
                ForEach(Array(ticks.enumerated()), id: \.offset) { idx, layerNum in
                    if idx > 0 { Spacer() }
                    Text("L\(layerNum)")
                        .font(.caption2)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(14)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }

    private var matrixHeaderText: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("\(document.architecture.architectureName) · \(document.architecture.numLayers) Layers × 7 Projections")
                .font(.subheadline.weight(.semibold))
                .lineLimit(2)
            Text(
                document.weightReport == nil
                ? "Showing recipe precision baseline. Click Inspect Weights to scan real safetensors kurtosis & 4-bit MSE."
                : "Click any cell to inspect histogram; enable Brush Paint to drag-assign bit-widths across layers."
            )
            .font(.caption)
            .foregroundStyle(.secondary)
            .lineLimit(2)
        }
        .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
    }

    private var legendBar: some View {
        HStack(spacing: 8) {
            Text("Low Risk")
                .font(.caption2)
                .foregroundStyle(.secondary)
            LinearGradient(
                colors: [
                    Color(red: 0.14, green: 0.24, blue: 0.34),
                    Color(red: 0.17, green: 0.46, blue: 0.54),
                    Color(red: 0.80, green: 0.52, blue: 0.16),
                    Color(red: 0.94, green: 0.72, blue: 0.20),
                ],
                startPoint: .leading,
                endPoint: .trailing
            )
            .frame(width: 84, height: 8)
            .clipShape(Capsule())
            Text("High Kurtosis")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .fixedSize()
    }

    private var cellReadoutStrip: some View {
        let activeLayer = hoveredCell?.layer ?? session.selectedLayer
        let activeRole = hoveredCell?.role ?? session.selectedRole
        let isHovering = (hoveredCell != nil)
        let format = document.recipe.format(forLayer: activeLayer, role: activeRole)
        let stats = document.weightReport?.stats(layer: activeLayer, role: activeRole)

        return HStack(spacing: 10) {
            Text(isHovering ? "Hover" : "Selected")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(isHovering ? .orange : .secondary)
                .textCase(.uppercase)

            Text("L\(activeLayer) · \(activeRole.shortLabel)")
                .font(.caption.weight(.semibold))
                .monospacedDigit()

            Text(format.displayName)
                .font(.caption)
                .foregroundStyle(.secondary)

            if let stats {
                Text(String(format: "κ %.2f", stats.excessKurtosis))
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(stats.excessKurtosis > 3.0 ? .orange : .secondary)
                Text(String(format: "Sens %.2f", stats.sensitivityScore))
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }

            Spacer()
        }
        .padding(.horizontal, 10)
        .frame(height: 24)
        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
    }

    private var summaryStrip: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                hotspotChips
                Spacer(minLength: 8)
                overrideCountLabel
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    hotspotChips
                }
                overrideCountLabel
            }
        }
    }

    @ViewBuilder
    private var hotspotChips: some View {
        if let report = document.weightReport {
            let hotspots = report.modules
                .sorted { $0.excessKurtosis > $1.excessKurtosis }
                .prefix(3)
            Text("Top Hotspots:")
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
                .fixedSize()
            ForEach(Array(hotspots)) { item in
                let isSelected = (session.selectedLayer == item.layerIndex && session.selectedRole == item.role)
                Button {
                    session.selectedLayer = item.layerIndex
                    session.selectedRole = item.role
                } label: {
                    HStack(spacing: 4) {
                        Text("L\(item.layerIndex)·\(item.role.shortLabel)")
                            .font(.caption.weight(.semibold))
                            .monospacedDigit()
                        Text(String(format: "κ %.1f", item.excessKurtosis))
                            .font(.caption)
                            .monospacedDigit()
                            .foregroundStyle(.orange)
                    }
                    .fixedSize()
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(
                        Capsule()
                            .fill(isSelected ? Color.accentColor.opacity(0.18) : Color.primary.opacity(0.05))
                    )
                    .overlay(
                        Capsule()
                            .strokeBorder(isSelected ? Color.accentColor.opacity(0.75) : Color.primary.opacity(0.08), lineWidth: 1)
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("Inspect Layer \(item.layerIndex) \(item.role.shortLabel)")
            }
        } else {
            Text("No safetensors scan stored in document yet.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2)
        }
    }

    private var overrideCountLabel: some View {
        Text("\(document.recipe.layerSpecs.count) layer overrides")
            .font(.caption)
            .monospacedDigit()
            .foregroundStyle(.secondary)
            .fixedSize()
    }
}
