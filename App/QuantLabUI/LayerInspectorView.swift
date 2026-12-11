import AppKit
import Charts
import SwiftUI

/// Right inspector: per-layer weight histogram, bit-width override, live `coreai-opt` YAML, and `.aimodel` export.
public struct LayerInspectorView: View {
    @Bindable public var document: QuantLabDocument
    @Bindable public var session: QuantLabSessionViewModel

    @Environment(\.undoManager) private var undoManager
    @State private var copiedYAML = false
    @State private var showingExportInfo = false

    public init(document: QuantLabDocument, session: QuantLabSessionViewModel) {
        self.document = document
        self.session = session
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                selectedModuleSection
                Divider()
                weightHistogramSection
                Divider()
                yamlAndExportSection
            }
            .padding(14)
        }
    }

    // MARK: - Selected Layer & Module

    private var selectedModuleSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Layer Inspector")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .textCase(.uppercase)
                Spacer()
                Text("L\(session.selectedLayer) · \(session.selectedRole.shortLabel)")
                    .font(.caption.weight(.semibold))
                    .monospacedDigit()
            }

            HStack(spacing: 8) {
                Stepper(
                    "Layer \(session.selectedLayer)",
                    value: $session.selectedLayer,
                    in: 0...max(0, document.architecture.numLayers - 1)
                )
                .font(.caption)
                .monospacedDigit()

                Picker("Role", selection: $session.selectedRole) {
                    ForEach(TransformerModuleRole.allCases) { role in
                        Text(role.shortLabel).tag(role)
                    }
                }
                .labelsHidden()
                .frame(width: 82)
            }

            if document.recipe.targetPlatform == .macOS,
               session.selectedRole == .qProj || session.selectedRole == .kProj || session.selectedRole == .vProj {
                Text("macOS fuses Q/K/V into `self_attn.qkv_proj` (highest precision wins).")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Module Format")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("Module Format", selection: Binding(
                    get: { session.selectedModuleFormat },
                    set: { newFormat in
                        document.setLayerFormat(
                            newFormat,
                            forLayer: session.selectedLayer,
                            role: session.selectedRole,
                            undoManager: undoManager
                        )
                    }
                )) {
                    ForEach(QuantizationBitFormat.commonChoices) { fmt in
                        Text(fmt.displayName).tag(fmt)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            Button("Apply to All L\(session.selectedLayer) Projections") {
                document.setLayerFormat(
                    session.selectedModuleFormat,
                    forLayer: session.selectedLayer,
                    role: nil,
                    undoManager: undoManager
                )
            }
            .controlSize(.small)
        }
    }

    // MARK: - Weight Histogram & Stats

    private var weightHistogramSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Weight Distribution")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)

            if let stats = session.selectedModuleStats {
                let bins = Array(stats.histogramBins.enumerated())
                Chart(bins, id: \.offset) { idx, density in
                    BarMark(
                        x: .value("Bin", idx),
                        y: .value("Density", density)
                    )
                    .foregroundStyle(
                        stats.excessKurtosis >= 3.0
                        ? Color(red: 0.85, green: 0.52, blue: 0.16)
                        : Color(red: 0.17, green: 0.54, blue: 0.58)
                    )
                }
                .chartXAxis(.hidden)
                .chartYAxis(.hidden)
                .frame(height: 88)
                .padding(8)
                .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8))

                HStack {
                    Text(String(format: "%.3f", stats.histogramMin))
                    Spacer()
                    Text(stats.shape.map(String.init).joined(separator: " × "))
                        .font(.caption2.monospaced())
                    Spacer()
                    Text(String(format: "%.3f", stats.histogramMax))
                }
                .font(.caption2)
                .monospacedDigit()
                .foregroundStyle(.secondary)

                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                    statCell("Excess Kurtosis", String(format: "%.2f", stats.excessKurtosis), highlight: stats.excessKurtosis >= 3.0)
                    statCell("3σ Outliers", String(format: "%.2f%%", stats.outlierFraction3Sigma * 100), highlight: stats.outlierFraction3Sigma > 0.01)
                    statCell("4-bit MSE", String(format: "%.2e", stats.quantizationMSE4Bit))
                    statCell("Sensitivity", String(format: "%.3f", stats.sensitivityScore))
                }
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Inspect safetensors weights to view real kurtosis, 3σ outlier density, and 64-bin distributions.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("Inspect Checkpoint Weights", systemImage: "waveform.and.magnifyingglass") {
                        session.runWeightInspection()
                    }
                    .controlSize(.small)
                    .disabled(session.isInspectingWeights)
                }
            }
        }
    }

    private func statCell(_ title: String, _ value: String, highlight: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.weight(.semibold))
                .monospacedDigit()
                .foregroundStyle(highlight ? .orange : .primary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(7)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 7))
    }

    // MARK: - Live YAML & Export

    private var yamlAndExportSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("coreai-opt YAML Config")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .textCase(.uppercase)
                Spacer()
                Button(copiedYAML ? "Copied" : "Copy YAML", systemImage: copiedYAML ? "checkmark" : "doc.on.doc") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(document.generatedYAML, forType: .string)
                    copiedYAML = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copiedYAML = false
                    }
                }
                .controlSize(.mini)
                .fixedSize()
            }

            ScrollView {
                Text(document.generatedYAML)
                    .font(.system(size: 11, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
            }
            .frame(height: 170)
            .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
            )

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 5) {
                    Text("Export .aimodel")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .textCase(.uppercase)
                    Button("Model & Export Compatibility", systemImage: "info.circle") {
                        showingExportInfo.toggle()
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .controlSize(.mini)
                    .foregroundStyle(.secondary)
                    .help("View model compatibility and export pre-flight checks")
                    .popover(isPresented: $showingExportInfo, arrowEdge: .leading) {
                        ModelCompatibilityInfoPopover(document: document, session: session)
                    }
                    Spacer()
                }

                TextField("Output folder name", text: $session.exportVariantName)
                    .textFieldStyle(.roundedBorder)
                    .font(.caption.monospaced())
                    .disabled(session.isExporting)

                Toggle("AOT Compile via coreai-build", isOn: $session.runAOTAfterExport)
                    .font(.caption)
                    .disabled(session.isExporting)

                ViewThatFits(in: .horizontal) {
                    HStack {
                        exportActionButtons
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        exportActionButtons
                    }
                }

                if session.isExporting || session.exportPhase != nil {
                    VStack(alignment: .leading, spacing: 4) {
                        if session.isExporting || session.exportPhase == .finished {
                            ProgressView(value: session.exportProgress, total: 1.0)
                        }
                        if let phase = session.exportPhase {
                            Text(phase.rawValue)
                                .font(.caption2)
                                .foregroundStyle(phase == .cancelled ? .orange : .secondary)
                        }
                    }
                }

                if let exportError = session.exportError {
                    Text(exportError)
                        .font(.caption2)
                        .foregroundStyle(.orange)
                }

                if !session.exportLogs.isEmpty {
                    ScrollView {
                        Text(session.exportLogs.joined(separator: "\n"))
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(height: 84)
                    .padding(6)
                    .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 6))
                }
            }
        }
    }

    @ViewBuilder
    private var exportActionButtons: some View {
        if session.isExporting {
            Button("Cancel Export", role: .destructive) {
                session.cancelExport()
            }
            .controlSize(.small)
            .fixedSize()
        } else {
            Button("Build .aimodel", systemImage: "shippingbox") {
                session.runCompressionExport()
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .fixedSize()
        }

        Button("Inspect Bundle", systemImage: "doc.text.magnifyingglass") {
            Task { await session.inspectCandidateAssetWithCoreAIBuild() }
        }
        .controlSize(.small)
        .fixedSize()
        .disabled(document.candidateAssetPath == nil && document.baselineAssetPath == nil)
    }
}
