import SwiftUI

/// Context-aware pre-flight compatibility & export checklist popover for supported Hugging Face models.
public struct ModelCompatibilityInfoPopover: View {
    @Bindable public var document: QuantLabDocument
    @Bindable public var session: QuantLabSessionViewModel

    @State private var freeDiskSpaceGB: Double?

    public init(document: QuantLabDocument, session: QuantLabSessionViewModel) {
        self.document = document
        self.session = session
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                headerSection
                Divider()
                activeModelSection

                if hasWarnings {
                    Divider()
                    warningsSection
                }

                Divider()
                checklistSection
            }
            .padding(14)
        }
        .frame(width: 376)
        .frame(maxHeight: 520)
        .onAppear {
            freeDiskSpaceGB = Self.availableRootDiskSpaceGB()
        }
    }

    // MARK: - Sections

    private var headerSection: some View {
        HStack(spacing: 8) {
            Image(systemName: "info.circle.fill")
                .foregroundStyle(Color.accentColor)
            VStack(alignment: .leading, spacing: 1) {
                Text("Model & Export Compatibility")
                    .font(.headline)
                Text("Pre-flight checks for inspect & coreai-opt export")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
    }

    private var activeModelSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Active Model")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)

            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 4) {
                GridRow {
                    Text("Model ID")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text(document.architecture.modelID)
                        .font(.caption.monospaced())
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                GridRow {
                    Text("Architecture")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text("\(document.architecture.architectureName) · \(document.architecture.numLayers) layers")
                        .font(.caption)
                        .monospacedDigit()
                }
                GridRow {
                    Text("Free Disk (/)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    if let freeDiskSpaceGB {
                        Text(String(format: "%.1f GB available", freeDiskSpaceGB))
                            .font(.caption)
                            .monospacedDigit()
                            .foregroundStyle(isLowDiskSpace ? .orange : .primary)
                    } else {
                        Text("Checking…")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }

    private var warningsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Pre-Flight Notes")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.orange)
                .textCase(.uppercase)

            if isGemma4 {
                warningRow(
                    title: "Gemma 4 Export & AOT Note",
                    message: "Requires an up-to-date coreai-models checkout (`git pull`). On Xcode 27.2, uncheck \"AOT Compile via coreai-build\" if graph compilation fails."
                ) {
                    if session.runAOTAfterExport {
                        Button("Uncheck AOT") {
                            session.runAOTAfterExport = false
                        }
                        .controlSize(.small)
                    }
                }
            }

            if isGatedFamily {
                warningRow(
                    title: "Gated Hugging Face Repository",
                    message: "Gemma 3 and Llama checkpoints require accepting the model license on Hugging Face and running `hf auth login` before export."
                )
            }

            if isMoEFamily {
                warningRow(
                    title: "Mixture-of-Experts Architecture",
                    message: "Routed MoE expert matrices are not displayed individually in the dense 7-row Layer Topography grid."
                )
            }

            if isLowDiskSpace, let freeDiskSpaceGB {
                warningRow(
                    title: "Low Free Disk Space",
                    message: String(
                        format: "%.1f GB free on / (%.1f GB+ recommended for FP16/BF16 export, weights cache, and AOT artifacts).",
                        freeDiskSpaceGB,
                        recommendedDiskHeadroomGB
                    )
                )
            }
        }
    }

    private var checklistSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Checklist")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)

            checklistBullet("Supported families: Qwen3, Llama, Gemma 3/4, Mistral, and Phi checkpoints supported by `coreai-models`.")
            checklistBullet("BF16 vs. FP16 baseline: prefer `Baseline (BF16)` for models trained in bfloat16 (Qwen3, Gemma 3/4) to avoid FP16 activation overflow.")
            checklistBullet("KV-cache quantization: static per-tensor INT8/FP8 KV compression requires `Graph` mode; `Eager` mode keeps KV states in FP16.")
            checklistBullet("Verify local export support anytime via `uv run coreai.model.registry --list-models`.")
        }
    }

    private func warningRow<Action: View>(
        title: String,
        message: String,
        @ViewBuilder action: () -> Action = { EmptyView() }
    ) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .top, spacing: 6) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .padding(.top, 1)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.caption.weight(.semibold))
                    Text(message)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            action()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(Color.orange.opacity(0.09), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(Color.orange.opacity(0.25), lineWidth: 1)
        )
    }

    private func checklistBullet(_ text: String) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Text("•")
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(LocalizedStringKey(text))
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: - Context Detection

    private var normalizedModelID: String {
        document.architecture.modelID.lowercased()
    }

    private var normalizedArchName: String {
        document.architecture.architectureName.lowercased()
    }

    private var isGemma4: Bool {
        normalizedModelID.contains("gemma-4")
            || normalizedModelID.contains("gemma4")
            || normalizedArchName.contains("gemma4")
    }

    private var isGatedFamily: Bool {
        normalizedModelID.contains("gemma-3")
            || normalizedModelID.contains("gemma3")
            || normalizedModelID.contains("llama")
            || normalizedArchName.contains("gemma3")
            || normalizedArchName.contains("llama")
    }

    private var isMoEFamily: Bool {
        normalizedModelID.contains("moe")
            || normalizedModelID.contains("mixtral")
            || normalizedModelID.contains("a3b")
            || normalizedArchName.contains("moe")
            || normalizedArchName.contains("mixtral")
    }

    private var recommendedDiskHeadroomGB: Double {
        max(10.0, document.memoryEstimate.estimatedWeightGB * 3.5)
    }

    private var isLowDiskSpace: Bool {
        guard let freeDiskSpaceGB else { return false }
        return freeDiskSpaceGB < recommendedDiskHeadroomGB
    }

    private var hasWarnings: Bool {
        isGemma4 || isGatedFamily || isMoEFamily || isLowDiskSpace
    }

    private static func availableRootDiskSpaceGB() -> Double? {
        let rootURL = URL(fileURLWithPath: "/", isDirectory: true)
        if let values = try? rootURL.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let bytes = values.volumeAvailableCapacityForImportantUsage {
            return Double(bytes) / 1_073_741_824.0
        }
        if let values = try? rootURL.resourceValues(forKeys: [.volumeAvailableCapacityKey]),
           let bytes = values.volumeAvailableCapacity {
            return Double(bytes) / 1_073_741_824.0
        }
        return nil
    }
}
