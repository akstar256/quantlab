import SwiftUI

/// Tab 2: Dual-model live Core AI streaming comparison, 120fps KL ribbon, and Top-5 token probability shift table.
public struct LogitDiffArenaView: View {
    @Bindable public var document: QuantLabDocument
    @Bindable public var session: QuantLabSessionViewModel

    private static let presetPrompts: [(label: String, prompt: String)] = [
        ("Quantization", "Explain in one crisp sentence why block-wise 4-bit quantization preserves transformer attention."),
        ("Arithmetic", "What is 17 multiplied by 24? Reply with only the integer."),
        ("Coding", "Write a one-line Python lambda that squares even integers in a list."),
        ("Logic", "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies?"),
    ]

    public init(document: QuantLabDocument, session: QuantLabSessionViewModel) {
        self.document = document
        self.session = session
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            promptBar

            if let err = session.logitDiffError {
                Label(err, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
            }

            HStack(spacing: 12) {
                outputColumn(
                    title: baselineColumnTitle,
                    subtitle: session.baselineAssetDescriptor?.displayName ?? "Reference",
                    text: session.baselineStreamText,
                    prefillMs: session.lastDiffResult?.baselinePrefillMs,
                    decodeTokPerSec: session.lastDiffResult?.baselineDecodeTokensPerSec
                )
                outputColumn(
                    title: "Compressed Candidate",
                    subtitle: session.candidateAssetDescriptor?.displayName ?? "Candidate",
                    text: session.candidateStreamText,
                    prefillMs: session.lastDiffResult?.candidatePrefillMs,
                    decodeTokPerSec: session.lastDiffResult?.candidateDecodeTokensPerSec
                )
            }
            .frame(minHeight: 165, maxHeight: 230)

            ribbonSection

            selectedTokenShiftSection
        }
        .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
    }

    private var baselineColumnTitle: String {
        Self.baselineColumnTitle(
            compressionLabel: session.baselineAssetDescriptor?.compressionLabel,
            displayName: session.baselineAssetDescriptor?.displayName,
            bundlePath: session.baselineAssetDescriptor?.bundleDirectoryPath ?? document.baselineAssetPath
        )
    }

    public static func baselineColumnTitle(
        compressionLabel: String?,
        displayName: String?,
        bundlePath: String?
    ) -> String {
        let dirComponent = bundlePath.map { URL(fileURLWithPath: $0).lastPathComponent }
        let candidates = [compressionLabel, displayName, dirComponent]
            .compactMap { $0?.lowercased() }

        if candidates.contains(where: { $0.contains("bf16") || $0.contains("bfloat16") }) {
            return "BF16 Baseline"
        }
        if candidates.contains(where: { $0.contains("fp16") || $0.contains("float16") }) {
            return "FP16 Baseline"
        }
        return "Baseline"
    }

    private var promptBar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                TextField("Prompt for live Baseline vs Compressed comparison…", text: $session.promptText)
                    .textFieldStyle(.roundedBorder)
                    .frame(minWidth: 160, maxWidth: .infinity)
                    .disabled(session.isRunningLogitDiff)

                Stepper("Tokens: \(session.maxComparisonTokens)", value: $session.maxComparisonTokens, in: 8...48, step: 4)
                    .font(.caption)
                    .monospacedDigit()
                    .fixedSize()

                if session.isRunningLogitDiff {
                    Button("Stop", systemImage: "stop.fill") {
                        session.cancelLogitDiff()
                    }
                    .controlSize(.regular)
                    .fixedSize()
                } else {
                    Button("Run Live Diff", systemImage: "play.fill") {
                        session.runLogitDiffComparison()
                    }
                    .buttonStyle(.borderedProminent)
                    .fixedSize()
                    .disabled(document.candidateAssetPath == nil)
                }
            }

            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) {
                    presetButtons
                    Spacer(minLength: 8)
                    statusBadge
                }

                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        presetButtons
                    }
                    statusBadge
                }
            }
        }
    }

    @ViewBuilder
    private var presetButtons: some View {
        ForEach(Self.presetPrompts, id: \.label) { item in
            Button(item.label) {
                session.promptText = item.prompt
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .fixedSize()
            .disabled(session.isRunningLogitDiff)
        }
    }

    private var statusBadge: some View {
        Text(session.logitDiffStatus)
            .font(.caption)
            .foregroundStyle(.secondary)
            .monospacedDigit()
            .lineLimit(1)
            .truncationMode(.tail)
    }

    private func outputColumn(
        title: String,
        subtitle: String,
        text: String,
        prefillMs: Double?,
        decodeTokPerSec: Double?
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 6) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(title)
                        .font(.caption.weight(.semibold))
                        .lineLimit(1)
                    Text(subtitle)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)

                if let prefillMs, let decodeTokPerSec {
                    HStack(spacing: 6) {
                        Text(String(format: "%.0f ms", prefillMs))
                        Text(String(format: "%.1f tok/s", decodeTokPerSec))
                    }
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .fixedSize()
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(Color.primary.opacity(0.06), in: Capsule())
                }
            }

            ScrollView {
                Text(text.isEmpty ? "Waiting for comparison run…" : text)
                    .font(.callout)
                    .foregroundStyle(text.isEmpty ? .tertiary : .primary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }

    private var ribbonSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack {
                    Text("Per-Token KL Divergence & Entropy Ribbon")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    ribbonMetricsRow
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Per-Token KL Divergence & Entropy Ribbon")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    ribbonMetricsRow
                }
            }

            LogitDivergenceRibbonView(
                steps: session.activeDiffSteps,
                selectedStepIndex: $session.selectedDiffStepIndex
            )
            .frame(height: 112)
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.1), lineWidth: 1)
            )
        }
    }

    @ViewBuilder
    private var ribbonMetricsRow: some View {
        let steps = session.activeDiffSteps
        if !steps.isEmpty {
            let meanKL = steps.map(\.klDivergence).reduce(0, +) / Double(steps.count)
            let meanCos = steps.map(\.cosineSimilarity).reduce(0, +) / Double(steps.count)
            let agreement = Double(steps.filter { !$0.tokensDiverged }.count) / Double(steps.count) * 100.0
            HStack(spacing: 10) {
                Text(String(format: "Mean KL %.4f", meanKL))
                Text(String(format: "Cos %.4f", meanCos))
                Text(String(format: "Agreement %.0f%%", agreement))
            }
            .font(.caption)
            .monospacedDigit()
            .foregroundStyle(.secondary)
            .fixedSize()
        }
    }

    private var selectedTokenShiftSection: some View {
        let steps = session.activeDiffSteps
        let selectedStep = steps.indices.contains(session.selectedDiffStepIndex)
            ? steps[session.selectedDiffStepIndex]
            : steps.first

        return VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) {
                    Text("Top-5 Vocabulary Probability Shifts")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    probabilityBarLegend
                    Spacer()
                    if let step = selectedStep {
                        stepSummaryRow(step)
                    }
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 10) {
                        Text("Top-5 Vocabulary Probability Shifts")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                        probabilityBarLegend
                    }
                    if let step = selectedStep {
                        stepSummaryRow(step)
                    }
                }
            }

            if let step = selectedStep, !step.topShifts.isEmpty {
                VStack(spacing: 6) {
                    ForEach(step.topShifts) { shift in
                        HStack(spacing: 8) {
                            Text(shift.tokenText.replacingOccurrences(of: "\n", with: "↵"))
                                .font(.caption.monospaced())
                                .frame(width: 84, alignment: .leading)
                                .lineLimit(1)
                                .truncationMode(.middle)

                            Text(String(format: "Base %.1f%%", shift.baselineProb * 100))
                                .font(.caption)
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                                .frame(width: 72, alignment: .trailing)

                            Text(String(format: "Cand %.1f%%", shift.candidateProb * 100))
                                .font(.caption)
                                .monospacedDigit()
                                .frame(width: 74, alignment: .trailing)

                            GeometryReader { geo in
                                let width = geo.size.width
                                let baseProb = max(0.0, min(1.0, shift.baselineProb))
                                let candProb = max(0.0, min(1.0, shift.candidateProb))
                                let baseW = baseProb > 0.001 ? max(2, width * baseProb) : 0
                                let candW = candProb > 0.001 ? max(2, width * candProb) : 0
                                let candidateFill = shift.deltaProb < -0.02
                                    ? Color(red: 0.88, green: 0.48, blue: 0.16)
                                    : Color(red: 0.17, green: 0.64, blue: 0.60)

                                VStack(alignment: .leading, spacing: 2) {
                                    ZStack(alignment: .leading) {
                                        Capsule().fill(Color.primary.opacity(0.08))
                                        Capsule()
                                            .fill(Color(red: 0.34, green: 0.56, blue: 0.84))
                                            .frame(width: baseW)
                                    }
                                    .frame(height: 4.5)

                                    ZStack(alignment: .leading) {
                                        Capsule().fill(Color.primary.opacity(0.08))
                                        Capsule()
                                            .fill(candidateFill)
                                            .frame(width: candW)
                                    }
                                    .frame(height: 4.5)
                                }
                            }
                            .frame(minWidth: 72)
                            .frame(height: 11)

                            Text(String(format: "%+.1f%%", shift.deltaProb * 100))
                                .font(.caption.weight(.medium))
                                .monospacedDigit()
                                .foregroundStyle(abs(shift.deltaProb) > 0.05 ? .orange : .secondary)
                                .frame(width: 56, alignment: .trailing)
                        }
                    }
                }
                .padding(10)
                .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            } else {
                Text("Run a comparison to inspect token-by-token vocabulary probability shifts.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.primary.opacity(0.02), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
        }
    }

    private func stepSummaryRow(_ step: TokenDiffStep) -> some View {
        HStack(spacing: 8) {
            Text("Step #\(step.stepIndex)")
                .fontWeight(.semibold)
            Text("Base: \(step.baselineTokenText.debugDescription)")
                .font(.caption.monospaced())
                .lineLimit(1)
            Text("Cand: \(step.candidateTokenText.debugDescription)")
                .font(.caption.monospaced())
                .foregroundStyle(step.tokensDiverged ? .orange : .secondary)
                .lineLimit(1)
            Text(String(format: "H %.2f → %.2f", step.baselineEntropy, step.candidateEntropy))
        }
        .font(.caption)
        .monospacedDigit()
    }

    private var probabilityBarLegend: some View {
        HStack(spacing: 8) {
            HStack(spacing: 4) {
                Capsule()
                    .fill(Color(red: 0.34, green: 0.56, blue: 0.84))
                    .frame(width: 10, height: 4)
                Text("Base")
            }
            HStack(spacing: 4) {
                Capsule()
                    .fill(Color(red: 0.17, green: 0.64, blue: 0.60))
                    .frame(width: 10, height: 4)
                Text("Cand")
            }
        }
        .font(.caption2)
        .foregroundStyle(.secondary)
        .fixedSize()
    }
}
