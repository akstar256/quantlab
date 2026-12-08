import Charts
import SwiftUI

/// Tab 3: Swift Charts Pareto frontier (Effective BPW vs Apple Evaluations Accuracy) and task breakdown.
public struct ParetoFrontierView: View {
    @Bindable public var document: QuantLabDocument
    @Bindable public var session: QuantLabSessionViewModel

    @Environment(\.undoManager) private var undoManager
    @State private var hoveredRunID: UUID?

    private static let timestampFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm"
        return formatter
    }()

    public init(document: QuantLabDocument, session: QuantLabSessionViewModel) {
        self.document = document
        self.session = session
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            actionHeader

            if let error = session.evaluationError {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
            }

            ViewThatFits(in: .horizontal) {
                HStack(alignment: .top, spacing: 14) {
                    paretoChartCard
                        .frame(minWidth: 320, maxWidth: .infinity, minHeight: 260)

                    recordedRunsCard
                        .frame(width: 260)
                        .frame(minHeight: 260)
                }

                VStack(alignment: .leading, spacing: 14) {
                    paretoChartCard
                        .frame(minWidth: 0, maxWidth: .infinity, minHeight: 250)

                    recordedRunsCard
                        .frame(minWidth: 0, maxWidth: .infinity, minHeight: 160)
                }
            }

            evaluationBreakdownCard
        }
        .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
    }

    private var actionHeader: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                evaluationButtons
                Spacer(minLength: 8)
                evaluationStatusLabel
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    evaluationButtons
                }
                evaluationStatusLabel
            }
        }
    }

    @ViewBuilder
    private var evaluationButtons: some View {
        if session.isRunningEvaluation {
            ProgressView()
                .controlSize(.small)
            Button("Stop") {
                session.cancelEvaluation()
            }
            .controlSize(.small)
            .fixedSize()
        } else {
            Button("Evaluate Candidate", systemImage: "checkmark.seal") {
                session.runAppleEvaluations(evaluateBaselineToo: false)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .fixedSize()
            .disabled(document.candidateAssetPath == nil)

            Button("Evaluate Baseline + Candidate", systemImage: "chart.bar.xaxis") {
                session.runAppleEvaluations(evaluateBaselineToo: true)
            }
            .controlSize(.small)
            .fixedSize()
            .disabled(document.candidateAssetPath == nil || document.baselineAssetPath == nil)
        }
    }

    private var evaluationStatusLabel: some View {
        Text(session.evaluationStatus)
            .font(.caption)
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .truncationMode(.tail)
    }

    private var paretoChartCard: some View {
        let runs = document.benchmarkRuns
        let frontier = computeParetoFrontier(from: runs)

        return VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack {
                    Text("Compression Pareto Frontier")
                        .font(.subheadline.weight(.semibold))
                    Spacer()
                    Text("BPW vs Evaluations Accuracy")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                VStack(alignment: .leading, spacing: 2) {
                    Text("Compression Pareto Frontier")
                        .font(.subheadline.weight(.semibold))
                    Text("BPW vs Evaluations Accuracy")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            if runs.isEmpty {
                ContentUnavailableView(
                    "No Benchmark Runs Yet",
                    systemImage: "chart.xyaxis.line",
                    description: Text("Run Evaluate Candidate or Evaluate Baseline + Candidate to plot real Apple Evaluations accuracy vs effective bits-per-weight.")
                )
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                Chart {
                    ForEach(frontier) { run in
                        LineMark(
                            x: .value("Effective BPW", run.effectiveBitsPerWeight),
                            y: .value("Accuracy %", (run.evaluationScore ?? 0) * 100.0)
                        )
                        .foregroundStyle(Color(red: 0.17, green: 0.56, blue: 0.58).opacity(0.6))
                        .lineStyle(StrokeStyle(lineWidth: 2, dash: [5, 4]))
                    }

                    ForEach(runs) { run in
                        let isSelected = (run.id == session.selectedBenchmarkID)
                        let accuracyPercent = (run.evaluationScore ?? 0) * 100.0
                        PointMark(
                            x: .value("Effective BPW", run.effectiveBitsPerWeight),
                            y: .value("Accuracy %", accuracyPercent)
                        )
                        .symbolSize(isSelected ? 140 : 85)
                        .foregroundStyle(isSelected ? Color(red: 0.85, green: 0.55, blue: 0.18) : Color(red: 0.17, green: 0.56, blue: 0.58))
                        .annotation(position: accuracyPercent >= 95 ? .bottom : .top, spacing: 6) {
                            Text("\(run.variantName) · \(String(format: "%.0f tok/s", run.decodeTokensPerSecond))")
                                .font(.caption2)
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .chartXScale(domain: 2.0...17.0)
                .chartYScale(domain: 0...115)
                .chartYAxis {
                    AxisMarks(values: [0, 25, 50, 75, 100])
                }
                .chartXAxisLabel("Effective Bits Per Weight (BPW)")
                .chartYAxisLabel("Apple Evaluations Score (%)")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .padding(12)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }

    private var recordedRunsCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Recorded Runs")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Text("\(document.benchmarkRuns.count)")
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }

            if document.benchmarkRuns.isEmpty {
                Text("Recorded variants appear here and are saved inside the .quantlab package.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            } else {
                ScrollView {
                    LazyVStack(spacing: 6) {
                        ForEach(document.benchmarkRuns) { run in
                            runRow(run)
                                .swipeActions(edge: .trailing, allowsFullSwipe: true) {
                                    Button("Delete", systemImage: "trash", role: .destructive) {
                                        deleteRun(run.id)
                                    }
                                }
                                .contextMenu {
                                    Button("Delete Run", systemImage: "trash", role: .destructive) {
                                        deleteRun(run.id)
                                    }
                                }
                        }
                    }
                }
                .swipeActionsContainer()
            }
        }
        .padding(12)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }

    private func deleteRun(_ id: UUID) {
        document.deleteBenchmarkRun(id: id, undoManager: undoManager)
        if session.selectedBenchmarkID == id {
            session.selectedBenchmarkID = document.benchmarkRuns.last?.id
        }
    }

    private func runRow(_ run: VariantBenchmarkRun) -> some View {
        let selected = (session.selectedBenchmarkID == run.id)
        let isHovered = (hoveredRunID == run.id)
        let timeLabel = Self.timestampFormatter.string(from: run.timestamp)

        return HStack(spacing: 6) {
            Button {
                session.selectedBenchmarkID = run.id
            } label: {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text(run.variantName)
                            .font(.caption.weight(.semibold))
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer(minLength: 4)
                        Text(timeLabel)
                            .font(.caption2)
                            .monospacedDigit()
                            .foregroundStyle(.tertiary)
                        if let score = run.evaluationScore {
                            Text(String(format: "%.0f%%", score * 100))
                                .font(.caption.weight(.semibold))
                                .monospacedDigit()
                                .foregroundStyle(score >= 0.8 ? .teal : .orange)
                        }
                    }
                    HStack(spacing: 6) {
                        Text(String(format: "%.2f bpw", run.effectiveBitsPerWeight))
                        Text(String(format: "%.2f GB", run.diskSizeGB))
                        Text(String(format: "%.1f tok/s", run.decodeTokensPerSecond))
                        if let kl = run.meanKLDivergence {
                            Text(String(format: "KL %.3f", kl))
                        }
                    }
                    .font(.caption2)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isHovered {
                Button("Delete Run", systemImage: "trash") {
                    deleteRun(run.id)
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .controlSize(.small)
                .foregroundStyle(.secondary)
                .help("Delete recorded run")
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(selected ? Color.accentColor.opacity(0.14) : Color.primary.opacity(0.03))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(selected ? Color.accentColor.opacity(0.5) : Color.primary.opacity(0.06), lineWidth: 1)
        )
        .onHover { hovering in
            hoveredRunID = hovering ? run.id : (hoveredRunID == run.id ? nil : hoveredRunID)
        }
    }

    private var evaluationBreakdownCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Apple Evaluations Task Breakdown")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if let report = session.lastEvaluationReport {
                    Text("\(report.variantName) · \(String(format: "%.1fs", report.durationSeconds))")
                        .font(.caption)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }

            if let report = session.lastEvaluationReport {
                VStack(spacing: 6) {
                    ForEach(report.outcomes) { outcome in
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                Image(systemName: outcome.passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                                    .foregroundStyle(outcome.passed ? Color.teal : Color.orange)
                                    .font(.caption)

                                Text(outcome.category)
                                    .font(.caption.weight(.semibold))
                                    .frame(width: 82, alignment: .leading)

                                Text("Exp: \(outcome.expected)")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)

                                Spacer(minLength: 8)

                                Text(outcome.rationale)
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }

                            Text(outcome.actualResponse)
                                .font(.caption)
                                .foregroundStyle(.primary)
                                .padding(.leading, 22)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 6)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.primary.opacity(0.025), in: RoundedRectangle(cornerRadius: 6))
                    }
                }
            } else {
                Text("Run Evaluate Candidate to inspect Reasoning, Arithmetic, Factual QA, Coding, and Logic scores.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.vertical, 6)
            }
        }
        .padding(12)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }

    private func computeParetoFrontier(from runs: [VariantBenchmarkRun]) -> [VariantBenchmarkRun] {
        let sorted = runs
            .filter { $0.evaluationScore != nil }
            .sorted { $0.effectiveBitsPerWeight < $1.effectiveBitsPerWeight }

        var frontier: [VariantBenchmarkRun] = []
        var bestSoFar = -Double.infinity
        for run in sorted {
            let score = run.evaluationScore ?? 0
            if score >= bestSoFar {
                frontier.append(run)
                bestSoFar = score
            }
        }
        return frontier
    }
}
