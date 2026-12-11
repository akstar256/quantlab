import Charts
import SwiftUI
import UniformTypeIdentifiers

private enum EvalSuiteModeOption: String, CaseIterable, Identifiable {
    case builtIn15
    case customEditor
    case importedJSONL

    var id: String { rawValue }

    var title: String {
        switch self {
        case .builtIn15: "Built-in (15 Qs)"
        case .customEditor: "Custom Test Set"
        case .importedJSONL: "Import .jsonl"
        }
    }
}

private enum EvalBreakdownFilter: String, CaseIterable, Identifiable {
    case all = "All"
    case flipsOnly = "Flips Only"
    case truncated = "Truncated"

    var id: String { rawValue }
}

/// Tab 3: Swift Charts Pareto frontier (Effective BPW vs Apple Evaluations Accuracy) and task breakdown.
public struct ParetoFrontierView: View {
    @Bindable public var document: QuantLabDocument
    @Bindable public var session: QuantLabSessionViewModel

    @Environment(\.undoManager) private var undoManager
    @State private var hoveredRunID: UUID?
    @State private var showingCustomEditor = false
    @State private var showingJSONLImporter = false
    @State private var pendingJSONLMapping: PendingJSONLMapping?
    @State private var lastImportedFile: (path: String, name: String)?
    @State private var wantsImportedModeWithoutFile = false
    @State private var breakdownFilter: EvalBreakdownFilter = .all

    private static let timestampFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm"
        return formatter
    }()

    public init(document: QuantLabDocument, session: QuantLabSessionViewModel) {
        self.document = document
        self.session = session
    }

    private var activeModeOption: EvalSuiteModeOption {
        if wantsImportedModeWithoutFile && document.importedEvalItems.isEmpty {
            return .importedJSONL
        }
        switch document.evalSuiteSource {
        case .builtIn15: return .builtIn15
        case .customEditor: return .customEditor
        case .importedJSONL: return .importedJSONL
        }
    }

    private var activeQuestionCount: Int {
        if wantsImportedModeWithoutFile && document.importedEvalItems.isEmpty {
            return 0
        }
        return document.activeEvalItems.count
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
        .onAppear {
            if case .importedJSONL(let path, let name) = document.evalSuiteSource {
                lastImportedFile = (path, name)
            }
        }
        .onChange(of: document.evalSuiteSource) { _, newValue in
            if case .importedJSONL(let path, let name) = newValue {
                lastImportedFile = (path, name)
                wantsImportedModeWithoutFile = false
            }
        }
        .sheet(isPresented: $showingCustomEditor) {
            CustomEvalEditorSheet(document: document)
        }
        .sheet(item: $pendingJSONLMapping) { pending in
            JSONLFieldMappingSheet(pending: pending, document: document)
        }
        .fileImporter(
            isPresented: $showingJSONLImporter,
            allowedContentTypes: [.jsonlDataset, .json, .plainText],
            allowsMultipleSelection: false
        ) { result in
            handleJSONLImportResult(result)
        }
    }

    private var actionHeader: some View {
        VStack(alignment: .leading, spacing: 8) {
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

            suiteSelectorBar
        }
    }

    private var suiteSelectorBar: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                suitePicker
                suiteContextControls
                Spacer(minLength: 0)
            }

            VStack(alignment: .leading, spacing: 6) {
                suitePicker
                HStack(spacing: 8) {
                    suiteContextControls
                }
            }
        }
    }

    private var suitePicker: some View {
        HStack(spacing: 8) {
            Text("Test Suite")
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)

            Picker("Test Suite", selection: suiteSelectionBinding) {
                ForEach(EvalSuiteModeOption.allCases) { option in
                    Text(option.title).tag(option)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .controlSize(.small)
            .fixedSize()
            .disabled(session.isRunningEvaluation)
        }
    }

    @ViewBuilder
    private var suiteContextControls: some View {
        switch activeModeOption {
        case .builtIn15:
            Text("15 Qs · 5 categories")
                .font(.caption)
                .monospacedDigit()
                .foregroundStyle(.secondary)

        case .customEditor:
            HStack(spacing: 8) {
                Text("Custom Test Set · \(document.customEvalItems.count) Qs")
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)

                Button("Edit Set…", systemImage: "slider.horizontal.3") {
                    showingCustomEditor = true
                }
                .controlSize(.small)
                .disabled(session.isRunningEvaluation)
            }

        case .importedJSONL:
            HStack(spacing: 8) {
                if case .importedJSONL(_, let fileName) = document.evalSuiteSource, !document.importedEvalItems.isEmpty {
                    Text("\(fileName) · \(document.importedEvalItems.count) Qs")
                        .font(.caption)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)

                    Button("Change File…", systemImage: "doc.badge.plus") {
                        showingJSONLImporter = true
                    }
                    .controlSize(.small)
                    .disabled(session.isRunningEvaluation)
                } else {
                    Text("No .jsonl file loaded")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    Button("Import .jsonl…", systemImage: "doc.badge.plus") {
                        showingJSONLImporter = true
                    }
                    .controlSize(.small)
                    .disabled(session.isRunningEvaluation)
                }
            }
        }
    }

    private var suiteSelectionBinding: Binding<EvalSuiteModeOption> {
        Binding(
            get: { activeModeOption },
            set: { newOption in
                switch newOption {
                case .builtIn15:
                    wantsImportedModeWithoutFile = false
                    document.setEvalSuiteSource(.builtIn15, undoManager: undoManager)

                case .customEditor:
                    wantsImportedModeWithoutFile = false
                    document.setEvalSuiteSource(.customEditor, undoManager: undoManager)
                    if document.customEvalItems.isEmpty {
                        showingCustomEditor = true
                    }

                case .importedJSONL:
                    if !document.importedEvalItems.isEmpty, let info = lastImportedFile {
                        wantsImportedModeWithoutFile = false
                        document.setEvalSuiteSource(
                            .importedJSONL(filePath: info.path, fileName: info.name),
                            undoManager: undoManager
                        )
                    } else if !document.importedEvalItems.isEmpty {
                        wantsImportedModeWithoutFile = false
                        document.setEvalSuiteSource(
                            .importedJSONL(filePath: "", fileName: "Imported .jsonl"),
                            undoManager: undoManager
                        )
                    } else {
                        wantsImportedModeWithoutFile = true
                        showingJSONLImporter = true
                    }
                }
            }
        )
    }

    private func handleJSONLImportResult(_ result: Result<[URL], Error>) {
        switch result {
        case .failure(let error):
            session.evaluationError = "Could not open .jsonl file: \(error.localizedDescription)"
        case .success(let urls):
            guard let url = urls.first else { return }
            let accessed = url.startAccessingSecurityScopedResource()
            defer {
                if accessed { url.stopAccessingSecurityScopedResource() }
            }

            do {
                let text = try String(contentsOf: url, encoding: .utf8)
                let outcome = try EvalJSONLParser.parse(text: text)
                switch outcome {
                case .parsed(let items, let skippedLines):
                    session.evaluationError = nil
                    wantsImportedModeWithoutFile = false
                    lastImportedFile = (url.path, url.lastPathComponent)
                    document.setImportedEvalSuite(
                        items: items,
                        filePath: url.path,
                        fileName: url.lastPathComponent,
                        undoManager: undoManager
                    )
                    if skippedLines > 0 {
                        session.evaluationStatus = "Loaded \(items.count) Qs from \(url.lastPathComponent) (\(skippedLines) skipped)"
                    } else {
                        session.evaluationStatus = "Loaded \(items.count) Qs from \(url.lastPathComponent)"
                    }

                case .needsFieldMapping(let availableKeys, let sampleValues):
                    session.evaluationError = nil
                    pendingJSONLMapping = PendingJSONLMapping(
                        filePath: url.path,
                        fileName: url.lastPathComponent,
                        rawText: text,
                        availableKeys: availableKeys,
                        sampleValues: sampleValues
                    )
                }
            } catch {
                session.evaluationError = error.localizedDescription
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
            .disabled(document.candidateAssetPath == nil || activeQuestionCount == 0)

            Button("Evaluate Baseline + Candidate", systemImage: "chart.bar.xaxis") {
                session.runAppleEvaluations(evaluateBaselineToo: true)
            }
            .controlSize(.small)
            .fixedSize()
            .disabled(document.candidateAssetPath == nil || document.baselineAssetPath == nil || activeQuestionCount == 0)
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
        session.evaluationReportsByRunID.removeValue(forKey: id)
        if session.lastBaselineRunID == id {
            session.lastBaselineRunID = nil
            session.lastBaselineEvaluationReport = nil
        }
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

                    if run.suiteName != nil || (run.truncatedCount ?? 0) > 0 {
                        let basePart: String? = run.suiteName.map { suite in
                            run.questionCount.map { "\(suite) · \($0) Qs" } ?? suite
                        }
                        let truncPart: String? = (run.truncatedCount ?? 0) > 0 ? "\(run.truncatedCount ?? 0) truncated" : nil
                        let footerText = [basePart, truncPart].compactMap { $0 }.joined(separator: " · ")
                        Text(footerText)
                            .font(.caption2)
                            .foregroundStyle(.tertiary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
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
        let displayedReport = session.displayedEvaluationReport
        let activeComparison = session.activePairedComparison

        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Apple Evaluations Task Breakdown")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if let report = displayedReport {
                    let passedCount = report.outcomes.filter(\.passed).count
                    let truncSegment: String = {
                        guard report.truncatedCount > 0 else { return "" }
                        let truncPct = Int((report.truncationRate * 100).rounded())
                        return " · Truncated: \(report.truncatedCount)/\(report.outcomes.count) (\(truncPct)%)"
                    }()
                    Text("\(report.suiteName) · \(passedCount)/\(report.outcomes.count) passed\(truncSegment) · \(report.variantName) · \(String(format: "%.1fs", report.durationSeconds))")
                        .font(.caption)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                } else {
                    Text("\(document.evalSuiteSource.displayName) · \(activeQuestionCount) Qs")
                        .font(.caption)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }

            if let report = displayedReport {
                if let comparison = activeComparison {
                    pairedComparisonStrip(comparison: comparison)
                } else if report.truncatedCount > 0 {
                    truncationFilterStrip(report: report)
                }

                let effectiveFilter: EvalBreakdownFilter = (activeComparison == nil && breakdownFilter == .flipsOnly) ? .all : breakdownFilter
                let filteredOutcomes = report.outcomes.filter { outcome in
                    switch effectiveFilter {
                    case .all:
                        return true
                    case .flipsOnly:
                        guard let comparison = activeComparison,
                              let status = comparison.perPromptStatus[outcome.prompt] else {
                            return false
                        }
                        return status == .regressed || status == .improved
                    case .truncated:
                        return outcome.wasTruncatedInThinking
                    }
                }

                ScrollView {
                    LazyVStack(spacing: 6) {
                        if filteredOutcomes.isEmpty {
                            Text("No tasks match the selected filter.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.vertical, 6)
                        } else {
                            ForEach(filteredOutcomes) { outcome in
                                outcomeRow(outcome: outcome, comparison: activeComparison)
                            }
                        }
                    }
                }
                .frame(maxHeight: 360)
            } else {
                Text("Run Evaluate Candidate to inspect scores across \(activeQuestionCount) questions in \(document.evalSuiteSource.displayName).")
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

    private func pairedComparisonStrip(comparison: PairedEvalComparison) -> some View {
        let deltaPct = comparison.netAccuracyDelta * 100
        let deltaColor: Color = deltaPct > 0.5 ? .teal : (deltaPct < -0.5 ? .orange : .secondary)
        let pFormatted = comparison.mcnemarPValue < 0.001
            ? "p < 0.001"
            : String(format: "p = %.3f", comparison.mcnemarPValue)
        let sigLabel = comparison.mcnemarPValue < 0.05 ? "stat. sig." : "n.s."

        return HStack(spacing: 10) {
            Label("Paired vs. Baseline", systemImage: "arrow.left.arrow.right")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            Text(String(format: "Net %+.0f%%", deltaPct))
                .font(.caption.weight(.semibold))
                .monospacedDigit()
                .foregroundStyle(deltaColor)

            Text(String(format: "Flip %.0f%% (%d ✓→✗ · %d ✗→✓)", comparison.flipRate * 100, comparison.regressions, comparison.improvements))
                .font(.caption)
                .monospacedDigit()
                .foregroundStyle(.secondary)
                .lineLimit(1)

            Text("McNemar \(pFormatted) (\(sigLabel))")
                .font(.caption)
                .monospacedDigit()
                .foregroundStyle(comparison.mcnemarPValue < 0.05 ? .orange : .secondary)
                .lineLimit(1)

            Spacer(minLength: 8)

            Picker("Filter", selection: $breakdownFilter) {
                ForEach(EvalBreakdownFilter.allCases) { mode in
                    Text(mode.rawValue).tag(mode)
                }
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .controlSize(.small)
            .fixedSize()
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private func truncationFilterStrip(report: QuantEvaluationReport) -> some View {
        let truncPct = Int((report.truncationRate * 100).rounded())
        return HStack(spacing: 10) {
            Text("Think-loop truncations: \(report.truncatedCount)/\(report.outcomes.count) (\(truncPct)%)")
                .font(.caption)
                .monospacedDigit()
                .foregroundStyle(.secondary)

            if let nonTruncAcc = report.nonTruncatedAccuracy {
                Text(String(format: "Non-truncated accuracy: %.0f%%", nonTruncAcc * 100))
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }

            Spacer(minLength: 8)

            Picker("Filter", selection: Binding(
                get: { breakdownFilter == .truncated ? EvalBreakdownFilter.truncated : .all },
                set: { breakdownFilter = $0 }
            )) {
                Text(EvalBreakdownFilter.all.rawValue).tag(EvalBreakdownFilter.all)
                Text(EvalBreakdownFilter.truncated.rawValue).tag(EvalBreakdownFilter.truncated)
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .controlSize(.small)
            .fixedSize()
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private func outcomeRow(outcome: EvaluationTaskOutcome, comparison: PairedEvalComparison?) -> some View {
        let flipStatus = comparison?.perPromptStatus[outcome.prompt]
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                Image(systemName: outcome.passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                    .foregroundStyle(outcome.passed ? Color.teal : Color.orange)
                    .font(.caption)

                Text(outcome.category)
                    .font(.caption.weight(.semibold))
                    .frame(width: 82, alignment: .leading)
                    .lineLimit(1)

                Text("Exp: \(outcome.expected)")
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)

                if flipStatus == .regressed {
                    Text("✓→✗ Regressed")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.orange)
                } else if flipStatus == .improved {
                    Text("✗→✓ Improved")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.teal)
                }

                Spacer(minLength: 8)

                Text(outcome.rationale)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Text(outcome.prompt)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .padding(.leading, 22)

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
