import SwiftUI
import UniformTypeIdentifiers

extension UTType {
    static let jsonlDataset: UTType = UTType(filenameExtension: "jsonl", conformingTo: .plainText) ?? .plainText
}

private struct JSONLExportDocument: FileDocument {
    static var readableContentTypes: [UTType] { [.jsonlDataset, .plainText] }
    var text: String

    init(text: String) {
        self.text = text
    }

    init(configuration: ReadConfiguration) throws {
        if let data = configuration.file.regularFileContents,
           let string = String(data: data, encoding: .utf8) {
            self.text = string
        } else {
            self.text = ""
        }
    }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: Data(text.utf8))
    }
}

/// Native macOS sheet for authoring, editing, and exporting custom evaluation question sets.
public struct CustomEvalEditorSheet: View {
    @Bindable public var document: QuantLabDocument
    @Environment(\.dismiss) private var dismiss
    @Environment(\.undoManager) private var undoManager

    @State private var draftItems: [EvalQuestionItem]
    @State private var validationMessage: String?
    @State private var exportDocument: JSONLExportDocument?
    @State private var showingFileExporter = false

    private static let categoryOptions: [String] = [
        "Reasoning",
        "Arithmetic",
        "Factual QA",
        "Coding",
        "Logic",
        "Custom",
    ]

    public init(document: QuantLabDocument) {
        self.document = document
        if document.customEvalItems.isEmpty {
            self._draftItems = State(initialValue: Self.starterTemplateRows())
        } else {
            self._draftItems = State(initialValue: document.customEvalItems)
        }
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            headerBar

            Divider()

            if let validationMessage {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    Text(validationMessage)
                        .font(.caption)
                        .foregroundStyle(.primary)
                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
                .background(.orange.opacity(0.1))

                Divider()
            }

            if draftItems.isEmpty {
                ContentUnavailableView(
                    "No Custom Questions",
                    systemImage: "checklist",
                    description: Text("Click + Add Question below to add prompts and expected answers.")
                )
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 10) {
                        ForEach(Array($draftItems.enumerated()), id: \.element.id) { index, $item in
                            rowEditor(index: index, item: $item)
                        }
                    }
                    .padding(16)
                }
            }

            Divider()

            footerToolbar
        }
        .frame(width: 680, height: 500)
        .fileExporter(
            isPresented: $showingFileExporter,
            document: exportDocument ?? JSONLExportDocument(text: ""),
            contentType: .jsonlDataset,
            defaultFilename: "custom-eval.jsonl"
        ) { result in
            if case .failure(let error) = result {
                validationMessage = "Export failed: \(error.localizedDescription)"
            }
        }
    }

    private var headerBar: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("Custom Test Set")
                    .font(.headline)
                Text("Author prompts, expected answers, and match rules. Blank template rows are ignored on save.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Text("\(nonBlankCount) ready")
                .font(.caption)
                .monospacedDigit()
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private func rowEditor(index: Int, item: Binding<EvalQuestionItem>) -> some View {
        let promptPlaceholder = Self.placeholderPrompt(for: index)
        let expectedPlaceholder = Self.placeholderExpected(for: index)

        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("#\(index + 1)")
                    .font(.caption.weight(.semibold))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .frame(width: 24, alignment: .leading)

                Picker("Category", selection: categoryBinding(for: item)) {
                    ForEach(categoriesForItem(item.wrappedValue.category), id: \.self) { category in
                        Text(category).tag(category)
                    }
                }
                .labelsHidden()
                .controlSize(.small)
                .frame(width: 120)

                Picker("Match Mode", selection: item.matchMode) {
                    ForEach(EvalMatchMode.allCases) { mode in
                        Text(mode.displayName).tag(mode)
                    }
                }
                .labelsHidden()
                .controlSize(.small)
                .frame(width: 100)
                .help("How model output is compared against the expected answer")

                Spacer()

                Button("Remove Question", systemImage: "trash") {
                    draftItems.removeAll { $0.id == item.wrappedValue.id }
                    validationMessage = nil
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .controlSize(.small)
                .foregroundStyle(.secondary)
                .help("Remove question")
            }

            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Question / Prompt")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    TextField(promptPlaceholder, text: item.prompt, axis: .vertical)
                        .textFieldStyle(.roundedBorder)
                        .lineLimit(2...4)
                        .font(.callout)
                }
                .frame(maxWidth: .infinity)

                VStack(alignment: .leading, spacing: 3) {
                    Text("Expected Answer")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    TextField(expectedPlaceholder, text: item.expected)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                }
                .frame(width: 185)
            }
        }
        .padding(10)
        .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
        )
    }

    private var footerToolbar: some View {
        HStack(spacing: 10) {
            Button("Add Question", systemImage: "plus") {
                draftItems.append(
                    EvalQuestionItem(category: "Custom", prompt: "", expected: "", matchMode: .auto)
                )
                validationMessage = nil
            }
            .controlSize(.regular)

            Button("Export .jsonl…", systemImage: "square.and.arrow.up") {
                guard let validItems = validatedItemsForCommit() else { return }
                do {
                    let encoded = try EvalJSONLParser.encodeToJSONL(validItems)
                    exportDocument = JSONLExportDocument(text: encoded)
                    showingFileExporter = true
                } catch {
                    validationMessage = "Could not encode .jsonl: \(error.localizedDescription)"
                }
            }
            .controlSize(.regular)

            Spacer()

            Button("Cancel", role: .cancel) {
                dismiss()
            }
            .keyboardShortcut(.cancelAction)

            Button("Save") {
                guard let validItems = validatedItemsForCommit() else { return }
                document.setCustomEvalItems(validItems, undoManager: undoManager)
                dismiss()
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.defaultAction)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    // MARK: - Helpers

    private var nonBlankCount: Int {
        draftItems.filter {
            !$0.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                && !$0.expected.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }.count
    }

    private func categoryBinding(for item: Binding<EvalQuestionItem>) -> Binding<String> {
        Binding(
            get: { item.wrappedValue.category.isEmpty ? "Custom" : item.wrappedValue.category },
            set: { item.wrappedValue.category = $0 }
        )
    }

    private func categoriesForItem(_ current: String) -> [String] {
        let resolved = current.isEmpty ? "Custom" : current
        if Self.categoryOptions.contains(resolved) {
            return Self.categoryOptions
        }
        return [resolved] + Self.categoryOptions
    }

    private func validatedItemsForCommit() -> [EvalQuestionItem]? {
        var cleaned: [EvalQuestionItem] = []

        for (index, item) in draftItems.enumerated() {
            let prompt = item.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
            let expected = item.expected.trimmingCharacters(in: .whitespacesAndNewlines)
            let category = item.category.trimmingCharacters(in: .whitespacesAndNewlines)

            if prompt.isEmpty && expected.isEmpty {
                continue
            }
            if prompt.isEmpty || expected.isEmpty {
                validationMessage = "Row #\(index + 1) must have both a question and an expected answer."
                return nil
            }
            cleaned.append(
                EvalQuestionItem(
                    id: item.id,
                    category: category.isEmpty ? "Custom" : category,
                    prompt: prompt,
                    expected: expected,
                    matchMode: item.matchMode
                )
            )
        }

        if cleaned.isEmpty {
            validationMessage = "Enter at least one complete question and expected answer before saving."
            return nil
        }

        validationMessage = nil
        return cleaned
    }

    private static func starterTemplateRows() -> [EvalQuestionItem] {
        [
            EvalQuestionItem(category: "Reasoning", prompt: "", expected: "", matchMode: .auto),
            EvalQuestionItem(category: "Arithmetic", prompt: "", expected: "", matchMode: .numeric),
            EvalQuestionItem(category: "Factual QA", prompt: "", expected: "", matchMode: .auto),
        ]
    }

    private static func placeholderPrompt(for index: Int) -> String {
        switch index {
        case 0: "e.g. A snail climbs 3m up a 10m well by day and slips 2m at night. Days to reach top?"
        case 1: "e.g. What is 23 * 19? Reply with only the integer."
        case 2: "e.g. What is the chemical symbol for Gold? Reply with only the symbol."
        default: "Enter evaluation prompt…"
        }
    }

    private static func placeholderExpected(for index: Int) -> String {
        switch index {
        case 0: "e.g. 8"
        case 1: "e.g. 437"
        case 2: "e.g. Au"
        default: "Expected value"
        }
    }
}
