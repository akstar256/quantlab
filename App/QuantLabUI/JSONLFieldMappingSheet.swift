import SwiftUI

/// Payload prepared when a `.jsonl` file requires manual key mapping.
public struct PendingJSONLMapping: Identifiable, Sendable {
    public let id = UUID()
    public let filePath: String
    public let fileName: String
    public let rawText: String
    public let availableKeys: [String]
    public let sampleValues: [String: String]
}

/// Native macOS sheet for mapping custom `.jsonl` keys to Question, Expected Answer, and optional Category.
public struct JSONLFieldMappingSheet: View {
    public let pending: PendingJSONLMapping
    @Bindable public var document: QuantLabDocument

    @Environment(\.dismiss) private var dismiss
    @Environment(\.undoManager) private var undoManager

    @State private var selectedQuestionKey: String
    @State private var selectedAnswerKey: String
    @State private var selectedCategoryKey: String
    @State private var errorMessage: String?

    private static let noCategorySentinel = "__quantlab_no_category__"

    public init(pending: PendingJSONLMapping, document: QuantLabDocument) {
        self.pending = pending
        self.document = document

        let keys = pending.availableKeys
        let first = keys.first ?? ""
        let second = keys.count > 1 ? keys[1] : first
        self._selectedQuestionKey = State(initialValue: first)
        self._selectedAnswerKey = State(initialValue: second)
        self._selectedCategoryKey = State(initialValue: Self.noCategorySentinel)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Map JSONL Fields")
                    .font(.headline)
                Text("QuantLab couldn't auto-detect standard prompt/answer keys in \(pending.fileName). Choose the fields to import.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)

            Divider()

            VStack(alignment: .leading, spacing: 14) {
                previewCard

                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                    GridRow {
                        Text("Question Field")
                            .font(.callout.weight(.medium))
                            .gridColumnAlignment(.trailing)
                        Picker("Question Field", selection: $selectedQuestionKey) {
                            ForEach(pending.availableKeys, id: \.self) { key in
                                Text(key).tag(key)
                            }
                        }
                        .labelsHidden()
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }

                    GridRow {
                        Text("Expected Answer Field")
                            .font(.callout.weight(.medium))
                        Picker("Expected Answer Field", selection: $selectedAnswerKey) {
                            ForEach(pending.availableKeys, id: \.self) { key in
                                Text(key).tag(key)
                            }
                        }
                        .labelsHidden()
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }

                    GridRow {
                        Text("Category Field")
                            .font(.callout.weight(.medium))
                        Picker("Category Field", selection: $selectedCategoryKey) {
                            Text("None (use \"Custom\")").tag(Self.noCategorySentinel)
                            ForEach(pending.availableKeys, id: \.self) { key in
                                Text(key).tag(key)
                            }
                        }
                        .labelsHidden()
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }

                if selectedQuestionKey == selectedAnswerKey {
                    Label("Question Field and Expected Answer Field must be different.", systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                } else if let errorMessage {
                    Label(errorMessage, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }
            .padding(16)

            Spacer(minLength: 0)

            Divider()

            HStack {
                Spacer()
                Button("Cancel", role: .cancel) {
                    dismiss()
                }
                .keyboardShortcut(.cancelAction)

                Button("Import") {
                    importWithMapping()
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(selectedQuestionKey.isEmpty || selectedAnswerKey.isEmpty || selectedQuestionKey == selectedAnswerKey)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
        }
        .frame(width: 520, height: 400)
    }

    private var previewCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("First Record Preview")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            ScrollView {
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(pending.availableKeys, id: \.self) { key in
                        HStack(alignment: .top, spacing: 8) {
                            Text(key)
                                .font(.caption.monospaced().weight(.semibold))
                                .foregroundStyle(.teal)
                                .frame(width: 110, alignment: .leading)
                                .lineLimit(1)
                                .truncationMode(.tail)

                            Text(pending.sampleValues[key] ?? "")
                                .font(.caption.monospaced())
                                .foregroundStyle(.primary)
                                .lineLimit(2)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }
                .padding(8)
            }
            .frame(height: 120)
            .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
            )
        }
    }

    private func importWithMapping() {
        let categoryKey = selectedCategoryKey == Self.noCategorySentinel ? nil : selectedCategoryKey
        do {
            let outcome = try EvalJSONLParser.parse(
                text: pending.rawText,
                questionKey: selectedQuestionKey,
                answerKey: selectedAnswerKey,
                categoryKey: categoryKey
            )
            switch outcome {
            case .parsed(let items, _):
                document.setImportedEvalSuite(
                    items: items,
                    filePath: pending.filePath,
                    fileName: pending.fileName,
                    undoManager: undoManager
                )
                dismiss()
            case .needsFieldMapping:
                errorMessage = "Could not resolve mapped fields in the first record."
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
