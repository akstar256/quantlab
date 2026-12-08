import SwiftUI

struct ContentView: View {
    @Bindable var document: QuantLabDocument

    @Environment(\.undoManager) private var undoManager
    @State private var session: QuantLabSessionViewModel
    @State private var inspectorPresented = true
    @State private var columnVisibility: NavigationSplitViewVisibility = .all

    init(document: QuantLabDocument) {
        self.document = document
        self._session = State(initialValue: QuantLabSessionViewModel(document: document))
    }

    var body: some View {
        NavigationSplitView(columnVisibility: $columnVisibility) {
            PipelineSidebarView(document: document, session: session)
                .navigationSplitViewColumnWidth(min: 280, ideal: 300, max: 350)
        } detail: {
            CockpitStageView(document: document, session: session)
                .inspector(isPresented: $inspectorPresented) {
                    LayerInspectorView(document: document, session: session)
                        .inspectorColumnWidth(min: 295, ideal: 325, max: 380)
                }
        }
        .toolbar {
            ToolbarItemGroup {
                Button("Inspect Weights", systemImage: "waveform.and.magnifyingglass") {
                    session.runWeightInspection()
                }
                .disabled(session.isInspectingWeights)

                Button("Run Live Diff", systemImage: "play.fill") {
                    session.selectedTab = .logitDiff
                    session.runLogitDiffComparison()
                }
                .disabled(session.isRunningLogitDiff || document.candidateAssetPath == nil)
            }
            .visibilityPriority(.high)

            ToolbarItemGroup {
                Button("Evaluate", systemImage: "checkmark.seal") {
                    session.selectedTab = .pareto
                    session.runAppleEvaluations(evaluateBaselineToo: false)
                }
                .disabled(session.isRunningEvaluation || document.candidateAssetPath == nil)

                Button("Inspect Bundle", systemImage: "doc.text.magnifyingglass") {
                    Task { await session.inspectCandidateAssetWithCoreAIBuild() }
                }
                .disabled(document.candidateAssetPath == nil && document.baselineAssetPath == nil)
            }
            .visibilityPriority(.low)

            ToolbarItem(placement: .primaryAction) {
                Button("Inspector", systemImage: "sidebar.right") {
                    inspectorPresented.toggle()
                }
                .help("Toggle Layer Inspector")
            }
            .visibilityPriority(.high)
        }
        .task {
            session.undoManager = undoManager
            await session.refreshDiscoveredAssets()
        }
        .onChange(of: undoManager) { _, newUndo in
            session.undoManager = newUndo
        }
        .onDisappear {
            session.stopBackgroundPolling()
        }
        .sheet(isPresented: $session.showingAssetInspectSheet) {
            CoreAIInspectSheet(output: session.assetInspectOutput)
        }
        .frame(minWidth: 1180, minHeight: 720)
    }
}

private struct CoreAIInspectSheet: View {
    var output: String
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("xcrun coreai-build inspect", systemImage: "doc.text.magnifyingglass")
                    .font(.headline)
                Spacer()
                Button("Done") {
                    dismiss()
                }
                .keyboardShortcut(.cancelAction)
            }

            ScrollView {
                Text(output)
                    .font(.system(size: 12, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
            }
            .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
        }
        .padding(18)
        .frame(width: 680, height: 480)
    }
}