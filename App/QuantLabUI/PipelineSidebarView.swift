import SwiftUI
import UniformTypeIdentifiers

/// Left sidebar: model bundle selection, recipe presets, SwiftUI 27 reorderable pipeline stages, and live memory budget.
public struct PipelineSidebarView: View {
    @Bindable public var document: QuantLabDocument
    @Bindable public var session: QuantLabSessionViewModel

    @Environment(\.undoManager) private var undoManager
    @State private var importingCheckpoint = false
    @State private var importingBaselineAsset = false
    @State private var importingCandidateAsset = false
    @State private var showingCheckpointInfo = false

    public init(document: QuantLabDocument, session: QuantLabSessionViewModel) {
        self.document = document
        self.session = session
    }

    public var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    modelSourcesSection
                    Divider()
                    recipeConfigSection
                    Divider()
                    pipelineStagesSection
                }
                .padding(14)
            }
            .swipeActionsContainer()

            Divider()

            MemoryPressureGaugeView(
                estimate: session.activeMemoryEstimate,
                liveMemory: session.liveMemory
            )
            .padding(14)
            .background(.bar)
        }
        .navigationTitle("QuantLab")
        .fileImporter(
            isPresented: $importingCheckpoint,
            allowedContentTypes: [.folder],
            allowsMultipleSelection: false
        ) { result in
            if case .success(let urls) = result, let url = urls.first {
                session.selectCheckpointFolder(url)
            }
        }
        .fileImporter(
            isPresented: $importingBaselineAsset,
            allowedContentTypes: [.folder, .item],
            allowsMultipleSelection: false
        ) { result in
            if case .success(let urls) = result, let url = urls.first {
                Task { await session.registerCustomAsset(at: url, asBaseline: true) }
            }
        }
        .fileImporter(
            isPresented: $importingCandidateAsset,
            allowedContentTypes: [.folder, .item],
            allowsMultipleSelection: false
        ) { result in
            if case .success(let urls) = result, let url = urls.first {
                Task { await session.registerCustomAsset(at: url, asBaseline: false) }
            }
        }
    }

    // MARK: - Sections

    private var modelSourcesSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Models & Bundles")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .textCase(.uppercase)
                Spacer()
                Button("Refresh", systemImage: "arrow.clockwise") {
                    Task { await session.refreshDiscoveredAssets() }
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .controlSize(.small)
                .help("Scan exports directory for .aimodel bundles")
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Baseline (FP16 / BF16)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack(spacing: 6) {
                    Picker("Baseline Bundle", selection: Binding(
                        get: { document.baselineAssetPath ?? "" },
                        set: { newVal in
                            document.setBaselineAssetPath(newVal.isEmpty ? nil : newVal, undoManager: undoManager)
                        }
                    )) {
                        Text("None").tag("")
                        ForEach(document.discoveredAssets) { asset in
                            Text("\(asset.displayName) (\(String(format: "%.2f GB", asset.diskSizeGB)))")
                                .tag(asset.bundleDirectoryPath)
                        }
                    }
                    .labelsHidden()
                    .help(baselineTooltip)

                    Button("Choose…", systemImage: "folder") {
                        importingBaselineAsset = true
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .help("Choose baseline .aimodel folder…")
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Candidate (.aimodel)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack(spacing: 6) {
                    Picker("Candidate Bundle", selection: Binding(
                        get: { document.candidateAssetPath ?? "" },
                        set: { newVal in
                            document.setCandidateAssetPath(newVal.isEmpty ? nil : newVal, undoManager: undoManager)
                        }
                    )) {
                        Text("None").tag("")
                        ForEach(document.discoveredAssets) { asset in
                            Text("\(asset.displayName) (\(String(format: "%.2f GB", asset.diskSizeGB)))")
                                .tag(asset.bundleDirectoryPath)
                        }
                    }
                    .labelsHidden()
                    .help(candidateTooltip)

                    Button("Choose…", systemImage: "folder") {
                        importingCandidateAsset = true
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .help("Choose candidate .aimodel folder…")
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    Text("Weights Checkpoint")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("Model & Export Compatibility", systemImage: "info.circle") {
                        showingCheckpointInfo.toggle()
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .controlSize(.mini)
                    .foregroundStyle(.secondary)
                    .help("View model compatibility and export pre-flight checks")
                    .popover(isPresented: $showingCheckpointInfo, arrowEdge: .trailing) {
                        ModelCompatibilityInfoPopover(document: document, session: session)
                    }
                    Spacer()
                    Button("Browse…") {
                        importingCheckpoint = true
                    }
                    .buttonStyle(.link)
                    .font(.caption)
                }
                Text(checkpointDisplayLabel)
                    .font(.caption2.monospaced())
                    .foregroundStyle(document.hfCheckpointPath == nil ? .orange : .secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
    }

    private var recipeConfigSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Compression Recipe")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)

            VStack(alignment: .leading, spacing: 4) {
                Text("Preset")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("Preset", selection: Binding(
                    get: { document.recipe.preset },
                    set: { preset in
                        if preset != .custom {
                            document.applyPreset(preset, undoManager: undoManager)
                        }
                    }
                )) {
                    ForEach(RecipePresetKind.allCases) { kind in
                        Text(kind.displayName).tag(kind)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            HStack(alignment: .top, spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Platform")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker("Platform", selection: Binding(
                        get: { document.recipe.targetPlatform },
                        set: { platform in
                            var next = document.recipe
                            next.targetPlatform = platform
                            if platform == .iOS && next.defaultWeightFormat == .int4PerBlock(blockSize: 32) {
                                next.defaultWeightFormat = .palettized(bits: 3, groupSize: 16)
                            } else if platform == .macOS {
                                if case .palettized = next.defaultWeightFormat {
                                    next.defaultWeightFormat = .int4PerBlock(blockSize: 32)
                                }
                            }
                            document.applyRecipe(next, undoManager: undoManager, actionName: "Change Target Platform")
                        }
                    )) {
                        ForEach(CompressionTargetPlatform.allCases) { platform in
                            Text(platform.rawValue).tag(platform)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                VStack(alignment: .leading, spacing: 4) {
                    Text("Mode")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker("Mode", selection: Binding(
                        get: { document.recipe.executionMode },
                        set: { mode in
                            var next = document.recipe
                            next.executionMode = mode
                            if mode == .eager {
                                next.kvCacheFormat = .none
                                if let idx = next.stages.firstIndex(where: { $0.kind == .kvCacheQuantization }) {
                                    next.stages[idx].isEnabled = false
                                }
                            }
                            document.applyRecipe(next, undoManager: undoManager, actionName: "Change Execution Mode")
                        }
                    )) {
                        Text("Eager").tag(CoreAIExecutionMode.eager)
                        Text("Graph").tag(CoreAIExecutionMode.graph)
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Compute Precision")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("Compute Precision", selection: Binding(
                    get: { document.recipe.computePrecision },
                    set: { precision in
                        var next = document.recipe
                        next.computePrecision = precision
                        document.applyRecipe(next, undoManager: undoManager, actionName: "Change Compute Precision")
                    }
                )) {
                    ForEach(CoreAIComputePrecision.allCases) { precision in
                        Text(precision.displayName).tag(precision)
                    }
                }
                .labelsHidden()
                .pickerStyle(.segmented)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Default Format")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("Default Format", selection: Binding(
                    get: { document.recipe.defaultWeightFormat },
                    set: { fmt in
                        var next = document.recipe
                        next.defaultWeightFormat = fmt
                        next.preset = .custom
                        document.applyRecipe(next, undoManager: undoManager, actionName: "Set Default Bit Format")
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

            VStack(alignment: .leading, spacing: 4) {
                Text("KV Cache")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("KV Cache", selection: Binding(
                    get: { document.recipe.kvCacheFormat },
                    set: { kv in
                        document.setKVFormat(kv, undoManager: undoManager)
                    }
                )) {
                    ForEach(KVCacheQuantFormat.allCases) { kv in
                        Text(kv.displayName).tag(kv)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Context Length")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("Context Length", selection: Binding<Int?>(
                    get: { document.recipe.maxContextLength },
                    set: { maxCtx in
                        var next = document.recipe
                        next.maxContextLength = maxCtx
                        document.applyRecipe(next, undoManager: undoManager, actionName: "Set Export Context Length")
                    }
                )) {
                    Text("Model Default").tag(Int?.none)
                    Text("4K (4096)").tag(Optional(4096))
                    Text("8K (8192)").tag(Optional(8192))
                    Text("16K (16384)").tag(Optional(16384))
                    Text("32K (32768)").tag(Optional(32768))
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .frame(maxWidth: .infinity, alignment: .leading)

                if document.recipe.maxContextLength == nil && isLongContextArchitecture {
                    Text("Tip: Cap to 8K or 4K for faster exports & smaller KV cache on long-context models.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    private var pipelineStagesSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Pipeline Order")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .textCase(.uppercase)
                Spacer()
                Text("Drag to reorder")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }

            LazyVStack(spacing: 6) {
                ForEach(document.recipe.stages) { stage in
                    stageRow(stage)
                        .swipeActions(edge: .trailing, allowsFullSwipe: true) {
                            Button(stage.isEnabled ? "Disable" : "Enable") {
                                document.setStageEnabled(stage.kind, isEnabled: !stage.isEnabled, undoManager: undoManager)
                            }
                            .tint(stage.isEnabled ? .orange : .teal)
                        }
                }
                .reorderable()
            }
            .reorderContainer(for: CompressionPipelineStage.self) { difference in
                var next = document.recipe
                difference.apply(to: &next.stages)
                document.applyRecipe(next, undoManager: undoManager, actionName: "Reorder Pipeline Stages")
            }
        }
    }

    private func stageRow(_ stage: CompressionPipelineStage) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "line.3.horizontal")
                .font(.caption2)
                .foregroundStyle(.tertiary)

            Image(systemName: stage.kind.systemImage)
                .font(.caption)
                .foregroundStyle(stage.isEnabled ? Color.accentColor : Color.secondary)
                .frame(width: 16)

            VStack(alignment: .leading, spacing: 2) {
                Text(stage.kind.title)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(stage.isEnabled ? .primary : .secondary)
                    .lineLimit(1)
                Text(stage.kind.detail)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }

            Spacer(minLength: 4)

            Toggle("Enable \(stage.kind.title)", isOn: Binding(
                get: { stage.isEnabled },
                set: { enabled in
                    document.setStageEnabled(stage.kind, isEnabled: enabled, undoManager: undoManager)
                }
            ))
            .labelsHidden()
            .toggleStyle(.switch)
            .controlSize(.mini)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(stage.isEnabled ? Color.primary.opacity(0.05) : Color.primary.opacity(0.02))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
        )
        .accessibilityElement(children: .combine)
    }

    private var isLongContextArchitecture: Bool {
        let archLower = document.architecture.architectureName.lowercased()
        let modelLower = document.architecture.modelID.lowercased()
        if document.architecture.maxContextLength >= 65_536 {
            return true
        }
        let longContextTokens = ["qwen3.5", "qwen3_5", "qwen3.6", "qwen3_6", "qwen3.8", "qwen3_8", "qwen3next", "gemma3", "gemma-3", "gemma_3", "phi-4", "phi4", "phi_4"]
        return longContextTokens.contains { archLower.contains($0) || modelLower.contains($0) }
    }

    private var checkpointDisplayLabel: String {
        guard let path = document.hfCheckpointPath else {
            return "Not found (select HF checkpoint folder…)"
        }
        return URL(fileURLWithPath: path).deletingLastPathComponent().deletingLastPathComponent().lastPathComponent
            + "/…/" + URL(fileURLWithPath: path).lastPathComponent
    }

    private var baselineTooltip: String {
        session.baselineAssetDescriptor?.displayName
            ?? document.baselineAssetPath.map { URL(fileURLWithPath: $0).lastPathComponent }
            ?? "No baseline bundle selected"
    }

    private var candidateTooltip: String {
        session.candidateAssetDescriptor?.displayName
            ?? document.candidateAssetPath.map { URL(fileURLWithPath: $0).lastPathComponent }
            ?? "No candidate bundle selected"
    }
}

private extension ReorderDifference where CollectionID == ReorderableSingleCollectionIdentifier {
    func apply<C>(to collection: inout C)
        where C: RangeReplaceableCollection,
              C.Element: Identifiable,
              C.Element.ID == ItemID
    {
        let moving = Set(sources)
        guard !moving.isEmpty else { return }

        var moved: [C.Element] = []
        moved.reserveCapacity(moving.count)
        collection.removeAll { element in
            guard moving.contains(element.id) else { return false }
            moved.append(element)
            return true
        }

        switch destination.position {
        case .before(let id):
            let index = collection.firstIndex { $0.id == id } ?? collection.endIndex
            collection.insert(contentsOf: moved, at: index)
        case .end:
            collection.append(contentsOf: moved)
        }
    }
}
