import Metal
import MetalKit
import SwiftUI

/// Uniforms matching `TopographyFrameUniforms` in `QuantLabShaders.metal`.
private struct TopographyFrameUniforms {
    var viewportSize: SIMD2<Float>
    var layerCount: UInt32
    var roleCount: UInt32
    var selectedLayer: Int32
    var selectedRole: Int32
    var hoveredLayer: Int32
    var hoveredRole: Int32
    var time: Float
    var reduceMotion: Float
}

/// Cell payload matching `TopographyCellData` in `QuantLabShaders.metal`.
private struct TopographyCellData {
    var normalizedSensitivity: Float
    var normalizedKurtosis: Float
    var effectiveBits: Float
    var isOverridden: Float
}

/// 120fps interactive Metal heatmap & outlier ridge topography across all transformer layers.
public struct WeightTopographyMetalView: View {
    public var architecture: ModelArchitectureProfile
    public var recipe: CompressionRecipe
    public var weightReport: WeightInspectionReport?
    @Binding public var selectedLayer: Int
    @Binding public var selectedRole: TransformerModuleRole
    public var onBrushCell: ((Int, TransformerModuleRole) -> Void)?
    public var onHoverCell: (((layer: Int, role: TransformerModuleRole)?) -> Void)?

    @State private var hoveredCell: (layer: Int, role: TransformerModuleRole)?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        architecture: ModelArchitectureProfile,
        recipe: CompressionRecipe,
        weightReport: WeightInspectionReport?,
        selectedLayer: Binding<Int>,
        selectedRole: Binding<TransformerModuleRole>,
        onBrushCell: ((Int, TransformerModuleRole) -> Void)? = nil,
        onHoverCell: (((layer: Int, role: TransformerModuleRole)?) -> Void)? = nil
    ) {
        self.architecture = architecture
        self.recipe = recipe
        self.weightReport = weightReport
        self._selectedLayer = selectedLayer
        self._selectedRole = selectedRole
        self.onBrushCell = onBrushCell
        self.onHoverCell = onHoverCell
    }

    public var body: some View {
        GeometryReader { proxy in
            ZStack {
                TopographyMTKRepresentable(
                    architecture: architecture,
                    recipe: recipe,
                    weightReport: weightReport,
                    selectedLayer: selectedLayer,
                    selectedRole: selectedRole,
                    hoveredCell: hoveredCell,
                    reduceMotion: reduceMotion
                )

                Color.clear
                    .contentShape(Rectangle())
                    .gesture(
                        DragGesture(minimumDistance: 0)
                            .onChanged { value in
                                if let hit = hitTest(location: value.location, size: proxy.size) {
                                    selectedLayer = hit.layer
                                    selectedRole = hit.role
                                    onBrushCell?(hit.layer, hit.role)
                                }
                            }
                    )
                    .onContinuousHover { phase in
                        switch phase {
                        case .active(let location):
                            let next = hitTest(location: location, size: proxy.size)
                            hoveredCell = next
                            onHoverCell?(next)
                        case .ended:
                            hoveredCell = nil
                            onHoverCell?(nil)
                        }
                    }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Layer Weight Topography Heatmap")
        .accessibilityValue("Selected Layer \(selectedLayer) \(selectedRole.shortLabel), \(recipe.format(forLayer: selectedLayer, role: selectedRole).displayName)")
    }

    private func hitTest(location: CGPoint, size: CGSize) -> (layer: Int, role: TransformerModuleRole)? {
        guard size.width > 0, size.height > 0 else { return nil }
        let nx = max(0, min(0.9999, location.x / size.width))
        let ny = max(0, min(0.9999, location.y / size.height))
        let layer = Int(nx * Double(architecture.numLayers))
        let roles = TransformerModuleRole.allCases
        let roleIdx = Int(ny * Double(roles.count))
        guard layer >= 0, layer < architecture.numLayers, roleIdx >= 0, roleIdx < roles.count else {
            return nil
        }
        return (layer, roles[roleIdx])
    }
}

private final class NonInteractiveTopographyMTKView: MTKView {
    override func hitTest(_ point: NSPoint) -> NSView? {
        nil
    }
}

private struct TopographyMTKRepresentable: NSViewRepresentable {
    var architecture: ModelArchitectureProfile
    var recipe: CompressionRecipe
    var weightReport: WeightInspectionReport?
    var selectedLayer: Int
    var selectedRole: TransformerModuleRole
    var hoveredCell: (layer: Int, role: TransformerModuleRole)?
    var reduceMotion: Bool

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeNSView(context: Context) -> MTKView {
        let view = NonInteractiveTopographyMTKView()
        view.device = MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm
        view.preferredFramesPerSecond = reduceMotion ? 30 : 120
        view.enableSetNeedsDisplay = false
        view.isPaused = false
        view.delegate = context.coordinator
        view.setContentHuggingPriority(.defaultLow, for: .horizontal)
        view.setContentHuggingPriority(.defaultLow, for: .vertical)
        view.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        view.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
        context.coordinator.setup(device: view.device)
        context.coordinator.update(
            architecture: architecture,
            recipe: recipe,
            weightReport: weightReport,
            selectedLayer: selectedLayer,
            selectedRole: selectedRole,
            hoveredCell: hoveredCell,
            reduceMotion: reduceMotion
        )
        return view
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: MTKView, context: Context) -> CGSize? {
        let width = proposal.width.flatMap { $0.isFinite ? $0 : nil } ?? 480
        let height = proposal.height.flatMap { $0.isFinite ? $0 : nil } ?? 340
        return CGSize(width: max(120, width), height: max(220, height))
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        nsView.preferredFramesPerSecond = reduceMotion ? 30 : 120
        context.coordinator.update(
            architecture: architecture,
            recipe: recipe,
            weightReport: weightReport,
            selectedLayer: selectedLayer,
            selectedRole: selectedRole,
            hoveredCell: hoveredCell,
            reduceMotion: reduceMotion
        )
    }

    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate {
        private var device: MTLDevice?
        private var commandQueue: MTLCommandQueue?
        private var pipelineState: MTLRenderPipelineState?
        private var cellBuffer: MTLBuffer?

        private var uniforms = TopographyFrameUniforms(
            viewportSize: .zero,
            layerCount: 28,
            roleCount: 7,
            selectedLayer: 0,
            selectedRole: 0,
            hoveredLayer: -1,
            hoveredRole: -1,
            time: 0,
            reduceMotion: 0
        )
        private let startTime = CACurrentMediaTime()

        func setup(device: MTLDevice?) {
            guard let device else { return }
            self.device = device
            self.commandQueue = device.makeCommandQueue()

            guard let library = device.makeDefaultLibrary(),
                  let vertexFn = library.makeFunction(name: "topographyVertex"),
                  let fragmentFn = library.makeFunction(name: "topographyFragment") else {
                return
            }

            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vertexFn
            desc.fragmentFunction = fragmentFn
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            self.pipelineState = try? device.makeRenderPipelineState(descriptor: desc)
        }

        func update(
            architecture: ModelArchitectureProfile,
            recipe: CompressionRecipe,
            weightReport: WeightInspectionReport?,
            selectedLayer: Int,
            selectedRole: TransformerModuleRole,
            hoveredCell: (layer: Int, role: TransformerModuleRole)?,
            reduceMotion: Bool
        ) {
            let roles = TransformerModuleRole.allCases
            let layerCount = max(1, architecture.numLayers)
            let roleCount = roles.count

            uniforms.layerCount = UInt32(layerCount)
            uniforms.roleCount = UInt32(roleCount)
            uniforms.selectedLayer = Int32(selectedLayer)
            uniforms.selectedRole = Int32(roles.firstIndex(of: selectedRole) ?? 0)
            uniforms.hoveredLayer = Int32(hoveredCell?.layer ?? -1)
            uniforms.hoveredRole = Int32(hoveredCell.flatMap { roles.firstIndex(of: $0.role) } ?? -1)
            uniforms.reduceMotion = reduceMotion ? 1.0 : 0.0

            let maxSens = Float(max(0.01, weightReport?.maxSensitivity ?? 1.0))
            let maxKurt = Float(max(0.5, weightReport?.maxKurtosis ?? 4.0))

            var cells: [TopographyCellData] = []
            cells.reserveCapacity(layerCount * roleCount)

            for l in 0..<layerCount {
                for r in roles {
                    let fmt = recipe.format(forLayer: l, role: r)
                    let stats = weightReport?.stats(layer: l, role: r)
                    let normSens: Float
                    let normKurt: Float
                    if let stats {
                        normSens = min(1.0, max(0.0, Float(stats.sensitivityScore) / maxSens))
                        normKurt = min(1.0, max(0.0, Float(max(0.0, stats.excessKurtosis)) / maxKurt))
                    } else {
                        // Before inspection runs, show neutral uniform baseline weighted by bit compression risk
                        let bitFactor = Float(max(0.0, (16.0 - fmt.effectiveBitsPerWeight) / 16.0))
                        normSens = 0.15 + 0.25 * bitFactor
                        normKurt = 0.12
                    }
                    let overridden: Float = (fmt != recipe.defaultWeightFormat) ? 1.0 : 0.0
                    cells.append(
                        TopographyCellData(
                            normalizedSensitivity: normSens,
                            normalizedKurtosis: normKurt,
                            effectiveBits: Float(fmt.effectiveBitsPerWeight),
                            isOverridden: overridden
                        )
                    )
                }
            }

            if let device, !cells.isEmpty {
                let byteCount = cells.count * MemoryLayout<TopographyCellData>.stride
                if cellBuffer == nil || cellBuffer!.length < byteCount {
                    cellBuffer = device.makeBuffer(length: byteCount, options: .storageModeShared)
                }
                cellBuffer?.contents().copyMemory(from: cells, byteCount: byteCount)
            }
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            uniforms.viewportSize = SIMD2<Float>(Float(size.width), Float(size.height))
        }

        func draw(in view: MTKView) {
            guard let pipelineState,
                  let commandQueue,
                  let cellBuffer,
                  let descriptor = view.currentRenderPassDescriptor,
                  let drawable = view.currentDrawable,
                  let commandBuffer = commandQueue.makeCommandBuffer(),
                  let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                return
            }

            uniforms.viewportSize = SIMD2<Float>(Float(view.drawableSize.width), Float(view.drawableSize.height))
            uniforms.time = Float(CACurrentMediaTime() - startTime)

            encoder.setRenderPipelineState(pipelineState)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<TopographyFrameUniforms>.stride, index: 0)
            encoder.setFragmentBuffer(cellBuffer, offset: 0, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
            encoder.endEncoding()

            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}
