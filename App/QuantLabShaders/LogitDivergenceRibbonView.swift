import Metal
import MetalKit
import SwiftUI

private struct RibbonFrameUniforms {
    var viewportSize: SIMD2<Float>
    var tokenCount: UInt32
    var selectedToken: Int32
    var hoveredToken: Int32
    var maxKL: Float
    var time: Float
    var reduceMotion: Float
}

private struct RibbonTokenSample {
    var klDivergence: Float
    var baselineEntropy: Float
    var candidateEntropy: Float
    var diverged: Float
}

/// 120fps Metal KL-divergence & entropy ribbon across generated tokens.
public struct LogitDivergenceRibbonView: View {
    public var steps: [TokenDiffStep]
    @Binding public var selectedStepIndex: Int

    @State private var hoveredStepIndex: Int?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(steps: [TokenDiffStep], selectedStepIndex: Binding<Int>) {
        self.steps = steps
        self._selectedStepIndex = selectedStepIndex
    }

    public var body: some View {
        GeometryReader { proxy in
            ZStack(alignment: .topTrailing) {
                RibbonMTKRepresentable(
                    steps: steps,
                    selectedStep: selectedStepIndex,
                    hoveredStep: hoveredStepIndex,
                    reduceMotion: reduceMotion
                )

                Color.clear
                    .contentShape(Rectangle())
                    .gesture(
                        DragGesture(minimumDistance: 0)
                            .onChanged { value in
                                if let idx = hitTest(location: value.location, width: proxy.size.width) {
                                    selectedStepIndex = idx
                                }
                            }
                    )
                    .onContinuousHover { phase in
                        switch phase {
                        case .active(let loc):
                            hoveredStepIndex = hitTest(location: loc, width: proxy.size.width)
                        case .ended:
                            hoveredStepIndex = nil
                        }
                    }

                if let idx = hoveredStepIndex ?? (steps.indices.contains(selectedStepIndex) ? selectedStepIndex : nil),
                   steps.indices.contains(idx) {
                    let step = steps[idx]
                    HStack(spacing: 10) {
                        Text("#\(step.stepIndex)")
                            .font(.caption.weight(.semibold))
                            .monospacedDigit()
                        Text("“\(step.baselineTokenText.trimmingCharacters(in: .newlines))”")
                            .font(.caption.monospaced())
                        Text(String(format: "KL %.4f", step.klDivergence))
                            .font(.caption)
                            .monospacedDigit()
                            .foregroundStyle(step.klDivergence > 0.15 ? .orange : .secondary)
                        if step.tokensDiverged {
                            Text("→ “\(step.candidateTokenText.trimmingCharacters(in: .newlines))”")
                                .font(.caption.monospaced())
                                .foregroundStyle(.orange)
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(.ultraThinMaterial, in: Capsule())
                    .padding(8)
                    .allowsHitTesting(false)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Token KL-Divergence Ribbon")
        .accessibilityValue(
            steps.indices.contains(selectedStepIndex)
            ? String(format: "Token %d, KL divergence %.4f", selectedStepIndex, steps[selectedStepIndex].klDivergence)
            : "No tokens sampled"
        )
    }

    private func hitTest(location: CGPoint, width: CGFloat) -> Int? {
        guard !steps.isEmpty, width > 0 else { return nil }
        let nx = max(0, min(1, location.x / width))
        if steps.count == 1 { return 0 }
        return Int((nx * Double(steps.count - 1)).rounded())
    }
}

private final class NonInteractiveRibbonMTKView: MTKView {
    override func hitTest(_ point: NSPoint) -> NSView? {
        nil
    }
}

private struct RibbonMTKRepresentable: NSViewRepresentable {
    var steps: [TokenDiffStep]
    var selectedStep: Int
    var hoveredStep: Int?
    var reduceMotion: Bool

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeNSView(context: Context) -> MTKView {
        let view = NonInteractiveRibbonMTKView()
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
        context.coordinator.update(steps: steps, selectedStep: selectedStep, hoveredStep: hoveredStep, reduceMotion: reduceMotion)
        return view
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: MTKView, context: Context) -> CGSize? {
        let width = proposal.width.flatMap { $0.isFinite ? $0 : nil } ?? 480
        let height = proposal.height.flatMap { $0.isFinite ? $0 : nil } ?? 112
        return CGSize(width: max(120, width), height: max(80, height))
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        nsView.preferredFramesPerSecond = reduceMotion ? 30 : 120
        context.coordinator.update(steps: steps, selectedStep: selectedStep, hoveredStep: hoveredStep, reduceMotion: reduceMotion)
    }

    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate {
        private var device: MTLDevice?
        private var commandQueue: MTLCommandQueue?
        private var pipelineState: MTLRenderPipelineState?
        private var sampleBuffer: MTLBuffer?
        private let startTime = CACurrentMediaTime()

        private var uniforms = RibbonFrameUniforms(
            viewportSize: .zero,
            tokenCount: 0,
            selectedToken: -1,
            hoveredToken: -1,
            maxKL: 0.25,
            time: 0,
            reduceMotion: 0
        )

        func setup(device: MTLDevice?) {
            guard let device else { return }
            self.device = device
            self.commandQueue = device.makeCommandQueue()

            guard let library = device.makeDefaultLibrary(),
                  let vertexFn = library.makeFunction(name: "topographyVertex"),
                  let fragmentFn = library.makeFunction(name: "ribbonFragment") else {
                return
            }

            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vertexFn
            desc.fragmentFunction = fragmentFn
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            self.pipelineState = try? device.makeRenderPipelineState(descriptor: desc)
        }

        func update(steps: [TokenDiffStep], selectedStep: Int, hoveredStep: Int?, reduceMotion: Bool) {
            uniforms.tokenCount = UInt32(steps.count)
            uniforms.selectedToken = Int32(selectedStep)
            uniforms.hoveredToken = Int32(hoveredStep ?? -1)
            uniforms.maxKL = Float(max(0.10, steps.map(\.klDivergence).max() ?? 0.25))
            uniforms.reduceMotion = reduceMotion ? 1.0 : 0.0

            let payload: [RibbonTokenSample] = steps.isEmpty
                ? [RibbonTokenSample(klDivergence: 0, baselineEntropy: 0, candidateEntropy: 0, diverged: 0)]
                : steps.map {
                    RibbonTokenSample(
                        klDivergence: Float($0.klDivergence),
                        baselineEntropy: Float($0.baselineEntropy),
                        candidateEntropy: Float($0.candidateEntropy),
                        diverged: $0.tokensDiverged ? 1.0 : 0.0
                    )
                }

            if let device {
                let bytes = payload.count * MemoryLayout<RibbonTokenSample>.stride
                if sampleBuffer == nil || sampleBuffer!.length < bytes {
                    sampleBuffer = device.makeBuffer(length: bytes, options: .storageModeShared)
                }
                sampleBuffer?.contents().copyMemory(from: payload, byteCount: bytes)
            }
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            uniforms.viewportSize = SIMD2<Float>(Float(size.width), Float(size.height))
        }

        func draw(in view: MTKView) {
            guard let pipelineState,
                  let commandQueue,
                  let sampleBuffer,
                  let descriptor = view.currentRenderPassDescriptor,
                  let drawable = view.currentDrawable,
                  let commandBuffer = commandQueue.makeCommandBuffer(),
                  let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                return
            }

            uniforms.viewportSize = SIMD2<Float>(Float(view.drawableSize.width), Float(view.drawableSize.height))
            uniforms.time = Float(CACurrentMediaTime() - startTime)

            encoder.setRenderPipelineState(pipelineState)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<RibbonFrameUniforms>.stride, index: 0)
            encoder.setFragmentBuffer(sampleBuffer, offset: 0, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
            encoder.endEncoding()

            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}
