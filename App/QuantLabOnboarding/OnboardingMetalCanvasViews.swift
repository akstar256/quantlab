import Metal
import MetalKit
import SwiftUI

private final class NonInteractiveOnboardingMTKView: MTKView {
    override func hitTest(_ point: NSPoint) -> NSView? {
        nil
    }
}

// MARK: - Stage 1: Real-Time Quantization Step-Field Wave

private struct OnboardingWaveUniforms {
    var viewportSize: SIMD2<Float>
    var pointerUV: SIMD2<Float>
    var quantizeAmount: Float
    var stepLevels: Float
    var time: Float
    var reduceMotion: Float
}

public struct OnboardingQuantizeWaveMetalView: NSViewRepresentable {
    public var quantizeAmount: Double
    public var stepLevels: Double
    public var pointerUV: CGPoint?
    public var reduceMotion: Bool

    public init(
        quantizeAmount: Double,
        stepLevels: Double,
        pointerUV: CGPoint?,
        reduceMotion: Bool
    ) {
        self.quantizeAmount = quantizeAmount
        self.stepLevels = stepLevels
        self.pointerUV = pointerUV
        self.reduceMotion = reduceMotion
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    public func makeNSView(context: Context) -> MTKView {
        let view = NonInteractiveOnboardingMTKView()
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
            quantizeAmount: quantizeAmount,
            stepLevels: stepLevels,
            pointerUV: pointerUV,
            reduceMotion: reduceMotion
        )
        return view
    }

    public func sizeThatFits(_ proposal: ProposedViewSize, nsView: MTKView, context: Context) -> CGSize? {
        let width = proposal.width.flatMap { $0.isFinite ? $0 : nil } ?? 840
        let height = proposal.height.flatMap { $0.isFinite ? $0 : nil } ?? 250
        return CGSize(width: max(200, width), height: max(120, height))
    }

    public func updateNSView(_ nsView: MTKView, context: Context) {
        nsView.preferredFramesPerSecond = reduceMotion ? 30 : 120
        context.coordinator.update(
            quantizeAmount: quantizeAmount,
            stepLevels: stepLevels,
            pointerUV: pointerUV,
            reduceMotion: reduceMotion
        )
    }

    public static func dismantleNSView(_ nsView: MTKView, coordinator: Coordinator) {
        nsView.isPaused = true
        nsView.delegate = nil
    }

    @MainActor
    public final class Coordinator: NSObject, MTKViewDelegate {
        private var commandQueue: MTLCommandQueue?
        private var pipelineState: MTLRenderPipelineState?
        private let startTime = CACurrentMediaTime()

        private var uniforms = OnboardingWaveUniforms(
            viewportSize: .zero,
            pointerUV: SIMD2<Float>(-1, -1),
            quantizeAmount: 0,
            stepLevels: 256,
            time: 0,
            reduceMotion: 0
        )

        func setup(device: MTLDevice?) {
            guard let device else { return }
            self.commandQueue = device.makeCommandQueue()

            guard let library = device.makeDefaultLibrary(),
                  let vertexFn = library.makeFunction(name: "onboardingQuadVertex"),
                  let fragmentFn = library.makeFunction(name: "onboardingQuantizeWaveFragment") else {
                return
            }

            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vertexFn
            desc.fragmentFunction = fragmentFn
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            self.pipelineState = try? device.makeRenderPipelineState(descriptor: desc)
        }

        func update(quantizeAmount: Double, stepLevels: Double, pointerUV: CGPoint?, reduceMotion: Bool) {
            uniforms.quantizeAmount = Float(min(1, max(0, quantizeAmount)))
            uniforms.stepLevels = Float(max(3, stepLevels))
            if let pt = pointerUV {
                uniforms.pointerUV = SIMD2<Float>(Float(pt.x), Float(pt.y))
            } else {
                uniforms.pointerUV = SIMD2<Float>(-1, -1)
            }
            uniforms.reduceMotion = reduceMotion ? 1.0 : 0.0
        }

        public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            uniforms.viewportSize = SIMD2<Float>(Float(size.width), Float(size.height))
        }

        public func draw(in view: MTKView) {
            guard let pipelineState,
                  let commandQueue,
                  let descriptor = view.currentRenderPassDescriptor,
                  let drawable = view.currentDrawable,
                  let commandBuffer = commandQueue.makeCommandBuffer(),
                  let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                return
            }

            uniforms.viewportSize = SIMD2<Float>(Float(view.drawableSize.width), Float(view.drawableSize.height))
            uniforms.time = Float(CACurrentMediaTime() - startTime)

            encoder.setRenderPipelineState(pipelineState)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<OnboardingWaveUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
            encoder.endEncoding()

            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}

// MARK: - Stage 2: Interactive 16-Column Mini Layer Topography

private struct OnboardingMiniTopoUniforms {
    var viewportSize: SIMD2<Float>
    var columnCount: UInt32
    var rowCount: UInt32
    var selectedColumn: Int32
    var hoveredColumn: Int32
    var outlierMask: UInt32
    var pinnedMask: UInt32
    var time: Float
    var reduceMotion: Float
}

public struct OnboardingMiniTopographyMetalView: NSViewRepresentable {
    public var columnCount: Int
    public var rowCount: Int
    public var selectedColumn: Int
    public var hoveredColumn: Int?
    public var outlierMask: UInt32
    public var pinnedMask: UInt32
    public var reduceMotion: Bool

    public init(
        columnCount: Int,
        rowCount: Int,
        selectedColumn: Int,
        hoveredColumn: Int?,
        outlierMask: UInt32,
        pinnedMask: UInt32,
        reduceMotion: Bool
    ) {
        self.columnCount = columnCount
        self.rowCount = rowCount
        self.selectedColumn = selectedColumn
        self.hoveredColumn = hoveredColumn
        self.outlierMask = outlierMask
        self.pinnedMask = pinnedMask
        self.reduceMotion = reduceMotion
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    public func makeNSView(context: Context) -> MTKView {
        let view = NonInteractiveOnboardingMTKView()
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
            columnCount: columnCount,
            rowCount: rowCount,
            selectedColumn: selectedColumn,
            hoveredColumn: hoveredColumn,
            outlierMask: outlierMask,
            pinnedMask: pinnedMask,
            reduceMotion: reduceMotion
        )
        return view
    }

    public func sizeThatFits(_ proposal: ProposedViewSize, nsView: MTKView, context: Context) -> CGSize? {
        let width = proposal.width.flatMap { $0.isFinite ? $0 : nil } ?? 840
        let height = proposal.height.flatMap { $0.isFinite ? $0 : nil } ?? 210
        return CGSize(width: max(200, width), height: max(120, height))
    }

    public func updateNSView(_ nsView: MTKView, context: Context) {
        nsView.preferredFramesPerSecond = reduceMotion ? 30 : 120
        context.coordinator.update(
            columnCount: columnCount,
            rowCount: rowCount,
            selectedColumn: selectedColumn,
            hoveredColumn: hoveredColumn,
            outlierMask: outlierMask,
            pinnedMask: pinnedMask,
            reduceMotion: reduceMotion
        )
    }

    public static func dismantleNSView(_ nsView: MTKView, coordinator: Coordinator) {
        nsView.isPaused = true
        nsView.delegate = nil
    }

    @MainActor
    public final class Coordinator: NSObject, MTKViewDelegate {
        private var commandQueue: MTLCommandQueue?
        private var pipelineState: MTLRenderPipelineState?
        private let startTime = CACurrentMediaTime()

        private var uniforms = OnboardingMiniTopoUniforms(
            viewportSize: .zero,
            columnCount: 16,
            rowCount: 5,
            selectedColumn: 3,
            hoveredColumn: -1,
            outlierMask: 0,
            pinnedMask: 0,
            time: 0,
            reduceMotion: 0
        )

        func setup(device: MTLDevice?) {
            guard let device else { return }
            self.commandQueue = device.makeCommandQueue()

            guard let library = device.makeDefaultLibrary(),
                  let vertexFn = library.makeFunction(name: "onboardingQuadVertex"),
                  let fragmentFn = library.makeFunction(name: "onboardingTopographyFragment") else {
                return
            }

            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vertexFn
            desc.fragmentFunction = fragmentFn
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            self.pipelineState = try? device.makeRenderPipelineState(descriptor: desc)
        }

        func update(
            columnCount: Int,
            rowCount: Int,
            selectedColumn: Int,
            hoveredColumn: Int?,
            outlierMask: UInt32,
            pinnedMask: UInt32,
            reduceMotion: Bool
        ) {
            uniforms.columnCount = UInt32(max(1, columnCount))
            uniforms.rowCount = UInt32(max(1, rowCount))
            uniforms.selectedColumn = Int32(selectedColumn)
            uniforms.hoveredColumn = Int32(hoveredColumn ?? -1)
            uniforms.outlierMask = outlierMask
            uniforms.pinnedMask = pinnedMask
            uniforms.reduceMotion = reduceMotion ? 1.0 : 0.0
        }

        public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            uniforms.viewportSize = SIMD2<Float>(Float(size.width), Float(size.height))
        }

        public func draw(in view: MTKView) {
            guard let pipelineState,
                  let commandQueue,
                  let descriptor = view.currentRenderPassDescriptor,
                  let drawable = view.currentDrawable,
                  let commandBuffer = commandQueue.makeCommandBuffer(),
                  let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                return
            }

            uniforms.viewportSize = SIMD2<Float>(Float(view.drawableSize.width), Float(view.drawableSize.height))
            uniforms.time = Float(CACurrentMediaTime() - startTime)

            encoder.setRenderPipelineState(pipelineState)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<OnboardingMiniTopoUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
            encoder.endEncoding()

            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}

// MARK: - Stage 3: Live KL-Divergence Ribbon

private struct OnboardingRibbonUniforms {
    var viewportSize: SIMD2<Float>
    var tokenCount: UInt32
    var selectedToken: Int32
    var time: Float
    var reduceMotion: Float
}

public struct OnboardingKLRibbonMetalView: NSViewRepresentable {
    public var tokenCount: Int
    public var selectedToken: Int
    public var reduceMotion: Bool

    public init(tokenCount: Int, selectedToken: Int, reduceMotion: Bool) {
        self.tokenCount = tokenCount
        self.selectedToken = selectedToken
        self.reduceMotion = reduceMotion
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    public func makeNSView(context: Context) -> MTKView {
        let view = NonInteractiveOnboardingMTKView()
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
        context.coordinator.update(tokenCount: tokenCount, selectedToken: selectedToken, reduceMotion: reduceMotion)
        return view
    }

    public func sizeThatFits(_ proposal: ProposedViewSize, nsView: MTKView, context: Context) -> CGSize? {
        let width = proposal.width.flatMap { $0.isFinite ? $0 : nil } ?? 840
        let height = proposal.height.flatMap { $0.isFinite ? $0 : nil } ?? 120
        return CGSize(width: max(200, width), height: max(84, height))
    }

    public func updateNSView(_ nsView: MTKView, context: Context) {
        nsView.preferredFramesPerSecond = reduceMotion ? 30 : 120
        context.coordinator.update(tokenCount: tokenCount, selectedToken: selectedToken, reduceMotion: reduceMotion)
    }

    public static func dismantleNSView(_ nsView: MTKView, coordinator: Coordinator) {
        nsView.isPaused = true
        nsView.delegate = nil
    }

    @MainActor
    public final class Coordinator: NSObject, MTKViewDelegate {
        private var commandQueue: MTLCommandQueue?
        private var pipelineState: MTLRenderPipelineState?
        private let startTime = CACurrentMediaTime()

        private var uniforms = OnboardingRibbonUniforms(
            viewportSize: .zero,
            tokenCount: 24,
            selectedToken: 13,
            time: 0,
            reduceMotion: 0
        )

        func setup(device: MTLDevice?) {
            guard let device else { return }
            self.commandQueue = device.makeCommandQueue()

            guard let library = device.makeDefaultLibrary(),
                  let vertexFn = library.makeFunction(name: "onboardingQuadVertex"),
                  let fragmentFn = library.makeFunction(name: "onboardingRibbonFragment") else {
                return
            }

            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vertexFn
            desc.fragmentFunction = fragmentFn
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            self.pipelineState = try? device.makeRenderPipelineState(descriptor: desc)
        }

        func update(tokenCount: Int, selectedToken: Int, reduceMotion: Bool) {
            uniforms.tokenCount = UInt32(max(2, tokenCount))
            uniforms.selectedToken = Int32(selectedToken)
            uniforms.reduceMotion = reduceMotion ? 1.0 : 0.0
        }

        public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            uniforms.viewportSize = SIMD2<Float>(Float(size.width), Float(size.height))
        }

        public func draw(in view: MTKView) {
            guard let pipelineState,
                  let commandQueue,
                  let descriptor = view.currentRenderPassDescriptor,
                  let drawable = view.currentDrawable,
                  let commandBuffer = commandQueue.makeCommandBuffer(),
                  let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                return
            }

            uniforms.viewportSize = SIMD2<Float>(Float(view.drawableSize.width), Float(view.drawableSize.height))
            uniforms.time = Float(CACurrentMediaTime() - startTime)

            encoder.setRenderPipelineState(pipelineState)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<OnboardingRibbonUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
            encoder.endEncoding()

            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}
