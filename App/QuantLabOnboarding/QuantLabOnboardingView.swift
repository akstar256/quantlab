import AppKit
import SwiftUI

/// Fixed-size 920x620 interactive 4-stage onboarding window for QuantLab.
public struct QuantLabOnboardingView: View {
    public var onCompleteAndLaunch: () -> Void
    public var onSkip: () -> Void
    public var onOpenExisting: () -> Void

    @State private var currentStage: OnboardingStage = .quantize
    @State private var quantizeAmount: Double = 0.0
    @State private var outlierState = OnboardingOutlierState()
    @State private var selectedToken: Int = 13
    @State private var probeSnapshot: OnboardingEnvironmentSnapshot?
    @State private var isProbing: Bool = true
    @State private var transitionDirection: Int = 1

    @Namespace private var dotsNamespace
    @Namespace private var navNamespace
    @FocusState private var isWindowFocused: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        onCompleteAndLaunch: @escaping () -> Void,
        onSkip: @escaping () -> Void,
        onOpenExisting: @escaping () -> Void
    ) {
        self.onCompleteAndLaunch = onCompleteAndLaunch
        self.onSkip = onSkip
        self.onOpenExisting = onOpenExisting
    }

    public var body: some View {
        ZStack {
            // Matte dark anodized graphite base
            LinearGradient(
                colors: [
                    OnboardingPalette.graphiteCanvas,
                    Color(red: 0.094, green: 0.104, blue: 0.118),
                    OnboardingPalette.graphiteCanvas
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .ignoresSafeArea()

            // Background NSWindow configuration & centering hook
            OnboardingWindowConfigurator()
                .frame(width: 0, height: 0)

            VStack(spacing: 0) {
                topBar
                    .padding(.horizontal, 34)
                    .padding(.top, 8)

                stageHeader
                    .padding(.horizontal, 34)
                    .padding(.top, 14)

                // Interactive Stage Viewport (fixed vertical rhythm, zero jump)
                ZStack {
                    stageContent
                        .id(currentStage)
                        .transition(stageTransition)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .padding(.horizontal, 34)
                .padding(.top, 14)
                .padding(.bottom, 14)

                bottomNavigationCapsule
                    .padding(.bottom, 20)
            }
        }
        .frame(width: 920, height: 588)
        .preferredColorScheme(.dark)
        .focusable()
        .focusEffectDisabled()
        .focused($isWindowFocused)
        .onKeyPress(.leftArrow) {
            goBackward()
            return .handled
        }
        .onKeyPress(.rightArrow) {
            if currentStage != .ready {
                goForward()
            }
            return .handled
        }
        .onKeyPress(.return) {
            if currentStage == .ready {
                onCompleteAndLaunch()
            } else {
                goForward()
            }
            return .handled
        }
        .onKeyPress(.escape) {
            onSkip()
            return .handled
        }
        .onAppear {
            isWindowFocused = true
        }
        .task {
            let result = await OnboardingEnvironmentProbe.shared.probe()
            probeSnapshot = result
            isProbing = false
        }
    }

    // MARK: - Subviews

    private var topBar: some View {
        HStack {
            HStack(spacing: 10) {
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [OnboardingPalette.tealBright, OnboardingPalette.tealDeep],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 9, height: 9)

                Text("QUANTLAB")
                    .font(.system(size: 11.5, weight: .semibold))
                    .tracking(1.6)
                    .foregroundStyle(OnboardingPalette.textPrimary)

                Text("•")
                    .foregroundStyle(OnboardingPalette.textSecondary.opacity(0.5))

                Text(currentStage.stepLabel)
                    .font(.system(size: 11.5, weight: .medium))
                    .monospacedDigit()
                    .contentTransition(.numericText())
                    .foregroundStyle(OnboardingPalette.textSecondary)
            }

            Spacer()

            Button("Skip", action: onSkip)
                .buttonStyle(.plain)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(OnboardingPalette.textSecondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .contentShape(Rectangle())
                .opacity(currentStage == .ready ? 0.0 : 1.0)
                .disabled(currentStage == .ready)
                .accessibilityHidden(currentStage == .ready)
        }
    }

    private var stageHeader: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(currentStage.headline)
                .font(.system(size: 30, weight: .semibold, design: .default))
                .tracking(-0.4)
                .foregroundStyle(OnboardingPalette.textPrimary)
                .contentTransition(.interpolate)

            Text(currentStage.subtitle)
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(OnboardingPalette.textSecondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .frame(height: 64, alignment: .topLeading)
    }

    @ViewBuilder
    private var stageContent: some View {
        switch currentStage {
        case .quantize:
            OnboardingQuantizeStageView(quantizeAmount: $quantizeAmount)
        case .outliers:
            OnboardingOutlierStageView(outlierState: $outlierState)
        case .logitDiff:
            OnboardingLogitDiffStageView(selectedToken: $selectedToken)
        case .ready:
            OnboardingReadyStageView(
                snapshot: probeSnapshot,
                isProbing: isProbing,
                onOpenExisting: onOpenExisting
            )
        }
    }

    private var bottomNavigationCapsule: some View {
        GlassEffectContainer(spacing: 16) {
            HStack(spacing: 18) {
                Button(action: goBackward) {
                    HStack(spacing: 5) {
                        Image(systemName: "chevron.left")
                            .font(.system(size: 11, weight: .semibold))
                        Text("Back")
                            .font(.system(size: 12.5, weight: .medium))
                    }
                    .foregroundStyle(
                        currentStage == .quantize
                            ? OnboardingPalette.textSecondary.opacity(0.35)
                            : OnboardingPalette.textPrimary
                    )
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                }
                .buttonStyle(.plain)
                .disabled(currentStage == .quantize)
                .glassEffect(.regular.interactive(), in: Capsule())
                .glassEffectID("backButton", in: navNamespace)

                // Animated Progress Dots
                HStack(spacing: 8) {
                    ForEach(OnboardingStage.allCases) { stage in
                        let isActive = stage == currentStage
                        Button {
                            jumpTo(stage)
                        } label: {
                            ZStack {
                                Capsule()
                                    .fill(Color.white.opacity(0.18))
                                    .frame(width: isActive ? 24 : 7, height: 7)

                                if isActive {
                                    Capsule()
                                        .fill(OnboardingPalette.tealBright)
                                        .frame(width: 24, height: 7)
                                        .matchedGeometryEffect(id: "activeOnboardingDot", in: dotsNamespace)
                                }
                            }
                            .padding(.vertical, 6)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Stage \(stage.rawValue + 1): \(stage.headline)")
                    }
                }
                .padding(.horizontal, 6)

                Button {
                    if currentStage == .ready {
                        onCompleteAndLaunch()
                    } else {
                        goForward()
                    }
                } label: {
                    HStack(spacing: 6) {
                        Text(currentStage.nextButtonTitle)
                            .font(.system(size: 12.5, weight: .semibold))
                        Image(systemName: currentStage == .ready ? "arrow.up.right" : "chevron.right")
                            .font(.system(size: 11, weight: .semibold))
                    }
                    .foregroundStyle(Color.white)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 7)
                }
                .buttonStyle(.plain)
                .glassEffect(
                    .regular.tint(OnboardingPalette.tealDeep.opacity(0.75)).interactive(),
                    in: Capsule()
                )
                .glassEffectID("nextButton", in: navNamespace)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .glassEffect(.regular, in: Capsule())
        }
    }

    // MARK: - Navigation

    private var stageTransition: AnyTransition {
        if reduceMotion {
            return .opacity
        }
        let offset: CGFloat = transitionDirection >= 0 ? 28 : -28
        return .asymmetric(
            insertion: .opacity.combined(with: .offset(x: offset)),
            removal: .opacity.combined(with: .offset(x: -offset))
        )
    }

    private func goForward() {
        guard let next = OnboardingStage(rawValue: currentStage.rawValue + 1) else { return }
        transitionDirection = 1
        withAnimation(reduceMotion ? nil : .spring(response: 0.36, dampingFraction: 0.86)) {
            currentStage = next
        }
    }

    private func goBackward() {
        guard let prev = OnboardingStage(rawValue: currentStage.rawValue - 1) else { return }
        transitionDirection = -1
        withAnimation(reduceMotion ? nil : .spring(response: 0.36, dampingFraction: 0.86)) {
            currentStage = prev
        }
    }

    private func jumpTo(_ target: OnboardingStage) {
        guard target != currentStage else { return }
        transitionDirection = target.rawValue > currentStage.rawValue ? 1 : -1
        withAnimation(reduceMotion ? nil : .spring(response: 0.36, dampingFraction: 0.86)) {
            currentStage = target
        }
    }
}

// MARK: - Centered Window Configurator

private struct OnboardingWindowConfigurator: NSViewRepresentable {
    func makeNSView(context: Context) -> WindowObserverNSView {
        WindowObserverNSView()
    }

    func updateNSView(_ nsView: WindowObserverNSView, context: Context) {}

    final class WindowObserverNSView: NSView {
        private var didConfigure = false

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            guard let window, !didConfigure else { return }
            didConfigure = true
            window.isMovableByWindowBackground = true
            window.titlebarAppearsTransparent = true
            window.titleVisibility = .hidden
            window.backgroundColor = NSColor(red: 0.082, green: 0.090, blue: 0.102, alpha: 1.0)
            window.center()
            window.makeKeyAndOrderFront(nil)
        }
    }
}
