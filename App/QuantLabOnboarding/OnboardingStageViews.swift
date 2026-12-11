import SwiftUI

// MARK: - QuantLab Onboarding Design Tokens

enum OnboardingPalette {
    static let graphiteCanvas = Color(red: 0.082, green: 0.090, blue: 0.102)   // #15171A
    static let graphitePanel = Color(red: 0.110, green: 0.122, blue: 0.141)    // #1C1F24
    static let graphiteElevated = Color(red: 0.141, green: 0.157, blue: 0.180) // #24282E
    static let borderHairline = Color.white.opacity(0.09)
    static let textPrimary = Color(red: 0.945, green: 0.957, blue: 0.969)
    static let textSecondary = Color(red: 0.620, green: 0.659, blue: 0.710)
    static let tealDeep = Color(red: 0.220, green: 0.639, blue: 0.647)         // #38A3A5
    static let tealBright = Color(red: 0.298, green: 0.788, blue: 0.941)       // #4CC9F0
    static let amberSignal = Color(red: 0.961, green: 0.620, blue: 0.043)      // #F59E0B
}

// MARK: - @Animatable & KeyframeAnimator Primitives

@Animatable
struct PrecisionMSEFillBar: View {
    var fillFraction: Double
    @AnimatableIgnored var tint: Color

    var body: some View {
        GeometryReader { proxy in
            let clamped = max(0.04, min(1.0, fillFraction))
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 3.5, style: .continuous)
                    .fill(Color.white.opacity(0.08))
                RoundedRectangle(cornerRadius: 3.5, style: .continuous)
                    .fill(tint)
                    .frame(width: max(8, proxy.size.width * clamped))
            }
        }
        .frame(height: 7)
    }
}

private struct InstrumentCalibrationKeyframe {
    var ringScale: Double = 1.0
    var ringOpacity: Double = 0.55
}

// MARK: - Stage 1: "Quantize in Real Time"

struct OnboardingQuantizeStageView: View {
    @Binding var quantizeAmount: Double
    @State private var pointerUV: CGPoint?
    @Namespace private var scrubberNamespace
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var metrics: OnboardingQuantizeMetrics {
        OnboardingQuantizeMetrics.compute(for: quantizeAmount)
    }

    private var activeStop: OnboardingPrecisionStop {
        OnboardingPrecisionStop.nearest(to: quantizeAmount)
    }

    var body: some View {
        VStack(spacing: 16) {
            // Live 120fps Metal Wave Canvas + Tabular Telemetry
            ZStack(alignment: .topTrailing) {
                GeometryReader { proxy in
                    OnboardingQuantizeWaveMetalView(
                        quantizeAmount: quantizeAmount,
                        stepLevels: metrics.stepLevels,
                        pointerUV: pointerUV,
                        reduceMotion: reduceMotion
                    )
                    .contentShape(Rectangle())
                    .onContinuousHover { phase in
                        switch phase {
                        case .active(let loc):
                            let w = max(1, proxy.size.width)
                            let h = max(1, proxy.size.height)
                            pointerUV = CGPoint(
                                x: min(1, max(0, loc.x / w)),
                                y: min(1, max(0, loc.y / h))
                            )
                        case .ended:
                            pointerUV = nil
                        }
                    }
                }

                // Tabular telemetry readout
                HStack(spacing: 20) {
                    TelemetryReadoutColumn(
                        label: "PRECISION",
                        value: metrics.formatLabel,
                        accent: metrics.quantizeAmount > 0.72 ? OnboardingPalette.amberSignal : OnboardingPalette.tealBright
                    )
                    TelemetryReadoutColumn(
                        label: "WEIGHTS",
                        value: String(format: "%.2f GB", metrics.weightSizeGB),
                        accent: OnboardingPalette.textPrimary
                    )
                    TelemetryReadoutColumn(
                        label: "THROUGHPUT",
                        value: "\(metrics.tokensPerSecond) tok/s",
                        accent: OnboardingPalette.tealDeep
                    )
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(OnboardingPalette.graphiteCanvas.opacity(0.84))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                        )
                )
                .padding(14)
                .allowsHitTesting(false)
            }
            .frame(height: 232)
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
            )

            // Interactive Bit-Depth Scrubber
            BitDepthScrubberBar(
                quantizeAmount: $quantizeAmount,
                activeStop: activeStop,
                namespace: scrubberNamespace,
                reduceMotion: reduceMotion
            )
        }
    }
}

private struct TelemetryReadoutColumn: View {
    let label: String
    let value: String
    let accent: Color

    var body: some View {
        VStack(alignment: .trailing, spacing: 2) {
            Text(label)
                .font(.system(size: 9, weight: .semibold, design: .default))
                .tracking(0.9)
                .foregroundStyle(OnboardingPalette.textSecondary)
            Text(value)
                .font(.system(size: 18, weight: .semibold, design: .default))
                .monospacedDigit()
                .contentTransition(.numericText())
                .foregroundStyle(accent)
        }
        .animation(.snappy(duration: 0.22), value: value)
    }
}

private struct BitDepthScrubberBar: View {
    @Binding var quantizeAmount: Double
    let activeStop: OnboardingPrecisionStop
    let namespace: Namespace.ID
    let reduceMotion: Bool

    private let buttonSpacing: CGFloat = 10

    var body: some View {
        VStack(spacing: 12) {
            // Tactile discrete-detent scrub track (4 points aligned directly above the centers of FP16–INT2)
            GeometryReader { proxy in
                let totalWidth = max(1, proxy.size.width)
                let stopCount = CGFloat(OnboardingPrecisionStop.allCases.count)
                let boxWidth = max(1, (totalWidth - buttonSpacing * (stopCount - 1)) / stopCount)
                let firstCenterX = boxWidth * 0.5
                let lastCenterX = totalWidth - boxWidth * 0.5
                let centerSpan = max(1, lastCenterX - firstCenterX)
                let clampedAmount = min(1, max(0, quantizeAmount))
                let thumbX = firstCenterX + centerSpan * clampedAmount
                let thumbDiameter: CGFloat = 16

                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(OnboardingPalette.graphiteCanvas.opacity(0.85))
                        .frame(height: 6)
                        .overlay(
                            Capsule()
                                .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                        )

                    Capsule()
                        .fill(
                            LinearGradient(
                                colors: [OnboardingPalette.tealDeep, OnboardingPalette.tealBright],
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                        )
                        .frame(width: max(6, thumbX), height: 6)

                    // 4 discrete stop points centered cleanly above each FP16–INT2 box
                    ForEach(OnboardingPrecisionStop.allCases) { stop in
                        let pointX = firstCenterX + centerSpan * stop.scrubberValue
                        Circle()
                            .fill(
                                stop.rawValue <= activeStop.rawValue
                                    ? Color.white.opacity(0.75)
                                    : Color.white.opacity(0.28)
                            )
                            .frame(width: 4, height: 4)
                            .position(x: pointX, y: proxy.size.height / 2)
                    }

                    // Circular slider thumb snapped onto aligned center points
                    Circle()
                        .fill(OnboardingPalette.textPrimary)
                        .frame(width: thumbDiameter, height: thumbDiameter)
                        .shadow(color: Color.black.opacity(0.45), radius: 3, y: 1.5)
                        .overlay(
                            Circle()
                                .strokeBorder(OnboardingPalette.tealBright, lineWidth: 2)
                        )
                        .position(x: thumbX, y: proxy.size.height / 2)
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            let normalized = min(1, max(0, (value.location.x - firstCenterX) / centerSpan))
                            let snapped = OnboardingPrecisionStop.nearest(to: normalized)
                            if abs(quantizeAmount - snapped.scrubberValue) > 0.001 {
                                withAnimation(reduceMotion ? nil : .spring(response: 0.24, dampingFraction: 0.86)) {
                                    quantizeAmount = snapped.scrubberValue
                                }
                            }
                        }
                        .onEnded { value in
                            let normalized = min(1, max(0, (value.location.x - firstCenterX) / centerSpan))
                            let snapped = OnboardingPrecisionStop.nearest(to: normalized)
                            withAnimation(reduceMotion ? nil : .spring(response: 0.24, dampingFraction: 0.86)) {
                                quantizeAmount = snapped.scrubberValue
                            }
                        }
                )
            }
            .frame(height: 22)

            // 4 separate precision buttons with subtly rounded corners (not pill-shaped)
            HStack(spacing: buttonSpacing) {
                ForEach(OnboardingPrecisionStop.allCases) { stop in
                    let isSelected = activeStop == stop
                    Button {
                        withAnimation(reduceMotion ? nil : .spring(response: 0.30, dampingFraction: 0.84)) {
                            quantizeAmount = stop.scrubberValue
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(isSelected ? OnboardingPalette.tealBright : Color.white.opacity(0.28))
                                .frame(width: 5, height: 5)
                            Text(stop.label)
                                .font(.system(size: 12, weight: isSelected ? .semibold : .medium))
                                .monospacedDigit()
                        }
                        .foregroundStyle(isSelected ? OnboardingPalette.textPrimary : OnboardingPalette.textSecondary)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background(
                            ZStack {
                                RoundedRectangle(cornerRadius: 5, style: .continuous)
                                    .fill(OnboardingPalette.graphiteElevated.opacity(0.65))
                                if isSelected {
                                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                                        .fill(OnboardingPalette.tealDeep.opacity(0.32))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                                .strokeBorder(OnboardingPalette.tealBright.opacity(0.75), lineWidth: 1)
                                        )
                                        .matchedGeometryEffect(id: "activePrecisionSegment", in: namespace)
                                }
                            }
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(OnboardingPalette.borderHairline, lineWidth: isSelected ? 0 : 1)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(OnboardingPalette.graphitePanel.opacity(0.92))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                )
        )
    }
}

// MARK: - Stage 2: "Protect the Outliers"

struct OnboardingOutlierStageView: View {
    @Binding var outlierState: OnboardingOutlierState
    @State private var hoveredColumn: Int?
    @Namespace private var focusNamespace
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(spacing: 12) {
            // Interactive 16-column Metal Weight Topography Strip + Labels Cleanly Below
            VStack(spacing: 6) {
                GeometryReader { proxy in
                    let colCount = OnboardingOutlierState.columnCount
                    let colWidth = proxy.size.width / CGFloat(colCount)
                    let selectedX = (CGFloat(outlierState.selectedColumn) + 0.5) * colWidth
                    // Match exact Metal shader cell span (gapX = 0.09, gapY = 0.10 across 5 rows)
                    let cellColumnWidth = max(18, colWidth * 0.82 + 4)
                    let cellColumnHeight = max(40, proxy.size.height * 0.96 + 4)

                    ZStack {
                        OnboardingMiniTopographyMetalView(
                            columnCount: OnboardingOutlierState.columnCount,
                            rowCount: OnboardingOutlierState.rowCount,
                            selectedColumn: outlierState.selectedColumn,
                            hoveredColumn: hoveredColumn,
                            outlierMask: outlierState.outlierMask,
                            pinnedMask: outlierState.pinnedMask,
                            reduceMotion: reduceMotion
                        )

                        // Single crisp rounded selection stroke (zero vertical overhang)
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(
                                outlierState.isOutlier(outlierState.selectedColumn) && !outlierState.isPinned(outlierState.selectedColumn)
                                    ? OnboardingPalette.amberSignal
                                    : OnboardingPalette.tealBright,
                                lineWidth: 2
                            )
                            .background(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .fill(
                                        (outlierState.isOutlier(outlierState.selectedColumn) && !outlierState.isPinned(outlierState.selectedColumn)
                                            ? OnboardingPalette.amberSignal
                                            : OnboardingPalette.tealBright
                                        ).opacity(0.08)
                                    )
                            )
                            .frame(width: cellColumnWidth, height: cellColumnHeight)
                            .matchedGeometryEffect(id: "topoFocusRing", in: focusNamespace, isSource: false)
                            .position(x: selectedX, y: proxy.size.height / 2)
                            .allowsHitTesting(false)
                            .animation(reduceMotion ? nil : .spring(response: 0.28, dampingFraction: 0.82), value: outlierState.selectedColumn)

                        // Hit area
                        Color.clear
                            .contentShape(Rectangle())
                            .gesture(
                                DragGesture(minimumDistance: 0)
                                    .onChanged { value in
                                        let col = hitColumn(x: value.location.x, width: proxy.size.width)
                                        if value.translation == .zero {
                                            withAnimation(reduceMotion ? nil : .spring(response: 0.34, dampingFraction: 0.78)) {
                                                if outlierState.isOutlier(col) && outlierState.selectedColumn == col {
                                                    outlierState.togglePin(column: col)
                                                } else {
                                                    outlierState.selectAndProtectIfOutlier(column: col)
                                                }
                                            }
                                        } else {
                                            withAnimation(reduceMotion ? nil : .spring(response: 0.25, dampingFraction: 0.85)) {
                                                outlierState.selectedColumn = col
                                            }
                                        }
                                    }
                            )
                            .onContinuousHover { phase in
                                switch phase {
                                case .active(let loc):
                                    hoveredColumn = hitColumn(x: loc.x, width: proxy.size.width)
                                case .ended:
                                    hoveredColumn = nil
                                }
                            }
                    }
                }
                .frame(height: 170)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                )

                // L0–L15 labels cleanly below the cells (no overlap with bottom amber bars)
                HStack(spacing: 0) {
                    ForEach(0..<OnboardingOutlierState.columnCount, id: \.self) { col in
                        let isOutlier = outlierState.isOutlier(col)
                        let isPinned = outlierState.isPinned(col)
                        let isSelected = outlierState.selectedColumn == col
                        Text("L\(col)")
                            .font(.system(size: 10, weight: (isOutlier || isSelected) ? .semibold : .medium))
                            .monospacedDigit()
                            .foregroundStyle(
                                isPinned
                                    ? OnboardingPalette.tealBright
                                    : (isOutlier
                                        ? OnboardingPalette.amberSignal
                                        : (isSelected ? OnboardingPalette.textPrimary : OnboardingPalette.textSecondary.opacity(0.75)))
                            )
                            .frame(maxWidth: .infinity)
                    }
                }
                .frame(height: 14)
            }

            // Inspector + Spring-Animated 4-Bit MSE Bar
            HStack(spacing: 14) {
                let col = outlierState.selectedColumn
                let kurtosis = outlierState.kurtosis(for: col)
                let isPinned = outlierState.isPinned(col)
                let isOutlier = outlierState.isOutlier(col)

                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Text("L\(col) · Gate Projection")
                            .font(.system(size: 13, weight: .semibold))
                            .monospacedDigit()
                            .foregroundStyle(OnboardingPalette.textPrimary)

                        Text(outlierState.precisionLabel(for: col))
                            .font(.system(size: 11, weight: .semibold))
                            .monospacedDigit()
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .fill(
                                        isPinned
                                            ? OnboardingPalette.tealDeep.opacity(0.24)
                                            : (isOutlier ? OnboardingPalette.amberSignal.opacity(0.20) : Color.white.opacity(0.07))
                                    )
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                                            .strokeBorder(
                                                isPinned
                                                    ? OnboardingPalette.tealBright.opacity(0.35)
                                                    : (isOutlier ? OnboardingPalette.amberSignal.opacity(0.35) : OnboardingPalette.borderHairline),
                                                lineWidth: 1
                                            )
                                    )
                            )
                            .foregroundStyle(
                                isPinned
                                    ? OnboardingPalette.tealBright
                                    : (isOutlier ? OnboardingPalette.amberSignal : OnboardingPalette.textSecondary)
                            )
                    }

                    Text(String(format: "Excess Kurtosis κ %.2f  •  %@", kurtosis, isOutlier ? (isPinned ? "Outlier protected" : "High outlier sensitivity") : "Nominal distribution"))
                        .font(.system(size: 11.5))
                        .monospacedDigit()
                        .foregroundStyle(OnboardingPalette.textSecondary)
                }

                Spacer(minLength: 8)

                // MSE Bar + Numeric Transition
                VStack(alignment: .trailing, spacing: 5) {
                    HStack(spacing: 8) {
                        Text("4-BIT MSE")
                            .font(.system(size: 9.5, weight: .semibold))
                            .tracking(0.8)
                            .foregroundStyle(OnboardingPalette.textSecondary)
                        Text(String(format: "%.2e", outlierState.simulatedMSE))
                            .font(.system(size: 14, weight: .semibold))
                            .monospacedDigit()
                            .contentTransition(.numericText())
                            .foregroundStyle(outlierState.mseReductionRatio > 0.7 ? OnboardingPalette.tealBright : OnboardingPalette.amberSignal)
                    }

                    PrecisionMSEFillBar(
                        fillFraction: outlierState.simulatedMSE / 0.00909,
                        tint: outlierState.mseReductionRatio > 0.7 ? OnboardingPalette.tealBright : OnboardingPalette.amberSignal
                    )
                    .frame(width: 170)
                    .animation(reduceMotion ? nil : .spring(response: 0.42, dampingFraction: 0.76), value: outlierState.simulatedMSE)
                }

                Button {
                    withAnimation(reduceMotion ? nil : .spring(response: 0.36, dampingFraction: 0.78)) {
                        outlierState.togglePin(column: col)
                    }
                } label: {
                    Text(isPinned ? "Unpin" : "Pin INT8")
                        .font(.system(size: 12, weight: .semibold))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(isPinned ? OnboardingPalette.graphiteElevated : OnboardingPalette.tealDeep.opacity(0.85))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .strokeBorder(
                                            isPinned ? OnboardingPalette.borderHairline : OnboardingPalette.tealBright.opacity(0.45),
                                            lineWidth: 1
                                        )
                                )
                        )
                }
                .buttonStyle(.plain)
                .foregroundStyle(OnboardingPalette.textPrimary)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 14)
            .background(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(OnboardingPalette.graphitePanel.opacity(0.92))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                    )
            )
        }
    }

    private func hitColumn(x: CGFloat, width: CGFloat) -> Int {
        guard width > 0 else { return 0 }
        let nx = max(0, min(0.9999, x / width))
        return Int(nx * CGFloat(OnboardingOutlierState.columnCount))
    }
}

// MARK: - Stage 3: "Diff Every Token in Unified Memory"

struct OnboardingLogitDiffStageView: View {
    @Binding var selectedToken: Int
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var stepData: OnboardingTokenStepData {
        OnboardingTokenStepData.sample(at: selectedToken)
    }

    var body: some View {
        VStack(spacing: 14) {
            // Live 120fps KL-Divergence Ribbon
            ZStack(alignment: .topTrailing) {
                GeometryReader { proxy in
                    OnboardingKLRibbonMetalView(
                        tokenCount: OnboardingTokenStepData.tokenCount,
                        selectedToken: selectedToken,
                        reduceMotion: reduceMotion
                    )
                    .contentShape(Rectangle())
                    .gesture(
                        DragGesture(minimumDistance: 0)
                            .onChanged { value in
                                let idx = hitToken(x: value.location.x, width: proxy.size.width)
                                if idx != selectedToken {
                                    selectedToken = idx
                                }
                            }
                    )
                }

                // Step badge
                HStack(spacing: 10) {
                    Text("#\(stepData.stepIndex)")
                        .font(.system(size: 11, weight: .semibold))
                        .monospacedDigit()
                        .foregroundStyle(OnboardingPalette.textSecondary)
                    Text("“\(stepData.tokenLabel)”")
                        .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(OnboardingPalette.textPrimary)
                    Text(String(format: "KL %.3f", stepData.klDivergence))
                        .font(.system(size: 11.5, weight: .semibold))
                        .monospacedDigit()
                        .contentTransition(.numericText())
                        .foregroundStyle(stepData.isPeakDivergence ? OnboardingPalette.amberSignal : OnboardingPalette.tealBright)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(OnboardingPalette.graphiteCanvas.opacity(0.86))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                        )
                )
                .padding(12)
                .allowsHitTesting(false)
            }
            .frame(height: 128)
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
            )

            // Synchronized Mini Token Probability Comparison Bars
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("TOP-5 TOKEN PROBABILITIES")
                        .font(.system(size: 10, weight: .semibold))
                        .tracking(0.9)
                        .foregroundStyle(OnboardingPalette.textSecondary)

                    Spacer()

                    HStack(spacing: 14) {
                        LegendSwatch(color: OnboardingPalette.tealBright, label: "FP16 / BF16 Baseline")
                        LegendSwatch(
                            color: stepData.isPeakDivergence ? OnboardingPalette.amberSignal : OnboardingPalette.tealDeep,
                            label: "4-Bit Candidate"
                        )
                    }
                }

                VStack(spacing: 8) {
                    ForEach(stepData.pairs) { pair in
                        HStack(spacing: 12) {
                            Text(pair.token)
                                .font(.system(size: 12, weight: .medium, design: .monospaced))
                                .foregroundStyle(OnboardingPalette.textPrimary)
                                .frame(width: 68, alignment: .leading)
                                .lineLimit(1)

                            VStack(spacing: 3) {
                                ProbabilityTrackBar(
                                    probability: pair.baselineProbability,
                                    color: OnboardingPalette.tealBright
                                )
                                ProbabilityTrackBar(
                                    probability: pair.candidateProbability,
                                    color: stepData.isPeakDivergence ? OnboardingPalette.amberSignal : OnboardingPalette.tealDeep
                                )
                            }
                            .animation(reduceMotion ? nil : .snappy(duration: 0.24), value: selectedToken)

                            HStack(spacing: 6) {
                                Text(String(format: "%4.1f%%", pair.baselineProbability * 100))
                                    .foregroundStyle(OnboardingPalette.tealBright)
                                Text("→")
                                    .foregroundStyle(OnboardingPalette.textSecondary)
                                Text(String(format: "%4.1f%%", pair.candidateProbability * 100))
                                    .foregroundStyle(stepData.isPeakDivergence ? OnboardingPalette.amberSignal : OnboardingPalette.textPrimary)
                            }
                            .font(.system(size: 11, weight: .medium))
                            .monospacedDigit()
                            .contentTransition(.numericText())
                            .frame(width: 118, alignment: .trailing)
                        }
                    }
                }
            }
            .padding(14)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(OnboardingPalette.graphitePanel.opacity(0.92))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                    )
            )
        }
    }

    private func hitToken(x: CGFloat, width: CGFloat) -> Int {
        guard width > 0 else { return 0 }
        let nx = max(0, min(1, x / width))
        return Int((nx * Double(OnboardingTokenStepData.tokenCount - 1)).rounded())
    }
}

private struct LegendSwatch: View {
    let color: Color
    let label: String

    var body: some View {
        HStack(spacing: 5) {
            RoundedRectangle(cornerRadius: 2)
                .fill(color)
                .frame(width: 10, height: 4)
            Text(label)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(OnboardingPalette.textSecondary)
        }
    }
}

private struct ProbabilityTrackBar: View {
    let probability: Double
    let color: Color

    var body: some View {
        GeometryReader { proxy in
            let w = max(2, proxy.size.width * CGFloat(max(0, min(1, probability))))
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 3)
                    .fill(Color.white.opacity(0.06))
                RoundedRectangle(cornerRadius: 3)
                    .fill(color)
                    .frame(width: w)
            }
        }
        .frame(height: 5)
    }
}

// MARK: - Stage 4: "Your Apple Silicon Lab Is Ready"

struct OnboardingReadyStageView: View {
    let snapshot: OnboardingEnvironmentSnapshot?
    let isProbing: Bool
    let onOpenExisting: () -> Void

    @State private var revealIndex: Int = 0
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(spacing: 16) {
            // Single grouped macOS inset container separated by hairline dividers
            VStack(spacing: 0) {
                ProbeStatusRow(
                    index: 0,
                    revealed: revealIndex >= 1 || snapshot != nil,
                    symbol: "cpu",
                    title: snapshot?.chipName ?? "Apple Silicon",
                    detail: snapshot?.formattedMemorySummary ?? "Checking Unified Memory…",
                    isReady: snapshot != nil,
                    reduceMotion: reduceMotion
                )

                InsetGroupDivider()

                ProbeStatusRow(
                    index: 1,
                    revealed: revealIndex >= 2 || snapshot != nil,
                    symbol: "hammer",
                    title: "xcrun coreai-build",
                    detail: snapshot.map { $0.coreAIBuildAvailable ? "AOT Compiler Ready" : "Not found in active Xcode toolchain" } ?? "Verifying CLI toolchain…",
                    isReady: snapshot?.coreAIBuildAvailable ?? false,
                    reduceMotion: reduceMotion
                )

                InsetGroupDivider()

                ProbeStatusRow(
                    index: 2,
                    revealed: revealIndex >= 3 || snapshot != nil,
                    symbol: "square.stack.3d.up",
                    title: "Pre-exported .aimodel Bundles",
                    detail: bundleDetail(for: snapshot),
                    isReady: (snapshot?.bothStarterBundlesAvailable ?? false) || (snapshot?.discoveredExportCount ?? 0) > 0,
                    reduceMotion: reduceMotion
                )

                InsetGroupDivider()

                ProbeStatusRow(
                    index: 3,
                    revealed: revealIndex >= 4 || snapshot != nil,
                    symbol: "terminal",
                    title: "Local coreai-opt Python Pipeline",
                    detail: snapshot.map {
                        $0.pythonExportReady
                            ? "uv + coreai-models export ready"
                            : "Inspect & eval ready; export path optional"
                    } ?? "Scanning workspace environment…",
                    isReady: snapshot?.pythonExportReady ?? false,
                    reduceMotion: reduceMotion
                )
            }
            .background(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(OnboardingPalette.graphitePanel.opacity(0.94))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                    )
            )
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .onChange(of: snapshot != nil) { _, ready in
                guard ready else { return }
                if reduceMotion {
                    revealIndex = 4
                } else {
                    for step in 1...4 {
                        Task { @MainActor in
                            try? await Task.sleep(for: .milliseconds(step * 75))
                            withAnimation(.spring(response: 0.38, dampingFraction: 0.80)) {
                                revealIndex = max(revealIndex, step)
                            }
                        }
                    }
                }
            }
            .onAppear {
                if snapshot != nil {
                    revealIndex = 4
                }
            }

            // Secondary file-open button (single primary CTA lives in bottom Liquid Glass dock)
            Button(action: onOpenExisting) {
                HStack(spacing: 7) {
                    Image(systemName: "folder")
                        .font(.system(size: 12, weight: .medium))
                    Text("Open Existing File…")
                        .font(.system(size: 12.5, weight: .medium))
                }
                .foregroundStyle(OnboardingPalette.textSecondary)
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(OnboardingPalette.graphitePanel.opacity(0.82))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .strokeBorder(OnboardingPalette.borderHairline, lineWidth: 1)
                        )
                )
            }
            .buttonStyle(.plain)
            .padding(.top, 2)
        }
    }

    private func bundleDetail(for snapshot: OnboardingEnvironmentSnapshot?) -> String {
        guard let snapshot else { return "Scanning ~/Downloads/coreai-models/exports…" }
        let names = snapshot.discoveredBundleNames
        if !names.isEmpty {
            let preview = names.prefix(2).joined(separator: " & ")
            return "\(preview) (\(snapshot.discoveredExportCount) total)"
        }
        if snapshot.discoveredExportCount > 0 {
            return "\(snapshot.discoveredExportCount) bundle(s) found in exports"
        }
        return "Ready to load custom .aimodel bundles"
    }
}

private struct InsetGroupDivider: View {
    var body: some View {
        Rectangle()
            .fill(OnboardingPalette.borderHairline)
            .frame(height: 1)
            .padding(.leading, 62)
    }
}

private struct ProbeStatusRow: View {
    let index: Int
    let revealed: Bool
    let symbol: String
    let title: String
    let detail: String
    let isReady: Bool
    let reduceMotion: Bool

    var body: some View {
        HStack(spacing: 14) {
            ZStack {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(isReady ? OnboardingPalette.tealDeep.opacity(0.18) : Color.white.opacity(0.06))
                    .frame(width: 32, height: 32)
                Image(systemName: symbol)
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(isReady ? OnboardingPalette.tealBright : OnboardingPalette.textSecondary)
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(OnboardingPalette.textPrimary)
                Text(detail)
                    .font(.system(size: 11.5))
                    .monospacedDigit()
                    .foregroundStyle(OnboardingPalette.textSecondary)
                    .lineLimit(1)
            }

            Spacer(minLength: 10)

            // Clean checkmark.circle.fill + Ready text (no pill)
            if isReady {
                HStack(spacing: 5) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 12.5, weight: .semibold))
                    Text("Ready")
                        .font(.system(size: 12, weight: .medium))
                }
                .foregroundStyle(OnboardingPalette.tealBright)
            } else {
                KeyframeAnimator(
                    initialValue: InstrumentCalibrationKeyframe(),
                    repeating: !reduceMotion
                ) { frame in
                    Circle()
                        .fill(OnboardingPalette.amberSignal.opacity(frame.ringOpacity))
                        .scaleEffect(frame.ringScale)
                        .frame(width: 8, height: 8)
                } keyframes: { _ in
                    KeyframeTrack(\.ringScale) {
                        CubicKeyframe(1.25, duration: 0.5)
                        CubicKeyframe(0.95, duration: 0.5)
                    }
                    KeyframeTrack(\.ringOpacity) {
                        LinearKeyframe(0.95, duration: 0.5)
                        LinearKeyframe(0.40, duration: 0.5)
                    }
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .opacity(revealed ? 1.0 : 0.35)
        .offset(y: (revealed || reduceMotion) ? 0 : 6)
        .animation(
            reduceMotion ? nil : .spring(response: 0.36, dampingFraction: 0.82).delay(Double(index) * 0.04),
            value: revealed
        )
    }
}
