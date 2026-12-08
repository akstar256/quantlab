import Foundation

/// Central storage key and helpers for QuantLab first-launch onboarding state.
public enum QuantLabOnboardingDefaults {
    public static let hasCompletedKey = "hasCompletedOnboarding"

    public static func hasCompleted(in defaults: UserDefaults = .standard) -> Bool {
        defaults.bool(forKey: hasCompletedKey)
    }

    public static func markCompleted(in defaults: UserDefaults = .standard) {
        defaults.set(true, forKey: hasCompletedKey)
    }

    public static func reset(in defaults: UserDefaults = .standard) {
        defaults.set(false, forKey: hasCompletedKey)
    }
}

/// The 4 interactive onboarding stages of QuantLab.
public enum OnboardingStage: Int, CaseIterable, Identifiable, Sendable {
    case quantize = 0
    case outliers = 1
    case logitDiff = 2
    case ready = 3

    public var id: Int { rawValue }

    public var stepLabel: String {
        String(format: "%02d / %02d", rawValue + 1, Self.allCases.count)
    }

    public var headline: String {
        switch self {
        case .quantize: "Quantize in Real Time"
        case .outliers: "Protect the Outliers"
        case .logitDiff: "Diff Every Token in Unified Memory"
        case .ready: "Your Lab Is Ready"
        }
    }

    public var subtitle: String {
        switch self {
        case .quantize:
            "Drag precision down from FP16 to INT2 and watch weights compress."
        case .outliers:
            "Click amber outlier columns to pin them to INT8 precision."
        case .logitDiff:
            "Scrub live KL-divergence peaks to inspect shifted vocabulary probabilities."
        case .ready:
            "Hardware, Core AI tools, and local model bundles verified."
        }
    }

    public var nextButtonTitle: String {
        switch self {
        case .ready: "Launch Starter Experiment"
        default: "Continue"
        }
    }
}

/// Precision stop along Stage 1's interactive Bit-Depth Scrubber.
public enum OnboardingPrecisionStop: Int, CaseIterable, Identifiable, Sendable {
    case fp16 = 0
    case int8 = 1
    case int4 = 2
    case int2 = 3

    public var id: Int { rawValue }

    public var label: String {
        switch self {
        case .fp16: "FP16"
        case .int8: "INT8"
        case .int4: "INT4"
        case .int2: "INT2"
        }
    }

    public var scrubberValue: Double {
        switch self {
        case .fp16: 0.0
        case .int8: 1.0 / 3.0
        case .int4: 2.0 / 3.0
        case .int2: 1.0
        }
    }

    public static func nearest(to amount: Double) -> OnboardingPrecisionStop {
        let clamped = min(1.0, max(0.0, amount))
        let index = Int((clamped * 3.0).rounded())
        return OnboardingPrecisionStop(rawValue: index) ?? .fp16
    }
}

/// Continuous metrics computed from Stage 1's scrubber (`0.0 = FP16` -> `1.0 = INT2`).
public struct OnboardingQuantizeMetrics: Equatable, Sendable {
    public var quantizeAmount: Double
    public var formatLabel: String
    public var bitsPerWeight: Double
    public var weightSizeGB: Double
    public var tokensPerSecond: Int
    public var stepLevels: Double

    public static func compute(for rawAmount: Double) -> OnboardingQuantizeMetrics {
        let amount = min(1.0, max(0.0, rawAmount))
        let anchorStops: [(t: Double, sizeGB: Double, tokPerSec: Double, bpw: Double, levels: Double)] = [
            (0.00, 1.11,  78, 16.0, 256.0),
            (0.3333, 0.62, 138,  8.5,  18.0),
            (0.6667, 0.38, 194,  4.5,   8.0),
            (1.00, 0.31, 214,  2.5,   4.0)
        ]

        var size = 1.11
        var tok = 78.0
        var bpw = 16.0
        var levels = 256.0

        for idx in 0..<(anchorStops.count - 1) {
            let a = anchorStops[idx]
            let b = anchorStops[idx + 1]
            if amount >= a.t && amount <= b.t {
                let u = (amount - a.t) / max(0.0001, b.t - a.t)
                size = a.sizeGB + (b.sizeGB - a.sizeGB) * u
                tok = a.tokPerSec + (b.tokPerSec - a.tokPerSec) * u
                bpw = a.bpw + (b.bpw - a.bpw) * u
                // Exponentially smooth step-level curve for tactile shader snapping
                let logA = log2(a.levels)
                let logB = log2(b.levels)
                levels = pow(2.0, logA + (logB - logA) * u)
                break
            }
        }

        let stop = OnboardingPrecisionStop.nearest(to: amount)
        return OnboardingQuantizeMetrics(
            quantizeAmount: amount,
            formatLabel: stop.label,
            bitsPerWeight: bpw,
            weightSizeGB: size,
            tokensPerSecond: Int(tok.rounded()),
            stepLevels: levels
        )
    }
}

/// Interactive state for Stage 2's 16-column weight topography strip.
public struct OnboardingOutlierState: Equatable, Sendable {
    public static let columnCount = 16
    public static let rowCount = 5
    public static let defaultOutlierColumns: Set<Int> = [3, 11]

    public var selectedColumn: Int
    public var pinnedColumns: Set<Int>
    public let outlierColumns: Set<Int>

    public init(
        selectedColumn: Int = 3,
        pinnedColumns: Set<Int> = [],
        outlierColumns: Set<Int> = Self.defaultOutlierColumns
    ) {
        self.selectedColumn = max(0, min(Self.columnCount - 1, selectedColumn))
        self.pinnedColumns = pinnedColumns
        self.outlierColumns = outlierColumns
    }

    public mutating func selectAndProtectIfOutlier(column: Int) {
        let clamped = max(0, min(Self.columnCount - 1, column))
        selectedColumn = clamped
        if outlierColumns.contains(clamped) {
            pinnedColumns.insert(clamped)
        }
    }

    public mutating func togglePin(column: Int) {
        let clamped = max(0, min(Self.columnCount - 1, column))
        selectedColumn = clamped
        if pinnedColumns.contains(clamped) {
            pinnedColumns.remove(clamped)
        } else {
            pinnedColumns.insert(clamped)
        }
    }

    public func isOutlier(_ column: Int) -> Bool {
        outlierColumns.contains(column)
    }

    public func isPinned(_ column: Int) -> Bool {
        pinnedColumns.contains(column)
    }

    public func kurtosis(for column: Int) -> Double {
        switch column {
        case 3: return 15.86
        case 11: return 12.40
        default:
            let base = 1.9 + Double((column * 7) % 13) * 0.14
            return (base * 100).rounded() / 100
        }
    }

    public func precisionLabel(for column: Int) -> String {
        isPinned(column) ? "INT8" : "INT4 (b32)"
    }

    /// Simulated 4-bit quantization MSE across the 16-layer strip.
    public var simulatedMSE: Double {
        let unpinnedOutliers = outlierColumns.subtracting(pinnedColumns).count
        let nonOutlierPinnedPenaltyReduction = Double(pinnedColumns.subtracting(outlierColumns).count) * 0.00004
        let base: Double
        switch unpinnedOutliers {
        case 2: base = 0.00909
        case 1: base = 0.00412
        default: base = 0.00084
        }
        return max(0.00062, base - nonOutlierPinnedPenaltyReduction)
    }

    public var mseReductionRatio: Double {
        let baseline = 0.00909
        return max(0, min(1, (baseline - simulatedMSE) / baseline))
    }

    public var outlierMask: UInt32 {
        outlierColumns.reduce(0) { acc, col in
            (col >= 0 && col < 32) ? (acc | (1 << UInt32(col))) : acc
        }
    }

    public var pinnedMask: UInt32 {
        pinnedColumns.reduce(0) { acc, col in
            (col >= 0 && col < 32) ? (acc | (1 << UInt32(col))) : acc
        }
    }
}

/// Synchronized Stage 3 token probability pair displayed alongside the Metal KL ribbon.
public struct OnboardingTokenProbabilityPair: Identifiable, Equatable, Sendable {
    public var id: String { token }
    public let token: String
    public let baselineProbability: Double
    public let candidateProbability: Double
}

/// Deterministic token-shift dataset for Stage 3's interactive ribbon scrubber.
public struct OnboardingTokenStepData: Equatable, Sendable {
    public static let tokenCount = 24

    public let stepIndex: Int
    public let tokenLabel: String
    public let klDivergence: Double
    public let pairs: [OnboardingTokenProbabilityPair]

    public var isPeakDivergence: Bool {
        klDivergence >= 0.14
    }

    public static func sample(at rawIndex: Int) -> OnboardingTokenStepData {
        let idx = max(0, min(tokenCount - 1, rawIndex))
        let tokens = [
            "To", "solve", "the", "problem", "let", "x", "denote", "cost",
            "of", "ball", "in", "cents", "2x", "+", "100", "=",
            "110", "therefore", "x", "=", "5", "cents", "\\boxed", "{5}"
        ]
        let label = tokens[idx]

        // Peak KL divergence around tokens 12..14 ("2x + 100") and token 20 ("5")
        let distPeak1 = abs(Double(idx) - 13.0)
        let distPeak2 = abs(Double(idx) - 6.0)
        let kl: Double
        if distPeak1 <= 1.5 {
            kl = 0.284 - distPeak1 * 0.065
        } else if distPeak2 <= 1.0 {
            kl = 0.145 - distPeak2 * 0.040
        } else {
            kl = 0.018 + Double((idx * 5) % 7) * 0.006
        }

        let pairs: [OnboardingTokenProbabilityPair]
        if kl >= 0.14 {
            pairs = [
                .init(token: "100", baselineProbability: 0.884, candidateProbability: 0.442),
                .init(token: "10", baselineProbability: 0.061, candidateProbability: 0.398),
                .init(token: "110", baselineProbability: 0.032, candidateProbability: 0.095),
                .init(token: "5", baselineProbability: 0.015, candidateProbability: 0.044),
                .init(token: "1", baselineProbability: 0.008, candidateProbability: 0.021)
            ]
        } else {
            pairs = [
                .init(token: label, baselineProbability: 0.946, candidateProbability: 0.921),
                .init(token: "is", baselineProbability: 0.024, candidateProbability: 0.036),
                .init(token: "the", baselineProbability: 0.014, candidateProbability: 0.021),
                .init(token: "value", baselineProbability: 0.010, candidateProbability: 0.013),
                .init(token: "total", baselineProbability: 0.006, candidateProbability: 0.009)
            ]
        }

        return OnboardingTokenStepData(
            stepIndex: idx,
            tokenLabel: label,
            klDivergence: kl,
            pairs: pairs
        )
    }
}
