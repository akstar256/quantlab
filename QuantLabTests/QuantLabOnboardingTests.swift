import AppKit
import Foundation
import SwiftUI
import Testing
@testable import QuantLab

@Suite("QuantLab Onboarding Tests")
struct QuantLabOnboardingTests {
    @Test func quantizeScrubberMetricsScaleMonotonicallyFromFP16ToINT2() {
        let fp16 = OnboardingQuantizeMetrics.compute(for: 0.0)
        let int8 = OnboardingQuantizeMetrics.compute(for: OnboardingPrecisionStop.int8.scrubberValue)
        let int4 = OnboardingQuantizeMetrics.compute(for: OnboardingPrecisionStop.int4.scrubberValue)
        let int2 = OnboardingQuantizeMetrics.compute(for: 1.0)

        #expect(fp16.formatLabel == "FP16")
        #expect(int8.formatLabel == "INT8")
        #expect(int4.formatLabel == "INT4")
        #expect(int2.formatLabel == "INT2")

        #expect(fp16.weightSizeGB > int8.weightSizeGB)
        #expect(int8.weightSizeGB > int4.weightSizeGB)
        #expect(int4.weightSizeGB > int2.weightSizeGB)

        #expect(fp16.tokensPerSecond < int8.tokensPerSecond)
        #expect(int8.tokensPerSecond < int4.tokensPerSecond)
        #expect(int4.tokensPerSecond < int2.tokensPerSecond)
        #expect(abs(fp16.weightSizeGB - 1.11) < 0.01)
        #expect(abs(int2.weightSizeGB - 0.31) < 0.01)

        #expect(OnboardingPrecisionStop.nearest(to: 0.10) == .fp16)
        #expect(OnboardingPrecisionStop.nearest(to: 0.35) == .int8)
        #expect(OnboardingPrecisionStop.nearest(to: 0.65) == .int4)
        #expect(OnboardingPrecisionStop.nearest(to: 0.90) == .int2)
        #expect(OnboardingStage.ready.nextButtonTitle == "Launch Starter Experiment")
    }

    @Test func outlierProtectionReducesSimulatedFourBitMSE() {
        var state = OnboardingOutlierState()
        let initialMSE = state.simulatedMSE
        #expect(state.kurtosis(for: 3) > 15.0)
        #expect(state.kurtosis(for: 11) > 12.0)

        state.selectAndProtectIfOutlier(column: 3)
        #expect(state.isPinned(3))
        let onePinnedMSE = state.simulatedMSE
        #expect(onePinnedMSE < initialMSE)

        state.selectAndProtectIfOutlier(column: 11)
        #expect(state.isPinned(11))
        let bothPinnedMSE = state.simulatedMSE
        #expect(bothPinnedMSE < onePinnedMSE)
        #expect(state.mseReductionRatio > 0.85)
    }

    @Test func logitDiffStageSynchronizesTop5ShiftsWithPeak() {
        let peak = OnboardingTokenStepData.sample(at: 13)
        let calm = OnboardingTokenStepData.sample(at: 2)

        #expect(peak.isPeakDivergence)
        #expect(!calm.isPeakDivergence)
        #expect(peak.pairs.count == 5)
        #expect(calm.pairs.count == 5)
        #expect(abs(peak.pairs[0].baselineProbability - peak.pairs[0].candidateProbability) > 0.25)
        #expect(abs(calm.pairs[0].baselineProbability - calm.pairs[0].candidateProbability) < 0.10)
    }

    @Test func environmentProbeDetectsAppleSiliconAndUnifiedMemory() async {
        let snapshot = await OnboardingEnvironmentProbe.shared.probe()
        #expect(!snapshot.chipName.isEmpty)
        #expect(snapshot.unifiedMemoryGB >= 8.0)
    }

    @Test func onboardingCompletionDefaultsToggleCleanly() {
        let suiteName = "com.quantlab.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        #expect(!QuantLabOnboardingDefaults.hasCompleted(in: defaults))
        QuantLabOnboardingDefaults.markCompleted(in: defaults)
        #expect(QuantLabOnboardingDefaults.hasCompleted(in: defaults))
        QuantLabOnboardingDefaults.reset(in: defaults)
        #expect(!QuantLabOnboardingDefaults.hasCompleted(in: defaults))
    }

    @MainActor
    @Test func onboardingWindowLayoutFits920x620StageBounds() {
        let view = QuantLabOnboardingView(
            onCompleteAndLaunch: {},
            onSkip: {},
            onOpenExisting: {}
        )
        let host = NSHostingView(rootView: view)
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 920, height: 620),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.contentView = host
        window.layoutIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.35))
        window.layoutIfNeeded()

        #expect(host.fittingSize.width <= 920)
        #expect(host.fittingSize.height <= 620)
    }
}
