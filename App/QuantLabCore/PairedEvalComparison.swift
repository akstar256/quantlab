import Foundation

/// Per-question paired status comparing baseline vs candidate outcomes.
public enum PairedQuestionFlip: String, Sendable, Equatable {
    case bothPassed
    case bothFailed
    case regressed
    case improved
}

/// Paired baseline-vs-candidate evaluation summary with flip rate and exact two-sided McNemar's test.
public struct PairedEvalComparison: Sendable, Equatable {
    public let totalPaired: Int
    public let bothPassed: Int
    public let bothFailed: Int
    public let regressions: Int
    public let improvements: Int
    public let flipRate: Double
    public let netAccuracyDelta: Double
    public let mcnemarPValue: Double
    public let perPromptStatus: [String: PairedQuestionFlip]

    public init?(baseline: QuantEvaluationReport, candidate: QuantEvaluationReport) {
        guard baseline.suiteName == candidate.suiteName,
              !baseline.outcomes.isEmpty,
              baseline.outcomes.count == candidate.outcomes.count else {
            return nil
        }

        let pairedOutcomes: [(baseline: EvaluationTaskOutcome, candidate: EvaluationTaskOutcome)]
        let basePrompts = baseline.outcomes.map(\.prompt)
        let candPrompts = candidate.outcomes.map(\.prompt)

        if basePrompts == candPrompts {
            pairedOutcomes = Array(zip(baseline.outcomes, candidate.outcomes))
        } else {
            var queuesByPrompt: [String: [EvaluationTaskOutcome]] = [:]
            for outcome in baseline.outcomes {
                queuesByPrompt[outcome.prompt, default: []].append(outcome)
            }
            var matched: [(EvaluationTaskOutcome, EvaluationTaskOutcome)] = []
            matched.reserveCapacity(candidate.outcomes.count)
            for candOutcome in candidate.outcomes {
                guard var list = queuesByPrompt[candOutcome.prompt], !list.isEmpty else {
                    return nil
                }
                let baseOutcome = list.removeFirst()
                queuesByPrompt[candOutcome.prompt] = list
                matched.append((baseOutcome, candOutcome))
            }
            pairedOutcomes = matched
        }

        var bothPassedCount = 0
        var bothFailedCount = 0
        var regressionsCount = 0
        var improvementsCount = 0
        var statusByPrompt: [String: PairedQuestionFlip] = [:]
        statusByPrompt.reserveCapacity(pairedOutcomes.count)

        for (baseOutcome, candOutcome) in pairedOutcomes {
            let status: PairedQuestionFlip
            switch (baseOutcome.passed, candOutcome.passed) {
            case (true, true):
                status = .bothPassed
                bothPassedCount += 1
            case (false, false):
                status = .bothFailed
                bothFailedCount += 1
            case (true, false):
                status = .regressed
                regressionsCount += 1
            case (false, true):
                status = .improved
                improvementsCount += 1
            }
            statusByPrompt[candOutcome.prompt] = status
        }

        self.totalPaired = pairedOutcomes.count
        self.bothPassed = bothPassedCount
        self.bothFailed = bothFailedCount
        self.regressions = regressionsCount
        self.improvements = improvementsCount
        self.flipRate = Double(regressionsCount + improvementsCount) / Double(max(1, pairedOutcomes.count))
        self.netAccuracyDelta = candidate.accuracyScore - baseline.accuracyScore
        self.mcnemarPValue = Self.exactMcNemarPValue(regressions: regressionsCount, improvements: improvementsCount)
        self.perPromptStatus = statusByPrompt
    }

    /// Exact two-sided binomial McNemar's test p-value over discordant pairs `b = regressions`, `c = improvements`.
    /// Computed in log-space so large discordant counts (e.g., n >= 500) never overflow.
    public static func exactMcNemarPValue(regressions: Int, improvements: Int) -> Double {
        let b = max(0, regressions)
        let c = max(0, improvements)
        let n = b + c
        guard n > 0 else { return 1.0 }

        var logFactorials = [Double](repeating: 0.0, count: n + 1)
        for i in 1...n {
            logFactorials[i] = logFactorials[i - 1] + log(Double(i))
        }

        let kMax = min(b, c)
        let logNFactorial = logFactorials[n]
        let nLogHalf = Double(n) * log(0.5)

        var oneSidedSum = 0.0
        for k in 0...kMax {
            let logProb = logNFactorial - logFactorials[k] - logFactorials[n - k] + nLogHalf
            oneSidedSum += exp(logProb)
        }
        return min(1.0, 2.0 * oneSidedSum)
    }
}
