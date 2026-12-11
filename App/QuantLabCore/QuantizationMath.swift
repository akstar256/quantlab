import Foundation

/// Top-K probability shift for a single vocabulary token between FP16 and compressed models.
public struct TokenProbabilityShift: Codable, Sendable, Equatable, Identifiable {
    public var id: Int32 { tokenID }
    public var tokenID: Int32
    public var tokenText: String
    public var baselineProb: Double
    public var candidateProb: Double

    public var deltaProb: Double {
        candidateProb - baselineProb
    }

    public init(
        tokenID: Int32,
        tokenText: String,
        baselineProb: Double,
        candidateProb: Double
    ) {
        self.tokenID = tokenID
        self.tokenText = tokenText
        self.baselineProb = baselineProb
        self.candidateProb = candidateProb
    }
}

/// Metrics captured for a single generated token step during dual-model diffing.
public struct TokenDiffStep: Codable, Sendable, Equatable, Identifiable {
    public var id: Int { stepIndex }
    public var stepIndex: Int
    public var baselineTokenID: Int32
    public var baselineTokenText: String
    public var candidateTokenID: Int32
    public var candidateTokenText: String
    public var klDivergence: Double
    public var cosineSimilarity: Double
    public var baselineEntropy: Double
    public var candidateEntropy: Double
    public var topShifts: [TokenProbabilityShift]

    public var tokensDiverged: Bool {
        baselineTokenID != candidateTokenID
    }

    public init(
        stepIndex: Int,
        baselineTokenID: Int32,
        baselineTokenText: String,
        candidateTokenID: Int32,
        candidateTokenText: String,
        klDivergence: Double,
        cosineSimilarity: Double,
        baselineEntropy: Double,
        candidateEntropy: Double,
        topShifts: [TokenProbabilityShift]
    ) {
        self.stepIndex = stepIndex
        self.baselineTokenID = baselineTokenID
        self.baselineTokenText = baselineTokenText
        self.candidateTokenID = candidateTokenID
        self.candidateTokenText = candidateTokenText
        self.klDivergence = klDivergence
        self.cosineSimilarity = cosineSimilarity
        self.baselineEntropy = baselineEntropy
        self.candidateEntropy = candidateEntropy
        self.topShifts = topShifts
    }
}

/// Recorded benchmark & evaluation run for a compressed `.aimodel` variant.
public struct VariantBenchmarkRun: Codable, Sendable, Equatable, Identifiable {
    public var id: UUID
    public var variantName: String
    public var aimodelPath: String
    public var timestamp: Date
    public var effectiveBitsPerWeight: Double
    public var diskSizeGB: Double
    public var prefillLatencyMs: Double
    public var decodeTokensPerSecond: Double
    public var peakUnifiedMemoryMB: Double
    public var meanKLDivergence: Double?
    public var evaluationScore: Double?
    public var evaluationSummary: String?
    public var suiteName: String?
    public var questionCount: Int?
    public var truncatedCount: Int?

    public init(
        id: UUID = UUID(),
        variantName: String,
        aimodelPath: String,
        timestamp: Date = Date(),
        effectiveBitsPerWeight: Double,
        diskSizeGB: Double,
        prefillLatencyMs: Double,
        decodeTokensPerSecond: Double,
        peakUnifiedMemoryMB: Double,
        meanKLDivergence: Double? = nil,
        evaluationScore: Double? = nil,
        evaluationSummary: String? = nil,
        suiteName: String? = nil,
        questionCount: Int? = nil,
        truncatedCount: Int? = nil
    ) {
        self.id = id
        self.variantName = variantName
        self.aimodelPath = aimodelPath
        self.timestamp = timestamp
        self.effectiveBitsPerWeight = effectiveBitsPerWeight
        self.diskSizeGB = diskSizeGB
        self.prefillLatencyMs = prefillLatencyMs
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.peakUnifiedMemoryMB = peakUnifiedMemoryMB
        self.meanKLDivergence = meanKLDivergence
        self.evaluationScore = evaluationScore
        self.evaluationSummary = evaluationSummary
        self.suiteName = suiteName
        self.questionCount = questionCount
        self.truncatedCount = truncatedCount
    }
}

/// Pure numerical math kernels for logit divergence, cosine similarity, entropy, and PSNR.
public enum QuantizationMath {
    private static let probabilityFloor = 1e-12

    /// Numerically stable log-softmax over raw logits.
    public static func logSoftmax(_ logits: [Float]) -> [Double] {
        guard !logits.isEmpty else { return [] }
        var maxVal: Float = -.greatestFiniteMagnitude
        for v in logits where v.isFinite {
            if v > maxVal { maxVal = v }
        }
        if maxVal == -.greatestFiniteMagnitude {
            return Array(repeating: -log(Double(logits.count)), count: logits.count)
        }

        var sumExp = 0.0
        for v in logits {
            if v.isFinite {
                sumExp += exp(Double(v - maxVal))
            }
        }
        let logNorm = Double(maxVal) + log(max(sumExp, probabilityFloor))
        return logits.map { v in
            v.isFinite ? Double(v) - logNorm : -30.0
        }
    }

    /// Computes KL divergence $D_{KL}(P \parallel Q) = \sum_i P_i (\log P_i - \log Q_i)$ in nats.
    public static func klDivergence(baselineLogits: [Float], candidateLogits: [Float]) -> Double {
        let count = min(baselineLogits.count, candidateLogits.count)
        guard count > 0 else { return 0 }

        let logP = logSoftmax(Array(baselineLogits.prefix(count)))
        let logQ = logSoftmax(Array(candidateLogits.prefix(count)))

        var kl = 0.0
        for i in 0..<count {
            let p = exp(logP[i])
            if p > probabilityFloor {
                kl += p * (logP[i] - logQ[i])
            }
        }
        return max(0.0, kl)
    }

    /// Shannon entropy $H(P) = -\sum_i P_i \log P_i$ in nats.
    public static func entropy(logits: [Float]) -> Double {
        let logP = logSoftmax(logits)
        var h = 0.0
        for lp in logP {
            let p = exp(lp)
            if p > probabilityFloor {
                h -= p * lp
            }
        }
        return max(0.0, h)
    }

    /// Cosine similarity between two logit vectors.
    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Double {
        let count = min(a.count, b.count)
        guard count > 0 else { return 0 }
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for i in 0..<count {
            let va = Double(a[i])
            let vb = Double(b[i])
            guard va.isFinite, vb.isFinite else { continue }
            dot += va * vb
            normA += va * va
            normB += vb * vb
        }
        let denom = sqrt(normA) * sqrt(normB)
        guard denom > 0 else { return 0 }
        return max(-1.0, min(1.0, dot / denom))
    }

    /// Peak Signal-to-Noise Ratio (dB) comparing compressed tensor/logits against FP16 reference.
    public static func psnr(reference: [Float], candidate: [Float]) -> Double {
        let count = min(reference.count, candidate.count)
        guard count > 0 else { return 0 }
        var maxAbs = 0.0
        var mseSum = 0.0
        for i in 0..<count {
            let r = Double(reference[i])
            let c = Double(candidate[i])
            guard r.isFinite, c.isFinite else { continue }
            maxAbs = max(maxAbs, abs(r))
            let diff = r - c
            mseSum += diff * diff
        }
        let mse = mseSum / Double(count)
        guard mse > 1e-16 else { return 120.0 }
        let peak = max(maxAbs, 1e-6)
        return 10.0 * log10((peak * peak) / mse)
    }

    /// Extracts top-K token indices sorted by baseline probability and their probability deltas.
    public static func topKProbabilityShifts(
        baselineLogits: [Float],
        candidateLogits: [Float],
        k: Int = 5,
        tokenLabeler: (Int32) -> String
    ) -> [TokenProbabilityShift] {
        let count = min(baselineLogits.count, candidateLogits.count)
        guard count > 0, k > 0 else { return [] }

        let logP = logSoftmax(Array(baselineLogits.prefix(count)))
        let logQ = logSoftmax(Array(candidateLogits.prefix(count)))

        // Partial top-k selection by baseline log-probability.
        var topIndices: [(index: Int, logP: Double)] = []
        topIndices.reserveCapacity(k + 1)

        for i in 0..<count {
            let lp = logP[i]
            if topIndices.count < k {
                topIndices.append((i, lp))
                if topIndices.count == k {
                    topIndices.sort { $0.logP > $1.logP }
                }
            } else if lp > topIndices[k - 1].logP {
                topIndices[k - 1] = (i, lp)
                topIndices.sort { $0.logP > $1.logP }
            }
        }
        topIndices.sort { $0.logP > $1.logP }

        return topIndices.map { item in
            let tokenID = Int32(item.index)
            return TokenProbabilityShift(
                tokenID: tokenID,
                tokenText: tokenLabeler(tokenID),
                baselineProb: exp(item.logP),
                candidateProb: exp(logQ[item.index])
            )
        }
    }
}
