#include <metal_stdlib>
using namespace metal;

struct OnboardingQuadOut {
    float4 position [[position]];
    float2 uv;
};

vertex OnboardingQuadOut onboardingQuadVertex(uint vertexID [[vertex_id]]) {
    constexpr float2 positions[6] = {
        float2(-1.0f, -1.0f), float2( 1.0f, -1.0f), float2(-1.0f,  1.0f),
        float2(-1.0f,  1.0f), float2( 1.0f, -1.0f), float2( 1.0f,  1.0f)
    };
    OnboardingQuadOut out;
    out.position = float4(positions[vertexID], 0.0f, 1.0f);
    out.uv = float2(
        (positions[vertexID].x + 1.0f) * 0.5f,
        1.0f - (positions[vertexID].y + 1.0f) * 0.5f
    );
    return out;
}

// MARK: - Stage 1: Real-Time Step-Field Quantizer

struct OnboardingWaveUniforms {
    float2 viewportSize;
    float2 pointerUV;      // -1 if inactive
    float quantizeAmount;  // 0.0 = FP16 continuous -> 1.0 = INT2 coarse terraces
    float stepLevels;      // e.g. 256 -> 16 -> 4
    float time;
    float reduceMotion;
};

inline float continuousWaveY(float x, float time, float2 pointerUV, float reduceMotion) {
    float t = (reduceMotion > 0.5f) ? 0.0f : time;
    float base = 0.50f
        + 0.21f * sin(x * 7.6f - t * 1.15f)
        + 0.09f * cos(x * 15.2f + t * 0.65f);

    if (pointerUV.x >= 0.0f && pointerUV.y >= 0.0f) {
        float dx = x - pointerUV.x;
        float bump = exp(-dx * dx * 42.0f) * (pointerUV.y - 0.5f) * 0.28f;
        base += bump;
    }
    return clamp(base, 0.12f, 0.88f);
}

fragment float4 onboardingQuantizeWaveFragment(
    OnboardingQuadOut in [[stage_in]],
    constant OnboardingWaveUniforms &u [[buffer(0)]]
) {
    // Anodized matte dark graphite (#15171A -> #1C1F24)
    float3 graphiteDark = float3(0.082f, 0.090f, 0.102f);
    float3 graphiteMid  = float3(0.110f, 0.122f, 0.141f);
    float3 bg = mix(graphiteDark, graphiteMid, smoothstep(0.0f, 1.0f, 1.0f - in.uv.y));

    // Subtle scientific grid
    float2 grid = abs(fract(in.uv * float2(16.0f, 8.0f)) - 0.5f);
    float gridLine = step(0.486f, max(grid.x, grid.y));
    bg += float3(0.024f, 0.028f, 0.034f) * gridLine;

    float2 px = max(float2(1.0f), u.viewportSize);
    float epsX = 1.5f / px.x;

    float yCont = continuousWaveY(in.uv.x, u.time, u.pointerUV, u.reduceMotion);
    float levels = max(3.0f, u.stepLevels);

    // Horizontally + vertically stepped quantization terraces
    float stepX = mix(in.uv.x, (floor(in.uv.x * levels * 1.8f) + 0.5f) / (levels * 1.8f), smoothstep(0.05f, 0.95f, u.quantizeAmount));
    float yAtStepX = continuousWaveY(stepX, u.time, u.pointerUV, u.reduceMotion);
    float yQuantRaw = floor(yAtStepX * levels + 0.5f) / levels;
    float ySignal = mix(yCont, yQuantRaw, smoothstep(0.0f, 0.18f, u.quantizeAmount));

    // Neighbor sample for crisp vertical terrace risers
    float stepXPrev = mix(in.uv.x - epsX, (floor((in.uv.x - epsX) * levels * 1.8f) + 0.5f) / (levels * 1.8f), smoothstep(0.05f, 0.95f, u.quantizeAmount));
    float yPrev = mix(
        continuousWaveY(in.uv.x - epsX, u.time, u.pointerUV, u.reduceMotion),
        floor(continuousWaveY(stepXPrev, u.time, u.pointerUV, u.reduceMotion) * levels + 0.5f) / levels,
        smoothstep(0.0f, 0.18f, u.quantizeAmount)
    );

    float3 tealCore = float3(0.220f, 0.639f, 0.647f); // #38A3A5
    float3 tealBright = float3(0.298f, 0.788f, 0.941f); // #4CC9F0
    float3 amberSignal = float3(0.961f, 0.620f, 0.043f); // #F59E0B

    float3 col = bg;

    // Subtle quantization error band between FP16 reference and quantized steps
    float minBand = min(yCont, ySignal);
    float maxBand = max(yCont, ySignal);
    if (in.uv.y >= minBand && in.uv.y <= maxBand && u.quantizeAmount > 0.06f) {
        float residueAlpha = clamp(abs(yCont - ySignal) * 5.0f, 0.05f, 0.24f) * u.quantizeAmount;
        col = mix(col, amberSignal, residueAlpha);
    }

    // Soft teal under-fill beneath the active signal
    float underFill = smoothstep(ySignal + 0.015f, ySignal, in.uv.y) * smoothstep(0.92f, 0.45f, in.uv.y);
    col += tealCore * underFill * 0.16f * (1.0f - (in.uv.y - ySignal) * 0.8f);

    // Faint FP16 reference ghost line when quantized
    if (u.quantizeAmount > 0.06f) {
        float distRefPx = abs(in.uv.y - yCont) * px.y;
        float dash = step(0.45f, fract(in.uv.x * 48.0f));
        float refStroke = exp(-distRefPx * distRefPx * 0.55f) * dash * 0.45f * u.quantizeAmount;
        col = mix(col, float3(0.70f, 0.76f, 0.82f), refStroke);
    }

    // Crisp anti-aliased main curve + terrace risers
    float distMin = min(abs(in.uv.y - ySignal), abs(in.uv.y - yPrev));
    float distVertical = (in.uv.y >= min(ySignal, yPrev) && in.uv.y <= max(ySignal, yPrev)) ? 0.0f : distMin;
    float distPx = min(abs(in.uv.y - ySignal), distVertical) * px.y;

    float glow = exp(-abs(in.uv.y - ySignal) * 28.0f) * 0.35f;
    float coreLine = exp(-distPx * distPx * 0.38f);
    float3 strokeColor = mix(tealBright, float3(0.92f, 0.98f, 1.0f), coreLine * 0.5f);

    col += tealCore * glow;
    col = mix(col, strokeColor, clamp(coreLine, 0.0f, 1.0f));

    return float4(col, 1.0f);
}

// MARK: - Stage 2: Interactive Mini Layer Topography

struct OnboardingMiniTopoUniforms {
    float2 viewportSize;
    uint columnCount;
    uint rowCount;
    int selectedColumn;
    int hoveredColumn;
    uint outlierMask;   // Bitmask of high-kurtosis columns (e.g. col 3 & 11)
    uint pinnedMask;    // Bitmask of columns pinned to INT8
    float time;
    float reduceMotion;
};

fragment float4 onboardingTopographyFragment(
    OnboardingQuadOut in [[stage_in]],
    constant OnboardingMiniTopoUniforms &u [[buffer(0)]]
) {
    float3 bg = float3(0.082f, 0.090f, 0.104f);
    if (u.columnCount == 0 || u.rowCount == 0) {
        return float4(bg, 1.0f);
    }

    float fCol = clamp(in.uv.x, 0.0f, 0.9999f) * float(u.columnCount);
    float fRow = clamp(in.uv.y, 0.0f, 0.9999f) * float(u.rowCount);
    uint colIdx = uint(fCol);
    uint rowIdx = uint(fRow);
    float2 cellUV = float2(fract(fCol), fract(fRow));

    float gapX = 0.09f;
    float gapY = 0.10f;
    float inX = smoothstep(gapX, gapX + 0.045f, cellUV.x) * (1.0f - smoothstep(1.0f - gapX - 0.045f, 1.0f - gapX, cellUV.x));
    float inY = smoothstep(gapY, gapY + 0.045f, cellUV.y) * (1.0f - smoothstep(1.0f - gapY - 0.045f, 1.0f - gapY, cellUV.y));
    float cellMask = inX * inY;

    bool isOutlier = ((u.outlierMask >> colIdx) & 1u) != 0u;
    bool isPinned = ((u.pinnedMask >> colIdx) & 1u) != 0u;

    float3 tealDeep = float3(0.145f, 0.390f, 0.430f);
    float3 tealStable = float3(0.220f, 0.639f, 0.647f);
    float3 amberHot = float3(0.961f, 0.620f, 0.043f);
    float3 graphiteCell = float3(0.130f, 0.155f, 0.185f);

    float hash = fract(sin(float(colIdx * 17u + rowIdx * 31u)) * 43758.5453f);
    float3 cellColor = mix(graphiteCell, tealDeep, 0.35f + 0.45f * hash);

    float pulsePhase = (u.reduceMotion > 0.5f) ? 0.5f : (0.5f + 0.5f * sin(u.time * 2.8f + float(colIdx) * 0.4f));

    if (isOutlier && !isPinned) {
        // High-kurtosis amber outlier column gently pulsing
        float rowHeat = (rowIdx == 2u || rowIdx == 3u) ? 1.0f : 0.72f;
        cellColor = mix(amberHot * 0.75f, float3(0.99f, 0.78f, 0.28f), pulsePhase * rowHeat);
    } else if (isOutlier && isPinned) {
        // Protected at INT8 -> calm deep scientific teal with precision bar
        cellColor = mix(tealDeep, tealStable, 0.75f);
    }

    // Bottom precision badge inside each cell
    if (cellUV.y > 0.75f && cellUV.y < 0.86f && cellUV.x > 0.16f && cellUV.x < 0.84f) {
        float3 badgeCol = isPinned ? float3(0.298f, 0.788f, 0.941f) : (isOutlier ? float3(1.0f, 0.86f, 0.52f) : float3(0.45f, 0.54f, 0.60f));
        cellColor = mix(cellColor, badgeCol, 0.82f);
    }

    // Subtle hover tint strictly inside cell bounds (selection ring is drawn cleanly in SwiftUI)
    bool isHoveredCol = (int(colIdx) == u.hoveredColumn);
    if (isHoveredCol) {
        cellColor = mix(cellColor, float3(0.92f, 0.80f, 0.48f), 0.16f);
    }

    float3 finalRGB = mix(bg, cellColor, cellMask);

    return float4(finalRGB, 1.0f);
}

// MARK: - Stage 3: Animated KL-Divergence Ribbon

struct OnboardingRibbonUniforms {
    float2 viewportSize;
    uint tokenCount;
    int selectedToken;
    float time;
    float reduceMotion;
};

inline float synthKLValue(float x, float time, float reduceMotion) {
    float t = (reduceMotion > 0.5f) ? 0.0f : time;
    float driftCenter = 0.56f + 0.08f * sin(t * 0.55f);
    float peak1 = exp(-pow((x - driftCenter) * 9.0f, 2.0f)) * 0.85f;
    float peak2 = exp(-pow((x - 0.26f) * 14.0f, 2.0f)) * 0.34f;
    float ripple = 0.12f + 0.07f * sin(x * 22.0f - t * 1.8f);
    return clamp(peak1 + peak2 + ripple, 0.05f, 1.0f);
}

fragment float4 onboardingRibbonFragment(
    OnboardingQuadOut in [[stage_in]],
    constant OnboardingRibbonUniforms &u [[buffer(0)]]
) {
    float3 bg = float3(0.082f, 0.090f, 0.104f);
    float gridY = abs(fract(in.uv.y * 4.0f) - 0.5f);
    if (gridY > 0.486f) {
        bg += float3(0.024f, 0.028f, 0.034f);
    }

    float kl = synthKLValue(in.uv.x, u.time, u.reduceMotion);
    float entropy = 0.25f + 0.22f * cos(in.uv.x * 11.0f + ((u.reduceMotion > 0.5f) ? 0.0f : u.time * 0.7f));

    float centerY = 0.60f;
    float upperEdge = centerY - (0.06f + kl * 0.42f);
    float lowerEdge = centerY + (0.05f + entropy * 0.24f);

    float aa = 0.014f;
    float inside = smoothstep(upperEdge - aa, upperEdge + aa, in.uv.y)
                 * (1.0f - smoothstep(lowerEdge - aa, lowerEdge + aa, in.uv.y));

    float3 tealDeep = float3(0.145f, 0.420f, 0.460f);
    float3 tealBright = float3(0.298f, 0.788f, 0.941f);
    float3 amberPeak = float3(0.961f, 0.620f, 0.043f);

    float3 heat = mix(tealDeep, tealBright, smoothstep(0.10f, 0.48f, kl));
    heat = mix(heat, amberPeak, smoothstep(0.48f, 0.86f, kl));

    float ridgeDist = abs(in.uv.y - upperEdge);
    float ridgeGlow = exp(-ridgeDist * 62.0f);
    float3 ribbonCol = mix(heat * 0.62f, heat * 1.25f + float3(0.12f, 0.10f, 0.05f), ridgeGlow);

    float3 col = mix(bg, ribbonCol, inside * 0.90f);
    col += heat * ridgeGlow * 0.42f;

    // Crisp selected token scrubber cursor
    uint count = max(2u, u.tokenCount);
    if (u.selectedToken >= 0 && uint(u.selectedToken) < count) {
        float selX = float(u.selectedToken) / float(count - 1u);
        float distPx = abs(in.uv.x - selX) * max(1.0f, u.viewportSize.x);
        float cursorAlpha = exp(-distPx * distPx * 0.28f);
        col = mix(col, float3(0.98f, 0.98f, 0.95f), cursorAlpha * 0.85f);
        if (in.uv.y < 0.09f && distPx < 4.0f) {
            col = amberPeak;
        }
    }

    return float4(col, 1.0f);
}
