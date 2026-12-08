#include <metal_stdlib>
#include <SwiftUI/SwiftUI_Metal.h>

using namespace metal;

// MARK: - Shared Scientific Colormap (Slate -> Deep Teal -> Amber -> Luminous Gold)

inline float3 scientificHeatColor(float t) {
    float x = clamp(t, 0.0f, 1.0f);
    // Restrained laboratory palette (no neon purple/cyan slop)
    const float3 c0 = float3(0.10f, 0.12f, 0.16f); // Cool graphite baseline
    const float3 c1 = float3(0.15f, 0.42f, 0.50f); // Deep scientific teal
    const float3 c2 = float3(0.76f, 0.49f, 0.14f); // Warm amber warning
    const float3 c3 = float3(0.98f, 0.84f, 0.36f); // Luminous outlier gold

    if (x < 0.35f) {
        return mix(c0, c1, x / 0.35f);
    } else if (x < 0.72f) {
        return mix(c1, c2, (x - 0.35f) / 0.37f);
    } else {
        return mix(c2, c3, (x - 0.72f) / 0.28f);
    }
}

// MARK: - 1. Weight Topography Matrix Shader

struct TopographyFrameUniforms {
    float2 viewportSize;
    uint layerCount;
    uint roleCount;
    int selectedLayer;
    int selectedRole;
    int hoveredLayer;
    int hoveredRole;
    float time;
    float reduceMotion;
};

struct TopographyCellData {
    float normalizedSensitivity; // 0..1
    float normalizedKurtosis;    // 0..1
    float effectiveBits;         // e.g. 3..16
    float isOverridden;          // 0 or 1
};

struct QuadVertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex QuadVertexOut topographyVertex(uint vertexID [[vertex_id]]) {
    constexpr float2 positions[6] = {
        float2(-1.0f, -1.0f), float2( 1.0f, -1.0f), float2(-1.0f,  1.0f),
        float2(-1.0f,  1.0f), float2( 1.0f, -1.0f), float2( 1.0f,  1.0f)
    };
    QuadVertexOut out;
    out.position = float4(positions[vertexID], 0.0f, 1.0f);
    out.uv = float2(
        (positions[vertexID].x + 1.0f) * 0.5f,
        1.0f - (positions[vertexID].y + 1.0f) * 0.5f
    );
    return out;
}

fragment float4 topographyFragment(
    QuadVertexOut in [[stage_in]],
    constant TopographyFrameUniforms &u [[buffer(0)]],
    device const TopographyCellData *cells [[buffer(1)]]
) {
    if (u.layerCount == 0 || u.roleCount == 0) {
        return float4(0.08f, 0.09f, 0.11f, 1.0f);
    }

    float fLayer = clamp(in.uv.x, 0.0f, 0.9999f) * float(u.layerCount);
    float fRole = clamp(in.uv.y, 0.0f, 0.9999f) * float(u.roleCount);

    uint layerIdx = uint(fLayer);
    uint roleIdx = uint(fRole);
    float2 cellUV = float2(fract(fLayer), fract(fRole));

    // Precision grid gap
    float gapX = 0.08f;
    float gapY = 0.09f;
    float inCellX = smoothstep(gapX, gapX + 0.04f, cellUV.x) * (1.0f - smoothstep(1.0f - gapX - 0.04f, 1.0f - gapX, cellUV.x));
    float inCellY = smoothstep(gapY, gapY + 0.04f, cellUV.y) * (1.0f - smoothstep(1.0f - gapY - 0.04f, 1.0f - gapY, cellUV.y));
    float cellMask = inCellX * inCellY;

    uint idx = layerIdx * u.roleCount + roleIdx;
    TopographyCellData cell = cells[idx];

    float3 baseHeat = scientificHeatColor(cell.normalizedSensitivity);

    // Micro-ridge contour inside cell reflecting outlier kurtosis & quantization risk
    float phase = (u.reduceMotion > 0.5f) ? 0.0f : u.time * 1.4f;
    float ridgeWave = sin((cellUV.y * 14.0f) + cell.normalizedKurtosis * 5.0f + sin(cellUV.x * 6.283f + phase) * 0.6f);
    float ridge = smoothstep(0.55f, 0.95f, ridgeWave) * (0.14f + 0.22f * cell.normalizedKurtosis);
    float3 color = baseHeat + float3(ridge * 0.95f, ridge * 0.78f, ridge * 0.38f);

    // Bit-width encoding badge bar along bottom edge of each cell
    if (cellUV.y > 0.76f && cellUV.y < 0.87f && cellUV.x > 0.14f && cellUV.x < 0.86f) {
        float bitNorm = clamp((cell.effectiveBits - 2.0f) / 14.0f, 0.0f, 1.0f);
        float3 barColor = mix(float3(0.45f, 0.52f, 0.58f), float3(0.96f, 0.96f, 0.94f), bitNorm);
        if (cell.isOverridden > 0.5f) {
            barColor = float3(0.97f, 0.72f, 0.26f);
        }
        color = mix(color, barColor, 0.75f);
    }

    float3 bg = float3(0.065f, 0.072f, 0.088f);
    float3 finalRGB = mix(bg, color, cellMask);

    // Crisp, unmistakable selection & hover rings (rendered over gap + inner bezel for contrast on gold/teal cells)
    bool isSelected = (int(layerIdx) == u.selectedLayer && int(roleIdx) == u.selectedRole);
    bool isHovered = (int(layerIdx) == u.hoveredLayer && int(roleIdx) == u.hoveredRole);
    float borderDist = min(min(cellUV.x - gapX, 1.0f - gapX - cellUV.x), min(cellUV.y - gapY, 1.0f - gapY - cellUV.y));

    if (isSelected) {
        if (borderDist >= -0.06f && borderDist < 0.055f) {
            finalRGB = float3(1.0f, 0.99f, 0.96f);
        } else if (borderDist >= 0.055f && borderDist < 0.115f) {
            finalRGB = float3(0.05f, 0.06f, 0.08f);
        }
    } else if (isHovered && borderDist >= -0.035f && borderDist < 0.045f) {
        finalRGB = mix(finalRGB, float3(0.96f, 0.86f, 0.52f), 0.90f);
    }

    return float4(finalRGB, 1.0f);
}

// MARK: - 2. Logit Divergence Ribbon Shader

struct RibbonFrameUniforms {
    float2 viewportSize;
    uint tokenCount;
    int selectedToken;
    int hoveredToken;
    float maxKL;
    float time;
    float reduceMotion;
};

struct RibbonTokenSample {
    float klDivergence;
    float baselineEntropy;
    float candidateEntropy;
    float diverged; // 1.0 if argmax token differs from FP16
};

inline RibbonTokenSample sampleRibbon(device const RibbonTokenSample *samples, uint count, float fIdx) {
    float clamped = clamp(fIdx, 0.0f, float(max(1u, count) - 1u));
    uint i0 = uint(floor(clamped));
    uint i1 = min(i0 + 1u, count - 1u);
    float t = smoothstep(0.0f, 1.0f, fract(clamped));

    RibbonTokenSample a = samples[i0];
    RibbonTokenSample b = samples[i1];
    RibbonTokenSample res;
    res.klDivergence = mix(a.klDivergence, b.klDivergence, t);
    res.baselineEntropy = mix(a.baselineEntropy, b.baselineEntropy, t);
    res.candidateEntropy = mix(a.candidateEntropy, b.candidateEntropy, t);
    res.diverged = max(a.diverged, b.diverged);
    return res;
}

fragment float4 ribbonFragment(
    QuadVertexOut in [[stage_in]],
    constant RibbonFrameUniforms &u [[buffer(0)]],
    device const RibbonTokenSample *samples [[buffer(1)]]
) {
    float3 bg = float3(0.068f, 0.074f, 0.090f);

    // Subtle horizontal scientific baseline grid
    float gridY = abs(fract(in.uv.y * 4.0f) - 0.5f);
    if (gridY > 0.485f) {
        bg += float3(0.03f, 0.035f, 0.045f);
    }

    if (u.tokenCount == 0) {
        return float4(bg, 1.0f);
    }

    float fToken = clamp(in.uv.x, 0.0f, 1.0f) * float(max(1u, u.tokenCount - 1u));
    uint nearestIdx = uint(round(fToken));
    RibbonTokenSample s = sampleRibbon(samples, u.tokenCount, fToken);

    float klNorm = clamp(s.klDivergence / max(u.maxKL, 0.08f), 0.0f, 1.0f);
    float entNorm = clamp(s.baselineEntropy / 5.0f, 0.0f, 1.0f);

    // Ribbon center around y = 0.55, upper amplitude from KL divergence, lower envelope from entropy
    float centerY = 0.58f;
    float upperEdge = centerY - (0.04f + klNorm * 0.44f);
    float lowerEdge = centerY + (0.04f + entNorm * 0.24f);

    float aa = 0.014f;
    float insideRibbon = smoothstep(upperEdge - aa, upperEdge + aa, in.uv.y)
                       * (1.0f - smoothstep(lowerEdge - aa, lowerEdge + aa, in.uv.y));

    float pulse = (u.reduceMotion > 0.5f) ? 0.0f : sin(in.uv.x * 18.0f - u.time * 2.2f) * 0.04f;
    float3 heat = scientificHeatColor(clamp(klNorm + pulse, 0.0f, 1.0f));

    // Crisp luminous ridge along the upper KL curve
    float ridgeDist = abs(in.uv.y - upperEdge);
    float ridgeGlow = exp(-ridgeDist * 65.0f);
    float3 ribbonColor = mix(heat * 0.65f, heat * 1.25f + float3(0.18f, 0.14f, 0.06f), ridgeGlow);

    float3 col = mix(bg, ribbonColor, insideRibbon * 0.88f);
    col += heat * ridgeGlow * 0.45f;

    // Token column tick + mismatch indicator
    float tokenSpacing = 1.0f / float(max(1u, u.tokenCount));
    float distToNearest = abs(in.uv.x - (float(nearestIdx) / float(max(1u, u.tokenCount - 1u))));
    if (u.tokenCount == 1) {
        distToNearest = abs(in.uv.x - 0.5f);
    }

    if (samples[nearestIdx].diverged > 0.5f && distToNearest < tokenSpacing * 0.14f && in.uv.y < 0.18f) {
        col = mix(col, float3(0.95f, 0.42f, 0.22f), 0.9f);
    }

    float viewWidth = max(1.0f, u.viewportSize.x);
    if (u.hoveredToken >= 0 && uint(u.hoveredToken) < u.tokenCount && u.hoveredToken != u.selectedToken) {
        float hoverX = (u.tokenCount <= 1u) ? 0.5f : (float(u.hoveredToken) / float(u.tokenCount - 1u));
        float hoverDistPx = abs(in.uv.x - hoverX) * viewWidth;
        float hoverAlpha = exp(-hoverDistPx * hoverDistPx * 0.35f);
        col = mix(col, float3(0.92f, 0.82f, 0.55f), hoverAlpha * 0.45f);
    }

    if (u.selectedToken >= 0 && uint(u.selectedToken) < u.tokenCount) {
        float selectedX = (u.tokenCount <= 1u) ? 0.5f : (float(u.selectedToken) / float(u.tokenCount - 1u));
        float selDistPx = abs(in.uv.x - selectedX) * viewWidth;
        float lineAlpha = exp(-selDistPx * selDistPx * 0.28f);
        col = mix(col, float3(0.98f, 0.98f, 0.95f), lineAlpha * 0.85f);
        if (in.uv.y < 0.09f && selDistPx < 4.0f) {
            col = float3(0.98f, 0.92f, 0.45f);
        }
    }

    return float4(col, 1.0f);
}

// MARK: - 3. Unified Memory Pressure Liquid Glass Caustic Shader

[[stitchable]] half4 memoryPressureCaustic(
    float2 position,
    half4 color,
    float2 size,
    float utilization,
    float time,
    float reduceMotion
) {
    if (size.x <= 1.0f || size.y <= 1.0f || color.a < 0.01h) {
        return color;
    }
    float2 uv = position / size;
    float phase = (reduceMotion > 0.5f) ? 0.0f : time * 1.35f;
    float caustic = sin(uv.x * 16.0f + phase) * cos(uv.y * 9.0f - phase * 0.7f);
    float shimmer = smoothstep(0.25f, 0.95f, caustic) * 0.11f;

    half3 tint = color.rgb;
    if (utilization > 0.82f) {
        tint = mix(tint, half3(0.92h, 0.42h, 0.18h), 0.35h);
    }
    tint += half3(shimmer * 0.9h, shimmer * 0.85h, shimmer * 0.7h);
    return half4(tint, color.a);
}
