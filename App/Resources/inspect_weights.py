#!/usr/bin/env python3
"""Fast weight distribution & quantization sensitivity inspector for HuggingFace safetensors."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

ROLES = [
    ("q_proj", "self_attn"),
    ("k_proj", "self_attn"),
    ("v_proj", "self_attn"),
    ("o_proj", "self_attn"),
    ("gate_proj", "mlp"),
    ("up_proj", "mlp"),
    ("down_proj", "mlp"),
]


def _resolve_tensor_files(checkpoint_dir: Path) -> dict[str, Path]:
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text())
        weight_map = data.get("weight_map", {})
        return {name: checkpoint_dir / fname for name, fname in weight_map.items()}
    single_path = checkpoint_dir / "model.safetensors"
    if not single_path.is_file():
        raise FileNotFoundError(f"No model.safetensors found in {checkpoint_dir}")
    with safe_open(str(single_path), framework="pt", device="cpu") as f:
        return {k: single_path for k in f.keys()}


def _simulate_int4_block_mse(tensor: torch.Tensor, block_size: int = 32) -> float:
    flat = tensor.reshape(-1)
    rem = flat.numel() % block_size
    if rem != 0:
        flat = torch.nn.functional.pad(flat, (0, block_size - rem))
    blocks = flat.view(-1, block_size)
    max_abs = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = torch.clamp(torch.round(blocks / scale), -8.0, 7.0)
    recon = q * scale
    diff = blocks - recon
    return float((diff * diff).mean().item())


def _inspect_tensor(
    tensor: torch.Tensor,
    layer_idx: int,
    role: str,
    tensor_name: str,
    num_bins: int = 64,
) -> dict[str, Any]:
    w = tensor.detach().to(dtype=torch.float32)
    shape = list(w.shape)
    param_count = int(w.numel())
    flat = w.reshape(-1)

    min_val = float(flat.min().item())
    max_val = float(flat.max().item())
    mean = float(flat.mean().item())
    centered = flat - mean
    var = float((centered * centered).mean().item())
    std = math.sqrt(max(var, 1e-16))

    # Excess kurtosis: E[(x - mu)^4] / sigma^4 - 3
    m4 = float((centered.pow(4)).mean().item())
    excess_kurtosis = (m4 / (std**4)) - 3.0 if std > 1e-10 else 0.0

    outlier_frac = float(((centered.abs()) > (3.0 * std)).to(torch.float32).mean().item())
    mse_4bit = _simulate_int4_block_mse(w, block_size=32)

    # Normalized sensitivity combining relative 4-bit MSE and heavy-tail kurtosis.
    rel_mse = mse_4bit / max(var, 1e-12)
    sensitivity = (rel_mse * 100.0) + max(0.0, math.log1p(max(0.0, excess_kurtosis))) * 0.45

    # Histogram over clamped range [-4*std, +4*std] around mean so outliers don't crush bins.
    h_min = max(min_val, mean - 4.0 * std)
    h_max = min(max_val, mean + 4.0 * std)
    if h_max <= h_min:
        h_min, h_max = min_val - 1e-4, max_val + 1e-4

    # Sample up to 262,144 elements deterministically for fast histogramming on large layers.
    if flat.numel() > 262_144:
        stride = max(1, flat.numel() // 262_144)
        sample = flat[::stride]
    else:
        sample = flat

    hist = torch.histc(sample.clamp(h_min, h_max), bins=num_bins, min=h_min, max=h_max)
    hist_max = float(hist.max().item())
    bins = (hist / hist_max).tolist() if hist_max > 0 else [0.0] * num_bins

    return {
        "layerIndex": layer_idx,
        "role": role,
        "tensorName": tensor_name,
        "shape": shape,
        "paramCount": param_count,
        "minValue": min_val,
        "maxValue": max_val,
        "mean": mean,
        "stdDev": std,
        "excessKurtosis": excess_kurtosis,
        "outlierFraction3Sigma": outlier_frac,
        "quantizationMSE4Bit": mse_4bit,
        "sensitivityScore": sensitivity,
        "histogramMin": h_min,
        "histogramMax": h_max,
        "histogramBins": [round(float(b), 4) for b in bins],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect HF safetensors layer weight statistics.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to HF snapshot directory")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    args = parser.parse_args()

    checkpoint_dir: Path = args.checkpoint.expanduser().resolve()
    config_path = checkpoint_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json at {config_path}")

    cfg = json.loads(config_path.read_text())
    num_layers = int(cfg.get("num_hidden_layers", 28))
    hidden_size = int(cfg.get("hidden_size", 1024))
    intermediate_size = int(cfg.get("intermediate_size", 3072))
    num_heads = int(cfg.get("num_attention_heads", 16))
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    head_dim = int(cfg.get("head_dim", hidden_size // max(1, num_heads)))
    vocab_size = int(cfg.get("vocab_size", 151936))
    max_ctx = int(cfg.get("max_position_embeddings", 8192))
    tie_emb = bool(cfg.get("tie_word_embeddings", True))
    arch_list = cfg.get("architectures") or ["CausalLM"]

    architecture = {
        "modelID": args.model_id,
        "architectureName": str(arch_list[0]),
        "hiddenSize": hidden_size,
        "intermediateSize": intermediate_size,
        "numLayers": num_layers,
        "numAttentionHeads": num_heads,
        "numKVHeads": num_kv_heads,
        "headDim": head_dim,
        "vocabSize": vocab_size,
        "maxContextLength": min(max_ctx, 8192),
        "tieWordEmbeddings": tie_emb,
    }

    tensor_files = _resolve_tensor_files(checkpoint_dir)
    opened: dict[Path, Any] = {}
    modules: list[dict[str, Any]] = []
    total_steps = num_layers * len(ROLES)
    completed = 0

    try:
        for layer_idx in range(num_layers):
            for role, subgroup in ROLES:
                tensor_name = f"model.layers.{layer_idx}.{subgroup}.{role}.weight"
                file_path = tensor_files.get(tensor_name)
                if file_path is not None:
                    if file_path not in opened:
                        opened[file_path] = safe_open(str(file_path), framework="pt", device="cpu")
                    tensor = opened[file_path].get_tensor(tensor_name)
                    modules.append(_inspect_tensor(tensor, layer_idx, role, tensor_name))
                completed += 1
            print(
                json.dumps(
                    {
                        "type": "progress",
                        "completed": completed,
                        "total": total_steps,
                        "layer": layer_idx,
                    }
                ),
                flush=True,
            )
    finally:
        opened.clear()

    report = {
        "modelID": args.model_id,
        "checkpointPath": str(checkpoint_dir),
        "architecture": architecture,
        "modules": modules,
    }
    print(json.dumps({"type": "report", "report": report}), flush=True)


if __name__ == "__main__":
    main()
