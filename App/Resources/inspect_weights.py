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


def _infer_model_id(checkpoint_dir: Path) -> str:
    for part in checkpoint_dir.parts:
        if part.startswith("models--"):
            slug = part[len("models--"):]
            if "--" in slug:
                org, repo = slug.split("--", 1)
                if org and repo:
                    return f"{org}/{repo}"
    name = checkpoint_dir.name
    if len(name) >= 8 and all(c in "0123456789abcdefABCDEF" for c in name):
        parent = checkpoint_dir.parent
        if parent.name == "snapshots" and parent.parent != parent:
            return parent.parent.name
        if parent.name:
            return parent.name
    return name


def _detect_layer_prefix(tensor_files: dict[str, Path]) -> str:
    keys = list(tensor_files.keys())
    for candidate in (
        "model.language_model.layers",
        "language_model.model.layers",
        "model.layers",
    ):
        prefix_dot = f"{candidate}."
        if any(k.startswith(prefix_dot) for k in keys):
            return candidate

    for marker in (".layers.0.self_attn.", ".layers.0.linear_attn."):
        bare_marker = marker.lstrip(".")
        for key in keys:
            lower = key.lower()
            if "vision" in lower or "audio" in lower or "mtp" in lower:
                continue
            if marker in key:
                prefix = key.split(marker, 1)[0]
                if prefix:
                    return f"{prefix}.layers"
            elif key.startswith(bare_marker):
                return "layers"

    return "model.layers"


def _load_projection_tensor(
    tensor_files: dict[str, Path],
    opened: dict[Path, Any],
    layer_prefix: str,
    layer_idx: int,
    role: str,
    subgroup: str,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    intermediate_size: int,
) -> tuple[torch.Tensor, str] | None:
    def _read(tensor_name: str) -> torch.Tensor | None:
        file_path = tensor_files.get(tensor_name)
        if file_path is None or not file_path.is_file():
            return None
        try:
            if file_path not in opened:
                opened[file_path] = safe_open(str(file_path), framework="pt", device="cpu")
            tensor = opened[file_path].get_tensor(tensor_name)
            if tensor.numel() == 0:
                return None
            return tensor
        except Exception:
            return None

    prefixes = [layer_prefix]
    if layer_prefix != "model.layers":
        prefixes.append("model.layers")

    linear_attn_role_map = {
        "q_proj": "in_proj_qkv",
        "k_proj": "in_proj_z",
        "o_proj": "out_proj",
    }

    for prefix in prefixes:
        direct_name = f"{prefix}.{layer_idx}.{subgroup}.{role}.weight"
        direct = _read(direct_name)
        if direct is not None:
            return direct, direct_name

        # Fallback for Phi-style fused QKV (`self_attn.qkv_proj.weight`)
        if role in ("q_proj", "k_proj", "v_proj"):
            fused_name = f"{prefix}.{layer_idx}.self_attn.qkv_proj.weight"
            fused = _read(fused_name)
            if fused is not None:
                q_dim = num_heads * head_dim
                k_dim = num_kv_heads * head_dim
                v_dim = num_kv_heads * head_dim
                if fused.shape[0] >= q_dim + k_dim + v_dim:
                    if role == "q_proj":
                        return fused[:q_dim], f"{fused_name}[0:{q_dim}]"
                    if role == "k_proj":
                        return fused[q_dim : q_dim + k_dim], f"{fused_name}[{q_dim}:{q_dim + k_dim}]"
                    return fused[q_dim + k_dim : q_dim + k_dim + v_dim], f"{fused_name}[{q_dim + k_dim}:{q_dim + k_dim + v_dim}]"

        # Fallback for Qwen 3.5 / Gated DeltaNet hybrid linear-attention layers (`linear_attn`)
        if role in linear_attn_role_map:
            gdn_name = f"{prefix}.{layer_idx}.linear_attn.{linear_attn_role_map[role]}.weight"
            gdn_tensor = _read(gdn_name)
            if gdn_tensor is not None:
                return gdn_tensor, gdn_name

        # Fallback for Phi-style fused MLP Gate/Up (`mlp.gate_up_proj.weight`)
        if role in ("gate_proj", "up_proj"):
            fused_name = f"{prefix}.{layer_idx}.mlp.gate_up_proj.weight"
            fused = _read(fused_name)
            if fused is not None:
                split_size = intermediate_size if fused.shape[0] >= 2 * intermediate_size else fused.shape[0] // 2
                if split_size > 0:
                    if role == "gate_proj":
                        return fused[:split_size], f"{fused_name}[0:{split_size}]"
                    return fused[split_size : 2 * split_size], f"{fused_name}[{split_size}:{2 * split_size}]"

    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect HF safetensors layer weight statistics.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to HF snapshot directory")
    parser.add_argument("--model-id", type=str, default=None, help="Optional model ID override")
    args = parser.parse_args()

    checkpoint_dir: Path = args.checkpoint.expanduser().resolve()
    model_id = (args.model_id or "").strip() or _infer_model_id(checkpoint_dir)
    config_path = checkpoint_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json at {config_path}")

    cfg = json.loads(config_path.read_text())
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    def _cfg_val(key: str, default: Any = None) -> Any:
        val = text_cfg.get(key)
        if val is not None:
            return val
        val = cfg.get(key)
        if val is not None:
            return val
        return default

    num_layers = int(_cfg_val("num_hidden_layers", 28))
    hidden_size = int(_cfg_val("hidden_size", 1024))
    intermediate_size = int(_cfg_val("intermediate_size", hidden_size * 4))
    num_heads = int(_cfg_val("num_attention_heads", max(1, hidden_size // 128)))
    num_kv_heads = int(_cfg_val("num_key_value_heads", num_heads))
    head_dim = int(_cfg_val("head_dim", hidden_size // max(1, num_heads)))
    vocab_size = int(_cfg_val("vocab_size", 32000))
    max_ctx = int(_cfg_val("max_position_embeddings", 8192))
    tie_emb = bool(_cfg_val("tie_word_embeddings", True))
    arch_list = cfg.get("architectures") or ["CausalLM"]

    architecture = {
        "modelID": model_id,
        "architectureName": str(arch_list[0]),
        "hiddenSize": hidden_size,
        "intermediateSize": intermediate_size,
        "numLayers": num_layers,
        "numAttentionHeads": num_heads,
        "numKVHeads": num_kv_heads,
        "headDim": head_dim,
        "vocabSize": vocab_size,
        "maxContextLength": max_ctx,
        "tieWordEmbeddings": tie_emb,
    }

    tensor_files = _resolve_tensor_files(checkpoint_dir)
    layer_prefix = _detect_layer_prefix(tensor_files)
    opened: dict[Path, Any] = {}
    modules: list[dict[str, Any]] = []
    total_steps = num_layers * len(ROLES)
    completed = 0

    try:
        for layer_idx in range(num_layers):
            for role, subgroup in ROLES:
                loaded = _load_projection_tensor(
                    tensor_files=tensor_files,
                    opened=opened,
                    layer_prefix=layer_prefix,
                    layer_idx=layer_idx,
                    role=role,
                    subgroup=subgroup,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    intermediate_size=intermediate_size,
                )
                if loaded is not None:
                    tensor, tensor_name = loaded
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

    if len(modules) == 0:
        sample_keys = ", ".join(list(tensor_files.keys())[:6])
        raise RuntimeError(
            f"No transformer attention/MLP projection weights found under prefix '{layer_prefix}' "
            f"(num_hidden_layers={num_layers}). Sample tensor keys: [{sample_keys}]"
        )

    report = {
        "modelID": model_id,
        "checkpointPath": str(checkpoint_dir),
        "architecture": architecture,
        "modules": modules,
    }
    print(json.dumps({"type": "report", "report": report}), flush=True)


if __name__ == "__main__":
    main()
