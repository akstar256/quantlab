<div align="center">

<img src="docs/app-icon.png" alt="QuantLab App Icon" width="96" height="96" />

# QuantLab

**Interactive Apple Silicon LLM Quantization, Layer Sensitivity & Logit-Divergence Workbench**

Built for **macOS 27** with **Swift 6**, **SwiftUI**, **Metal**, **Core AI**, **Foundation Models**, and **Apple Evaluations**.

[![Platform](https://img.shields.io/badge/platform-macOS%2027.0%2B%20(Apple%20Silicon)-15171A?style=flat-square)](https://developer.apple.com/documentation/coreai)
[![Swift](https://img.shields.io/badge/Swift-6.0-F05138?style=flat-square)](https://www.swift.org/)
[![CoreAI](https://img.shields.io/badge/Apple-Core%20AI%20%2B%20Metal-38A3A5?style=flat-square)](https://github.com/apple/coreai-models)
[![Tests](https://img.shields.io/badge/Tests-58%20Passing%20(8%20Suites)-22C55E?style=flat-square)](#running-tests)

</div>

---

## Overview

**QuantLab** is a native macOS desktop instrument for designing, profiling, comparing, and exporting compressed on-device Large Language Models (`.aimodel`) for Apple Silicon.

Instead of treating model compression as a blind CLI batch job, QuantLab brings together **safetensors weight distribution profiling**, **120fps Metal heatmaps**, **dual-model FP16/BF16-vs-quantized token logit diffing**, **paired Apple `Evaluations` benchmarking with McNemar's test**, and **validated `coreai-opt` YAML + `.aimodel` export** inside a single `.quantlab` document workspace.

### Why It Exists

Compressing a transformer (such as `Qwen3-0.6B`, `Qwen3.5-2B`, or `Qwen3.5-4B`) from 16-bit down to 4-bit or mixed-precision dramatically reduces Unified Memory footprint and increases decode throughput (`tok/s`), **but uniform compression can silently break model behavior**:
- Heavy-tailed projections with high excess kurtosis ($\kappa$) suffer severe clipping error when forced into coarse bit-widths.
- Hybrid Gated DeltaNet models (`Qwen3.5` / `Qwen3.6` / `Qwen3.8`) contain fragile recurrent gates (`linear_attn.in_proj_a`, `in_proj_b`, `conv1d`) that collapse unless pinned uncompressed.
- Quantization noise at a single reasoning or syntax token can flip top-1 vocabulary probabilities while leaving surface-level perplexity looking deceptively normal.
- Apple's macOS Graph compiler fuses `Q`/`K`/`V` projections into `self_attn.qkv_proj`, while iOS targets require distinct palettization configs—making hand-written export YAML error-prone.

**QuantLab makes those failure modes visible and fixable in real time.**

### Who It Is Made For

- **On-Device ML & Core AI Engineers** tuning mixed-precision recipes (`FP16`, `BF16`, `INT8`, `INT4`, `FP4`, `K-Means Palettization`, `KV-Cache Quantization`, and `--max-context-length` caps) before shipping `.aimodel` bundles in macOS and iOS apps.
- **LLM Compression Researchers** studying how per-layer excess kurtosis ($\kappa$), $3\sigma$ outliers, and 4-bit quantization MSE relate to token-level KL divergence, paired flip rates, exact McNemar $p$-values, and downstream task accuracy.
- **Apple Silicon Developers** experimenting with `apple/coreai-models`, `FoundationModels`, `coreai-build`, and Apple's `Evaluations` framework.

### Supported Models

QuantLab's weight inspector (`inspect_weights.py`), architecture reader (`config.json` + nested `text_config` for VLMs), Metal Layer Topography, Logit Diff Arena, and `coreai-opt` YAML exporter dynamically adapt to **any transformer or hybrid architecture and layer count** supported by [`apple/coreai-models`](https://github.com/apple/coreai-models):
- **Qwen3 & Qwen2.5** (`0.6B` – `30B+`, standard `model.layers.*` and fused QKV)
- **Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrid Gated DeltaNet** (`0.8B`, `2B`, `4B`, `9B`, `27B`, `35B-A3B` — native `linear_attn` weight inspection & fragile gate protection)
- **Gemma 3 / 3n & Gemma 4** (`E2B`, `E4B`, `4B`, `12B` — nested `text_config` & multimodal `language_model` tensor prefixes; Gemma 4 weight inspection & bundle eval are supported natively, while Gemma 4 export uses `apple/coreai-models`' standalone `models/gemma4/export.py` rather than `coreai.llm.export`)
- **Mistral / Mixtral**, **Phi-3 / Phi-4 Mini**, **SmolLM2 / SmolLM3**, and **OLMo2** (single and sharded `model.safetensors.index.json` checkpoints)

![Supported coreai-models LLM Registry](docs/screenshots/supported%20models.png)

> **Dynamic Hardware & Model Scaling:** QuantLab automatically reads your checkpoint's `config.json`, detects Hugging Face `models--<org>--<repo>` cache identifiers, scales memory estimates to your Mac's actual Unified Memory (16 GB – 128 GB+), and includes a **Model & Export Compatibility** pre-flight popover right in the sidebar.

---

## Screenshots

### 1. Layer Topography & Weight Inspector (`Metal`)
Inspect every transformer layer × 7 projections (`Q`, `K`, `V`, `O`, `Gate`, `Up`, `Down`) rendered on Metal at 120fps across both standard attention and hybrid Gated DeltaNet models. Scan excess kurtosis ($\kappa$), jump directly to **Top Hotspots**, **Brush Paint** per-layer bit-widths, protect outlier layers ($\kappa \ge 3$), pick **FP16/BF16 Compute Precision**, **Context Length** caps (`Model Default` – `32K`), and watch the live `coreai-opt` YAML update automatically.

- **Qwen3-0.6B (`28 × 7`) — `Baseline (BF16)` Preset:**
![QuantLab Layer Topography Qwen3-0.6B](docs/screenshots/6a.png)

- **Qwen3.5-2B (`24 × 7` Hybrid Gated DeltaNet) — `INT8 Mac` + `8K (8192)` Context Cap & Wired Memory Telemetry:**
![QuantLab Layer Topography Qwen3.5-2B](docs/screenshots/2a.png)

- **Qwen3.5-4B (`32 × 7` Hybrid Gated DeltaNet) — `4-bit Mac` (BF16):**
![QuantLab Layer Topography Qwen3.5-4B](docs/screenshots/4a.png)

### 2. Dual-Model Logit Diff Arena
Run `FP16` or `BF16` baseline and quantized candidate `.aimodel` bundles through a pipelined Unified Memory execution engine (preventing OOMs on 4B+ models, with a single-model fast path when baseline and candidate match). Scrub along any spike on the **Per-Token KL Divergence & Entropy Ribbon** to inspect exact **Top-5 Vocabulary Probability Shifts**, cosine similarity, and token agreement at every generation step.

- **Qwen3-0.6B (`BF16 Baseline` @ 73.0 tok/s vs. `Mixed 4/8-bit` @ 146.0 tok/s — Mean KL `0.0341`, Agreement `90%`):**
![QuantLab Logit Diff Arena Qwen3-0.6B](docs/screenshots/6b.png)

- **Qwen3.5-2B (`BF16 Baseline` @ 23.9 tok/s vs. `Mixed 4/8-bit` @ 55.5 tok/s — Mean KL `0.0158`, Agreement `100%`):**
![QuantLab Logit Diff Arena Qwen3.5-2B](docs/screenshots/2b.png)

- **Qwen3.5-4B (`BF16 Baseline` @ 11.4 tok/s vs. `Mixed 4/8-bit` @ 25.9 tok/s — Mean KL `0.0116`, Agreement `95%`):**
![QuantLab Logit Diff Arena Qwen3.5-4B](docs/screenshots/4b.png)

### 3. Compression Pareto Frontier & Apple `Evaluations`
Benchmark variants deterministically (greedy decoding) with Apple's `Evaluations` framework using the **15-question Built-in Suite** (`Reasoning`, `Arithmetic`, `Factual QA`, `Coding`, `Logic`), an in-app **Custom Test Set** editor, or **Custom `.jsonl` Imports** with automatic schema detection (canonical, GSM8K `####`, instruction/output) and fallback key mapping. Includes **Paired vs. Baseline** flip-rate analysis, exact **McNemar's test** significance ($p$-value), `Flips Only` / `Truncated` filters, `<think>` stripping & mid-thought truncation tracking, `\boxed{...}` / `Yes`/`No` verdict extraction, and persisted **Effective BPW vs. Accuracy (%)** Pareto plotting.

- **Qwen3-0.6B — `Mixed 4/8-bit (BF16)` achieves 80% (12/15) @ 187 tok/s (`0.45 GB`, +7% over BF16 baseline):**
![QuantLab Pareto and Evaluations Qwen3-0.6B](docs/screenshots/6c.png)

- **Qwen3.5-4B — `Mixed 4/8-bit (BF16)` achieves 93% (14/15) @ 25.9 tok/s (`3.69 GB`) vs. BF16 100% @ 11.2 tok/s (`7.84 GB`):**
![QuantLab Pareto and Evaluations Qwen3.5-4B](docs/screenshots/4c.png)

#### Verified Paired Benchmarks (Apple M5 · 24 GB Unified Memory · Built-in 15 Qs · Greedy `temperature = 0.0`)

| Model (BF16 Paired) | Context | BF16 Baseline | Mixed 4/8-bit (`Protect κ ≥ 3`) | Uniform 4-bit |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen3-0.6B` | `8K` | `73% (11/15)` · `1.11 GB` · `83 tok/s` | **`80% (12/15)`** (`0 ✓→× · 1 ×→✓`) · `0.45 GB` · `187 tok/s` | `67% (10/15)` (`2 ✓→× · 1 ×→✓`) · `0.31 GB` · `152 tok/s` |
| `Qwen/Qwen3.5-2B` | `8K` | `73% (11/15)` · `3.51 GB` · `25.7 tok/s` | **`73% (11/15)`** (`0%` flips: `0 ✓→× · 0 ×→✓`) · `1.71 GB` · `54.2 tok/s` | `73% (11/15)` (`13%` flips: `1 ✓→× · 1 ×→✓`) · `1.39 GB` · `64.4 tok/s` |
| `Qwen/Qwen3.5-4B` | `262K` | `100% (15/15)` · `7.84 GB` · `11.2 tok/s` | **`93% (14/15)`** (`0` wrong, `1` `<think>` cap) · `3.69 GB` · `25.9 tok/s` | `87% (13/15)` (`2` `<think>` cap) · `3.22 GB` · `29.0 tok/s` |

> **Key Takeaways:**
> - **Why paired flip tracking matters:** On `Qwen3.5-2B`, aggregate accuracy makes Mixed 4/8-bit and Uniform 4-bit look identical at `73%`, yet paired analysis reveals Mixed 4/8-bit matched BF16 on all **15/15** questions (`0%` flips, `100%` Arena logit agreement) while Uniform 4-bit masked a Reasoning regression (`1 ✓→×`) behind an Arithmetic flip (`1 ×→✓`).
> - **Why `--max-context-length` matters on 24 GB Macs:** Capping `Qwen3.5-2B` from its native `262K` context to `8K` kept peak kernel wired memory at **`2.7 GB`** (zero swap, 15-question eval in ~7s), compared to **`18.6 GB` wired memory** on uncapped `262K` `Qwen3.5-4B`.

### 4. Interactive 4-Stage Onboarding
First-time launch replaces a cold file dialog with a bespoke `920 × 620` Metal-powered interactive 4-stage introduction: **01 Quantize in Real Time**, **02 Protect the Outliers**, **03 Diff Every Token in Unified Memory**, and **04 Your Lab Is Ready** (live hardware, Xcode toolchain, `.aimodel` bundle, and `uv` environment probing).

![QuantLab Interactive Onboarding](docs/screenshots/onboarding.jpg)

---

## Key Features

- **Real Multi-Architecture Weight Profiling (`safetensors` → Metal):** Scans single or sharded Hugging Face checkpoints via `inspect_weights.py` across standard (`model.layers`), multimodal (`language_model.model.layers`, `model.language_model.layers`, `text_config`), Phi fused QKV, and Qwen3.5 hybrid `linear_attn` layouts to compute excess kurtosis, $3\sigma$ outlier ratios, 4-bit block-32 MSE, sensitivity scores, and 64-bin histograms.
- **Presets, Compute Precision & Export Context Cap:**
  - Built-in presets: `Baseline (BF16)`, `INT8 Mac`, `Mixed 4/8-bit`, `4-bit Mac`, `FP4 + 8-bit KV`, `3-bit Palettized`, and `Custom`.
  - Toggle **Compute Precision (`FP16` / `BF16`)** passed directly to `--compute-precision`, and cap **Context Length** (`Model Default`, `4K`, `8K`, `16K`, `32K` via `--max-context-length`, defaulting iOS exports to `4096`) for leaner, faster exports on 128K–262K context models.
- **Platform-Aware `coreai-opt` YAML Generation:**
  - **macOS (`Eager` / `Graph`):** Emits `quantization_config` with fused `self_attn.qkv_proj` + unfused `q_proj`/`k_proj`/`v_proj` promotion, automatic protection for hybrid Gated DeltaNet gates (`linear_attn.(in_proj_a|in_proj_b|conv1d)`), and opt-in mutable KV-cache quantization (`INT8` / `FP8`).
  - **iOS:** Emits `kmeans_palettization_config` (LUT palettization) tailored for iOS Core AI deployment.
- **Rigorous Paired Apple `Evaluations` Workbench (`Built-in` / `Custom` / `.jsonl`):**
  - Greedy deterministic decoding across the 15-question built-in suite, native custom test-set editor, or imported `.jsonl` datasets.
  - Computes paired baseline-vs-candidate net delta, flip rate, regressions/improvements (`✓→×` / `×→✓`), and exact McNemar's test $p$-values, strips multi-family reasoning tags (`<think>`, `<thought>`, `<|thought|>`) while separating token-limit truncations from wrong answers, and persists exported recipe BPW by bundle name for accurate Pareto charts across restarts.
- **Pipelined Dual-Model Logit Diff Engine:** Loads/unloads models safely to avoid 4B+ Unified Memory OOMs, handles cross-family vocab mismatches cleanly, and takes a single-model fast path when comparing identical bundles.
- **Real-Time Mach Unified Memory Budget Gauge:** Displays dynamic recipe or active `.aimodel` bundle memory estimates alongside live process footprint, kernel wired memory (`wire_count`), and host memory pressure (`MemoryPressureGaugeView`).
- **One-Click `.aimodel` Export & Host AOT Compile:** Streams `RELEASE`-mode `uv run python -m coreai_models.llm.export` (omitting debug info by default for leaner bundles) and host-targeted `xcrun coreai-build compile` directly into writable export folders with `.aimodelc` fallback discovery, surfaced Python error diagnostics, and immediate subprocess-group cancellation (`SIGTERM`).
- **Document-Based `.quantlab` Packages & Shortcuts:** Full macOS `DocumentGroup` autosave, `UndoManager`, checkpoint path persistence, and App Intents (`RunCompressionJobIntent`, `BenchmarkSummarySnippetIntent`).

---

## Prerequisites & Resources

> [!IMPORTANT]
> QuantLab targets **macOS 27.0+** and Apple's **Core AI** stack. Before building and running all features (live weight scanning, dual-model inference, `Evaluations`, and `.aimodel` export), ensure the system tools, Swift/Python dependencies, and model bundles below are installed.

### 1. Hardware & System Requirements
| Requirement | Minimum / Recommended | Notes |
| --- | --- | --- |
| **Mac** | Apple Silicon (`arm64`) | Required for Metal shaders, Core AI, and unified memory inference |
| **OS** | **macOS 27.0+** | Uses macOS 27 SwiftUI `Document`, Liquid Glass, and Core AI APIs |
| **Unified Memory** | **16 GB min / 24 GB+ recommended** | Dual-model Logit Diff scales dynamically to host RAM (16 GB – 128 GB+) |
| **Xcode** | **Xcode 27.0+** with Metal Toolchain | Provides `CoreAI`, `FoundationModels`, `Evaluations`, and `xcrun coreai-build` |

Verify `coreai-build` is available in your active Xcode toolchain:
```bash
xcrun --find coreai-build
```

### 2. Required Tools & Repositories

- **Apple `coreai-models`** — Official Core AI model export recipes, `coreai_models` Python primitives, and `CoreAILM` Swift package:
  - Repository: [github.com/apple/coreai-models](https://github.com/apple/coreai-models)
  - Qwen3 Export Guide: [models/qwen3/README.md](https://github.com/apple/coreai-models/tree/main/models/qwen3)
  - Core AI Docs: [developer.apple.com/documentation/coreai](https://developer.apple.com/documentation/coreai)
- **`uv` (Python Package & Environment Manager)** — Used to run `coreai_models.llm.export`:
  - Docs: [docs.astral.sh/uv](https://docs.astral.sh/uv/)
  ```bash
  brew install uv
  ```
- **Hugging Face Checkpoints** — Quickstart uses `Qwen/Qwen3-0.6B`, and QuantLab also supports `Qwen/Qwen3.5-*`, `google/gemma-3-*` / `gemma-4-*`, `microsoft/Phi-4-mini-instruct`, `mistralai/Mistral-7B-Instruct-v0.3`, `HuggingFaceTB/SmolLM3-3B`, and `allenai/OLMo-2-*`:
  - Quickstart Model Card: [huggingface.co/Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
  - Libraries used for weight scanning: [PyTorch](https://pytorch.org/) · [`safetensors`](https://huggingface.co/docs/safetensors/index) · [`huggingface_hub`](https://huggingface.co/docs/huggingface_hub/index)

### 3. Setup Guide (Models & Python Environments)

#### Step A — Clone `coreai-models` and Export Baseline / Candidate `.aimodel` Bundles
QuantLab links `coreai-models` as a local Swift Package and checks `~/Downloads/coreai-models/exports` by default:

```bash
git clone https://github.com/apple/coreai-models.git ~/Downloads/coreai-models
cd ~/Downloads/coreai-models
uv sync

# 1. Export BF16 Baseline (~1.11 GB for Qwen3-0.6B)
uv run python -m coreai_models.llm.export Qwen/Qwen3-0.6B \
  --compression none \
  --compute-precision bfloat16 \
  --output-dir ./exports \
  --output-name qwen3_0_6b_bf16

# 2. Export 4-bit Dynamic Candidate (~0.31 GB)
uv run python -m coreai_models.llm.export Qwen/Qwen3-0.6B \
  --compression 4bit_weights_8bit_kv_cache \
  --compute-precision bfloat16 \
  --output-dir ./exports \
  --output-name qwen3_0_6b_4bit_dynamic
```

> **Context Cap Tip:** For long-context models (`Qwen3.5`, `Gemma 3`, `Phi-4` with `128K`–`262K` native context), pass `--max-context-length 8192` (or select **8K** in QuantLab's **Context Length** picker) to dramatically cut wired GPU memory and avoid SSD swap on 16–24 GB Macs.
>
> **Note:** Exporting a Hugging Face model caches its `safetensors` snapshot under `~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/`, which QuantLab automatically detects and syncs to the architecture profile. You can also browse to any other local `.aimodel` folder or checkpoint inside the sidebar (QuantLab remembers your last chosen checkpoint).
>
> **Optional `HF_TOKEN` Note:** Public models like Qwen3/Qwen3.5 require no authentication. To export gated Hugging Face models (such as Gemma or Llama) or get higher download rate limits, run `huggingface-cli login` once to save a free Read token.

#### Step B — Create the Python Weight Inspector Environment (`QuantLabEnv`)
`WeightInspectorWorker` executes `App/Resources/inspect_weights.py` using `~/QuantLabEnv/.venv/bin/python` (resolved dynamically via `NSHomeDirectory()`):

```bash
uv venv ~/QuantLabEnv/.venv --python 3.12
uv pip install --python ~/QuantLabEnv/.venv/bin/python torch safetensors
```

#### Step C — Local Path Configuration (If Your Directories Differ)
All Swift runtime paths (`~/Downloads/coreai-models`, `~/Downloads/coreai-models/exports`, and `~/QuantLabEnv/.venv/bin/python`) resolve automatically via `NSHomeDirectory()` so any user following Steps A & B works out of the box.

Only the local Swift package path in `New Project.xcodeproj/project.xcproj` (`"packages"` → `../../../../../../Downloads/coreai-models`) needs re-pointing in Xcode if you clone `quantlab` at a different folder depth or store `coreai-models` outside `~/Downloads/coreai-models`.

---

## Building & Running

1. Open `New Project.xcodeproj` in **Xcode 27.0+**.
2. Wait for Swift Package Manager to resolve `coreai-models` and its transitive dependencies (`swift-transformers`, `swift-huggingface`, `swift-jinja`, `xgrammar`, `swift-collections`, `swift-crypto`, `yyjson`, `EventSource`).
3. Under **Signing & Capabilities** for `New Project`, select your own **Signing Team** (or *Sign to Run Locally*), and keep **App Sandbox disabled** (`ENABLE_APP_SANDBOX = NO`) so QuantLab can invoke your local `uv`, Python, and `xcrun coreai-build` subprocesses.
4. Select the **`New Project`** scheme (`QuantLab.app`) with destination **My Mac**, and press **Cmd + R** (`⌘R`).

---

## Running Tests

The `QuantLabTests` target contains **58 tests across 8 suites** covering quantization math, multi-architecture YAML export validation (including Qwen3.5 `linear_attn` protection & KV-cache combinations), `.quantlab` package persistence & undo, dynamic checkpoint/architecture sync & nested `text_config`, multi-layout weight inspection, `coreai-build` asset discovery/compile, dual-model KL logit diffing, paired Apple `Evaluations` grading (`.jsonl` schema parsing, `<think>` cutoffs, McNemar's test, `Yes`/`No` verdict extraction), live wired memory telemetry, App Intents, and onboarding layout/state bounds.

Run the full macOS test suite in Xcode (**Cmd + U**) or from Terminal:

```bash
xcodebuild test \
  -project "New Project.xcodeproj" \
  -scheme "New Project" \
  -destination "platform=macOS"
```

---

## Project Architecture

```text
App/
├── App.swift                     # Lifecycle, onboarding gating, DocumentGroup, menus
├── ContentView.swift             # 3-column NavigationSplitView + onboarding replay
├── Info.plist                    # Bundle metadata & .quantlab UTType
├── Resources/
│   └── inspect_weights.py        # Multi-arch safetensors scanner (kurtosis, MSE, 64-bin)
├── QuantLabCore/                 # Domain models, BPW/memory math, McNemar, JSONL, YAML
├── QuantLabDocument/             # .quantlab persistence, checkpoint sync, UndoManager
├── QuantLabBridge/               # Workers for inspection, asset discovery, and export
├── QuantLabRuntime/              # LogitDiffEngine, QuantEvaluationsRunner, MemoryMonitor
├── QuantLabShaders/              # Metal shaders (N×7 topography, KL ribbon, RAM gauge)
├── QuantLabUI/                   # Sidebar, Compatibility Popover, Cockpit, Pareto/Evals
├── QuantLabOnboarding/           # 4-stage 120fps Metal onboarding & environment probe
└── QuantLabIntents/              # App Intents & Shortcuts integration
QuantLabTests/                    # 58 Swift Testing cases across 8 suites
```

---

## Tech Stack

<p align="left">
  <img src="docs/icons/swift-96x96_2x.png" alt="Swift" width="36" height="36" />&nbsp;&nbsp;
  <img src="docs/icons/swiftui-96x96_2x.png" alt="SwiftUI" width="36" height="36" />&nbsp;&nbsp;
  <img src="docs/icons/metal-256x256_2x.png" alt="Metal" width="36" height="36" />&nbsp;&nbsp;
  <img src="docs/icons/core-ai-96x96_2x.png" alt="Core AI" width="36" height="36" />&nbsp;&nbsp;
  <img src="docs/icons/foundationmodel-96x96_2x.png" alt="Foundation Models" width="36" height="36" />
</p>

- **UI & Document Architecture:** Swift 6, SwiftUI (macOS 27 `DocumentGroup`, `Liquid Glass`, `@Observable`, `@Animatable`), Swift Charts
- **GPU Visualization:** Metal & MetalKit (`QuantLabShaders.metal`, `OnboardingQuantShaders.metal`)
- **On-Device Inference & Evaluation:** Apple `CoreAI`, `CoreAILanguageModels` (`coreai-models`), `FoundationModels`, `Evaluations`, `Tokenizers`
- **Model Compression & Profiling:** `coreai_models.llm.export` via `uv`, `xcrun coreai-build`, PyTorch + `safetensors`
