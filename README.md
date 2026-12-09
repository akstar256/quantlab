<div align="center">

<img src="docs/app-icon.png" alt="QuantLab App Icon" width="96" height="96" />

# QuantLab

**Interactive Apple Silicon LLM Quantization, Layer Sensitivity & Logit-Divergence Workbench**

Built for **macOS 27** with **Swift 6**, **SwiftUI**, **Metal**, **Core AI**, **Foundation Models**, and **Apple Evaluations**.

[![Platform](https://img.shields.io/badge/platform-macOS%2027.0%2B%20(Apple%20Silicon)-15171A?style=flat-square)](https://developer.apple.com/documentation/coreai)
[![Swift](https://img.shields.io/badge/Swift-6.0-F05138?style=flat-square)](https://www.swift.org/)
[![CoreAI](https://img.shields.io/badge/Apple-Core%20AI%20%2B%20Metal-38A3A5?style=flat-square)](https://github.com/apple/coreai-models)
[![Tests](https://img.shields.io/badge/Tests-44%20Passing%20(8%20Suites)-22C55E?style=flat-square)](#running-tests)

</div>

---

## Overview

**QuantLab** is a native macOS desktop instrument for designing, profiling, comparing, and exporting compressed on-device Large Language Models (`.aimodel`) for Apple Silicon.

Instead of treating model compression as a blind CLI batch job, QuantLab brings together **safetensors weight distribution profiling**, **120fps Metal heatmaps**, **dual-model FP16-vs-quantized token logit diffing**, **Apple `Evaluations` quality benchmarking**, and **validated `coreai-opt` YAML + `.aimodel` export** inside a single `.quantlab` document workspace.

### Why It Exists

Compressing a transformer (such as `Qwen3-0.6B`) from FP16 down to 4-bit or mixed-precision dramatically reduces Unified Memory footprint and increases decode throughput (`tok/s`), **but uniform compression can silently break model behavior**:
- Heavy-tailed projections with high excess kurtosis ($\kappa$) suffer severe clipping error when forced into coarse bit-widths.
- Quantization noise at a single reasoning or syntax token can flip top-1 vocabulary probabilities while leaving surface-level perplexity looking deceptively normal.
- Apple's macOS Graph compiler fuses `Q`/`K`/`V` projections into `self_attn.qkv_proj`, while iOS targets require distinct palettization configs—making hand-written export YAML error-prone.

**QuantLab makes those failure modes visible and fixable in real time.**

### Who It Is Made For

- **On-Device ML & Core AI Engineers** tuning mixed-precision recipes (`FP16`, `INT8`, `INT4`, `FP4`, `K-Means Palettization`, `KV-Cache Quantization`) before shipping `.aimodel` bundles in macOS and iOS apps.
- **LLM Compression Researchers** studying how per-layer excess kurtosis ($\kappa$), $3\sigma$ outliers, and 4-bit quantization MSE relate to token-level KL divergence and downstream task accuracy.
- **Apple Silicon Developers** experimenting with `apple/coreai-models`, `FoundationModels`, `coreai-build`, and Apple's `Evaluations` framework.

### Supported Models

QuantLab's weight inspector (`inspect_weights.py`), Metal Layer Topography, Logit Diff Arena, and `coreai-opt` YAML exporter dynamically adapt to **any transformer architecture and layer count** supported by [`apple/coreai-models`](https://github.com/apple/coreai-models) (e.g., Qwen3 / Qwen3.5, Gemma 3 / 4, Mistral 7B, Phi-4 Mini, SmolLM2 / SmolLM3, OLMo2 — across both single and sharded `model.safetensors.index.json` checkpoints).

> **`Qwen/Qwen3-0.6B` in Quickstart & Screenshots:** `Qwen/Qwen3-0.6B` (28 layers) is used in the screenshots and Quickstart below because it exports in under a minute and lets 16–24 GB Macs hold both FP16 and 4-bit bundles in Unified Memory simultaneously.

---

## Screenshots

### 1. Layer Topography & Weight Inspector (`Metal`)
Inspect every transformer layer × 7 projections (`Q`, `K`, `V`, `O`, `Gate`, `Up`, `Down` — e.g., `28 × 7` on `Qwen3-0.6B`) rendered on Metal at 120fps. Scan excess kurtosis ($\kappa$), jump directly to **Top Hotspots**, **Brush Paint** per-layer bit-widths, protect outlier layers ($\kappa \ge 3$), inspect 64-bin weight histograms, and watch the live `coreai-opt` YAML update automatically.

![QuantLab Layer Topography](docs/screenshots/layer-topography.png)

### 2. Dual-Model Logit Diff Arena
Run FP16 baseline and quantized candidate `.aimodel` bundles side by side in Unified Memory. Scrub along any spike on the **Per-Token KL Divergence & Entropy Ribbon** to inspect exact **Top-5 Vocabulary Probability Shifts**, cosine similarity, and token agreement at every generation step.

![QuantLab Logit Diff Arena](docs/screenshots/logit-diff-arena.png)

### 3. Compression Pareto Frontier & Apple `Evaluations`
Benchmark variants with Apple's `Evaluations` framework using the **15-question Built-in Suite** (`Reasoning`, `Arithmetic`, `Factual QA`, `Coding`, `Logic`), an in-app **Custom Test Set** editor, or **Custom `.jsonl` Imports** with automatic schema detection (canonical, GSM8K `####`, instruction/output) and fallback key mapping. Includes `<think>` stripping & cutoff detection, `\boxed{...}` / `Yes`/`No` verdict extraction, and Pareto plotting of **Effective BPW vs. Accuracy (%)**—with Mixed 4/8-bit (`qwen3_0_6b_mixed48`) reaching **87% (13/15)** at **194 tok/s** (`0.45 GB`).

![QuantLab Pareto and Evaluations](docs/screenshots/pareto-evals.png)

### 4. Interactive 4-Stage Onboarding
First-time launch replaces a cold file dialog with a bespoke `920 × 620` Metal-powered interactive 4-stage introduction: **01 Quantize in Real Time**, **02 Protect the Outliers**, **03 Diff Every Token in Unified Memory**, and **04 Your Lab Is Ready** (live hardware, Xcode toolchain, `.aimodel` bundle, and `uv` environment probing).

![QuantLab Interactive Onboarding](docs/screenshots/onboarding.jpg)

---

## Key Features

- **Real Weight Profiling (`safetensors` → Metal):** Scans Hugging Face checkpoints via `inspect_weights.py` to compute excess kurtosis, $3\sigma$ outlier ratios, 4-bit block-32 MSE, sensitivity scores, and 64-bin weight distributions per tensor.
- **Platform-Aware `coreai-opt` YAML Generation:**
  - **macOS (`Eager` / `Graph`):** Emits `quantization_config` with automatic fused `self_attn.qkv_proj` promotion (highest precision across `Q/K/V` wins) and opt-in mutable KV-cache quantization (`INT8` / `FP8`). The `Mixed 4/8-bit` preset defaults to `Eager` mode with `FP16 (Uncompressed)` KV Cache so mixed-precision weight exports aren't degraded by static KV-cache quantization unless explicitly enabled.
  - **iOS:** Emits `kmeans_palettization_config` (LUT palettization) tailored for iOS Core AI deployment.
- **Flexible Apple `Evaluations` Workbench (`Built-in` / `Custom` / `.jsonl`):** Run serialized evaluations across the 15-question built-in suite, author and export custom prompt/answer sets in a native macOS sheet, or import external `.jsonl` datasets with automatic field detection and interactive key mapping.
- **Drag-to-Reorder Compression Pipeline:** Configure and reorder `Outlier Channel Protection`, `Mixed-Bit Weight Compression`, `KV-Cache Quantization`, `FP8 Activation Calibration`, and `AOT Compile (coreai-build)`.
- **Live Unified Memory Budget Gauge:** Estimates compressed weight + KV-cache + runtime activation footprint against your Mac's physical Unified Memory alongside live process memory pressure (`MemoryPressureGaugeView`).
- **One-Click `.aimodel` Export & Host AOT Compile:** Streams `uv run python -m coreai_models.llm.export` and host-targeted `xcrun coreai-build compile` (writing `.aimodelc` directly inside the writable export folder) in the inspector, with immediate subprocess-group cancellation (`SIGTERM` across `uv` and child Python workers).
- **Document-Based `.quantlab` Packages:** Full macOS `DocumentGroup` autosave and `UndoManager` integration storing `layer-specs.json`, `weight-stats.json`, `benchmark-runs.json`, `eval-summary.json`, `custom-eval.jsonl`, and `recipe.yaml`.
- **Shortcuts & App Intents:** Exposes `RunCompressionJobIntent` and `BenchmarkSummarySnippetIntent` for macOS automation.

---

## Prerequisites & Resources

> [!IMPORTANT]
> QuantLab targets **macOS 27.0+** and Apple's **Core AI** stack. Before building and running all features (live weight scanning, dual-model inference, `Evaluations`, and `.aimodel` export), ensure the system tools, Swift/Python dependencies, and model bundles below are installed.

### 1. Hardware & System Requirements
| Requirement | Minimum / Recommended | Notes |
| --- | --- | --- |
| **Mac** | Apple Silicon (`arm64`) | Required for Metal shaders, Core AI, and unified memory inference |
| **OS** | **macOS 27.0+** | Uses macOS 27 SwiftUI `Document`, Liquid Glass, and Core AI APIs |
| **Unified Memory** | **16 GB min / 24 GB+ recommended** | Dual-model FP16 + 4-bit Logit Diff runs both models in Unified Memory |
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
- **Hugging Face `Qwen/Qwen3-0.6B` Checkpoint** — Quickstart architecture (`Qwen3ForCausalLM`, 28 layers, ~596M tied parameters):
  - Model Card & Weights: [huggingface.co/Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
  - Libraries used for weight scanning: [PyTorch](https://pytorch.org/) · [`safetensors`](https://huggingface.co/docs/safetensors/index) · [`huggingface_hub`](https://huggingface.co/docs/huggingface_hub/index)

### 3. Setup Guide (Models & Python Environments)

#### Step A — Clone `coreai-models` and Export Baseline / Candidate `.aimodel` Bundles
QuantLab links `coreai-models` as a local Swift Package and checks `~/Downloads/coreai-models/exports` by default:

```bash
git clone https://github.com/apple/coreai-models.git ~/Downloads/coreai-models
cd ~/Downloads/coreai-models
uv sync

# 1. Export FP16 Baseline (~1.11 GB)
uv run python -m coreai_models.llm.export Qwen/Qwen3-0.6B \
  --compression none \
  --include-debug-info \
  --output-dir ./exports \
  --output-name qwen3_0_6b_dynamic

# 2. Export 4-bit Dynamic Candidate (~0.31 GB)
uv run python -m coreai_models.llm.export Qwen/Qwen3-0.6B \
  --compression 4bit_weights_8bit_kv_cache \
  --include-debug-info \
  --output-dir ./exports \
  --output-name qwen3_0_6b_4bit_dynamic
```

> **Note:** Exporting `Qwen/Qwen3-0.6B` also caches the Hugging Face `model.safetensors` snapshot under `~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/`, which QuantLab automatically detects on launch. You can also browse to any other local `.aimodel` folder or checkpoint inside the sidebar.
>
> **Optional `HF_TOKEN` Note:** Public models like Qwen3 require no authentication. To export gated Hugging Face models (such as Gemma or Llama) or get higher download rate limits, run `huggingface-cli login` once to save a free Read token.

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

The `QuantLabTests` target contains **44 tests across 8 suites** covering quantization math, YAML export validation across recipe & KV-cache combinations, `.quantlab` package persistence & undo, weight inspection, `coreai-build` asset discovery/compile, dual-model KL logit diffing, Apple `Evaluations` grading (including `.jsonl` schema parsing, `<think>` cutoffs, and `Yes`/`No` verdict extraction), App Intents, and onboarding layout/state bounds.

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
├── App.swift                     # App lifecycle, first-launch onboarding gating, DocumentGroup, Menu commands
├── ContentView.swift             # 3-column NavigationSplitView host + onboarding replay listener
├── Info.plist                    # Bundle metadata & .quantlab UTType declaration
├── Resources/
│   └── inspect_weights.py        # Safetensors scanner (64-bin histograms, kurtosis, 3σ outliers, 4-bit MSE)
├── QuantLabCore/                 # Pure Swift domain models, BPW/memory math, EvalDataset/JSONL parser, CoreAI-Opt YAML
├── QuantLabDocument/             # .quantlab Document package persistence, snapshots, UndoManager mutations
├── QuantLabBridge/               # Subprocess bridges (WeightInspectorWorker, AssetDiscoveryService, CompressionExportWorker)
├── QuantLabRuntime/              # Serialized Core AI dual-model LogitDiffEngine, QuantEvaluationsRunner, UnifiedMemoryMonitor
├── QuantLabShaders/              # Metal shaders & MTKView wrappers (28×7 topography, KL ribbon, memory gauge)
├── QuantLabUI/                   # Main workspace views (Sidebar, Cockpit, Inspector, Logit Diff, Pareto & Custom Eval Sheets)
├── QuantLabOnboarding/           # 4-stage 120fps Metal onboarding views, shader wrappers & environment probe
└── QuantLabIntents/              # App Intents & Shortcuts integration
QuantLabTests/                    # 44 Swift Testing cases across 8 test suites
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
