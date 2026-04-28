# CacheFlow-KV

**Two-Stage KV Cache Compression with Runtime-Aware Adaptation**

CacheFlow-KV combines token eviction (Stage-A) with per-group symmetric quantization (Stage-B, INT8/INT4) to compress the KV cache in long-context LLM inference. Designed for integration with existing serving engines (vLLM, SGLang) without changes to model architecture or attention kernels.

## Reproducing the Paper Results

### Environment Setup

**Hardware requirements:**

- NVIDIA GPU with CUDA support (RTX 4090 or similar used for paper experiments)
- Minimum 12 GB GPU memory for component-level benchmarks
- Minimum 24 GB GPU memory for serving engine benchmarks

**Software requirements:**

| Component | Version |
|-----------|---------|
| Operating System | Ubuntu 22.04 LTS (recommended) / Windows 11 with WSL2 |
| Python | 3.10+ (3.10 recommended) |
| CUDA Toolkit | 12.1+ |
| PyTorch | 2.1+ (with CUDA support) |

**Step-by-step installation:**

```bash
# 1. Create a Python 3.10 virtual environment
conda create -n cacheflow-kv python=3.10 -y
conda activate cacheflow-kv

# 2. Install PyTorch with CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3. Install remaining dependencies and the package itself
pip install pyyaml matplotlib numpy
pip install -e .

# 4. (Optional) Install serving engines for engine-integration benchmarks
pip install vllm>=0.5.0
pip install sglang>=0.3.0

# 5. Verify installation
python -c "import cacheflow_kv; import torch; print(torch.cuda.is_available())"
```

### Reproduction Guide

The following table maps each paper result to its reproduction command, expected output, and approximate runtime on an RTX 4090.

| Paper Result | Command | Output | Duration |
|---|---|---|---|
| Component-level benchmark (Tables 1--4) | `python benchmarks/benchmark_real.py` | Console output + `artifacts/cacheflow-kv-real/report.json` | ~5 min |
| SOTA full-context comparison (Table 6) | `python benchmarks/sota_full_context.py --trials 3 --seed 42` | `artifacts/sota-full-context/report.json` | ~15 min |
| LaTeX SOTA table | `python benchmarks/make_sota_table.py --input artifacts/sota-full-context/report.json` | LaTeX table printed to stdout | <1 min |
| Ablation study (Table 4) | `python benchmarks/ablation_study.py` | Console output with per-component breakdown | ~10 min |
| Statistical analysis | `python benchmarks/statistical_analysis.py` | Paired t-tests, confidence intervals | ~2 min |
| Publication-quality figures | `python benchmarks/generate_figures.py` | `artifacts/cacheflow-kv-real/figures/*.png` | ~3 min |
| vLLM BlockSpace benchmark | `python engines/run_vllm_blockspace_compression.py` | Engine throughput and latency | ~20 min |
| SGLang RadixCache benchmark | `python engines/run_sglang_blockspace_compression.py` | Engine throughput and latency | ~20 min |
| Inline compression benchmark | `python engines/run_inline_compression_benchmark.py` | Per-layer MAE per decode step | ~10 min |
| Full benchmark suite | `python benchmarks/benchmark_suite.py` | All component benchmarks sequentially | ~30 min |

**Notes:**

- All component-level benchmarks (`benchmarks/`) run on synthetic KV tensors at Llama-3.1-8B dimensions (32 layers, 32 heads, head_dim=128, seq_len=4096, FP16). No model download or network access required.
- Serving engine benchmarks (`engines/`) require `vllm` or `sglang` installed and a loaded model. Set `CUDA_VISIBLE_DEVICES=0` to target a specific GPU.
- Run `pytest tests/` to verify core correctness (compression + quantization unit tests).

## Quick Start

### 1. Install dependencies

```bash
pip install torch pyyaml
pip install -e .
```

### 2. Run component-level benchmark

```bash
python benchmarks/benchmark_real.py
```

### 3. Run SOTA comparison (full 4K context)

```bash
python benchmarks/sota_full_context.py --trials 3 --seed 42
python benchmarks/make_sota_table.py --input artifacts/sota-full-context/report.json
```

### 4. Run ablation study

```bash
python benchmarks/ablation_study.py
```

### 5. Generate figures

```bash
python benchmarks/generate_figures.py
```

### 6. Run serving engine benchmarks (requires vLLM/SGLang)

```bash
python engines/run_vllm_blockspace_compression.py
python engines/run_sglang_blockspace_compression.py
python engines/run_inline_compression_benchmark.py
```

## Project Structure

```
cacheflow_kv/
├── README.md                     # This file
├── requirements.txt              # Dependencies
├── setup.py                      # Package install (pip install -e .)
├── config.yaml                   # Configuration
├── LICENSE
├── paper_cmc.tex / paper_cmc.pdf # Camera-ready paper (CMC)
├── .gitignore
│
├── cacheflow_kv/                 # Core Python package
│   ├── __init__.py
│   ├── compression.py            # Stage-A (eviction) + Stage-B (quantization)
│   └── quantization.py           # INT8/INT4 per-group utilities
│
├── benchmarks/                   # Scripts to reproduce paper results
│   ├── sota_full_context.py      # Head-to-head at 4K context (Table 6)
│   ├── make_sota_table.py        # LaTeX table generator
│   ├── ablation_study.py         # Component ablation (Table 4)
│   ├── benchmark_real.py         # Component-level GPU benchmark
│   ├── benchmark_e2e.py          # End-to-end inference benchmark
│   ├── benchmark_suite.py        # Full benchmark suite
│   ├── sota_comparison.py        # Generation-based SOTA comparison
│   ├── baseline_methods.py       # Baseline method implementations
│   ├── statistical_analysis.py   # Paired t-tests, CI, effect sizes
│   └── generate_figures.py       # Publication-quality figures
│
├── engines/                      # Serving engine integration benchmarks
│   ├── run_vllm_blockspace_compression.py
│   ├── run_sglang_blockspace_compression.py
│   ├── run_inline_compression_benchmark.py
│   ├── run_sglang_inline_benchmark.py
│   ├── run_engine_benchmark.py
│   ├── run_needle_eval.py
│   ├── run_decode_compression.py
│   ├── run_serving_inplace_compression.py
│   └── run_serving_inplace_compression_sglang.py
│
├── integration/                  # Architecture specifications
│   ├── vllm_integration.py       # vLLM BlockSpaceManager integration
│   └── sglang_integration.py     # SGLang RadixCache integration
│
├── tests/                        # Unit tests
│   ├── __init__.py
│   ├── test_compression.py
│   └── test_quantization.py
│
├── Definitions/                  # LaTeX template (tsp.cls)
├── artifacts/                    # Generated benchmark results
└── paper/                        # Empty directory (Windows lock)
```

## Key Results

### SOTA Head-to-Head (4K context, Llama-3.1-8B, RTX 4090D)

| Method       | KV Eff. (MB) | Reduction | MAE    | Time (ms) |
|--------------|-------------|-----------|--------|-----------|
| Full-KV      | 2048.0      | 0.0%      | 0.000  | 0.09      |
| H2O          | 903.2       | 55.9%     | 0.000  | 44.51     |
| SnapKV       | 544.5       | 73.4%     | 0.000  | 33.15     |
| KIVI-INT4    | 512.0       | 75.0%     | 0.086  | 157.99    |
| **CFKV-INT8**| **507.3**   | **75.2%** | **0.006** | **27.88** |
| **CFKV-INT4**| **127.2**   | **93.8%** | **0.100** | **17.69** |

CFKV-INT8 achieves **15.6x lower MAE** than KIVI-INT4 at comparable effective storage with **82% lower compute**. CFKV-INT4 achieves the highest reduction (93.8%) with MAE of 0.100.

### Integration Results (vLLM 0.5.5 + SGLang, TinyLlama-1.1B)

- vLLM baseline: 231 tok/s throughput, 277ms avg latency
- SGLang baseline: 275ms avg latency
- INT8 compression: 50% KV reduction, MAE=0.006
- INT4 compression: 75% KV reduction, MAE=0.100
- Engine-inline: near-zero MAE (Phase 3, vLLM PagedAttention)

## Reproducing Results

### Component-level benchmark (GPU required)

```bash
python benchmarks/benchmark_real.py
```

### SOTA comparison at full context (GPU required)

```bash
python benchmarks/sota_full_context.py --trials 3 --seed 42
```

### Ablation study (GPU required)

```bash
python benchmarks/ablation_study.py
```

### Serving engine benchmarks (requires vLLM/SGLang)

```bash
python engines/run_vllm_blockspace_compression.py
python engines/run_sglang_blockspace_compression.py
```

## Evidence Boundaries

- **Component-level**: Direct GPU measurements on synthetic KV tensors at Llama-3.1-8B dimensions.
- **Closed-loop**: End-to-end inference with TinyLlama-1.1B and Qwen2.5-7B-Int4.
- **Engine integration**: vLLM 0.5.5 and SGLang baselines with CacheFlow-KV compression applied at integration points. Full BlockSpaceManager / RadixCache integration is reference architecture.

## License

MIT License
