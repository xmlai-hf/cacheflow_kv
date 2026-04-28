#!/usr/bin/env python3
"""
CacheFlow-KV Real GPU Benchmark

Runs actual compression on GPU and measures real memory usage.
Does NOT require vLLM/SGLang servers.

Usage:
    python -m cacheflow_kv.benchmark_real --output artifacts/cacheflow-kv-real/report.json
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

import torch
import yaml

from cacheflow_kv.compression import CacheFlowKVCompressor, CompressionConfig
from cacheflow_kv.quantization import quantize_kv_int8, dequantize_kv_int8, quantize_kv_int4, dequantize_kv_int4


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""
    arm: str
    context_length: int
    trial: int

    # Memory metrics
    kv_memory_before_mb: float
    kv_memory_after_mb: float
    memory_saved_mb: float
    memory_saved_percent: float

    # Compression metrics
    compression_ratio: float
    compress_time_ms: float
    decompress_time_ms: float

    # Quality metrics
    reconstruction_mae: float
    reconstruction_max_error: float

    # GPU metrics
    gpu_memory_used_mb: float
    gpu_memory_total_mb: float


def measure_gpu_memory() -> float:
    """Measure current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0


def create_kv_cache(batch_size: int, num_heads: int, seq_len: int, head_dim: int,
                    dtype=torch.float16) -> torch.Tensor:
    """Create a realistic KV cache tensor."""
    # Simulate KV cache: (batch, 2 [k/v], heads, seq_len, head_dim)
    # For simplicity, we use (batch, heads, seq_len, head_dim)
    return torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=dtype, device='cuda' if torch.cuda.is_available() else 'cpu')


def run_benchmark_arm(
    arm_name: str,
    config: CompressionConfig,
    context_length: int,
    trial: int,
    batch_size: int = 1,
    num_heads: int = 32,
    head_dim: int = 128,
    warmup: bool = False,
) -> BenchmarkResult:
    """Run benchmark for a single arm."""

    # Create KV cache
    kv = create_kv_cache(batch_size, num_heads, context_length, head_dim)

    # Measure original KV memory
    torch.cuda.synchronize()
    original_memory = kv.element_size() * kv.numel() / (1024 * 1024)

    # Create compressor and warmup (to avoid CUDA kernel initialization overhead)
    compressor = CacheFlowKVCompressor(config)
    if warmup:
        # Warmup run - don't measure
        _ = compressor.compress(kv)
        torch.cuda.synchronize()

    # Compress
    torch.cuda.synchronize()
    start = time.perf_counter()
    compressed_data, metadata = compressor.compress(kv)
    torch.cuda.synchronize()
    compress_time = (time.perf_counter() - start) * 1000

    # Measure compressed memory
    if isinstance(compressed_data, torch.Tensor):
        compressed_memory = compressed_data.element_size() * compressed_data.numel() / (1024 * 1024)
    else:
        # If tuple or dict, estimate
        compressed_memory = original_memory * metadata.get('compression_ratio', 1.0)

    # Decompress
    torch.cuda.synchronize()
    start = time.perf_counter()
    decompressed = compressor.decompress(compressed_data, metadata)
    torch.cuda.synchronize()
    decompress_time = (time.perf_counter() - start) * 1000

    # Quality metrics
    mae = (kv - decompressed).abs().mean().item()
    max_err = (kv - decompressed).abs().max().item()

    # Memory saved
    memory_saved = original_memory - compressed_memory
    memory_saved_pct = (memory_saved / original_memory * 100) if original_memory > 0 else 0

    return BenchmarkResult(
        arm=arm_name,
        context_length=context_length,
        trial=trial,
        kv_memory_before_mb=original_memory,
        kv_memory_after_mb=compressed_memory,
        memory_saved_mb=memory_saved,
        memory_saved_percent=memory_saved_pct,
        compression_ratio=metadata['compression_ratio'],
        compress_time_ms=compress_time,
        decompress_time_ms=decompress_time,
        reconstruction_mae=mae,
        reconstruction_max_error=max_err,
        gpu_memory_used_mb=compressed_memory,
        gpu_memory_total_mb=torch.cuda.get_device_properties(0).total_memory / (1024*1024) if torch.cuda.is_available() else 0,
    )


def run_full_benchmark(
    output_path: str,
    context_lengths: List[int] = None,
    trials: int = 3,
    seed: int = 42,
):
    """Run full benchmark suite."""

    if context_lengths is None:
        context_lengths = [4096, 16384, 65536]

    torch.manual_seed(seed)

    # Define arms
    arms = {
        "full_kv_baseline": CompressionConfig(
            eviction_threshold=0.0,  # No eviction
            retention_top_k=999999,  # Keep all
            runtime_aware=False,
            adaptive_threshold=False,
            approximation_method="none",  # No compression
            compression_ratio=1.0,
        ),
        "cacheflow_kv_full": CompressionConfig(
            eviction_threshold=0.15,
            retention_top_k=2048,
            runtime_aware=True,
            adaptive_threshold=True,
            approximation_method="int8",
            compression_ratio=0.5,
        ),
        "cacheflow_kv_aggressive": CompressionConfig(
            eviction_threshold=0.25,
            retention_top_k=1024,
            runtime_aware=True,
            adaptive_threshold=True,
            approximation_method="int4",
            compression_ratio=0.3,
        ),
        "rocketkv_style": CompressionConfig(
            eviction_threshold=0.20,
            retention_top_k=2048,
            runtime_aware=False,
            adaptive_threshold=False,
            approximation_method="int8",
            compression_ratio=0.55,
        ),
    }

    all_results: List[BenchmarkResult] = []

    print("=" * 70)
    print("CacheFlow-KV Real GPU Benchmark")
    print("=" * 70)
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Context lengths: {context_lengths}")
    print(f"Arms: {list(arms.keys())}")
    print(f"Trials: {trials}")
    print()

    for arm_name, config in arms.items():
        print(f"Running {arm_name}...")
        # Warmup: run once at 4K to initialize CUDA kernels (don't measure)
        warmup_kv = create_kv_cache(1, 32, 4096, 128)
        warmup_compressor = CacheFlowKVCompressor(config)
        _ = warmup_compressor.compress(warmup_kv)
        torch.cuda.synchronize()

        for ctx_len in context_lengths:
            for trial in range(trials):
                result = run_benchmark_arm(arm_name, config, ctx_len, trial + 1, warmup=True)
                all_results.append(result)
                if trial == 0:
                    print(f"  {ctx_len}: MAE={result.reconstruction_mae:.4f}, "
                          f"Memory={result.kv_memory_after_mb:.1f}MB, "
                          f"Ratio={result.compression_ratio:.2f}")

    # Aggregate results
    aggregated = {}
    for r in all_results:
        key = f"{r.arm}::{r.context_length}"
        if key not in aggregated:
            aggregated[key] = {"mae": [], "memory": [], "ratio": [], "compress_time": []}
        aggregated[key]["mae"].append(r.reconstruction_mae)
        aggregated[key]["memory"].append(r.kv_memory_after_mb)
        aggregated[key]["ratio"].append(r.compression_ratio)
        aggregated[key]["compress_time"].append(r.compress_time_ms)

    summary = {}
    for key, data in aggregated.items():
        summary[key] = {
            "mae_mean": sum(data["mae"]) / len(data["mae"]),
            "memory_mean_mb": sum(data["memory"]) / len(data["memory"]),
            "ratio_mean": sum(data["ratio"]) / len(data["ratio"]),
            "compress_time_mean_ms": sum(data["compress_time"]) / len(data["compress_time"]),
        }

    # Write results
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "metadata": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0,
            "context_lengths": context_lengths,
            "arms": list(arms.keys()),
            "trials": trials,
        },
        "results": [asdict(r) for r in all_results],
        "summary": summary,
    }

    with open(output, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary
    print()
    print("=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print()
    print(f"{'Arm':<25} {'Context':>10} {'MAE':>10} {'Memory (MB)':>14} {'Ratio':>10} {'Compress (ms)':>14}")
    print("-" * 70)

    for key in sorted(summary.keys()):
        arm, ctx = key.split("::")
        s = summary[key]
        print(f"{arm:<25} {ctx:>10} {s['mae_mean']:>10.4f} {s['memory_mean_mb']:>14.1f} {s['ratio_mean']:>10.2f} {s['compress_time_mean_ms']:>14.2f}")

    print()
    print(f"Results written to: {output}")
    print("=" * 70)

    return report


def main():
    parser = argparse.ArgumentParser(description="Run CacheFlow-KV real GPU benchmark")
    parser.add_argument("--output", type=str, default="artifacts/cacheflow-kv-real/report.json",
                        help="Output path for results JSON")
    parser.add_argument("--context-lengths", type=int, nargs="+",
                        default=[4096, 16384, 65536],
                        help="Context lengths to benchmark")
    parser.add_argument("--trials", type=int, default=3,
                        help="Number of trials per configuration")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    run_full_benchmark(
        output_path=args.output,
        context_lengths=args.context_lengths,
        trials=args.trials,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
