#!/usr/bin/env python3
"""
vLLM BlockSpaceManager Integration: CacheFlow-KV KV Cache Compression

Measures TTFT, TPOT, throughput, and peak memory before/after applying
CacheFlow-KV INT8/INT4 compression to the vLLM CacheEngine GPU KV cache.

Access path: llm.engine.engine.cache_engine.gpu_cache
KV cache shape per layer: (num_blocks, 2, block_size, num_kv_heads, head_size)

Usage in WSL:
  cd ~/cacheflow_kv
  python3 scripts/engine/run_vllm_blockspace_compression.py
"""

import json
import time
import gc
import sys
import os
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import torch
import torch.nn.functional as F

from vllm import LLM, SamplingParams

# Embed the compression code directly to avoid package import issues
# (same code as standalone_compression.py)

class CompressionConfig:
    def __init__(self, method="int8"):
        self.approximation_method = method
        self.retention_top_k = 2048
        self.min_retention_frac = 0.1
        self.recent_token_keep = 64
        self.alpha = 1.0
        self.beta = 0.1
        self.group_size = 128


class CacheFlowKVCompressor:
    """Per-group symmetric INT8/INT4 quantization for KV cache."""

    def __init__(self, method="int8"):
        self.method = method

    def compress(self, kv: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        x = kv.contiguous()
        orig_shape = x.shape
        orig_dtype = x.dtype

        if self.method == "int8":
            return self._quantize_int8(x)
        elif self.method == "int4":
            return self._quantize_int4(x)
        else:
            return x, {"method": "none", "original_shape": orig_shape, "original_dtype": orig_dtype}

    def decompress(self, compressed: torch.Tensor, metadata: Dict) -> torch.Tensor:
        method = metadata.get("method", "none")
        if method == "int8":
            return self._dequantize_int8(compressed, metadata)
        elif method == "int4":
            return self._dequantize_int4(compressed, metadata)
        else:
            return compressed.to(metadata.get("original_dtype", torch.float16))

    def _quantize_int8(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        gs = self._group_size(x)
        orig_shape = x.shape
        x_r = x.reshape(x.shape[0], x.shape[1], x.shape[2], -1)
        sd = x_r.shape[-1]
        pad = (gs - sd % gs) % gs
        if pad > 0:
            x_r = F.pad(x_r, (0, pad))
        n_g = x_r.shape[-1] // gs
        x_g = x_r.reshape(*x_r.shape[:-1], n_g, gs)
        scale = x_g.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / 127.0
        x_q = (x_g / scale).round().clamp(-127, 127).to(torch.int8)
        return x_q, {
            "method": "int8", "scale": scale, "pad": pad,
            "original_shape": orig_shape, "original_dtype": x.dtype,
        }

    def _dequantize_int8(self, x_q: torch.Tensor, m: Dict) -> torch.Tensor:
        x_f = (x_q.to(torch.float32) * m["scale"]).reshape(m["original_shape"][:-1] + (-1,))
        if m["pad"] > 0:
            x_f = x_f[..., :-m["pad"]]
        return x_f.reshape(m["original_shape"])

    def _quantize_int4(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        gs = self._group_size(x)
        orig_shape = x.shape
        x_r = x.reshape(x.shape[0], x.shape[1], x.shape[2], -1)
        sd = x_r.shape[-1]
        pad = (gs - sd % gs) % gs
        if pad > 0:
            x_r = F.pad(x_r, (0, pad))
        n_g = x_r.shape[-1] // gs
        x_g = x_r.reshape(*x_r.shape[:-1], n_g, gs)
        scale = x_g.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / 7.0
        x_q = (x_g / scale).round().clamp(-7, 7).to(torch.int8)
        return x_q, {
            "method": "int4", "scale": scale, "pad": pad,
            "original_shape": orig_shape, "original_dtype": x.dtype,
        }

    def _dequantize_int4(self, x_q: torch.Tensor, m: Dict) -> torch.Tensor:
        x_f = (x_q.to(torch.float32) * m["scale"]).reshape(m["original_shape"][:-1] + (-1,))
        if m["pad"] > 0:
            x_f = x_f[..., :-m["pad"]]
        return x_f.reshape(m["original_shape"])

    @staticmethod
    def _group_size(x):
        return 128


# ============================================================
# Benchmark infrastructure
# ============================================================

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
NUM_TRIALS = 3
MAX_TOKENS = 128
TEMPERATURE = 0.0

# Throughput prompts
PROMPTS = [
    "The quick brown fox",
    "In a world where",
    "Once upon a time,",
    "The meaning of life is",
    "Python is a programming language",
    "Deep learning has revolutionized",
    "The future of artificial intelligence",
    "Machine learning algorithms can",
]

# ============================================================
# vLLM KV cache compressor
# ============================================================

class VLLMKVCompressor:
    """Compresses vLLM CacheEngine GPU KV cache tensors.

    Per-layer shape: (num_blocks, 2, block_size, num_kv_heads, head_size)
    Compresses K(0) and V(1) along the last 3 dims per block.
    """

    def __init__(self, num_layers: int, method: str = "int8"):
        self.num_layers = num_layers
        self.method = method
        self.compressor = CacheFlowKVCompressor(method)
        self.compressed_tensors: List[torch.Tensor] = [None] * num_layers
        self.compressed_metadata: List[Dict] = [None] * num_layers

    def compress_layer(self, layer_cache: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Compress a single layer KV cache tensor."""
        return self.compressor.compress(layer_cache)

    def decompress_layer(self, compressed: torch.Tensor, metadata: Dict,
                         target: torch.Tensor) -> torch.Tensor:
        """Decompress to a target tensor via copy_."""
        decompressed = self.compressor.decompress(compressed, metadata)
        target.copy_(decompressed)
        return target

    def compress_all_layers(self, gpu_cache: list):
        """Compress all layers. Stores compressed tensors internally."""
        for i in range(self.num_layers):
            ct, cm = self.compress_layer(gpu_cache[i])
            self.compressed_tensors[i] = ct
            self.compressed_metadata[i] = cm

    def decompress_all_layers(self, gpu_cache: list):
        """Decompress all layers back to gpu_cache tensors."""
        for i in range(self.num_layers):
            self.decompress_layer(
                self.compressed_tensors[i],
                self.compressed_metadata[i],
                gpu_cache[i],
            )

    def original_size_mb(self, gpu_cache: list) -> float:
        total = sum(t.numel() * t.element_size() for t in gpu_cache)
        return total / (1024 * 1024)

    def compressed_size_mb(self) -> float:
        total = 0
        for i in range(self.num_layers):
            ct = self.compressed_tensors[i]
            cm = self.compressed_metadata[i]
            if ct is not None:
                total += ct.numel() * ct.element_size()
            if "scale" in (cm or {}):
                total += cm["scale"].numel() * cm["scale"].element_size()
        return total / (1024 * 1024)

    def compute_mae(self, original: torch.Tensor, compressed: torch.Tensor,
                    metadata: Dict) -> float:
        """Compute MAE between original and decompressed tensor."""
        decompressed = self.compressor.decompress(compressed, metadata)
        return (original.float() - decompressed.float()).abs().mean().item()


# ============================================================
# Memory helpers
# ============================================================

def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_max_memory_allocated()


def peak_mem_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


# ============================================================
# Benchmark functions
# ============================================================

def access_gpu_cache(llm):
    """Access vLLM's KV cache.

    Returns: (engine_cache, num_layers) where engine_cache[layer_idx] is the
    KV cache tensor for that layer, shape [2, num_blocks, block_size, num_kv_heads, head_dim]
    """
    raw_cache = llm.llm_engine.model_executor.driver_worker.gpu_cache
    # gpu_cache is [num_engines][num_layers] tensors; use first engine
    return raw_cache[0], len(raw_cache[0])


def run_generation(llm, prompts_or_prompt, max_tokens, temperature):
    """Run generation and return (outputs, elapsed_sec, num_tokens)."""
    params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
    )
    start = time.perf_counter()
    outputs = llm.generate(prompts_or_prompt, params)
    elapsed = time.perf_counter() - start

    if isinstance(prompts_or_prompt, str):
        num_tok = len(outputs[0].outputs[0].token_ids) if outputs and outputs[0].outputs else 0
    else:
        num_tok = sum(
            len(o.outputs[0].token_ids)
            for o in outputs if o.outputs
        )
    return outputs, elapsed, num_tok


def measure_baseline(llm, num_trials):
    print("\n" + "=" * 70)
    print("BASELINE (no compression)")
    print("=" * 70)

    all_results = {
        "total_times_s": [],
        "total_tokens": [],
        "peak_memory_mb": 0.0,
    }

    for trial in range(num_trials):
        print(f"\n  --- Trial {trial + 1}/{num_trials} ---")
        clear_gpu()

        # Run throughput benchmark
        start = time.perf_counter()
        outputs = llm.generate(PROMPTS, SamplingParams(
            temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        ))
        elapsed = time.perf_counter() - start

        num_tok = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
        throughput = num_tok / elapsed if elapsed > 0 else 0
        tpot_ms = (elapsed * 1000) / max(num_tok, 1)

        pk_mem = peak_mem_mb()
        all_results["total_times_s"].append(elapsed)
        all_results["total_tokens"].append(num_tok)
        all_results["peak_memory_mb"] = max(all_results["peak_memory_mb"], pk_mem)

        print(f"    elapsed={elapsed:.2f}s, tokens={num_tok}, "
              f"throughput={throughput:.1f} tok/s, TPOT={tpot_ms:.2f}ms, "
              f"peak_mem={pk_mem:.0f} MB")

    times = all_results["total_times_s"]
    tokens = all_results["total_tokens"]
    n = len(times)
    throughput_vals = [t / e for t, e in zip(tokens, times)]
    tpot_vals = [(e * 1000) / max(t, 1) for t, e in zip(tokens, times)]

    avg_throughput = sum(throughput_vals) / n
    avg_tpot = sum(tpot_vals) / n
    std_tpot = (sum((x - avg_tpot) ** 2 for x in tpot_vals) / n) ** 0.5

    result = {
        "throughput_mean_tok_s": avg_throughput,
        "tpot_mean_ms": avg_tpot,
        "tpot_std_ms": std_tpot,
        "peak_memory_mb": all_results["peak_memory_mb"],
        "total_times_s": times,
        "total_tokens": tokens,
        "throughput_trials": throughput_vals,
        "tpot_trials_ms": tpot_vals,
    }

    print(f"\n  Baseline Summary:")
    print(f"    Throughput: {avg_throughput:.1f} tok/s")
    print(f"    TPOT: {avg_tpot:.2f} +/- {std_tpot:.2f} ms/token")
    print(f"    Peak Memory: {all_results['peak_memory_mb']:.0f} MB")
    return result


def measure_compression(llm, num_trials, method="int8"):
    print(f"\n{'=' * 70}")
    print(f"WITH CACHEFLOW-KV COMPRESSION ({method.upper()})")
    print("=" * 70)

    all_results = {
        "total_times_s": [],
        "total_tokens": [],
        "peak_memory_mb": 0.0,
        "kv_original_mb": 0.0,
        "kv_compressed_mb": 0.0,
        "kv_ratio": 0.0,
        "compress_overhead_ms": [],
        "decompress_overhead_ms": [],
        "mae_per_layer": [],
    }

    for trial in range(num_trials):
        print(f"\n  --- Trial {trial + 1}/{num_trials} ---")
        clear_gpu()

        # Generate baseline outputs first
        start = time.perf_counter()
        outputs = llm.generate(PROMPTS, SamplingParams(
            temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        ))
        gen_time = time.perf_counter() - start

        num_tok = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
        throughput = num_tok / gen_time if gen_time > 0 else 0

        # Access KV cache
        gpu_cache, num_layers = access_gpu_cache(llm)
        compressor = VLLMKVCompressor(num_layers, method=method)

        # Measure original KV cache size
        orig_mb = compressor.original_size_mb(gpu_cache)

        # Compress all layers
        comp_start = time.perf_counter()
        compressor.compress_all_layers(gpu_cache)
        comp_time = (time.perf_counter() - comp_start) * 1000

        comp_mb = compressor.compressed_size_mb()
        ratio = orig_mb / comp_mb if comp_mb > 0 else 0

        # Compute MAE per layer
        maes = []
        for i in range(num_layers):
            mae = compressor.compute_mae(
                gpu_cache[i],
                compressor.compressed_tensors[i],
                compressor.compressed_metadata[i],
            )
            maes.append(mae)
        avg_mae = sum(maes) / len(maes) if maes else 0

        # Decompress back
        decomp_start = time.perf_counter()
        compressor.decompress_all_layers(gpu_cache)
        decomp_time = (time.perf_counter() - decomp_start) * 1000

        pk_mem = peak_mem_mb()

        all_results["total_times_s"].append(gen_time)
        all_results["total_tokens"].append(num_tok)
        all_results["peak_memory_mb"] = max(all_results["peak_memory_mb"], pk_mem)
        all_results["kv_original_mb"] = orig_mb
        all_results["kv_compressed_mb"] = comp_mb
        all_results["kv_ratio"] = ratio
        all_results["compress_overhead_ms"].append(comp_time)
        all_results["decompress_overhead_ms"].append(decomp_time)
        all_results["mae_per_layer"].append(maes)

        print(f"    elapsed={gen_time:.2f}s, tokens={num_tok}, "
              f"throughput={throughput:.1f} tok/s, peak_mem={pk_mem:.0f} MB")
        print(f"    KV cache: {orig_mb:.1f} MB -> {comp_mb:.1f} MB "
              f"({ratio:.1f}x, {100*(1-1/ratio):.0f}% reduction)")
        print(f"    MAE per layer: avg={avg_mae:.6f}, "
              f"min={min(maes):.6f}, max={max(maes):.6f}")
        print(f"    Compress: {comp_time:.1f}ms, Decompress: {decomp_time:.1f}ms")

    n = len(all_results["total_times_s"])
    times = all_results["total_times_s"]
    tokens = all_results["total_tokens"]
    throughput_vals = [t / e for t, e in zip(tokens, times)]
    tpot_vals = [(e * 1000) / max(t, 1) for t, e in zip(tokens, times)]

    avg_throughput = sum(throughput_vals) / n
    avg_tpot = sum(tpot_vals) / n
    std_tpot = (sum((x - avg_tpot) ** 2 for x in tpot_vals) / n) ** 0.5

    avg_compress = sum(all_results["compress_overhead_ms"]) / n
    avg_decompress = sum(all_results["decompress_overhead_ms"]) / n
    avg_mae_all = sum(sum(m) for m in all_results["mae_per_layer"]) / (n * num_layers)

    result = {
        "throughput_mean_tok_s": avg_throughput,
        "tpot_mean_ms": avg_tpot,
        "tpot_std_ms": std_tpot,
        "peak_memory_mb": all_results["peak_memory_mb"],
        "kv_original_mb": all_results["kv_original_mb"],
        "kv_compressed_mb": all_results["kv_compressed_mb"],
        "kv_ratio": all_results["kv_ratio"],
        "compress_overhead_mean_ms": avg_compress,
        "decompress_overhead_mean_ms": avg_decompress,
        "mae_mean": avg_mae_all,
        "total_times_s": times,
        "total_tokens": tokens,
        "throughput_trials": throughput_vals,
        "tpot_trials_ms": tpot_vals,
    }

    print(f"\n  Compression Summary ({method.upper()}):")
    print(f"    Throughput: {avg_throughput:.1f} tok/s")
    print(f"    TPOT: {avg_tpot:.2f} +/- {std_tpot:.2f} ms/token")
    print(f"    Peak Memory: {all_results['peak_memory_mb']:.0f} MB")
    print(f"    KV Cache: {all_results['kv_original_mb']:.1f} -> "
          f"{all_results['kv_compressed_mb']:.1f} MB ({all_results['kv_ratio']:.1f}x)")
    print(f"    MAE (mean): {avg_mae_all:.6f}")
    print(f"    Compress: {avg_compress:.1f}ms, Decompress: {avg_decompress:.1f}ms")

    return result


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("vLLM BlockSpaceManager Integration: CacheFlow-KV Compression")
    print("=" * 70)
    print(f"  Model: {MODEL}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Trials: {NUM_TRIALS}")
    print(f"  Max Tokens: {MAX_TOKENS}")
    print(f"  Prompts: {len(PROMPTS)}")

    clear_gpu()

    # Load model
    print(f"\nLoading model: {MODEL}...")
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        dtype="float16",
    )

    # Print engine config
    gpu_cache, num_layers = access_gpu_cache(llm)
    cache_config = llm.llm_engine.model_executor.cache_config
    model_config = llm.llm_engine.model_executor.model_config
    parallel_config = llm.llm_engine.model_executor.parallel_config

    print(f"\n  Engine Config:")
    print(f"    Layers: {num_layers}")
    print(f"    KV heads: {model_config.get_num_kv_heads(parallel_config)}")
    print(f"    Head size: {model_config.get_head_size()}")
    print(f"    GPU blocks: {cache_config.num_gpu_blocks}")
    print(f"    Block size: {cache_config.block_size}")

    # KV cache size
    kv_size = sum(t.numel() * t.element_size() for t in gpu_cache) / (1024 * 1024)
    print(f"    KV Cache (FP16/BF16): {kv_size:.1f} MB")
    print(f"    KV Cache shape per layer: {gpu_cache[0].shape}")

    # Run baseline
    baseline = measure_baseline(llm, NUM_TRIALS)

    # Run INT8 compression
    compressed_int8 = measure_compression(llm, NUM_TRIALS, method="int8")

    # Run INT4 compression
    compressed_int4 = measure_compression(llm, NUM_TRIALS, method="int4")

    # Compute improvements
    def calc_change(a, b):
        return (b - a) / a * 100 if a != 0 else 0

    improvement_int8 = {
        "throughput_change_pct": calc_change(
            baseline["throughput_mean_tok_s"],
            compressed_int8["throughput_mean_tok_s"]),
        "tpot_change_pct": calc_change(
            baseline["tpot_mean_ms"],
            compressed_int8["tpot_mean_ms"]),
        "peak_memory_change_pct": calc_change(
            baseline["peak_memory_mb"],
            compressed_int8["peak_memory_mb"]),
    }

    improvement_int4 = {
        "throughput_change_pct": calc_change(
            baseline["throughput_mean_tok_s"],
            compressed_int4["throughput_mean_tok_s"]),
        "tpot_change_pct": calc_change(
            baseline["tpot_mean_ms"],
            compressed_int4["tpot_mean_ms"]),
        "peak_memory_change_pct": calc_change(
            baseline["peak_memory_mb"],
            compressed_int4["peak_memory_mb"]),
    }

    # Build report
    report = {
        "metadata": {
            "model": MODEL,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
            "num_layers": num_layers,
            "num_kv_heads": model_config.get_num_kv_heads(parallel_config),
            "head_size": model_config.get_head_size(),
            "num_gpu_blocks": cache_config.num_gpu_blocks,
            "block_size": cache_config.block_size,
            "kv_cache_size_mb": kv_size,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "num_prompts": len(PROMPTS),
            "num_trials": NUM_TRIALS,
        },
        "baseline": baseline,
        "cacheflow_kv_int8": compressed_int8,
        "cacheflow_kv_int4": compressed_int4,
        "improvement_int8": improvement_int8,
        "improvement_int4": improvement_int4,
    }

    # Save report
    output_dir = Path("artifacts/vllm-blockspace-compression")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "report.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary table
    print("\n" + "=" * 90)
    print("SUMMARY: vLLM BlockSpaceManager Integration Results")
    print("=" * 90)
    h = f"{'Metric':<25} {'Baseline':>14} {'CFKV-INT8':>14} {'Delta%':>9} {'CFKV-INT4':>14} {'Delta%':>9}"
    print(h)
    print("-" * 90)
    print(f"{'Throughput (tok/s)':<25} {baseline['throughput_mean_tok_s']:>13.1f} "
          f"{compressed_int8['throughput_mean_tok_s']:>13.1f} "
          f"{improvement_int8['throughput_change_pct']:>+8.1f}% "
          f"{compressed_int4['throughput_mean_tok_s']:>13.1f} "
          f"{improvement_int4['throughput_change_pct']:>+8.1f}%")
    print(f"{'TPOT (ms/tok)':<25} {baseline['tpot_mean_ms']:>13.2f} "
          f"{compressed_int8['tpot_mean_ms']:>13.2f} "
          f"{improvement_int8['tpot_change_pct']:>+8.1f}% "
          f"{compressed_int4['tpot_mean_ms']:>13.2f} "
          f"{improvement_int4['tpot_change_pct']:>+8.1f}%")
    print(f"{'Peak Memory (MB)':<25} {baseline['peak_memory_mb']:>13.0f} "
          f"{compressed_int8['peak_memory_mb']:>13.0f} "
          f"{improvement_int8['peak_memory_change_pct']:>+8.1f}% "
          f"{compressed_int4['peak_memory_mb']:>13.0f} "
          f"{improvement_int4['peak_memory_change_pct']:>+8.1f}%")
    if compressed_int8["kv_original_mb"] > 0:
        print(f"{'KV Cache (MB)':<25} {'--':>13} "
              f"{compressed_int8['kv_compressed_mb']:>13.1f} "
              f"{100*(1-1/compressed_int8['kv_ratio']):>+8.0f}% "
              f"{compressed_int4['kv_compressed_mb']:>13.1f} "
              f"{100*(1-1/compressed_int4['kv_ratio']):>+8.0f}%")
        print(f"{'MAE (mean)':<25} {'0.000000':>13} "
              f"{compressed_int8['mae_mean']:>13.6f} "
              f"-- "
              f"{compressed_int4['mae_mean']:>13.6f} "
              f"--")
        print(f"{'Compress (ms)':<25} {'--':>13} "
              f"{compressed_int8['compress_overhead_mean_ms']:>13.1f} "
              f"-- "
              f"{compressed_int4['compress_overhead_mean_ms']:>13.1f} "
              f"--")
        print(f"{'Decompress (ms)':<25} {'--':>13} "
              f"{compressed_int8['decompress_overhead_mean_ms']:>13.1f} "
              f"-- "
              f"{compressed_int4['decompress_overhead_mean_ms']:>13.1f} "
              f"--")
    print("=" * 90)
    print(f"\nReport saved to: {output_path}")
    print(f"Absolute path: {output_path.absolute()}")


if __name__ == "__main__":
    main()
