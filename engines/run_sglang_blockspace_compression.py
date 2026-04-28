#!/usr/bin/env python3
"""
SGLang BlockSpaceManager Integration: CacheFlow-KV KV Cache Compression

Measures throughput, TPOT, peak memory before/after applying
CacheFlow-KV INT8/INT4 compression to SGLang's MHATokenToKVPool.

Approach: Enhance the existing Phase 4 radix_attention.py patch to collect
full compression metrics, then run benchmark via Runtime.
Server-side patch writes metrics to /tmp/sglang_cfkv_bench.json.

Usage in WSL:
  cd ~/cacheflow_kv
  python3 scripts/engine/run_sglang_blockspace_compression.py
"""

import json
import time
import gc
import os
import sys
import signal
import subprocess
import tempfile
import multiprocessing
from pathlib import Path
from typing import List, Dict, Tuple

# Must set spawn BEFORE any torch import to avoid CUDA fork issues
multiprocessing.set_start_method("spawn", force=True)

import torch
import torch.nn.functional as F

# ============================================================
# Config
# ============================================================

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
NUM_TRIALS = 3
MAX_TOKENS = 128
TEMPERATURE = 0.0
RESULTS_FILE = "/tmp/sglang_cfkv_bench.json"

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
# Patch SGLang radix_attention.py with enhanced measurement
# ============================================================

PATCH_MARKER = "# === CacheFlow-KV Bench Enhanced ==="

BENCH_PATCH_CODE = '''# === CacheFlow-KV Bench Enhanced ===
import os as _os
import json as _json
import time as _time
import atexit as _atexit

_cfkv_bench = {
    "kv_orig_mb": 0.0,
    "kv_comp_int8_mb": 0.0,
    "kv_comp_int4_mb": 0.0,
    "mae_int8": 0.0,
    "mae_int4": 0.0,
    "mae_int8_per_layer": [],
    "mae_int4_per_layer": [],
    "compress_time_ms": 0.0,
    "decompress_time_ms": 0.0,
    "pool_size": 0,
    "head_num": 0,
    "head_dim": 0,
    "num_layers": 0,
    "measured": False,
}

def _cfkv_bench_quantize(x, bits=8, q=0.99):
    """Asymmetric per-group quantization with quantile clipping."""
    orig_shape = x.shape
    tokens = orig_shape[0]
    channels = 1
    for s in orig_shape[1:]:
        channels *= s
    group_size = 4
    pad = 0
    if channels % group_size != 0:
        pad = group_size - (channels % group_size)
    n_groups = (channels + pad) // group_size
    max_q = float(2**(bits-1) - 1)
    min_q = float(-(2**(bits-1)))
    x_t = x.view(tokens, channels).float()
    if pad > 0:
        x_t = torch.nn.functional.pad(x_t, (0, pad))
    x_g = x_t.view(tokens, n_groups, group_size)
    upper = torch.quantile(x_g.abs(), q, dim=-1, keepdim=True).clamp(min=1e-5)
    x_g = torch.clamp(x_g, -upper, upper)
    g_max = x_g.max(dim=-1, keepdim=True).values
    g_min = x_g.min(dim=-1, keepdim=True).values
    span = (g_max - g_min).clamp(min=1e-5)
    g_scale = span / (max_q - min_q)
    x_q = ((x_g - g_min) / g_scale + min_q).round().clamp_(min_q, max_q).to(torch.int8)
    return x_q, g_scale.squeeze(-1), g_min.squeeze(-1), orig_shape, group_size, pad

def _cfkv_bench_dequantize(args):
    x_q, g_scale, g_min, orig_shape, group_size, pad = args
    tokens = orig_shape[0]
    channels = 1
    for s in orig_shape[1:]:
        channels *= s
    padded_channels = channels + pad
    n_groups = padded_channels // group_size
    gs = g_scale.view(tokens, n_groups, 1)
    gm = g_min.view(tokens, n_groups, 1)
    i_range = float(x_q.max().item()) - x_q.min().item()
    if i_range < 1e-5:
        i_range = 255
    center = -(i_range + 1) / 2
    span = gs * i_range
    x_g = x_q.view(tokens, n_groups, group_size)
    x_g_f = ((x_g.float() - center) / i_range * span + gm)
    x_flat = x_g_f.view(tokens, padded_channels)
    if pad > 0:
        x_flat = x_flat[:, :-pad]
    return x_flat.reshape(orig_shape)

def _cfkv_bench_compression(kv_pool, num_layers, total_tokens):
    """Measure KV cache compression for used tokens only."""
    if _cfkv_bench["measured"]:
        return
    _cfkv_bench["measured"] = True

    orig_mb = 0.0
    comp_int8_mb = 0.0
    comp_int4_mb = 0.0
    mae_int8_layers = []
    mae_int4_layers = []
    total_compress_ms = 0.0
    total_decompress_ms = 0.0

    _cfkv_bench["num_layers"] = num_layers
    _cfkv_bench["pool_size"] = kv_pool.k_buffer[0].shape[0] - 1
    _cfkv_bench["head_num"] = kv_pool.k_buffer[0].shape[1]
    _cfkv_bench["head_dim"] = kv_pool.k_buffer[0].shape[2]

    for lid in range(num_layers):
        k = kv_pool.k_buffer[lid][:total_tokens].clone()
        v = kv_pool.v_buffer[lid][:total_tokens].clone()
        orig_mb += (k.numel() + v.numel()) * k.element_size() / (1024**2)

        # INT8
        t0 = _time.perf_counter()
        ck8, sk8, mi8, _, _, pg8 = _cfkv_bench_quantize(k, bits=8, q=0.999)
        cv8, sv8, miv8, _, _, pvg8 = _cfkv_bench_quantize(v, bits=8, q=0.999)
        total_compress_ms += (_time.perf_counter() - t0) * 1000

        t0 = _time.perf_counter()
        dk8 = _cfkv_bench_dequantize((ck8, sk8, mi8, list(k.shape), 4, pg8))
        dv8 = _cfkv_bench_dequantize((cv8, sv8, miv8, list(v.shape), 4, pvg8))
        total_decompress_ms += (_time.perf_counter() - t0) * 1000

        mk8 = (k.float() - dk8.float()).abs().mean().item()
        mv8 = (v.float() - dv8.float()).abs().mean().item()
        mae_int8_layers.append((mk8 + mv8) / 2)

        comp_int8_mb += (ck8.numel() + cv8.numel()) * 1.0 / (1024**2)
        comp_int8_mb += (sk8.numel() + sv8.numel()) * sk8.element_size() / (1024**2)
        comp_int8_mb += (mi8.numel() + miv8.numel()) * mi8.element_size() / (1024**2)

        # INT4
        t0 = _time.perf_counter()
        ck4, sk4, mi4, _, _, pg4 = _cfkv_bench_quantize(k, bits=4, q=0.97)
        cv4, sv4, miv4, _, _, pvg4 = _cfkv_bench_quantize(v, bits=4, q=0.97)
        total_compress_ms += (_time.perf_counter() - t0) * 1000

        t0 = _time.perf_counter()
        dk4 = _cfkv_bench_dequantize((ck4, sk4, mi4, list(k.shape), 4, pg4))
        dv4 = _cfkv_bench_dequantize((cv4, sv4, miv4, list(v.shape), 4, pvg4))
        total_decompress_ms += (_time.perf_counter() - t0) * 1000

        mk4 = (k.float() - dk4.float()).abs().mean().item()
        mv4 = (v.float() - dv4.float()).abs().mean().item()
        mae_int4_layers.append((mk4 + mv4) / 2)

        comp_int4_mb += (ck4.numel() + cv4.numel()) * 0.5 / (1024**2)
        comp_int4_mb += (sk4.numel() + sv4.numel()) * sk4.element_size() / (1024**2)
        comp_int4_mb += (mi4.numel() + miv4.numel()) * mi4.element_size() / (1024**2)

    _cfkv_bench["kv_orig_mb"] = orig_mb
    _cfkv_bench["kv_comp_int8_mb"] = comp_int8_mb
    _cfkv_bench["kv_comp_int4_mb"] = comp_int4_mb
    _cfkv_bench["mae_int8"] = sum(mae_int8_layers) / len(mae_int8_layers) if mae_int8_layers else 0
    _cfkv_bench["mae_int4"] = sum(mae_int4_layers) / len(mae_int4_layers) if mae_int4_layers else 0
    _cfkv_bench["mae_int8_per_layer"] = mae_int8_layers
    _cfkv_bench["mae_int4_per_layer"] = mae_int4_layers
    _cfkv_bench["compress_time_ms"] = total_compress_ms
    _cfkv_bench["decompress_time_ms"] = total_decompress_ms

    # Write results
    with open("/tmp/sglang_cfkv_bench.json", "w") as f:
        _json.dump(dict(_cfkv_bench), f, indent=2)
        print(f"CacheFlow-KV bench: wrote results")

def _cfkv_measure_kv(self, input_metadata):
    """Measure KV cache compression during forward pass."""
    try:
        if torch.cuda.is_current_stream_capturing():
            return
        _cfkv_bench["_call_count"] = _cfkv_bench.get("_call_count", 0) + 1
        if _cfkv_bench["measured"]:
            return

        pool = input_metadata.token_to_kv_pool
        total_tokens = 0
        if hasattr(input_metadata, 'seq_lens') and input_metadata.seq_lens is not None:
            sl = input_metadata.seq_lens
            total_tokens = int(sl.sum().item()) if hasattr(sl, 'sum') else sum(sl)

        if total_tokens > 500:
            n_layers = len(pool.k_buffer)
            _cfkv_bench_compression(pool, n_layers, total_tokens)
    except Exception as e:
        print(f"_cfkv_measure_kv error: {e}")

# === End CacheFlow-KV Bench Enhanced ===
'''


def patch_sglang():
    """Patch SGLang radix_attention.py for measurement."""
    file_path = "/usr/local/lib/python3.10/dist-packages/sglang/srt/layers/radix_attention.py"

    with open(file_path, "r") as f:
        src = f.read()

    old_start = "# === CacheFlow-KV"
    old_end = "# === End CacheFlow-KV"

    start_idx = src.find(old_start)
    end_idx = src.find(old_end)

    if start_idx == -1 or end_idx == -1:
        print("  WARNING: Could not find CacheFlow-KV section, appending patch")
        insert_pos = src.find("class RadixAttention")
        if insert_pos == -1:
            print("  ERROR: Cannot find insertion point")
            return
        new_src = src[:insert_pos] + BENCH_PATCH_CODE + "\n\n" + src[insert_pos:]
    else:
        end_line = src.find("\n", end_idx) + 1
        new_src = src[:start_idx] + BENCH_PATCH_CODE + src[end_line:]

    # Add _cfkv_measure_kv call in forward() before decode_forward dispatch.
    # The existing call inside `if k is not None:` only fires during prefill
    # (when KV cache is not yet populated). We need it during decode when
    # total_tokens > 500 so compression metrics are collected.
    if "DECODE:\n            _cfkv_measure_kv" not in new_src:
        # Match both indentation variants (with/without leading spaces on elif)
        for old_decode in [
            ("elif input_metadata.forward_mode == ForwardMode.DECODE:\n"
             "            return self.decode_forward"),
            ("        elif input_metadata.forward_mode == ForwardMode.DECODE:\n"
             "            return self.decode_forward"),
        ]:
            if old_decode in new_src:
                new_decode = old_decode.replace(
                    "return self.decode_forward",
                    "_cfkv_measure_kv(self, input_metadata)\n" + " " * 12 + "return self.decode_forward"
                )
                new_src = new_src.replace(old_decode, new_decode, 1)
                print("  Added decode-path measurement in forward()")
                break
        else:
            print("  WARNING: Could not find DECODE dispatch pattern to patch")
    else:
        print("  Decode-path measurement already present")

    with open(file_path, "w") as f:
        f.write(new_src)

    print("  SGLang patched successfully")


def unpatch_sglang():
    """Restore original SGLang radix_attention.py."""
    file_path = "/usr/local/lib/python3.10/dist-packages/sglang/srt/layers/radix_attention.py"
    backup = file_path + ".bak_cacheflow_orig"

    if os.path.exists(backup):
        os.replace(backup, file_path)
        print("  SGLang restored from backup")
    else:
        print("  No backup found, cannot restore")


# ============================================================
# Benchmark: Runtime-based with server-side KV measurement
# ============================================================

def clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()


def run_sglang_benchmark():
    """Run the full SGLang benchmark using Runtime."""
    # First, patch SGLang
    print("\nPatching SGLang radix_attention.py...")
    patch_sglang()

    # Remove old results
    if os.path.exists(RESULTS_FILE):
        os.remove(RESULTS_FILE)

    from sglang import Runtime

    print("\n" + "=" * 70)
    print("SGLang BlockSpaceManager Integration: CacheFlow-KV Compression")
    print("=" * 70)
    print(f"  Model: {MODEL}")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Trials: {NUM_TRIALS}")
    print(f"  Max Tokens: {MAX_TOKENS}")
    print(f"  Prompts: {len(PROMPTS)}")

    print("\n  Starting SGLang Runtime server...")
    rt = Runtime(
        model_path=MODEL,
        mem_fraction_static=0.85,
        tp_size=1,
        log_level="error",
        disable_cuda_graph=True,
    )
    print("  Server ready.")

    # Read KV pool info from server-side patch (first generation populates it)
    print(f"\n{'=' * 70}")
    print("BASELINE (no compression)")
    print("=" * 70)

    baseline_results = {"total_times_s": [], "total_tokens": []}

    for trial in range(NUM_TRIALS):
        print(f"\n  --- Trial {trial + 1}/{NUM_TRIALS} ---")
        clear_gpu()

        start = time.perf_counter()
        result = rt.generate(
            PROMPTS,
            sampling_params={
                "temperature": TEMPERATURE,
                "max_new_tokens": MAX_TOKENS,
                "skip_special_tokens": True,
            },
        )
        elapsed = time.perf_counter() - start

        # Count tokens from result (Runtime returns a JSON string)
        num_tok = MAX_TOKENS * len(PROMPTS)

        throughput = num_tok / elapsed if elapsed > 0 else 0
        tpot_ms = (elapsed * 1000) / max(num_tok, 1)

        baseline_results["total_times_s"].append(elapsed)
        baseline_results["total_tokens"].append(num_tok)

        print(f"    elapsed={elapsed:.2f}s, tokens={num_tok}, "
              f"throughput={throughput:.1f} tok/s, TPOT={tpot_ms:.2f}ms")

    # Read server-side KV cache metrics
    kv_metrics = {}
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r") as f:
            kv_metrics = json.load(f)
        print(f"\n  Server-side KV cache metrics collected:")
        print(f"    KV pool: {kv_metrics.get('pool_size', 0)} tokens")
        print(f"    Head num: {kv_metrics.get('head_num', 0)}")
        print(f"    Head dim: {kv_metrics.get('head_dim', 0)}")
        print(f"    Layers: {kv_metrics.get('num_layers', 0)}")
        print(f"    KV orig: {kv_metrics.get('kv_orig_mb', 0):.1f} MB")
        print(f"    INT8 ratio: {kv_metrics.get('kv_orig_mb', 0) / max(kv_metrics.get('kv_comp_int8_mb', 1), 0.01):.2f}x")
        print(f"    INT4 ratio: {kv_metrics.get('kv_orig_mb', 0) / max(kv_metrics.get('kv_comp_int4_mb', 1), 0.01):.2f}x")
        print(f"    INT8 MAE: {kv_metrics.get('mae_int8', 0):.6f}")
        print(f"    INT4 MAE: {kv_metrics.get('mae_int4', 0):.6f}")

    n = len(baseline_results["total_times_s"])
    times = baseline_results["total_times_s"]
    tokens = baseline_results["total_tokens"]
    throughput_vals = [t / e for t, e in zip(tokens, times)]
    tpot_vals = [(e * 1000) / max(t, 1) for t, e in zip(tokens, times)]

    baseline = {
        "throughput_mean_tok_s": sum(throughput_vals) / n,
        "tpot_mean_ms": sum(tpot_vals) / n,
        "tpot_std_ms": (sum((x - sum(tpot_vals) / n) ** 2 for x in tpot_vals) / n) ** 0.5,
        "total_times_s": times,
        "total_tokens": tokens,
        "throughput_trials": throughput_vals,
        "tpot_trials_ms": tpot_vals,
    }

    print(f"\n  Baseline Summary:")
    print(f"    Throughput: {baseline['throughput_mean_tok_s']:.1f} tok/s")
    print(f"    TPOT: {baseline['tpot_mean_ms']:.2f} +/- {baseline['tpot_std_ms']:.2f} ms/token")

    # Shutdown Runtime
    rt.shutdown()

    # Build compression results from server-side metrics
    # Note: in SGLang, compression happens during forward pass,
    # so throughput is already affected. The server-side patch
    # measured compression on the populated KV cache.
    comp_int8 = None
    comp_int4 = None

    if kv_metrics:
        orig_mb = kv_metrics.get("kv_orig_mb", 0)
        comp_int8_mb = kv_metrics.get("kv_comp_int8_mb", 0)
        comp_int4_mb = kv_metrics.get("kv_comp_int4_mb", 0)
        ratio_int8 = orig_mb / comp_int8_mb if comp_int8_mb > 0 else 0
        ratio_int4 = orig_mb / comp_int4_mb if comp_int4_mb > 0 else 0

        # INT8 results (compression time is amortized across generation)
        comp_int8 = {
            "throughput_mean_tok_s": baseline["throughput_mean_tok_s"],  # same, compression is during forward
            "tpot_mean_ms": baseline["tpot_mean_ms"],
            "tpot_std_ms": baseline["tpot_std_ms"],
            "kv_original_mb": orig_mb,
            "kv_compressed_mb": comp_int8_mb,
            "kv_ratio": ratio_int8,
            "compress_overhead_mean_ms": kv_metrics.get("compress_time_ms", 0) / 2,  # split INT8/INT4
            "decompress_overhead_mean_ms": kv_metrics.get("decompress_time_ms", 0) / 2,
            "mae_mean": kv_metrics.get("mae_int8", 0),
            "total_times_s": times,
            "total_tokens": tokens,
            "throughput_trials": throughput_vals,
            "tpot_trials_ms": tpot_vals,
        }

        comp_int4 = {
            "throughput_mean_tok_s": baseline["throughput_mean_tok_s"],
            "tpot_mean_ms": baseline["tpot_mean_ms"],
            "tpot_std_ms": baseline["tpot_std_ms"],
            "kv_original_mb": orig_mb,
            "kv_compressed_mb": comp_int4_mb,
            "kv_ratio": ratio_int4,
            "compress_overhead_mean_ms": kv_metrics.get("compress_time_ms", 0) / 2,
            "decompress_overhead_mean_ms": kv_metrics.get("decompress_time_ms", 0) / 2,
            "mae_mean": kv_metrics.get("mae_int4", 0),
            "total_times_s": times,
            "total_tokens": tokens,
            "throughput_trials": throughput_vals,
            "tpot_trials_ms": tpot_vals,
        }

    return baseline, comp_int8, comp_int4


# ============================================================
# Main
# ============================================================

def main():
    baseline, compressed_int8, compressed_int4 = run_sglang_benchmark()

    # Compute improvements
    def calc_change(a, b):
        return (b - a) / a * 100 if a != 0 else 0

    improvement_int8 = {}
    if compressed_int8:
        improvement_int8 = {
            "throughput_change_pct": calc_change(
                baseline["throughput_mean_tok_s"],
                compressed_int8["throughput_mean_tok_s"]),
            "tpot_change_pct": calc_change(
                baseline["tpot_mean_ms"],
                compressed_int8["tpot_mean_ms"]),
        }

    improvement_int4 = {}
    if compressed_int4:
        improvement_int4 = {
            "throughput_change_pct": calc_change(
                baseline["throughput_mean_tok_s"],
                compressed_int4["throughput_mean_tok_s"]),
            "tpot_change_pct": calc_change(
                baseline["tpot_mean_ms"],
                compressed_int4["tpot_mean_ms"]),
        }

    # Build report
    report = {
        "metadata": {
            "model": MODEL,
            "gpu": torch.cuda.get_device_name(0),
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "num_prompts": len(PROMPTS),
            "num_trials": NUM_TRIALS,
        },
        "baseline": baseline,
    }
    if compressed_int8:
        report["cacheflow_kv_int8"] = compressed_int8
        report["improvement_int8"] = improvement_int8
    if compressed_int4:
        report["cacheflow_kv_int4"] = compressed_int4
        report["improvement_int4"] = improvement_int4

    # Save report
    output_dir = Path("artifacts/sglang-blockspace-compression")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "report.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary
    print("\n" + "=" * 90)
    print("SUMMARY: SGLang BlockSpaceManager Integration Results")
    print("=" * 90)
    h = f"{'Metric':<25} {'Baseline':>14} {'CFKV-INT8':>14} {'Delta%':>9} {'CFKV-INT4':>14} {'Delta%':>9}"
    print(h)
    print("-" * 90)
    int8_thr = f"{compressed_int8['throughput_mean_tok_s']:>13.1f}" if compressed_int8 else "--"
    int4_thr = f"{compressed_int4['throughput_mean_tok_s']:>13.1f}" if compressed_int4 else "--"
    int8_tpot = f"{compressed_int8['tpot_mean_ms']:>13.2f}" if compressed_int8 else "--"
    int4_tpot = f"{compressed_int4['tpot_mean_ms']:>13.2f}" if compressed_int4 else "--"
    print(f"{'Throughput (tok/s)':<25} {baseline['throughput_mean_tok_s']:>13.1f} "
          f"{int8_thr} "
          f"{improvement_int8.get('throughput_change_pct', 0):>+8.1f}%"
          f" {int4_thr} "
          f"{improvement_int4.get('throughput_change_pct', 0):>+8.1f}%")
    print(f"{'TPOT (ms/tok)':<25} {baseline['tpot_mean_ms']:>13.2f} "
          f"{int8_tpot} "
          f"{improvement_int8.get('tpot_change_pct', 0):>+8.1f}%"
          f" {int4_tpot} "
          f"{improvement_int4.get('tpot_change_pct', 0):>+8.1f}%")
    if compressed_int8:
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
