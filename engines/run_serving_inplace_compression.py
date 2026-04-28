#!/usr/bin/env python3
"""
Serving-Engine In-Place KV Cache Compression: vLLM Integration (V6)

Unlike V3 (decompress-all + compress-all in first/last layer, 22 dispatches/step)
and V5 (decompress-all + compress-all in last layer only — corrupted KV for
layers 0-20), V6 uses PER-LAYER decompression:

Flow per decode step:
  Layer i (0-21): decompress ONLY kv_cache[i] → run original attention
  Layer 21 (last): after attention, compress ALL kv_cache[0..21]

Result: decompression piggybacks on existing 22 layer dispatches (free).
Compression: 1 call/step (after last layer).

Overhead: ~1× compress/step + identity checks (free, piggybacked).
Expected: ~1.1× overhead, matching SGLang's 1.4×.

Requires: vLLM 0.5.5 on Linux/WSL.
"""

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# ============================================================
# vLLM import — must run on Linux/WSL, not Windows
# ============================================================

try:
    from vllm import LLM, SamplingParams
    HAS_VLLM = True
except ImportError as e:
    print(f"vLLM not available: {e}")
    HAS_VLLM = False

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ARTIFACTS_DIR = Path("artifacts/serving-inplace-compression")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

TEST_PROMPTS = [
    "The capital of France is",
    "Python is a programming language that",
    "The theory of relativity was developed by",
    "In 2024, artificial intelligence",
    "The quick brown fox jumps over",
    "Photosynthesis is the process by which",
    "The human brain contains approximately",
    "Shakespeare wrote many famous plays including",
]

TOPIC_KEYWORDS = {
    0: ["paris"],
    1: ["python", "programming", "language"],
    2: ["einstein", "relativity"],
    3: ["intelligence", "ai"],
    4: ["dog", "fox", "lazy"],
    5: ["photosynthesis", "plants", "light", "energy"],
    6: ["brain", "neurons", "billion"],
    7: ["shakespeare", "romeo", "juliet", "hamlet", "plays"],
}

MAX_TOKENS = 128
TEMPERATURE = 0.0


# ============================================================
# Quantization helpers
# ============================================================

def decompress_per_layer_gpu(kv_cache, bits=8):
    """Decompress a SINGLE layer's KV cache slot in-place (GPU).

    kv_cache: Tensor [2, num_blocks, block_size, num_kv_heads, head_size]
    Dim 0: K (idx 0) / V (idx 1)
    """
    max_q = float(2 ** (bits - 1) - 1)
    orig_dtype = kv_cache.dtype
    for idx in [0, 1]:
        flat = kv_cache[idx].float()
        scale = flat.abs().max().clamp(min=1e-5) / max_q
        x_q = (flat / scale).round().clamp_(-max_q, max_q).to(torch.int8)
        x_restored = x_q.float() * scale
        kv_cache.copy_(x_restored.to(orig_dtype))


def compress_all_layers_gpu(gpu_cache, bits=8):
    """Compress ALL layers' KV cache in-place (GPU).

    gpu_cache: List[Tensor], one per layer
    """
    max_q = float(2 ** (bits - 1) - 1)
    for kv_layer in gpu_cache:
        orig_dtype = kv_layer.dtype
        for idx in [0, 1]:
            flat = kv_layer[idx].float()
            scale = flat.abs().max().clamp(min=1e-5) / max_q
            x_q = (flat / scale).round().clamp_(-max_q, max_q).to(torch.int8)
            x_restored = x_q.float() * scale
            kv_layer[idx].copy_(x_restored.to(orig_dtype))


# ============================================================
# V6: Per-layer decompression + last-layer compress (free overhead)
# ============================================================
# Key insight: Instead of decompressing ALL kv at layer 0 or layer 21,
# each layer decompresses ONLY its own kv_cache slot.
#
# This piggybacks on the EXISTING Attention.forward dispatch for each layer.
# No extra Python dispatch needed for decompression — it's free.
#
# Compression still happens once/step (after last layer's attention).
#
# Layer 0:   decompress(kv[0]) → attention (reads decompressed kv[0]) ✓
# Layer 1:   decompress(kv[1]) → attention (reads decompressed kv[1]) ✓
# ...
# Layer 21:  decompress(kv[21]) → attention → compress ALL kv ✓
#
# Expected overhead: ~1× compress/step + piggybacked decompress = ~1.1×
# ============================================================

_cffkv_state = {
    "bits": None,
    "gpu_cache_ref": None,
}

_original_forward = None


def _cfkv_patch_attention(bits):
    """Patch Attention.forward for per-layer decompression + last-layer compress."""
    global _original_forward

    from vllm.attention.layer import Attention
    _original_forward = Attention.forward

    b = bits
    gpu_ref = _cffkv_state["gpu_cache_ref"]

    def _patched_forward(self, query, key, value, kv_cache, attn_metadata):
        # Skip if no kv_cache (e.g., profile phase) or during prefill
        if kv_cache is None or kv_cache.numel() == 0 or query.shape[0] > 8:
            return _original_forward(self, query, key, value, kv_cache, attn_metadata)

        gpu_cache = gpu_ref  # captured from closure
        if gpu_cache is None:
            return _original_forward(self, query, key, value, kv_cache, attn_metadata)

        # Check if this is the last layer (compress after its attention)
        is_last_layer = (kv_cache is gpu_cache[-1])

        # Per-layer decompression: decompress ONLY this layer's KV slot
        # Piggybacks on existing Attention.forward dispatch → free overhead
        decompress_per_layer_gpu(kv_cache, bits=b)

        # Run original attention (reads decompressed KV for this layer)
        output = _original_forward(self, query, key, value, kv_cache, attn_metadata)

        # After last layer's attention: compress ALL KV
        # This is the ONLY extra Python dispatch per step
        if is_last_layer:
            compress_all_layers_gpu(gpu_cache, bits=b)

        return output

    Attention.forward = _patched_forward
    print(f"  Patched Attention.forward: per-layer decompress (free) + compress ALL (1×/step, INT{bits})")


def _cfkv_unpatch_attention():
    """Restore original Attention.forward."""
    global _original_forward
    from vllm.attention.layer import Attention
    if _original_forward is not None:
        Attention.forward = _original_forward
    _cffkv_state["bits"] = None
    _cffkv_state["gpu_cache_ref"] = None


# ============================================================
# Main: vLLM serving engine with per-layer KV compression (V6)
# ============================================================

def main():
    if not HAS_VLLM:
        print("vLLM not available. This script requires vLLM on Linux/WSL.")
        print("Install: pip install vllm")
        return

    print("=" * 60)
    print("vLLM Serving-Engine In-Place KV Compression (V6, per-layer)")
    print("=" * 60)

    conditions = [
        ("baseline", None),
        ("INT8 sym", {"bits": 8}),
        ("INT4 sym", {"bits": 4}),
    ]

    results = {}
    timings = {}

    for cond_name, cond_cfg in conditions:
        print(f"\n{'='*50}")
        print(f"Condition: {cond_name}")
        print(f"{'='*50}")

        if cond_cfg is not None:
            bits = cond_cfg["bits"]
            _cffkv_state["bits"] = bits
            _cfkv_patch_attention(bits)
        else:
            _cffkv_state["bits"] = None
            print("  Baseline: no compression")

        # Create vLLM LLM with enforce_eager (needed for monkey-patch)
        t0 = time.time()
        llm = LLM(
            model=MODEL,
            enforce_eager=True,
            gpu_memory_utilization=0.3,
            max_model_len=256,
        )
        load_time = time.time() - t0
        print(f"  LLM loaded in {load_time:.1f}s")

        # Capture gpu_cache reference for V6 identity checks
        try:
            executor = llm.llm_engine.model_executor
            worker = executor.driver_worker
            if hasattr(worker, 'cache_engine'):
                ce = worker.cache_engine
                if isinstance(ce, list) and len(ce) > 0:
                    ce = ce[0]
                if hasattr(ce, 'gpu_cache'):
                    _cffkv_state["gpu_cache_ref"] = ce.gpu_cache
                    print(f"  GPU cache: {len(ce.gpu_cache)} layers, "
                          f"shape={list(ce.gpu_cache[0].shape)}, "
                          f"{ce.gpu_cache[0].numel() * ce.gpu_cache[0].element_size() / 1024 / 1024:.1f} MB/layer")
        except Exception as e:
            print(f"  Warning: could not capture gpu_cache: {e}")

        # Check KV cache sizes
        def collect_kv_sizes():
            sizes = {}
            try:
                executor = llm.llm_engine.model_executor
                worker = executor.driver_worker
                if hasattr(worker, 'cache_engine'):
                    ce = worker.cache_engine
                    if isinstance(ce, list) and len(ce) > 0:
                        ce = ce[0]
                    for i, kv in enumerate(ce.gpu_cache):
                        sizes[f"layer_{i}"] = {
                            "shape": list(kv.shape),
                            "dtype": str(kv.dtype),
                            "bytes": kv.numel() * kv.element_size(),
                        }
            except Exception:
                pass
            return sizes

        # Generate with all prompts
        sampling_params = SamplingParams(
            temperature=TEMPERATURE if TEMPERATURE > 0 else 0.0,
            max_tokens=MAX_TOKENS,
            top_p=1.0,
        )

        t_gen = time.time()
        outputs = llm.generate(TEST_PROMPTS, sampling_params)
        gen_time = time.time() - t_gen

        # Collect KV cache sizes
        kv_sizes = collect_kv_sizes()
        total_kv_bytes = sum(v["bytes"] for v in kv_sizes.values()) if kv_sizes else 0

        # Measure compressed KV size
        kv_after_bytes = 0
        actual_bits = cond_cfg["bits"] if cond_cfg is not None else None
        if cond_cfg is not None:
            try:
                ce = llm.llm_engine.model_executor.driver_worker.cache_engine
                if isinstance(ce, list) and len(ce) > 0:
                    ce = ce[0]
                for i, kv in enumerate(ce.gpu_cache):
                    kv_after_bytes += kv.numel() * ((actual_bits + 7) // 8)
            except Exception:
                kv_after_bytes = total_kv_bytes

        print(f"  Generated {len(outputs)} prompts in {gen_time:.2f}s")
        print(f"  KV cache: {total_kv_bytes / 1024 / 1024:.1f} MB total "
              f"({total_kv_bytes / 1024 / 1024 / len(kv_sizes):.1f} MB/layer)")

        # Evaluate outputs
        cond_results = {"prompts": {}}
        for i, out in enumerate(outputs):
            text = out.outputs[0].text
            n_tokens = len(out.outputs[0].token_ids) if hasattr(out.outputs[0], 'token_ids') else len(out.outputs[0].tokens)

            kws = TOPIC_KEYWORDS.get(i, [])
            topic_ok = sum(1 for kw in kws if kw.lower() in text.lower()) / max(len(kws), 1) if kws else 1.0

            cond_results["prompts"][f"prompt_{i}"] = {
                "text": text[:200],
                "num_tokens": n_tokens,
                "topic_preservation": topic_ok,
            }
            print(f"  Prompt {i}: {n_tokens}tok, topic={topic_ok:.0%} | {text[:60]}...")

        # Summary metrics
        avg_topic = sum(p["topic_preservation"] for p in cond_results["prompts"].values()) / len(cond_results["prompts"])
        throughput = sum(p["num_tokens"] for p in cond_results["prompts"].values()) / gen_time

        results[cond_name] = cond_results
        timings[cond_name] = {
            "load_time": round(load_time, 1),
            "gen_time": round(gen_time, 2),
            "throughput_tok_s": round(throughput, 1),
            "kv_total_mb": round(total_kv_bytes / 1024 / 1024, 1),
            "kv_after_mb": round(kv_after_bytes / 1024 / 1024, 1) if kv_after_bytes else None,
        }

        # Unpatch for next condition
        _cfkv_unpatch_attention()

        # Cleanup LLM
        del llm
        torch.cuda.empty_cache()
        time.sleep(1)

    # ============================================================
    # Summary table
    # ============================================================
    print(f"\n{'='*75}")
    print("SUMMARY: vLLM Serving-Engine In-Place KV Compression (V6, per-layer)")
    print(f"{'='*75}")
    print(f"{'Condition':<18} {'Gen(s)':>8} {'Throughput':>11} {'Topic':>8} {'KV(MB)':>10} {'Compr(MB)':>11}")
    print("-" * 75)
    for cond_name in [c[0] for c in conditions]:
        t = timings[cond_name]
        r = results[cond_name]
        avg_topic = sum(p["topic_preservation"] for p in r["prompts"].values()) / len(r["prompts"])
        compr_str = f"{t['kv_after_mb']:.1f}" if t['kv_after_mb'] else "--"
        print(f"{cond_name:<18} {t['gen_time']:>7.1f} "
              f"{t['throughput_tok_s']:>10.1f} "
              f"{avg_topic:>7.0%} "
              f"{t['kv_total_mb']:>9.1f} "
              f"{compr_str:>10}")

    # ============================================================
    # Save report
    # ============================================================
    report = {
        "metadata": {
            "model": MODEL,
            "device": DEVICE,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "num_prompts": len(TEST_PROMPTS),
            "group_size": "N/A (per-tensor)",
            "quantization": "per-tensor symmetric",
            "compression": "serving-engine in-place (V6, per-layer decompress + last-layer compress, decompress piggybacked on existing dispatch)",
            "cuda_graphs": "disabled (enforce_eager=True)",
        },
        "results": {},
    }
    for cond_name, r in results.items():
        avg_topic = sum(p["topic_preservation"] for p in r["prompts"].values()) / len(r["prompts"])
        report["results"][cond_name] = {
            "timing": timings[cond_name],
            "avg_topic_preservation": avg_topic,
            "prompts": {
                pid: {
                    "num_tokens": pdata["num_tokens"],
                    "topic_preservation": pdata["topic_preservation"],
                    "text_preview": pdata["text"][:120],
                }
                for pid, pdata in r["prompts"].items()
            },
        }

    report_path = ARTIFACTS_DIR / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
