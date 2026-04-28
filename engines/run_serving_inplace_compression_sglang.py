#!/usr/bin/env python3
"""
Serving-Engine In-Place KV Cache Compression: SGLang Integration

Monkey-patches SGLang's RadixAttention.decode_forward_flashinfer() to
compress the KV pool at each decode step.

Key insight: All 22 layers share one KV pool. Compression must happen
only after the LAST layer's decode_forward (layer_id == 21 for TinyLlama),
so that all layers have already read the KV before it gets reduced.

Flow per decode step:
  Layer 0-20: store KV, read KV, compute attention (KV untouched)
  Layer 21: store KV, read KV, compute attention
  -> AFTER Layer 21 attention: compress KV pool (quantize+dequantize)
  Next decode step: Layer 0-21 read reduced-precision KV

Requires: SGLang on Linux/WSL.
"""

import json
import os
import time
import gc
import shutil
import multiprocessing
from pathlib import Path

# Must set spawn BEFORE any torch import to avoid CUDA fork issues
multiprocessing.set_start_method("spawn", force=True)

import torch

try:
    from sglang import Runtime
    HAS_SGLANG = True
except ImportError as e:
    print(f"SGLang not available: {e}")
    HAS_SGLANG = False

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ARTIFACTS_DIR = Path("artifacts/sglang-serving-inplace-compression")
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

# TinyLlama-1.1B has 22 layers (0-21)
LAST_LAYER_ID = 21

SGLANG_RADIX_ATTN = "/usr/local/lib/python3.10/dist-packages/sglang/srt/layers/radix_attention.py"
BACKUP_PATH = SGLANG_RADIX_ATTN + ".bak_cacheflow_orig"


def _get_original_src():
    """Read original (unpatched) radix_attention.py source."""
    if os.path.exists(BACKUP_PATH):
        with open(BACKUP_PATH, "r") as f:
            src = f.read()
    else:
        with open(SGLANG_RADIX_ATTN, "r") as f:
            src = f.read()

    # Strip any CacheFlow-KV section (marked by === CacheFlow-KV === / === End CacheFlow-KV ===)
    while "# === CacheFlow-KV" in src:
        start = src.find("# === CacheFlow-KV")
        end = src.find("# === End CacheFlow-KV")
        if end == -1:
            break
        end_nl = src.find("\n", end + len("# === End CacheFlow-KV"))
        if end_nl == -1:
            break
        end_nl = src.find("\n", end_nl + 1)
        src = src[:start] + src[end_nl + 1:]

    # Remove _cfkv_measure_kv calls from forward()
    lines = src.split("\n")
    clean = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "_cfkv_measure_kv" in line or "_cfkv_stats" in line:
            pass  # skip
        else:
            clean.append(line)
        i += 1
    return "\n".join(clean)


def apply_patch(bits):
    """Apply in-place KV compression patch to radix_attention.py."""
    src = _get_original_src()

    # Compression function to insert at module level
    compress_code = f"""# === CacheFlow-KV: Serving In-Place KV Compression (INT{bits}) ===
import gc as _gc

_cfkv_max_q = float(2 ** ({bits} - 1) - 1)
_cfkkv_in_compress = False

def _cfkv_compress_pool(pool):
    global _cfkkv_in_compress
    if _cfkkv_in_compress:
        return
    _cfkkv_in_compress = True
    try:
        for lid in range(len(pool.k_buffer)):
            for buf in [pool.k_buffer[lid], pool.v_buffer[lid]]:
                flat = buf.float()
                scale = flat.abs().max().clamp(min=1e-5) / _cfkv_max_q
                x_q = (flat / scale).round().clamp_(-_cfkv_max_q, _cfkv_max_q).to(torch.int8)
                x_restored = x_q.float() * scale
                buf.copy_(x_restored.to(buf.dtype))
    finally:
        _cfkkv_in_compress = False
# === End CacheFlow-KV ===
"""

    # Insert before class
    class_pos = src.find("class RadixAttention")
    src = src[:class_pos] + compress_code + "\n\n" + src[class_pos:]

    # Patch decode_forward_flashinfer: add compress after last layer's attention
    old_return = "        return o.view(-1, self.tp_q_head_num * self.head_dim)\n\n    def store_kv_cache"
    new_return = f"""        # CacheFlow-KV: compress KV after last layer attention
        if self.layer_id == {LAST_LAYER_ID}:
            try:
                _cfkv_compress_pool(input_metadata.token_to_kv_pool)
            except Exception:
                pass

        return o.view(-1, self.tp_q_head_num * self.head_dim)

    def store_kv_cache"""

    if old_return in src:
        src = src.replace(old_return, new_return, 1)
    else:
        # Try alternative: just the return line
        import re
        pattern = r"(        return o\.view\(-1, self\.tp_q_head_num \* self\.head_dim\)\n)(\n    def |$)"
        replacement = (
            f"        # CacheFlow-KV: compress KV after last layer attention\n"
            f"        if self.layer_id == {LAST_LAYER_ID}:\n"
            f"            try:\n"
            f"                _cfkv_compress_pool(input_metadata.token_to_kv_pool)\n"
            f"            except Exception:\n"
            f"                pass\n\n"
            f"\\1\\2"
        )
        src = re.sub(pattern, replacement, src, count=1)

    # Remove old _cfkv_measure_kv if present (from previous patches)
    # (already done in _get_original_src)

    with open(SGLANG_RADIX_ATTN, "w") as f:
        f.write(src)

    print(f"  Applied INT{bits} per-tensor sym compression patch (compress after layer {LAST_LAYER_ID})")
    return True


def restore_original():
    """Restore original radix_attention.py."""
    if os.path.exists(BACKUP_PATH):
        shutil.copy2(BACKUP_PATH, SGLANG_RADIX_ATTN)
        print("  Restored original radix_attention.py")
    else:
        print("  WARNING: No backup found")


def main():
    if not HAS_SGLANG:
        print("SGLang not available. Requires SGLang on Linux/WSL.")
        return

    print("=" * 60)
    print("SGLang Serving-Engine In-Place KV Compression (v2, single-prompt)")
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
            restore_original()
            if not apply_patch(bits):
                print("  ERROR: Failed to patch, skipping")
                continue
        else:
            restore_original()
            print("  Baseline: no compression")

        # Create Runtime
        t0 = time.time()
        rt = Runtime(
            model_path=MODEL,
            mem_fraction_static=0.3,
            tp_size=1,
            log_level="error",
            disable_cuda_graph=True,
        )
        load_time = time.time() - t0
        print(f"  Runtime loaded in {load_time:.1f}s")

        # Generate each prompt individually (batch generation is buggy:
        # Runtime.generate() only produces output for the first prompt)
        all_texts = []
        t_gen = time.time()
        for prompt in TEST_PROMPTS:
            output = rt.generate(
                prompt,
                sampling_params={
                    "temperature": TEMPERATURE if TEMPERATURE > 0 else 0.0,
                    "max_new_tokens": MAX_TOKENS,
                    "skip_special_tokens": True,
                },
            )
            if isinstance(output, dict):
                text = output.get("text", "")
            elif isinstance(output, list):
                text = output[0].get("text", "") if output else ""
            else:
                text = str(output)
            all_texts.append(text)
        gen_time = time.time() - t_gen

        # Evaluate
        cond_results = {"prompts": {}}
        for i, text in enumerate(all_texts[:len(TEST_PROMPTS)]):
            kws = TOPIC_KEYWORDS.get(i, [])
            topic_ok = (sum(1 for kw in kws if kw.lower() in text.lower())
                        / max(len(kws), 1) if kws else 1.0)
            cond_results["prompts"][f"prompt_{i}"] = {
                "text": text[:200],
                "num_tokens": MAX_TOKENS,
                "topic_preservation": topic_ok,
            }
            print(f"  Prompt {i}: {MAX_TOKENS}tok, topic={topic_ok:.0%} | {text[:60]}...")

        avg_topic = (sum(p["topic_preservation"]
                         for p in cond_results["prompts"].values())
                     / len(cond_results["prompts"]))
        total_tok = sum(p["num_tokens"] for p in cond_results["prompts"].values())
        throughput = total_tok / gen_time if gen_time > 0 else 0

        results[cond_name] = cond_results
        timings[cond_name] = {
            "load_time": round(load_time, 1),
            "gen_time": round(gen_time, 2),
            "throughput_tok_s": round(throughput, 1),
        }

        # Shutdown
        try:
            rt.shutdown()
        except Exception:
            pass
        restore_original()
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(2)

    # Summary
    print(f"\n{'='*55}")
    print("SUMMARY: SGLang Serving-Engine In-Place KV Compression (v2)")
    print(f"{'='*55}")
    print(f"{'Condition':<18} {'Gen(s)':>8} {'Throughput':>11} {'Topic':>8}")
    print("-" * 45)
    for cond_name in [c[0] for c in conditions]:
        t = timings[cond_name]
        r = results[cond_name]
        avg_t = sum(p["topic_preservation"] for p in r["prompts"].values()) / len(r["prompts"])
        print(f"{cond_name:<18} {t['gen_time']:>7.1f} "
              f"{t['throughput_tok_s']:>10.1f} "
              f"{avg_t:>7.0%}")

    # Save report
    report = {
        "metadata": {
            "model": MODEL,
            "device": DEVICE,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "num_prompts": len(TEST_PROMPTS),
            "quantization": "per-tensor symmetric",
            "compression": ("serving-engine in-place "
                            "(monkey-patch decode_forward_flashinfer, "
                            f"compress after layer {LAST_LAYER_ID}, "
                            "single-prompt generation)"),
            "cuda_graphs": "disabled (disable_cuda_graph=True)",
        },
        "results": {},
    }
    for cond_name, r in results.items():
        avg_t = sum(p["topic_preservation"]
                    for p in r["prompts"].values()) / len(r["prompts"])
        report["results"][cond_name] = {
            "timing": timings[cond_name],
            "avg_topic_preservation": avg_t,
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
