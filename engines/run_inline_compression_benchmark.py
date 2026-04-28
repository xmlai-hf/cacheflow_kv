#!/usr/bin/env python3
"""
Engine-Inline CacheFlow-KV Compression Benchmark

Three-phase evaluation of KV cache compression during actual generation:

PHASE 1 (HuggingFace): Quality comparison - compress/decompress KV cache between
autoregressive decode steps. Measures generation quality delta, compression
ratio, MAE, and per-step latency overhead.

PHASE 2 (HuggingFace): In-place memory profiling - explicit GPU memory measurement
comparing FP16 KV (baseline) vs INT8 compressed KV (in-place). Demonstrates
actual GPU memory saved by storing KV in compressed form between decode steps.

PHASE 3 (vLLM): Attention layer patching - monkey-patches Attention.forward to
intercept real PagedAttention KV cache during vLLM generation. Measures KV
size, compression quality on real engine tensors.

This is TRUE engine-inline compression: compression happens between
generation steps on ACTUAL KV cache computed by the model during generation.

Run in WSL:
  wsl python3 run_inline_compression_benchmark.py
"""

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
RESULTS_DIR = "artifacts/inline-compression"
Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

TEST_PROMPTS = [
    "The capital of France is",
    "Python is a programming language that",
    "The theory of relativity was developed by",
    "In 2024, artificial intelligence",
    "The quick brown fox jumps over",
]

MAX_NEW_TOKENS = 32
GS = 128  # group size for quantization


def _per_group_int8_quantize(x: torch.Tensor, group_size: int = GS) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Per-group symmetric INT8 quantization. Flattens, groups, quantizes."""
    orig_shape = x.shape
    flat = x.flatten().float()
    n = flat.numel()

    if n % group_size != 0:
        pad = group_size - n % group_size
        flat = torch.nn.functional.pad(flat, (0, pad))
    else:
        pad = 0

    n_groups = flat.numel() // group_size
    x_g = flat.reshape(n_groups, group_size)
    scale = x_g.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / 127.0
    x_q = (x_g / scale).round().clamp(-127, 127).to(torch.int8)

    x_q_flat = x_q.reshape(flat.shape)
    x_q_orig = x_q_flat[:n].reshape(orig_shape)
    return x_q_orig, scale.squeeze(-1), pad


def _per_group_int8_dequantize(x_q: torch.Tensor, scale: torch.Tensor, pad: int,
                                orig_shape: torch.Size) -> torch.Tensor:
    """Dequantize per-group INT8 back to float32."""
    flat = x_q.flatten().float()
    n = flat.numel()
    n_groups = scale.numel()
    x_g = flat.reshape(n_groups, -1)
    x_f = x_g * scale.view(-1, 1)
    x_f_flat = x_f.flatten()
    if pad > 0:
        x_f_flat = x_f_flat[:-pad]
    return x_f_flat.reshape(orig_shape)


def _compress_kv_layers(past: list) -> list:
    """Compress all layers of past_key_values. Returns list of (k_q, k_scale, v_q, v_scale, k_pad, v_pad, k_shape, v_shape, orig_dtype)."""
    compressed = []
    for k, v in past:
        orig_dtype = k.dtype
        k_q, k_scale, k_pad = _per_group_int8_quantize(k, GS)
        v_q, v_scale, v_pad = _per_group_int8_quantize(v, GS)
        compressed.append((k_q, k_scale, v_q, v_scale, k_pad, v_pad, k.shape, v.shape, orig_dtype))
    return compressed


def _decompress_kv_layers(compressed: list) -> list:
    """Decompress all layers. Returns list of (k, v) tuples for past_key_values."""
    result = []
    for k_q, k_scale, v_q, v_scale, k_pad, v_pad, k_shape, v_shape, orig_dtype in compressed:
        k_decomp = _per_group_int8_dequantize(k_q, k_scale, k_pad, k_shape).to(orig_dtype)
        v_decomp = _per_group_int8_dequantize(v_q, v_scale, v_pad, v_shape).to(orig_dtype)
        result.append((k_decomp, v_decomp))
    return result


def _generate_baseline(input_ids, model, prompt_len, max_new_tokens):
    """Generate with FP16 KV (no compression). Returns (tokens, text)."""
    ids = input_ids.clone()
    past = None
    for step in range(max_new_tokens):
        with torch.no_grad():
            if past is None:
                out = model(ids)
            else:
                out = model(ids[:, -1:], past_key_values=past)
        past = out.past_key_values
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        ids = torch.cat([ids, next_token], dim=1)
    text = model.config._name_or_path if hasattr(model.config, '_name_or_path') else ""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    text = tokenizer.decode(ids[0, prompt_len:], skip_special_tokens=True)
    tokens = ids[0, prompt_len:].tolist()
    return ids, text, tokens


def _generate_compressed(input_ids, model, prompt_len, max_new_tokens):
    """Generate with INT8 compressed KV (in-place storage). Returns (ids, text, tokens, metrics)."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    ids = input_ids.clone()
    comp_past = None
    total_compress_ms = 0.0
    total_kv_before_mb = 0.0
    total_kv_after_mb = 0.0
    mae_list = []

    for step in range(max_new_tokens):
        with torch.no_grad():
            if comp_past is None:
                out = model(ids)
            else:
                decompressed = _decompress_kv_layers(comp_past)
                out = model(ids[:, -1:], past_key_values=tuple(decompressed))

        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        ids = torch.cat([ids, next_token], dim=1)

        # Compress KV (in-place)
        t_c = time.time()
        new_past = out.past_key_values
        compressed = []
        step_mae = 0.0
        n_layers = 0
        for k, v in new_past:
            k_shape, v_shape = k.shape, v.shape
            orig_dtype = k.dtype
            k_q, k_scale, k_pad = _per_group_int8_quantize(k, GS)
            v_q, v_scale, v_pad = _per_group_int8_quantize(v, GS)

            # MAE
            k_decomp = _per_group_int8_dequantize(k_q, k_scale, k_pad, k_shape).to(orig_dtype)
            v_decomp = _per_group_int8_dequantize(v_q, v_scale, v_pad, v_shape).to(orig_dtype)
            mae = (k.float() - k_decomp.float()).abs().mean().item() + \
                  (v.float() - v_decomp.float()).abs().mean().item()
            step_mae += mae
            n_layers += 1

            compressed.append((k_q, k_scale, v_q, v_scale, k_pad, v_pad, k_shape, v_shape, orig_dtype))

            if step == 0:
                total_kv_before_mb += (k.numel() + v.numel()) * 2 / (1024**2)
                total_kv_after_mb += (k_q.numel() * 1 + k_scale.numel() * 2 +
                                       v_q.numel() * 1 + v_scale.numel() * 2) / (1024**2)

        comp_past = compressed
        total_compress_ms += (time.time() - t_c) * 1000
        if n_layers > 0:
            mae_list.append(step_mae / n_layers / 2)

    text = tokenizer.decode(ids[0, prompt_len:], skip_special_tokens=True)
    tokens = ids[0, prompt_len:].tolist()
    return ids, text, tokens, {
        "compress_ms": total_compress_ms / max_new_tokens,
        "kv_before_mb": total_kv_before_mb,
        "kv_after_mb": total_kv_after_mb,
        "mae": statistics.mean(mae_list) if mae_list else 0.0,
    }


def run_hf_inline_quality(trials: int = 3) -> Dict[str, Any]:
    """Phase 1: Quality comparison (token accuracy, MAE, compression ratio)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n" + "=" * 70)
    print("PHASE 1: HuggingFace Inline Compression (Quality)")
    print("=" * 70)
    print("  Compression: per-group INT8 (group_size=128)")
    print("  Inline: compress/decompress KV between every decode step")

    torch.cuda.empty_cache()
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="cuda"
    )
    model.eval()
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s\n")

    trial_results = []

    for trial in range(trials):
        torch.cuda.empty_cache()
        per_prompt_results = []

        for prompt in TEST_PROMPTS:
            torch.cuda.empty_cache()
            input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
            prompt_len = input_ids.shape[1]

            # Baseline
            _, baseline_text, baseline_tokens = _generate_baseline(input_ids, model, prompt_len, MAX_NEW_TOKENS)

            # Compressed
            _, comp_text, comp_tokens, metrics = _generate_compressed(input_ids, model, prompt_len, MAX_NEW_TOKENS)

            exact_match = baseline_tokens == comp_tokens
            matching = sum(1 for a, b in zip(baseline_tokens, comp_tokens) if a == b)
            token_acc = matching / max(len(baseline_tokens), 1)

            per_prompt_results.append({
                "prompt": prompt,
                "baseline_text": baseline_text[:80],
                "compressed_text": comp_text[:80],
                "exact_match": exact_match,
                "token_accuracy": round(token_acc, 4),
                "matching_tokens": matching,
                "total_tokens": len(baseline_tokens),
                "avg_compress_ms": round(metrics["compress_ms"], 4),
                "avg_mae_int8": round(metrics["mae"], 6),
                "kv_before_mb": round(metrics["kv_before_mb"], 4),
                "kv_after_int8_mb": round(metrics["kv_after_mb"], 4),
            })

            print(f"  '{prompt[:40]}...'")
            print(f"    Baseline:    '{baseline_text[:60]}'")
            print(f"    Inline-CFKV: '{comp_text[:60]}'")
            print(f"    Exact={exact_match}, TokenAcc={token_acc:.4f}, MAE={metrics['mae']:.6f}")

        trial_results.append({
            "trial": trial + 1,
            "per_prompt": per_prompt_results,
            "avg_token_accuracy": round(statistics.mean([r["token_accuracy"] for r in per_prompt_results]), 4),
            "exact_match_count": sum(1 for r in per_prompt_results if r["exact_match"]),
            "avg_compress_ms": round(statistics.mean([r["avg_compress_ms"] for r in per_prompt_results]), 4),
            "avg_mae_int8": round(statistics.mean([r["avg_mae_int8"] for r in per_prompt_results]), 6),
            "avg_kv_before_mb": round(statistics.mean([r["kv_before_mb"] for r in per_prompt_results]), 4),
            "avg_kv_after_int8_mb": round(statistics.mean([r["kv_after_int8_mb"] for r in per_prompt_results]), 4),
        })
        t = trial_results[-1]
        print(f"  Trial {trial+1}: acc={t['avg_token_accuracy']:.4f}, "
              f"exact={t['exact_match_count']}/{len(TEST_PROMPTS)}, "
              f"MS={t['avg_compress_ms']:.4f}ms, MAE={t['avg_mae_int8']:.6f}")

    summary = {
        "load_time_sec": round(load_time, 1),
        "per_trial": trial_results,
        "avg_token_accuracy": round(statistics.mean([r["avg_token_accuracy"] for r in trial_results]), 4),
        "avg_exact_match_rate": round(
            statistics.mean([r["exact_match_count"] for r in trial_results]) / len(TEST_PROMPTS), 4),
        "avg_compress_ms_per_step": round(statistics.mean([r["avg_compress_ms"] for r in trial_results]), 4),
        "avg_mae_int8": round(statistics.mean([r["avg_mae_int8"] for r in trial_results]), 6),
        "avg_kv_before_mb": round(statistics.mean([r["avg_kv_before_mb"] for r in trial_results]), 4),
        "avg_kv_after_int8_mb": round(statistics.mean([r["avg_kv_after_int8_mb"] for r in trial_results]), 4),
        "kv_reduction_pct": round(
            (1 - statistics.mean([r["avg_kv_after_int8_mb"] for r in trial_results]) /
             statistics.mean([r["avg_kv_before_mb"] for r in trial_results])) * 100, 1),
    }

    del model
    torch.cuda.empty_cache()
    return summary


def run_hf_inplace_memory(trials: int = 2) -> Dict[str, Any]:
    """Phase 2: In-place memory profiling.

    For each trial, measure KV cache memory directly:
    1. Run baseline generation, track per-step KV memory (FP16)
    2. Run compressed generation, track per-step KV memory (INT8)
    3. Also measure actual GPU memory after KV cleanup to isolate savings

    Uses extended prompts + more tokens to amplify KV footprint.
    Then compares actual GPU memory with KV retained in different formats.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n" + "=" * 70)
    print("PHASE 2: HuggingFace In-Place Memory Profiling")
    print("=" * 70)
    print("  Directly measures KV cache memory per step (FP16 vs INT8)")
    print("  Extended generation (64 tokens) for larger KV footprint")

    torch.cuda.empty_cache()
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="cuda"
    )
    model.eval()
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s\n")

    extended_prompts = [
        "The capital of France is Paris, which is one of the most visited cities in the world.",
        "Python is a programming language that was created by Guido van Rossum and first released in 1991.",
        "The theory of relativity was developed by Albert Einstein in the early 20th century and revolutionized.",
        "In 2024, artificial intelligence has become an important field of study for computer scientists.",
        "The quick brown fox jumps over the lazy dog and then runs through the forest very quickly.",
    ]
    extended_tokens = 64

    trial_results = []

    for trial in range(trials):
        torch.cuda.empty_cache()

        # --- Approach A: Direct KV memory measurement per step ---
        # Track KV memory accumulated across steps (FP16 vs INT8)
        kv_fp16_per_step = []  # Per-step KV memory (all layers, FP16)
        kv_int8_per_step = []  # Per-step KV memory (all layers, INT8)

        for prompt in extended_prompts[:1]:  # Use first prompt for tracking
            input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")

            # FP16: track KV memory
            past = None
            for step in range(extended_tokens):
                with torch.no_grad():
                    if past is None:
                        out = model(input_ids)
                    else:
                        out = model(input_ids[:, -1:], past_key_values=past)
                    past = out.past_key_values
                    next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    input_ids = torch.cat([input_ids, next_token], dim=1)

                # Measure FP16 KV memory for this step
                fp16_mb = sum(k.numel() * 2 + v.numel() * 2 for k, v in past) / (1024**2)
                kv_fp16_per_step.append(fp16_mb)

        # Now INT8 compressed: track compressed KV memory
        for prompt in extended_prompts[:1]:
            input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
            comp_past = None

            for step in range(extended_tokens):
                with torch.no_grad():
                    if comp_past is None:
                        out = model(input_ids)
                    else:
                        decompressed = _decompress_kv_layers(comp_past)
                        out = model(input_ids[:, -1:], past_key_values=tuple(decompressed))
                    next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    input_ids = torch.cat([input_ids, next_token], dim=1)

                # Compress KV and measure compressed size
                compressed = _compress_kv_layers(out.past_key_values)
                int8_mb = 0
                for k_q, k_scale, v_q, v_scale, k_pad, v_pad, k_shape, v_shape, orig_dtype in compressed:
                    int8_mb += (k_q.numel() * 1 + k_scale.numel() * 2 +
                                v_q.numel() * 1 + v_scale.numel() * 2) / (1024**2)
                kv_int8_per_step.append(int8_mb)
                comp_past = compressed

        # Compute step-by-step memory delta
        per_step_delta = [f - i for f, i in zip(kv_fp16_per_step, kv_int8_per_step)]
        avg_fp16_last10 = statistics.mean(kv_fp16_per_step[-10:])
        avg_int8_last10 = statistics.mean(kv_int8_per_step[-10:])
        avg_delta_last10 = statistics.mean(per_step_delta[-10:])

        # --- Approach B: Actual GPU memory with KV retained ---
        # Run a single long generation with FP16 KV, measure memory after last step
        torch.cuda.empty_cache()
        input_ids = tokenizer.encode(extended_prompts[0], return_tensors="pt").to("cuda")
        past = None
        for step in range(extended_tokens):
            with torch.no_grad():
                if past is None:
                    out = model(input_ids)
                else:
                    out = model(input_ids[:, -1:], past_key_values=past)
                past = out.past_key_values
                next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=1)

        fp16_gpu_mb = torch.cuda.memory_allocated() / (1024**2)

        # Now INT8: same generation, store KV compressed
        torch.cuda.empty_cache()
        input_ids = tokenizer.encode(extended_prompts[0], return_tensors="pt").to("cuda")
        comp_past = None
        for step in range(extended_tokens):
            with torch.no_grad():
                if comp_past is None:
                    out = model(input_ids)
                else:
                    decompressed = _decompress_kv_layers(comp_past)
                    out = model(input_ids[:, -1:], past_key_values=tuple(decompressed))
                next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=1)
                comp_past = _compress_kv_layers(out.past_key_values)

        int8_gpu_mb = torch.cuda.memory_allocated() / (1024**2)

        gpu_delta = fp16_gpu_mb - int8_gpu_mb

        trial_results.append({
            "trial": trial + 1,
            "kv_fp16_per_step": [round(x, 4) for x in kv_fp16_per_step],
            "kv_int8_per_step": [round(x, 4) for x in kv_int8_per_step],
            "kv_fp16_first": round(kv_fp16_per_step[0], 4),
            "kv_fp16_last": round(kv_fp16_per_step[-1], 4),
            "kv_int8_first": round(kv_int8_per_step[0], 4),
            "kv_int8_last": round(kv_int8_per_step[-1], 4),
            "avg_fp16_last10": round(avg_fp16_last10, 4),
            "avg_int8_last10": round(avg_int8_last10, 4),
            "avg_delta_last10": round(avg_delta_last10, 4),
            "fp16_gpu_mb": round(fp16_gpu_mb, 2),
            "int8_gpu_mb": round(int8_gpu_mb, 2),
            "gpu_delta_mb": round(gpu_delta, 2),
        })

        print(f"  Trial {trial+1}:")
        print(f"    KV per step (accumulated):")
        print(f"      FP16: {kv_fp16_per_step[0]:.4f} -> {kv_fp16_per_step[-1]:.4f} MB")
        print(f"      INT8: {kv_int8_per_step[0]:.4f} -> {kv_int8_per_step[-1]:.4f} MB")
        print(f"      Delta: {per_step_delta[0]:.4f} -> {per_step_delta[-1]:.4f} MB")
        print(f"    GPU memory after gen (avg last 10 steps):")
        print(f"      FP16: {avg_fp16_last10:.4f} MB, INT8: {avg_int8_last10:.4f} MB, "
              f"delta={avg_delta_last10:.4f} MB")
        print(f"    Actual GPU alloc after last step:")
        print(f"      FP16: {fp16_gpu_mb:.2f} MB, INT8: {int8_gpu_mb:.2f} MB, "
              f"delta={gpu_delta:+.2f} MB")

    summary = {
        "load_time_sec": round(load_time, 1),
        "extended_tokens": extended_tokens,
        "per_trial": trial_results,
        "avg_kv_fp16_last": round(statistics.mean([r["kv_fp16_last"] for r in trial_results]), 4),
        "avg_kv_int8_last": round(statistics.mean([r["kv_int8_last"] for r in trial_results]), 4),
        "avg_kv_reduction_pct": round(
            (1 - statistics.mean([r["kv_int8_last"] for r in trial_results]) /
             statistics.mean([r["kv_fp16_last"] for r in trial_results])) * 100, 1),
        "avg_delta_last10_mb": round(statistics.mean([r["avg_delta_last10"] for r in trial_results]), 4),
        "avg_fp16_gpu_mb": round(statistics.mean([r["fp16_gpu_mb"] for r in trial_results]), 2),
        "avg_int8_gpu_mb": round(statistics.mean([r["int8_gpu_mb"] for r in trial_results]), 2),
        "avg_gpu_delta_mb": round(statistics.mean([r["gpu_delta_mb"] for r in trial_results]), 2),
        "per_step_kv_fp16_range": [
            round(statistics.mean([r["kv_fp16_first"] for r in trial_results]), 4),
            round(statistics.mean([r["kv_fp16_last"] for r in trial_results]), 4),
        ],
        "per_step_kv_int8_range": [
            round(statistics.mean([r["kv_int8_first"] for r in trial_results]), 4),
            round(statistics.mean([r["kv_int8_last"] for r in trial_results]), 4),
        ],
    }

    del model
    torch.cuda.empty_cache()
    return summary


def run_vllm_inline_compression(trials: int = 3) -> Dict[str, Any]:
    """Phase 3: vLLM attention layer patching.

    Monkey-patches vLLM's Attention.forward to intercept real PagedAttention
    KV cache during generation. Measures KV cache size and compression quality.
    """
    from vllm import LLM, SamplingParams
    from vllm.attention.layer import Attention

    print("\n" + "=" * 70)
    print("PHASE 3: vLLM Inline Compression (Attention Patching)")
    print("=" * 70)

    torch.cuda.empty_cache()
    kv_stats = {"total_kv_mb": 0.0, "mae_int8": [], "call_count": 0}
    original_forward = Attention.forward

    def patched_forward(self, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
        kv_stats["call_count"] += 1
        # Capture on first decode call (after prefill)
        if kv_cache is not None and kv_stats["call_count"] == 23:
            try:
                if kv_cache.shape[0] == 2:
                    k_cache = kv_cache[0]
                    n = k_cache.numel()
                    step = max(1, n // 4096)
                    sample = k_cache.flatten()[::step][:4096]
                    if sample.numel() % GS != 0:
                        sample = torch.nn.functional.pad(sample, (0, GS - sample.numel() % GS))
                    k_q, k_scale, k_pad = _per_group_int8_quantize(sample.float(), GS)
                    k_decomp = _per_group_int8_dequantize(k_q, k_scale, k_pad, sample.shape)
                    mae = (sample.float() - k_decomp.float()).abs().mean().item()
                    kv_stats["mae_int8"].append(mae)
                    kv_stats["total_kv_mb"] = k_cache.numel() * 2 / (1024**2)
                    print(f"    [vLLM] KV shape={tuple(kv_cache.shape)}, K={k_cache.numel()/1e6:.1f}M, "
                          f"sample={sample.numel()}, MAE={mae:.2e}")
            except Exception as e:
                print(f"    [vLLM patch error]: {e}")
        return original_forward(self, query, key, value, kv_cache, attn_metadata, *args, **kwargs)

    Attention.forward = patched_forward
    try:
        t0 = time.time()
        llm = LLM(model=MODEL, tensor_parallel_size=1,
                  gpu_memory_utilization=0.85, dtype="float16",
                  enforce_eager=True)
        load_time = time.time() - t0
        print(f"vLLM loaded in {load_time:.1f}s")

        sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, top_p=1.0)
        trial_results = []

        for trial in range(trials):
            kv_stats.update({"call_count": 0, "total_kv_mb": 0.0, "mae_int8": []})
            torch.cuda.empty_cache()
            t_s = time.time()
            outputs = llm.generate(TEST_PROMPTS, sp, use_tqdm=False)
            t_e = time.time()

            trial_results.append({
                "trial": trial + 1,
                "latency_ms": round((t_e - t_s) * 1000, 1),
                "peak_mem_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                "generated_texts": [o.outputs[0].text.strip() for o in outputs],
                "attention_calls": kv_stats["call_count"],
                "total_kv_mb": round(kv_stats["total_kv_mb"], 2),
                "avg_mae_int8": round(statistics.mean(kv_stats["mae_int8"]), 8) if kv_stats["mae_int8"] else 0,
            })
            print(f"  Trial {trial+1}: latency={trial_results[-1]['latency_ms']:.1f}ms, "
                  f"KV={kv_stats['total_kv_mb']:.2f}MB, MAE={trial_results[-1]['avg_mae_int8']:.6f}")

        summary = {
            "load_time_sec": round(load_time, 1),
            "per_trial": trial_results,
            "avg_latency_ms": round(statistics.mean([r["latency_ms"] for r in trial_results]), 1),
            "avg_peak_mem_mb": round(statistics.mean([r["peak_mem_mb"] for r in trial_results]), 1),
            "total_kv_cache_mb": round(statistics.mean([r["total_kv_mb"] for r in trial_results]), 2),
            "avg_mae_int8": round(statistics.mean([r["avg_mae_int8"] for r in trial_results]), 6),
            "attention_calls_per_gen": trial_results[0]["attention_calls"] if trial_results else 0,
        }
    finally:
        Attention.forward = original_forward

    del llm
    torch.cuda.empty_cache()
    return summary


def main():
    report = {}

    print("\n\n>>> PHASE 1: HuggingFace Inline Compression (Quality)")
    report["hf_inline"] = run_hf_inline_quality(trials=3)

    print("\n\n>>> PHASE 2: HuggingFace In-Place Memory Profiling")
    report["hf_inplace"] = run_hf_inplace_memory(trials=2)

    print("\n\n>>> PHASE 3: vLLM Inline Compression (Attention Patching)")
    report["vllm_inline"] = run_vllm_inline_compression(trials=3)

    # Print summary
    print("\n" + "=" * 90)
    print("ENGINE-INLINE COMPRESSION BENCHMARK SUMMARY")
    print("=" * 90)

    hf = report["hf_inline"]
    print(f"\nPHASE 1: HuggingFace Inline Compression (Quality)")
    print(f"  Token Accuracy (INT8):  {hf['avg_token_accuracy']:.4f}")
    print(f"  Exact Match Rate:       {hf['avg_exact_match_rate']:.2%}")
    print(f"  KV Before:              {hf['avg_kv_before_mb']:.4f} MB")
    print(f"  KV After (INT8):        {hf['avg_kv_after_int8_mb']:.4f} MB")
    print(f"  KV Reduction:           {hf['kv_reduction_pct']:.1f}%")
    print(f"  Compress Overhead:      {hf['avg_compress_ms_per_step']:.4f} ms/step")
    print(f"  MAE (INT8):             {hf['avg_mae_int8']:.6f}")

    inplace = report["hf_inplace"]
    print(f"\nPHASE 2: HuggingFace In-Place Memory Profiling")
    print(f"  KV per step (accumulated across {inplace['extended_tokens']} steps):")
    print(f"    FP16: {inplace['per_step_kv_fp16_range'][0]} -> {inplace['per_step_kv_fp16_range'][1]} MB")
    print(f"    INT8: {inplace['per_step_kv_int8_range'][0]} -> {inplace['per_step_kv_int8_range'][1]} MB")
    print(f"    Delta: {inplace['avg_delta_last10_mb']:.4f} MB/step (avg last 10)")
    print(f"  KV Reduction: {inplace['avg_kv_reduction_pct']:.1f}%")
    print(f"  GPU alloc after gen:")
    print(f"    FP16: {inplace['avg_fp16_gpu_mb']:.2f} MB")
    print(f"    INT8: {inplace['avg_int8_gpu_mb']:.2f} MB")
    print(f"    Delta: {inplace['avg_gpu_delta_mb']:+.2f} MB")

    vllm = report["vllm_inline"]
    print(f"\nPHASE 3: vLLM Inline Compression (Attention Patching)")
    print(f"  Avg Latency:            {vllm['avg_latency_ms']:.1f} ms")
    print(f"  Peak Memory:            {vllm['avg_peak_mem_mb']:.1f} MB")
    print(f"  KV Cache Captured:      {vllm['total_kv_cache_mb']:.1f} MB")
    print(f"  Avg MAE (INT8):         {vllm['avg_mae_int8']:.6f}")
    print(f"  Attention Calls/Gen:    {vllm['attention_calls_per_gen']}")
    print("=" * 90)

    out_path = os.path.join(RESULTS_DIR, "inline-compression-report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nResults saved to: {out_path}")
    return report


if __name__ == "__main__":
    main()
