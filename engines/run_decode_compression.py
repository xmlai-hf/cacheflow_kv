#!/usr/bin/env python3
"""
Per-Decode-Step KV Cache Compression: In-Place Generation Test

At each decode step: compress KV cache (per-group asymmetric quantization),
store compressed, decompress before attention. Measures self-consistency,
topic preservation, repetition, and baseline token match.
"""

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.0
RESULTS_DIR = "artifacts/decode-compression"
Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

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

# Keywords for topic preservation check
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


# ============================================================
# Quantization (matches SGLang in-engine: per-group asymmetric)
# ============================================================

def compress_kv(x, bits=8, q=0.99):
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
    max_q = float(2 ** (bits - 1) - 1)
    min_q = float(-(2 ** (bits - 1)))
    x_t = x.view(tokens, channels).float()
    if pad > 0:
        x_t = F.pad(x_t, (0, pad))
    x_g = x_t.view(tokens, n_groups, group_size)
    upper = torch.quantile(x_g.abs(), q, dim=-1, keepdim=True).clamp(min=1e-5)
    x_g = torch.clamp(x_g, -upper, upper)
    g_max = x_g.max(dim=-1, keepdim=True).values
    g_min = x_g.min(dim=-1, keepdim=True).values
    span = (g_max - g_min).clamp(min=1e-5)
    g_scale = span / (max_q - min_q)
    x_q = ((x_g - g_min) / g_scale + min_q).round().clamp_(min_q, max_q).to(torch.int8)
    return x_q, g_scale.squeeze(-1), g_min.squeeze(-1), list(orig_shape), group_size, pad


def decompress_kv(x_q, g_scale, g_min, orig_shape, group_size, pad):
    """Asymmetric per-group dequantization."""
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


def compress_layer_kv(k, v, bits=8, q=0.99):
    """Compress and decompress a single layer's K and V tensors.
    Input shape: [batch, heads, seq, head_dim]
    """
    orig_dtype = k.dtype
    bsz, nheads, seq_len, head_dim = k.shape
    channels = nheads * head_dim

    k_flat = k.transpose(1, 2).reshape(bsz * seq_len, channels)
    v_flat = v.transpose(1, 2).reshape(bsz * seq_len, channels)

    k_q, ks, km, ksh, gs, kp = compress_kv(k_flat, bits=bits, q=q)
    k_d = decompress_kv(k_q, ks, km, ksh, gs, kp)
    v_q, vs, vm, vsh, gs2, vp = compress_kv(v_flat, bits=bits, q=q)
    v_d = decompress_kv(v_q, vs, vm, vsh, gs2, vp)

    k_restored = k_d.to(orig_dtype).view(bsz, seq_len, nheads, head_dim).transpose(1, 2).contiguous()
    v_restored = v_d.to(orig_dtype).view(bsz, seq_len, nheads, head_dim).transpose(1, 2).contiguous()
    return k_restored, v_restored


# ============================================================
# KV cache extraction helpers
# ============================================================

def extract_tuple(past_obj):
    """Extract (K, V) tuple from various cache formats."""
    if hasattr(past_obj, 'to_legacy_cache'):
        return past_obj.to_legacy_cache()
    elif hasattr(past_obj, 'layers'):
        return tuple(
            (past_obj.layers[i].keys, past_obj.layers[i].values)
            for i in range(len(past_obj.layers))
        )
    elif isinstance(past_obj, tuple):
        return past_obj
    else:
        return tuple(
            (past_obj.key_cache[i], past_obj.value_cache[i])
            for i in range(len(past_obj.key_cache))
        )


def to_dynamic_cache(past_tuple):
    """Convert (K, V) tuple to DynamicCache."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(past_tuple):
        cache.update(k, v, layer_idx)
    return cache


# ============================================================
# In-place per-decode-step compression generation
# ============================================================

def generate_inplace(model, tokenizer, prompt, max_new_tokens=128,
                     compress_fn=None, temperature=0.0):
    """In-place per-decode-step KV compression.

    At each decode step:
      1. Compress the full KV cache (quantize)
      2. Decompress (dequantize)
      3. Feed decompressed KV to attention
      4. Store returned KV (compressed at next iteration)

    If compress_fn is None, runs without compression (baseline).
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]

    # Prefill: encode prompt, get initial KV
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)
        logits = outputs.logits
        past = extract_tuple(outputs.past_key_values)

    # First token from prefill logits
    if temperature > 0:
        next_logits = logits[:, -1, :] / temperature
        next_token = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
    else:
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

    generated = [next_token.item()]

    for step in range(max_new_tokens - 1):
        # === IN-PLACE COMPRESSION ===
        # Compress the full KV cache, store compressed, decompress before attention
        if compress_fn is not None:
            past = compress_fn(past)

        # Convert compressed KV to DynamicCache for model.forward()
        cache = to_dynamic_cache(past)

        # Forward with decompressed KV cache
        with torch.no_grad():
            outputs = model(
                input_ids=next_token,
                past_key_values=cache,
                use_cache=True,
            )
            logits = outputs.logits[:, -1, :]
            past = extract_tuple(outputs.past_key_values)

        # Sample next token
        if temperature > 0:
            next_logits = logits / temperature
            next_token = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
        else:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

        tok = next_token.item()
        generated.append(tok)
        if tok == tokenizer.eos_token_id:
            break

    return generated


# ============================================================
# Baseline generation (no compression)
# ============================================================

def generate_baseline(model, tokenizer, prompt, max_new_tokens=128, temperature=0.0):
    """Standard generation without compression."""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        # Return only generated tokens (exclude prompt)
        return out[0][inputs["input_ids"].shape[1]:].tolist()


# ============================================================
# Quality metrics
# ============================================================

def compute_repetition_rate(tokens):
    """Fraction of tokens that repeat a recent trigram."""
    if len(tokens) < 3:
        return 0.0
    repeats = 0
    for i in range(3, len(tokens)):
        if tokens[i] == tokens[i-1] == tokens[i-2]:
            repeats += 1
    return repeats / max(len(tokens) - 2, 1)


def compute_topic_preservation(text, keywords):
    """Fraction of topic keywords found in generated text."""
    if not keywords:
        return 1.0
    text_lower = text.lower()
    found = sum(1 for kw in keywords if kw in text_lower)
    return found / len(keywords)


def compute_token_match(gen_tokens, baseline_tokens):
    """Token-by-token match rate against baseline."""
    if not baseline_tokens:
        return 1.0
    matches = sum(1 for a, b in zip(gen_tokens, baseline_tokens) if a == b)
    return matches / max(len(gen_tokens), len(baseline_tokens))


# ============================================================
# Main
# ============================================================

def main():
    print(f"Loading {MODEL} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32 if DEVICE == "cpu" else torch.float16
    )
    if DEVICE == "cuda":
        model = model.to(DEVICE)
    model.eval()
    print("Model loaded.")

    # ---- Baseline ----
    print("\n=== Baseline (no compression) ===")
    baselines = {}
    for i, prompt in enumerate(TEST_PROMPTS):
        tokens = generate_baseline(model, tokenizer, prompt, MAX_NEW_TOKENS, TEMPERATURE)
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        bt = compute_topic_preservation(text, TOPIC_KEYWORDS.get(i, []))
        br = compute_repetition_rate(tokens)
        baselines[i] = {"tokens": tokens, "text": text,
                        "topic": bt, "repetition": br}
        print(f"  Prompt {i}: {len(tokens)} tokens | {text[:80]}")

    # ---- Conditions ----
    conditions = {
        "INT8 (group=4)": {"bits": 8, "q": 0.999},
        "INT4 (group=4)": {"bits": 4, "q": 0.97},
    }

    results = {}

    for cond_name, cond_cfg in conditions.items():
        print(f"\n{'='*60}")
        print(f"Condition: {cond_name}")
        print(f"{'='*60}")

        cond_results = {"prompts": {}, "summary": {}}

        compress_fn = (lambda bits=cond_cfg["bits"], q=cond_cfg["q"]: (
            lambda past: tuple(
                compress_layer_kv(k, v, bits=bits, q=q) for k, v in past
            )
        ))()

        # --- Per-prompt: run compression twice (self-consistency) ---
        for i, prompt in enumerate(TEST_PROMPTS):
            t0 = time.time()
            run_a = generate_inplace(
                model, tokenizer, prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                compress_fn=compress_fn,
                temperature=TEMPERATURE,
            )
            run_b = generate_inplace(
                model, tokenizer, prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                compress_fn=compress_fn,
                temperature=TEMPERATURE,
            )
            elapsed = time.time() - t0

            text_a = tokenizer.decode(run_a, skip_special_tokens=True)
            text_b = tokenizer.decode(run_b, skip_special_tokens=True)
            baseline_toks = baselines[i]["tokens"]

            # Metrics
            self_match = compute_token_match(run_a, run_b)
            baseline_match = compute_token_match(run_a, baseline_toks)
            repetition = compute_repetition_rate(run_a)
            topic_ok = compute_topic_preservation(text_a, TOPIC_KEYWORDS.get(i, []))
            baseline_topic_ok = compute_topic_preservation(baselines[i]["text"], TOPIC_KEYWORDS.get(i, []))

            cond_results["prompts"][f"prompt_{i}"] = {
                "tokens_run_a": run_a,
                "tokens_run_b": run_b,
                "text": text_a,
                "text_run_b": text_b,
                "num_tokens": len(run_a),
                "self_consistency": self_match,
                "baseline_match": baseline_match,
                "repetition_rate": repetition,
                "topic_preservation": topic_ok,
                "baseline_topic": baseline_topic_ok,
                "baseline_text": baselines[i]["text"][:120],
                "elapsed_sec": round(elapsed, 2),
            }

            print(f"  Prompt {i}: {len(run_a)}tok | "
                  f"self={self_match:.0%} bl={baseline_match:.0%} "
                  f"topic={topic_ok:.0%} rpt={repetition:.1%} | {text_a[:60]}...")

        # Summary
        p = cond_results["prompts"]
        cond_results["summary"] = {
            "avg_self_consistency": sum(x["self_consistency"] for x in p.values()) / len(p),
            "avg_baseline_match": sum(x["baseline_match"] for x in p.values()) / len(p),
            "avg_repetition": sum(x["repetition_rate"] for x in p.values()) / len(p),
            "avg_topic_preservation": sum(x["topic_preservation"] for x in p.values()) / len(p),
            "baseline_topic_preservation": sum(x["baseline_topic"] for x in p.values()) / len(p),
            "avg_tokens": sum(x["num_tokens"] for x in p.values()) / len(p),
        }
        results[cond_name] = cond_results

    # ============================================================
    # Print summary
    # ============================================================
    print(f"\n{'='*70}")
    print("SUMMARY: Per-Decode-Step In-Place KV Compression")
    print(f"{'='*70}")
    hdr = f"{'Condition':<18} {'Self Cons':>10} {'Bl Match':>10} {'Topic':>8} {'Repetition':>11} {'Avg Tok':>8}"
    print(hdr)
    print("-" * 70)
    bt = sum(len(v["tokens"]) for v in baselines.values()) / len(baselines)
    btopic = sum(x["topic"] for x in baselines.values()) / len(baselines)
    brep = sum(x["repetition"] for x in baselines.values()) / len(baselines)
    print(f"{'Baseline':<18} {'100.0%':>10} {'100.0%':>10} "
          f"{btopic:>7.0%} {brep:>10.1%} {bt:>7.1f}")
    for cond_name, c in results.items():
        s = c["summary"]
        print(f"{cond_name:<18} {s['avg_self_consistency']:>9.1%} "
              f"{s['avg_baseline_match']:>9.1%} {s['avg_topic_preservation']:>7.0%} "
              f"{s['avg_repetition']:>10.1%} {s['avg_tokens']:>7.1f}")

    # ============================================================
    # Save report
    # ============================================================
    report = {
        "metadata": {
            "model": MODEL,
            "device": DEVICE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "num_prompts": len(TEST_PROMPTS),
            "group_size": 4,
            "quantization": "per-group asymmetric with quantile clipping",
            "compression": "in-place per-decode-step (compress KV, store compressed, decompress before attention)",
        },
        "baseline": {
            "prompts": {
                f"prompt_{i}": {
                    "num_tokens": len(v["tokens"]),
                    "text_preview": v["text"][:120],
                }
                for i, v in baselines.items()
            }
        },
    }
    for cond_name, c in results.items():
        report[cond_name] = {
            "summary": c["summary"],
            "prompts": {
                pid: {
                    "num_tokens": pdata["num_tokens"],
                    "self_consistency": pdata["self_consistency"],
                    "baseline_match": pdata["baseline_match"],
                    "repetition_rate": pdata["repetition_rate"],
                    "topic_preservation": pdata["topic_preservation"],
                    "text_preview": pdata["text"][:120],
                    "baseline_preview": pdata["baseline_text"][:120],
                    "elapsed_sec": pdata["elapsed_sec"],
                }
                for pid, pdata in c["prompts"].items()
            },
        }

    report_path = os.path.join(RESULTS_DIR, "report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
