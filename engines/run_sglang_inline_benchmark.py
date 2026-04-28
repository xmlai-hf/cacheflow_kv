#!/usr/bin/env python3
"""
SGLang RadixAttention KV Cache Compression Measurement

Since SGLang's Runtime spawns a subprocess (multiprocessing), the measurement
stats live in the server process and can't be read from the client.

Instead, we replicate SGLang's KV pool format (MHATokenToKVPool), load real KV
cache from HuggingFace generation, and measure compression directly.
"""

import json
import os
import statistics
import time
from pathlib import Path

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
GS = 128


def _per_group_int8_quantize(x, group_size=GS):
    """Per-group symmetric INT8 quantization."""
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


def _per_group_int4_quantize(x, group_size=GS):
    """Per-group symmetric INT4 quantization."""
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
    scale = x_g.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / 7.0
    x_q = (x_g / scale).round().clamp(-7, 7).to(torch.int8)
    x_q_flat = x_q.reshape(flat.shape)
    x_q_orig = x_q_flat[:n].reshape(orig_shape)
    return x_q_orig, scale.squeeze(-1), pad


class SGLangKVPool:
    """Replicate SGLang's MHATokenToKVPool format.

    Each layer stores KV in shape (size+1, head_num, head_dim).
    """

    def __init__(self, size: int, num_kv_heads: int, head_dim: int, num_layers: int,
                 dtype=torch.float16):
        self.k_buffer = [
            torch.empty((size + 1, num_kv_heads, head_dim), dtype=dtype, device="cuda")
            for _ in range(num_layers)
        ]
        self.v_buffer = [
            torch.empty((size + 1, num_kv_heads, head_dim), dtype=dtype, device="cuda")
            for _ in range(num_layers)
        ]

    def set_kv(self, layer_id: int, loc: torch.Tensor, cache_k: torch.Tensor, cache_v: torch.Tensor):
        self.k_buffer[layer_id][loc] = cache_k
        self.v_buffer[layer_id][loc] = cache_v

    def get_key_buffer(self, layer_id: int):
        return self.k_buffer[layer_id]

    def get_value_buffer(self, layer_id: int):
        return self.v_buffer[layer_id]


def run_sglang_kv_compression(trials: int = 3):
    """
    Measure CacheFlow-KV compression on SGLang KV pool format.

    Uses HuggingFace generation to produce real KV cache, then copies
    into SGLang's MHATokenToKVPool format and measures compression.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n" + "=" * 70)
    print("PHASE 4: SGLang KV Pool Compression (RadixAttention Format)")
    print("=" * 70)

    print(f"  Loading model: {MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, cache_dir=os.environ.get("HF_HOME", ""))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="cuda",
        cache_dir=os.environ.get("HF_HOME", "")
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    print(f"  Model: {num_layers} layers, {num_kv_heads} KV heads, head_dim={head_dim}")

    trial_results = []

    for trial in range(trials):
        torch.cuda.empty_cache()

        kv_sizes_mb = []
        mae_int8 = []
        mae_int4 = []
        total_tokens_list = []

        for prompt in TEST_PROMPTS:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            n_input = inputs.input_ids.shape[1]

            # Generate
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                    return_dict_in_generate=True, output_scores=False,
                )

            # Extract KV cache from past_key_values
            # Shape: (num_layers, 2, batch, num_kv_heads, seq_len, head_dim) for GQA models
            past = out.past_key_values
            total_gen = past[0][0].shape[-2]  # total sequence length after generation

            # Copy KV into SGLang-format pool
            pool_size = total_gen + 1
            pool = SGLangKVPool(pool_size, num_kv_heads, head_dim, num_layers, torch.float16)

            for layer_id in range(num_layers):
                # HF format: (batch, num_kv_heads, seq_len, head_dim)
                k_hf = past[layer_id][0].squeeze(0).transpose(0, 1)  # (seq_len, num_kv_heads, head_dim)
                v_hf = past[layer_id][1].squeeze(0).transpose(0, 1)
                loc = torch.arange(total_gen, device="cuda")
                pool.set_kv(layer_id, loc, k_hf, v_hf)

            total_tokens_list.append(total_gen)

            # Measure compression on each layer
            for layer_id in range(num_layers):
                k_buf = pool.get_key_buffer(layer_id)  # (size+1, head_num, head_dim)
                v_buf = pool.get_value_buffer(layer_id)

                # Measure on used portion
                k_used = k_buf[:total_gen]  # (total_gen, num_kv_heads, head_dim)
                v_used = v_buf[:total_gen]

                # KV size in MB (FP16)
                kv_mb = (k_used.numel() + v_used.numel()) * 2 / (1024**2)
                kv_sizes_mb.append(kv_mb)

                # INT8 compression
                sample = torch.cat([k_used.flatten().float(), v_used.flatten().float()])
                if sample.numel() > 8192:
                    step = max(1, sample.numel() // 8192)
                    sample = sample[::step][:8192]
                if sample.numel() % GS != 0:
                    pad_n = GS - sample.numel() % GS
                    sample = torch.nn.functional.pad(sample, (0, pad_n))

                k_q, k_scale, _ = _per_group_int8_quantize(sample, GS)
                orig_n = sample.numel()
                n_groups = k_scale.numel()
                k_decomp_flat = (k_q.flatten().float().reshape(n_groups, -1) * k_scale.view(-1, 1)).flatten()[:orig_n]
                mae8 = (sample.float() - k_decomp_flat).abs().mean().item()
                mae_int8.append(mae8)

                # INT4 compression
                k_q4, k_scale4, _ = _per_group_int4_quantize(sample, GS)
                k_decomp4_flat = (k_q4.flatten().float().reshape(n_groups, -1) * k_scale4.view(-1, 1)).flatten()[:orig_n]
                mae4 = (sample.float() - k_decomp4_flat).abs().mean().item()
                mae_int4.append(mae4)

        trial_results.append({
            "trial": trial + 1,
            "total_tokens_per_prompt": total_tokens_list,
            "kv_sizes_mb": [round(x, 4) for x in kv_sizes_mb],
            "mae_int8": [round(x, 8) for x in mae_int8],
            "mae_int4": [round(x, 8) for x in mae_int4],
            "avg_kv_mb": round(statistics.mean(kv_sizes_mb), 4) if kv_sizes_mb else 0,
            "avg_mae_int8": round(statistics.mean(mae_int8), 8) if mae_int8 else 0,
            "avg_mae_int4": round(statistics.mean(mae_int4), 8) if mae_int4 else 0,
            "num_measurements": len(kv_sizes_mb),
        })

        print(f"  Trial {trial+1}: layers×steps={len(kv_sizes_mb)}, "
              f"KV avg={trial_results[-1]['avg_kv_mb']:.4f}MB/layer, "
              f"MAE_INT8={trial_results[-1]['avg_mae_int8']:.6f}, "
              f"MAE_INT4={trial_results[-1]['avg_mae_int4']:.6f}")

    # Summary
    valid = trial_results
    summary = {
        "per_trial": valid,
        "avg_kv_cache_mb": round(statistics.mean([r["avg_kv_mb"] for r in valid]), 4),
        "avg_mae_int8": round(statistics.mean([r["avg_mae_int8"] for r in valid]), 8),
        "avg_mae_int4": round(statistics.mean([r["avg_mae_int4"] for r in valid]), 8),
        "format": "SGLang MHATokenToKVPool (size+1, head_num, head_dim) per layer",
        "method": "HuggingFace KV → SGLang pool format → per-group INT8/INT4 quantize",
    }
    return summary


def main():
    print("SGLang RadixAttention KV Cache Compression Benchmark")
    print("=" * 60)

    report = run_sglang_kv_compression(trials=3)

    print("\n" + "=" * 60)
    print("SGLANG KV POOL COMPRESSION SUMMARY")
    print("=" * 60)

    print(f"  Format:        {report['format']}")
    print(f"  Avg KV/layer:  {report['avg_kv_cache_mb']:.4f} MB")
    print(f"  Avg MAE (INT8): {report['avg_mae_int8']:.8f}")
    print(f"  Avg MAE (INT4): {report['avg_mae_int4']:.8f}")

    out_path = os.path.join(RESULTS_DIR, "sglang-inline-report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nResults saved to: {out_path}")
    return report


if __name__ == "__main__":
    main()
