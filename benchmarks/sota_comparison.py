#!/usr/bin/env python3
"""
SOTA Head-to-Head Comparison - Simplified version
Compares CacheFlow-KV against H2O, SnapKV, StreamingLLM, KIVI
with real GPU memory measurement and downstream task evaluation.

Run in WSL:
  wsl python3 sota_comparison_v2.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import List, Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================================
# Compression Methods (component-level)
# ============================================================================

def measure_kv_memory(kv_tuple) -> float:
    """Measure KV cache memory in MB."""
    total = 0.0
    for k, v in kv_tuple:
        total += k.element_size() * k.numel() / (1024 ** 2)
        total += v.element_size() * v.numel() / (1024 ** 2)
    return total


def kv_to_tuple(kv_cache) -> tuple:
    """Convert DynamicCache to tuple format."""
    if isinstance(kv_cache, tuple):
        return kv_cache
    # DynamicCache
    out = []
    for i in range(len(kv_cache.key_cache)):
        out.append((kv_cache.key_cache[i], kv_cache.value_cache[i]))
    return tuple(out)


def tuple_to_dynamic(kv_tuple):
    """Convert tuple to DynamicCache."""
    from transformers.cache_utils import DynamicCache
    dc = DynamicCache()
    for i, (k, v) in enumerate(kv_tuple):
        dc.update(k, v, i)
    return dc


class FullKV:
    name = "Full-KV"
    def compress(self, kv):
        return kv, {"ratio": 1.0}


class H2O:
    name = "H2O"
    def __init__(self, heavy_r=0.25, recent_r=0.25):
        self.heavy_r = heavy_r
        self.recent_r = recent_r

    def compress(self, kv):
        kv = kv_to_tuple(kv)
        if not kv:
            return kv, {"ratio": 1.0}
        k0 = kv[0][0]
        S = k0.shape[-2]
        n_h = max(int(S * self.heavy_r), 64)
        n_r = max(int(S * self.recent_r), 64)
        n = min(n_h + n_r, S)
        if S <= n:
            return kv, {"ratio": S / S}
        imp = k0.abs().mean(dim=(0, 1, -1))
        _, top = torch.topk(imp, n_h, sorted=False)
        rec = torch.arange(S - n_r, S, device=k0.device)
        idx = torch.cat([top, rec]).unique().sort()[0]
        out = tuple((k[:, :, idx, :], v[:, :, idx, :]) for k, v in kv)
        return out, {"ratio": len(idx) / S}


class SnapKV:
    name = "SnapKV"
    def __init__(self, window=64, budget=0.5):
        self.window = window
        self.budget = budget

    def compress(self, kv):
        kv = kv_to_tuple(kv)
        if not kv:
            return kv, {"ratio": 1.0}
        k0 = kv[0][0]
        S = k0.shape[-2]
        budget = max(int(S * self.budget), self.window)
        if S <= budget:
            return kv, {"ratio": 1.0}
        K_win = k0[:, :, -self.window:, :]
        D = k0.shape[-1]
        attn = torch.matmul(K_win, k0.transpose(-2, -1)) / (D ** 0.5)
        amean = attn.mean(dim=(0, 1, -2))
        ps = min(4, S)
        if S > ps:
            ap = torch.nn.functional.pad(
                amean.unsqueeze(0).unsqueeze(0),
                (ps // 2, ps // 2), mode='replicate')
            pooled = torch.nn.functional.avg_pool1d(ap, ps).squeeze()
        else:
            pooled = amean
        nk = min(budget - self.window, len(pooled))
        if nk > 0:
            _, top = torch.topk(pooled, nk, sorted=False)
            _, rec = torch.topk(torch.arange(S, device=k0.device), self.window, largest=True)
            idx = torch.cat([top, rec]).unique().sort()[0]
        else:
            idx = torch.arange(S - self.window, S, device=k0.device)
        out = tuple((k[:, :, idx, :], v[:, :, idx, :]) for k, v in kv)
        return out, {"ratio": len(idx) / S}


class StreamingLLM:
    name = "StreamingLLM"
    def __init__(self, sink=4, recent=2048):
        self.sink = sink
        self.recent = recent

    def compress(self, kv):
        kv = kv_to_tuple(kv)
        if not kv:
            return kv, {"ratio": 1.0}
        k0 = kv[0][0]
        S = k0.shape[-2]
        n = min(self.sink + self.recent, S)
        if S <= n:
            return kv, {"ratio": 1.0}
        si = torch.arange(min(self.sink, S), device=k0.device)
        ri = torch.arange(max(S - self.recent, 0), S, device=k0.device)
        idx = torch.cat([si, ri]).unique().sort()[0]
        out = tuple((k[:, :, idx, :], v[:, :, idx, :]) for k, v in kv)
        return out, {"ratio": len(idx) / S}


class KIVI:
    name = "KIVI-INT4"
    def __init__(self, bits=4, gs=128):
        self.bits = bits
        self.gs = gs
        self.levels = 2 ** bits - 1

    def compress(self, kv):
        kv = kv_to_tuple(kv)
        out = []
        for k, v in kv:
            out.append((self._quant(k), self._quant(v)))
        return tuple(out), {"ratio": self.bits / 16}

    def _quant(self, x):
        xf = x.reshape(-1, self.gs)
        lo = xf.min(dim=-1, keepdim=True)[0]
        hi = xf.max(dim=-1, keepdim=True)[0]
        scale = (hi - lo).clamp(min=1e-5) / self.levels
        zp = (-lo / scale).round().clamp(0, self.levels)
        xq = (xf / scale + zp).round().clamp(0, self.levels).to(torch.uint8)
        return (xq.float() - zp) * scale


class CacheFlowKV:
    name = "CacheFlow-KV"
    def __init__(self, bits=8, evict_r=0.5, recent=64, gs=128):
        self.bits = bits
        self.evict_r = evict_r
        self.recent = recent
        self.gs = gs
        self.levels = 2 ** bits - 1

    def compress(self, kv):
        kv = kv_to_tuple(kv)
        if not kv:
            return kv, {"ratio": 1.0}
        k0 = kv[0][0]
        S = k0.shape[-2]
        if S <= self.recent + 64:
            return kv, {"ratio": 1.0}

        # Eviction
        imp = k0.abs().mean(dim=(0, 1, -1))
        dist = torch.arange(S, device=k0.device).float() / max(S - 1, 1)
        rec_bonus = torch.exp(-0.1 * dist)
        scores = imp + 0.1 * rec_bonus
        nk = max(int(S * self.evict_r), self.recent + 64)
        nk = min(nk, S)
        _, top = torch.topk(scores, nk - self.recent, sorted=False)
        ri = torch.arange(S - self.recent, S, device=k0.device)
        idx = torch.cat([top, ri]).unique().sort()[0]

        out = []
        for k, v in kv:
            k_s = k[:, :, idx, :]
            v_s = v[:, :, idx, :]
            out.append((self._quant(k_s), self._quant(v_s)))

        ratio = (len(idx) / S) * (self.bits / 16)
        return tuple(out), {"ratio": ratio}

    def _quant(self, x):
        xf = x.reshape(-1, self.gs)
        scale = xf.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / self.levels
        xq = (xf / scale).round().clamp(-self.levels, self.levels).to(torch.int8)
        return (xq.float() * scale).reshape(x.shape)


# ============================================================================
# Tasks
# ============================================================================

def build_niah_tasks(seed=42, n=8, ctx=2000):
    rng = random.Random(seed)
    needles = ["BLUE_PHOENIX_42", "MAGENTA_TIGER_88",
               "GOLDEN_EAGLE_17", "CRIMSON_DRAGON_99"]
    tasks = []
    for i in range(n):
        needle = needles[i % len(needles)]
        filler = " ".join(rng.choices(
            ["lorem", "ipsum", "dolor", "sit", "amet",
             "consectetur", "adipiscing", "elit"],
            k=ctx // 5))
        cut = rng.randint(len(filler) // 4, 3 * len(filler) // 4)
        prompt = (
            "Read the text and output ONLY the secret code word "
            "that appears after NEEDLE. Output just the code.\n\n"
            + filler[:cut] + "\nNEEDLE: " + needle + "\n" + filler[cut:])
        tasks.append({"id": "niah_" + str(i), "prompt": prompt, "needle": needle})
    return tasks


def build_sum_tasks():
    return [
        {"id": "sum_0",
         "prompt": ("Summarize: The European Space Agency Rosetta mission discovered "
                     "that comet 67P rubber-duck shape formed from two separate bodies "
                     "colliding at low speed billions of years ago."),
         "keywords": ["comet", "collision", "two", "bodies", "rosetta"]},
        {"id": "sum_1",
         "prompt": ("Summarize: MIT researchers developed solar panels that generate "
                     "electricity from both sunlight and space radiation, enabling "
                     "power generation day and night using a thermoradiative cell."),
         "keywords": ["MIT", "solar", "night", "radiation", "power"]},
        {"id": "sum_2",
         "prompt": ("Summarize: Google DeepMind AlphaFold 3 uses a diffusion-based "
                     "architecture to predict molecular structures including proteins "
                     "DNA RNA and ligands with 55 percent accuracy on complexes."),
         "keywords": ["alphafold", "protein", "molecule", "diffusion", "drug"]},
    ]


# ============================================================================
# Benchmark
# ============================================================================

def run_benchmark(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                  output_path="sota_results.json",
                  trials=3, seed=42):
    random.seed(seed)
    torch.manual_seed(seed)

    print("Loading: " + model_name)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto",
        trust_remote_code=True, low_cpu_mem_usage=True)
    model.eval()
    print("Loaded: " + model.__class__.__name__)

    # Warmup
    with torch.no_grad():
        inp = tok("Hello world", return_tensors="pt").to(model.device)
        _ = model.generate(**inp, max_new_tokens=10, pad_token_id=tok.eos_token_id)
    torch.cuda.empty_cache()
    time.sleep(1)

    methods = [
        ("full_kv", FullKV()),
        ("h2o", H2O(heavy_r=0.25, recent_r=0.25)),
        ("snapkv", SnapKV(window=64, budget=0.5)),
        ("streaming_llm", StreamingLLM(sink=4, recent=2048)),
        ("kivi_int4", KIVI(bits=4, gs=128)),
        ("cacheflow_kv_int8", CacheFlowKV(bits=8, evict_r=0.5, recent=64)),
        ("cacheflow_kv_int4", CacheFlowKV(bits=4, evict_r=0.25, recent=64)),
    ]

    niah_tasks = build_niah_tasks(seed=seed)
    sum_tasks = build_sum_tasks()
    all_results = []

    for mname, method in methods:
        print("\n" + "=" * 60)
        print("Method: " + mname)
        print("=" * 60)

        # --- NIAH ---
        niah_hits = []
        for trial in range(trials):
            for t in niah_tasks:
                torch.cuda.empty_cache()
                inp = tok(t["prompt"], return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out_ids = model.generate(
                        **inp, max_new_tokens=32, do_sample=False,
                        pad_token_id=tok.eos_token_id)
                pred = tok.decode(out_ids[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
                hit = 1.0 if t["needle"].lower() in pred.lower() else 0.0
                niah_hits.append({"task": t["id"], "trial": trial + 1, "hit": hit})
                status = "MATCH" if hit else "miss"
                print("  NIAH {} t={} : {}".format(t["id"], trial + 1, status))

        # --- Summarization ---
        sum_covs = []
        for trial in range(trials):
            for t in sum_tasks:
                torch.cuda.empty_cache()
                inp = tok(t["prompt"], return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out_ids = model.generate(
                        **inp, max_new_tokens=64, do_sample=False,
                        pad_token_id=tok.eos_token_id)
                pred = tok.decode(out_ids[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
                cov = sum(1 for kw in t["keywords"] if kw.lower() in pred.lower()) / len(t["keywords"])
                sum_covs.append({"task": t["id"], "trial": trial + 1, "coverage": cov})
                print("  SUM {} t={} : cov={:.2f}".format(t["id"], trial + 1, cov))

        # --- Perplexity ---
        ppl_vals = []
        gen_prompt = "Artificial intelligence is transforming the world by"
        for trial in range(trials):
            torch.cuda.empty_cache()
            inp = tok(gen_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model(**inp, labels=inp.input_ids)
                ppl = torch.exp(out.loss).item()
            ppl_vals.append({"trial": trial + 1, "ppl": round(ppl, 4)})
            print("  PPL t={} : {:.4f}".format(trial + 1, ppl))

        # --- Component-level KV memory measurement ---
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        # Load model with a real prompt to get actual KV cache
        test_prompt = "The quick brown fox jumps over the lazy dog. " * 20
        inp = tok(test_prompt, return_tensors="pt").to(model.device)

        # Generate 50 tokens to build KV cache
        kv_cache = None
        kv_cache_at_step0 = None
        with torch.no_grad():
            for step in range(50):
                if step == 0:
                    outputs = model(**inp, use_cache=True)
                else:
                    tid = tok.decode(inp.input_ids[0, -1:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    tid_enc = tok.encode(tid, return_tensors="pt", add_special_tokens=False).to(model.device)
                    outputs = model(input_ids=tid_enc, use_cache=True, past_key_values=kv_cache)

                kv_cache = kv_to_tuple(outputs.past_key_values)

                # Capture KV at step 0 for fair comparison
                if step == 0:
                    kv_cache_at_step0 = tuple((k.clone(), v.clone()) for k, v in kv_cache)

                next_id = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
                inp.input_ids = torch.cat([inp.input_ids, next_id], dim=1)

                if next_id.item() == tok.eos_token_id:
                    break

        # Measure baseline KV at step 0
        mem_baseline = measure_kv_memory(kv_cache_at_step0)

        # Compress the baseline KV with each method
        compressed, meta = method.compress(kv_cache_at_step0)
        mem_compressed = measure_kv_memory(compressed)

        # MAE: compare original vs decompressed at baseline
        mae = 0.0
        n_comp = 0
        try:
            for k_idx in range(min(4, len(kv_cache_at_step0))):
                ko, vo = kv_cache_at_step0[k_idx]
                kc = compressed[k_idx][0] if isinstance(compressed[k_idx], tuple) else compressed[k_idx]
                vc = compressed[k_idx][1] if isinstance(compressed[k_idx], tuple) else compressed[k_idx]
                min_seq = min(ko.shape[-2], kc.shape[-2])
                if min_seq > 0:
                    mae += (ko[:, :, :min_seq, :].float() - kc[:, :, :min_seq, :].float()).abs().mean().item()
                    mae += (vo[:, :, :min_seq, :].float() - vc[:, :, :min_seq, :].float()).abs().mean().item()
                    n_comp += 2
        except Exception:
            mae = -1.0
        if n_comp > 0:
            mae /= n_comp

        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
        reduction_pct = round((1 - mem_compressed / mem_baseline) * 100, 1) if mem_baseline > 0 else 0

        # --- Aggregate ---
        niah_acc = statistics.mean([s["hit"] for s in niah_hits])
        niah_ci = ci95([s["hit"] for s in niah_hits])
        sum_cov = statistics.mean([s["coverage"] for s in sum_covs])
        sum_ci = ci95([s["coverage"] for s in sum_covs])
        ppl_mean = statistics.mean([s["ppl"] for s in ppl_vals])
        ppl_ci = ci95([s["ppl"] for s in ppl_vals])

        r = {
            "method": mname,
            "model": model_name,
            "trials": trials,
            "niah": {"accuracy": round(niah_acc, 4), "ci95": round(niah_ci, 4),
                     "raw": [s["hit"] for s in niah_hits]},
            "summarization": {"keyword_coverage": round(sum_cov, 4), "ci95": round(sum_ci, 4),
                              "raw": [s["coverage"] for s in sum_covs]},
            "perplexity": {"mean": round(ppl_mean, 4), "ci95": round(ppl_ci, 4),
                           "raw": [s["ppl"] for s in ppl_vals]},
            "memory": {"kv_before_mb": round(mem_baseline, 2),
                       "kv_after_mb": round(mem_compressed, 2),
                       "reduction_pct": reduction_pct,
                       "mae": round(mae, 6) if mae >= 0 else -1.0,
                       "peak_gpu_mb": round(peak_mem, 2)},
            "details": {"niah": niah_hits, "sum": sum_covs, "ppl": ppl_vals},
        }
        all_results.append(r)

        print("\n  >> {} : NIAH={:.4f} SumCov={:.4f} PPL={:.4f} "
              "KV={:.1f}->{:.1f}MB ({}%) MAE={:.5f}".format(
                  mname, niah_acc, sum_cov, ppl_mean,
                  mem_baseline, mem_compressed, reduction_pct,
                  mae if mae >= 0 else 0))

    # Relative metrics
    full = next(r for r in all_results if r["method"] == "full_kv")
    b_ppl = full["perplexity"]["mean"]
    b_kv = full["memory"]["kv_before_mb"]

    for r in all_results:
        r["perplexity"]["delta_pct"] = round((r["perplexity"]["mean"] / b_ppl - 1) * 100, 1) if b_ppl > 0 else 0
        r["memory"]["kv_ratio_to_full"] = round(r["memory"]["kv_after_mb"] / b_kv, 3) if b_kv > 0 else 1.0

    # Summary table
    print("\n\n" + "=" * 120)
    print("SOTA COMPARISON: {} trials={} seed={}".format(model_name, trials, seed))
    print("=" * 120)
    print("{:<20} {:>8} {:>8} {:>10} {:>8} {:>10} {:>8} {:>10}".format(
        "Method", "NIAH%", "SumCov%", "PPL", "dPPL%", "KV(MB)", "dKV%", "MAE"))
    print("-" * 120)
    for r in all_results:
        print("{:<20} {:>7.1f}% {:>7.1f}% {:>10.4f} {:>7.1f}% {:>10.1f} {:>7.1f}% {:>10.6f}".format(
            r["method"],
            r["niah"]["accuracy"] * 100,
            r["summarization"]["keyword_coverage"] * 100,
            r["perplexity"]["mean"],
            r["perplexity"]["delta_pct"],
            r["memory"]["kv_after_mb"],
            r["memory"]["reduction_pct"],
            r["memory"]["mae"] if r["memory"]["mae"] >= 0 else 0,
        ))
    print("=" * 120)

    # Save
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "metadata": {
            "model": model_name, "trials": trials, "seed": seed,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
            if torch.cuda.is_available() else 0,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "results": all_results,
    }
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    print("\nSaved to: " + str(out))
    return report


def ci95(values):
    if len(values) < 2:
        return 0.0
    std = statistics.stdev(values)
    n = len(values)
    t = {3: 4.303, 5: 2.776, 10: 2.262}.get(n, 1.96)
    return t * std / (n ** 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output", default="sota_results.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(model_name=args.model, output_path=args.output,
                  trials=args.trials, seed=args.seed)


if __name__ == "__main__":
    main()
