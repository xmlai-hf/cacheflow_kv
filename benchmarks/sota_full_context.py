#!/usr/bin/env python3
"""
SOTA Head-to-Head Comparison at Full-Capacity Context (4K tokens).

Unlike the generation-based sota_comparison.py (limited to ~160 tokens by
TinyLlama-1.1B's 512-token context), this script uses synthetic KV caches
at Llama-3.1-8B dimensions (32 layers, 32 heads, 4K seq, 128 head_dim, FP16)
to measure all methods under identical full-capacity conditions.

All methods operate on the SAME seed-deterministic KV cache.

Usage in WSL:
    wsl python sota_full_context.py --trials 3 --seed 42
"""

import argparse
import json
import statistics
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Tuple

import torch


# ============================================================================
# Synthetic KV cache generation (Llama-3.1-8B dimensions)
# ============================================================================

NUM_LAYERS = 32
NUM_HEADS = 32
HEAD_DIM = 128
SEQ_LEN = 4096
BATCH_SIZE = 1
DTYPE = torch.float16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_kv_cache(seed: int = 42) -> Tuple:
    """Generate a deterministic synthetic KV cache at Llama-3.1-8B dimensions.

    Returns tuple of (K, V) per layer, each [B, H, S, D].
    """
    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(seed)
    kv = []
    for _ in range(NUM_LAYERS):
        k = torch.randn(BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM,
                        dtype=DTYPE, device=DEVICE, generator=rng)
        v = torch.randn(BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM,
                        dtype=DTYPE, device=DEVICE, generator=rng)
        kv.append((k, v))
    return tuple(kv)


def measure_kv_mb(kv: Tuple) -> float:
    """Total KV cache size in MB."""
    total = 0.0
    for k, v in kv:
        total += k.element_size() * k.numel() / (1024 ** 2)
        total += v.element_size() * v.numel() / (1024 ** 2)
    return total


def compute_mae(orig: Tuple, compressed: Tuple, indices=None) -> float:
    """Mean absolute error across all layers on retained tokens.

    For eviction methods, positional comparison (no indices) overestimates
    error because retained tokens are compacted to positions 0..N-1.
    With indices, matches each retained position to its original location.
    For quantization-only methods, compare the full tensor.
    Runs on CPU to avoid GPU OOM.
    """
    err_sum = 0.0
    n = 0
    for (ko, vo), (kc, vc) in zip(orig, compressed):
        kc_cpu = kc.cpu()
        vc_cpu = vc.cpu()
        if indices is not None:
            ko_sel = ko[:, :, indices, :].cpu()
            vo_sel = vo[:, :, indices, :].cpu()
        else:
            ko_sel = ko[:, :, :kc.shape[-2], :].cpu()
            vo_sel = vo[:, :, :vc.shape[-2], :].cpu()
        err_sum += (ko_sel.float() - kc_cpu.float()).abs().mean().item()
        err_sum += (vo_sel.float() - vc_cpu.float()).abs().mean().item()
        n += 2
    return err_sum / n if n > 0 else 0.0


# ============================================================================
# Compression Methods
# ============================================================================

class FullKV:
    name = "Full-KV"

    def compress(self, kv):
        S = kv[0][0].shape[-2]
        return kv, {"ratio": 1.0, "indices": list(range(S))}


class H2O:
    name = "H2O"

    def __init__(self, heavy_r=0.25, recent_r=0.25):
        self.heavy_r = heavy_r
        self.recent_r = recent_r

    def compress(self, kv):
        k0 = kv[0][0]
        S = k0.shape[-2]
        n_h = max(int(S * self.heavy_r), 64)
        n_r = max(int(S * self.recent_r), 64)
        n = min(n_h + n_r, S)
        if S <= n:
            return kv, {"ratio": 1.0, "indices": list(range(S))}
        imp = k0.abs().mean(dim=(0, 1, -1))
        _, top = torch.topk(imp, n_h, sorted=False)
        rec = torch.arange(S - n_r, S, device=k0.device)
        idx = torch.cat([top, rec]).unique().sort()[0]
        out = tuple((k[:, :, idx, :], v[:, :, idx, :]) for k, v in kv)
        return out, {"ratio": len(idx) / S, "indices": idx.cpu().numpy().tolist()}


class SnapKV:
    name = "SnapKV"

    def __init__(self, window=64, budget=0.5):
        self.window = window
        self.budget = budget

    def compress(self, kv):
        k0 = kv[0][0]
        S = k0.shape[-2]
        budget = max(int(S * self.budget), self.window)
        if S <= budget:
            return kv, {"ratio": 1.0, "indices": list(range(S))}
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
        return out, {"ratio": len(idx) / S, "indices": idx.cpu().numpy().tolist()}


class StreamingLLM:
    name = "StreamingLLM"

    def __init__(self, sink=4, recent=2048):
        self.sink = sink
        self.recent = recent

    def compress(self, kv):
        k0 = kv[0][0]
        S = k0.shape[-2]
        n = min(self.sink + self.recent, S)
        if S <= n:
            return kv, {"ratio": 1.0, "indices": list(range(S))}
        si = torch.arange(min(self.sink, S), device=k0.device)
        ri = torch.arange(max(S - self.recent, 0), S, device=k0.device)
        idx = torch.cat([si, ri]).unique().sort()[0]
        out = tuple((k[:, :, idx, :], v[:, :, idx, :]) for k, v in kv)
        return out, {"ratio": len(idx) / S, "indices": idx.cpu().numpy().tolist()}


class KIVI:
    name = "KIVI-INT4"

    def __init__(self, bits=4, gs=128):
        self.bits = bits
        self.gs = gs
        self.levels = 2 ** bits - 1

    def compress(self, kv):
        S = kv[0][0].shape[-2]
        out = []
        for k, v in kv:
            out.append((self._quant(k), self._quant(v)))
        return tuple(out), {"ratio": self.bits / 16, "indices": list(range(S))}

    def _quant(self, x):
        orig_shape = x.shape
        xf = x.reshape(-1, self.gs)
        lo = xf.min(dim=-1, keepdim=True)[0]
        hi = xf.max(dim=-1, keepdim=True)[0]
        scale = (hi - lo).clamp(min=1e-5) / self.levels
        zp = (-lo / scale).round().clamp(0, self.levels)
        xq = (xf / scale + zp).round().clamp(0, self.levels).to(torch.uint8)
        return ((xq.float() - zp) * scale).reshape(orig_shape).to(torch.float16)


class CFKVBase:
    """CacheFlow-KV: eviction + per-group symmetric quantization."""
    def __init__(self, bits, evict_r, recent, gs):
        self.bits = bits
        self.evict_r = evict_r
        self.recent = recent
        self.gs = gs
        self.levels = 2 ** (bits - 1) - 1

    def compress(self, kv):
        k0 = kv[0][0]
        S = k0.shape[-2]
        if S <= self.recent + 64:
            return kv, {"ratio": 1.0, "indices": list(range(S))}
        imp = k0.abs().mean(dim=(0, 1, -1))
        dist = torch.arange(S, device=k0.device).float() / max(S - 1, 1)
        rec_bonus = torch.exp(-0.1 * dist)
        scores = imp + 0.1 * rec_bonus
        nk = max(int(S * self.evict_r), self.recent + 64)
        nk = min(nk, S)
        _, top = torch.topk(scores, nk - self.recent, sorted=False)
        ri = torch.arange(S - self.recent, S, device=k0.device)
        idx = torch.cat([top, ri]).unique().sort()[0]
        retained = len(idx)
        out = []
        for k, v in kv:
            out.append((self._quant(k[:, :, idx, :]), self._quant(v[:, :, idx, :])))
        return tuple(out), {"ratio": retained / S * self.bits / 16, "indices": idx.cpu().numpy().tolist()}

    def _quant(self, x):
        orig_shape = x.shape
        xf = x.reshape(-1, self.gs)
        scale = xf.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / self.levels
        xq = (xf / scale).round().clamp_(-self.levels, self.levels).to(torch.int8)
        return (xq.float() * scale).reshape(orig_shape).to(torch.float16)


class CFKV_INT8(CFKVBase):
    name = "CFKV-INT8"
    def __init__(self, evict_r=0.5, recent=64, gs=128):
        super().__init__(bits=8, evict_r=evict_r, recent=recent, gs=gs)


class CFKV_INT4(CFKVBase):
    name = "CFKV-INT4"
    def __init__(self, evict_r=0.25, recent=64, gs=128):
        super().__init__(bits=4, evict_r=evict_r, recent=recent, gs=gs)


# ============================================================================
# Main
# ============================================================================

@dataclass
class MethodResult:
    method: str
    kv_before_mb: float
    kv_after_mb: float
    kv_effective_mb: float
    reduction_pct: float
    mae: float
    compress_ms: float


def run_trial(seed: int = 42) -> List[MethodResult]:
    kv = make_kv_cache(seed)
    kv_mb = measure_kv_mb(kv)
    print(f"Synthetic KV cache: {NUM_LAYERS} layers x {BATCH_SIZE} batch x "
          f"{NUM_HEADS} heads x {SEQ_LEN} seq x {HEAD_DIM} dim = {kv_mb:.1f} MB")

    methods = [
        ("full_kv", FullKV()),
        ("h2o", H2O(heavy_r=0.25, recent_r=0.25)),
        ("snapkv", SnapKV(window=64, budget=0.5)),
        ("streaming_llm", StreamingLLM(sink=4, recent=2048)),
        ("kivi_int4", KIVI(bits=4, gs=128)),
        ("cacheflow_kv_int8", CFKV_INT8(evict_r=0.5, recent=64)),
        ("cacheflow_kv_int4", CFKV_INT4(evict_r=0.25, recent=64)),
    ]

    results = []
    for mname, method in methods:
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        compressed, meta = method.compress(kv)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed_ms = (time.perf_counter() - t0) * 1000

        after_mb = measure_kv_mb(compressed)
        indices = meta.get("indices", None)
        mae = compute_mae(kv, compressed, indices)

        effective_mb = kv_mb * meta.get("ratio", 1.0)
        results.append(MethodResult(
            method=method.name,
            kv_before_mb=kv_mb,
            kv_after_mb=after_mb,
            kv_effective_mb=round(effective_mb, 1),
            reduction_pct=round((1 - effective_mb / kv_mb) * 100, 1),
            mae=round(mae, 6),
            compress_ms=round(elapsed_ms, 2),
        ))

        eff_reduction = (1 - effective_mb / kv_mb) * 100
        print(f"  {method.name:<20} KV={after_mb:>10.1f} MB  "
              f"Eff={effective_mb:>7.1f} MB  "
              f"Red={eff_reduction:>6.1f}%  MAE={mae:.6f}  {elapsed_ms:.1f} ms")

    return results


def ci95(values):
    if len(values) < 2:
        return 0.0
    std = statistics.stdev(values)
    n = len(values)
    t = {3: 4.303, 5: 2.776, 10: 2.262}.get(n, 1.96)
    return t * std / (n ** 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    print("=" * 70)
    print(f"SOTA Full-Context Comparison: {args.trials} trials, seed={args.seed}")
    print(f"Config: {SEQ_LEN} tokens, {NUM_LAYERS} layers, {NUM_HEADS} heads, "
          f"{HEAD_DIM} dim, FP16, {DEVICE}")
    print("=" * 70)

    all_trials = []
    for trial in range(args.trials):
        print(f"\n--- Trial {trial + 1}/{args.trials} (seed={args.seed + trial}) ---")
        results = run_trial(seed=args.seed + trial)
        all_trials.append(results)

    # Aggregate
    method_names = [r.method for r in all_trials[0]]
    summary = {}
    for mname in method_names:
        after_mbs = [next(r.kv_after_mb for r in t if r.method == mname) for t in all_trials]
        eff_mbs = [next(r.kv_effective_mb for r in t if r.method == mname) for t in all_trials]
        reds = [next(r.reduction_pct for r in t if r.method == mname) for t in all_trials]
        maes = [next(r.mae for r in t if r.method == mname) for t in all_trials]
        comp_times = [next(r.compress_ms for r in t if r.method == mname) for t in all_trials]
        summary[mname] = {
            "kv_after_mb_mean": round(statistics.mean(after_mbs), 1),
            "kv_after_mb_ci": round(ci95(after_mbs), 1),
            "kv_effective_mb_mean": round(statistics.mean(eff_mbs), 1),
            "kv_effective_mb_ci": round(ci95(eff_mbs), 1),
            "reduction_mean": round(statistics.mean(reds), 1),
            "reduction_ci": round(ci95(reds), 1),
            "mae_mean": round(statistics.mean(maes), 6),
            "mae_ci": round(ci95(maes), 6),
            "compress_ms_mean": round(statistics.mean(comp_times), 2),
            "compress_ms_ci": round(ci95(comp_times), 2),
        }

    # Print summary table
    print("\n" + "=" * 100)
    print("SUMMARY (full 4K context)")
    print("=" * 100)
    print(f"{'Method':<20} {'EffKB(MB)':>10} {'95%CI':>8} {'Red(%)':>8} {'95%CI':>8} "
          f"{'MAE':>12} {'95%CI':>10} {'Time(ms)':>10}")
    print("-" * 100)
    for mname in method_names:
        s = summary[mname]
        print(f"{mname:<20} {s['kv_effective_mb_mean']:>9.1f} "
              f"{s['kv_effective_mb_ci']:>7.1f} "
              f"{s['reduction_mean']:>7.1f} "
              f"{s['reduction_ci']:>7.1f} "
              f"{s['mae_mean']:>11.6f} "
              f"{s['mae_ci']:>9.6f} "
              f"{s['compress_ms_mean']:>9.2f}")
    print("=" * 100)

    # Save report
    report = {
        "metadata": {
            "config": f"{SEQ_LEN} tokens, {NUM_LAYERS} layers, {NUM_HEADS} heads, "
                      f"{HEAD_DIM} dim, FP16, {DEVICE}",
            "trials": args.trials,
            "seed": args.seed,
        },
        "trials": [[asdict(r) for r in t] for t in all_trials],
        "summary": summary,
    }

    out_path = args.output or "artifacts/sota-full-context/report.json"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved to: {out}")


if __name__ == "__main__":
    main()
