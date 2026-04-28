#!/usr/bin/env python3
"""
CacheFlow-KV: Compression Algorithms

Stage-A: Attention-guided token eviction with runtime-aware threshold
Stage-B: Adaptive quantization (INT8/INT4) with per-channel scaling
"""

import torch
from dataclasses import dataclass, field
from typing import Tuple, Dict, Any, Optional


@dataclass
class CompressionConfig:
    eviction_threshold: float = 0.15
    retention_top_k: int = 2048
    approximation_method: str = "int8"
    compression_ratio: float = 0.5
    runtime_aware: bool = True
    adaptive_threshold: bool = False
    min_retention_frac: float = 0.1
    recent_token_keep: int = 64
    alpha: float = 1.0
    beta: float = 0.1
    gamma: float = 0.0
    group_size: int = 128


class CacheFlowKVCompressor:
    def __init__(self, config: CompressionConfig):
        self.config = config

    def compress(self, kv: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        # kv shape: (2, B, H, S, D)
        x = kv.contiguous()
        original_shape = x.shape
        original_dtype = x.dtype

        # Stage-A: Token eviction
        if self.config.eviction_threshold > 0 or self.config.retention_top_k < original_shape[3]:
            x_evicted, keep_idx = self._evict_tokens(x)
        else:
            x_evicted = x
            keep_idx = None

        # Stage-B: Quantization
        method = self.config.approximation_method
        if method == "none":
            compressed = x_evicted
            metadata = {"compression_ratio": 1.0, "method": "none", "original_shape": original_shape}
        elif method == "int8":
            compressed, metadata = self._quantize_int8(x_evicted)
        elif method == "int4":
            compressed, metadata = self._quantize_int4(x_evicted)
        else:
            compressed = x_evicted
            metadata = {"compression_ratio": 1.0, "method": "none", "original_shape": original_shape}

        metadata["eviction_indices"] = keep_idx
        metadata["original_shape"] = original_shape
        metadata["original_dtype"] = original_dtype
        return compressed, metadata

    def decompress(self, compressed: torch.Tensor, metadata: Dict) -> torch.Tensor:
        method = metadata.get("method", "none")
        if method == "none":
            result = compressed
        elif method == "int8":
            result = self._dequantize_int8(compressed, metadata)
        elif method == "int4":
            result = self._dequantize_int4(compressed, metadata)
        else:
            result = compressed

        orig_shape = metadata.get("original_shape", result.shape)
        orig_dtype = metadata.get("original_dtype", torch.float16)
        if result.shape != torch.Size(orig_shape):
            result = result.reshape(orig_shape)
        return result.to(orig_dtype)

    def _evict_tokens(self, x: torch.Tensor):
        # x: (2, B, H, S, D)
        # Compute importance from attention-weighted magnitude
        B, H, S, D = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
        # Use key (index 0) magnitudes as importance proxy
        key = x[0]  # (B, H, S, D)
        importance = key.abs().mean(dim=-1)  # (B, H, S)

        # Recency bonus
        recency = torch.exp(-self.config.beta * torch.arange(S, device=x.device, dtype=x.dtype) / S)
        recency = recency.unsqueeze(0).unsqueeze(0)  # (1, 1, S)

        scores = self.config.alpha * importance + self.config.beta * recency  # (B, H, S)
        avg_scores = scores.mean(dim=(0, 1))  # (S,)

        k = max(self.config.retention_top_k, int(S * self.config.min_retention_frac))
        k = min(k, S)

        _, top_idx = torch.topk(avg_scores, k, dim=0, sorted=False)
        top_idx, _ = torch.sort(top_idx)

        # Always keep recent tokens
        recent_n = min(self.config.recent_token_keep, S)
        recent_idx = torch.arange(S - recent_n, S, device=x.device)
        all_idx = torch.cat([top_idx, recent_idx]).unique()

        x_evicted = x[:, :, :, all_idx, :]
        return x_evicted, all_idx

    def _quantize_int8(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        gs = self.config.group_size
        orig_shape = x.shape
        flat = x.reshape(-1)

        # Per-channel (per-head) symmetric quantization
        x_reshaped = x.reshape(x.shape[0], x.shape[1], x.shape[2], -1)  # (2, B, H, S*D)
        sd = x_reshaped.shape[-1]
        if sd % gs != 0:
            pad = gs - sd % gs
            x_reshaped = torch.nn.functional.pad(x_reshaped, (0, pad))
        else:
            pad = 0

        n_groups = x_reshaped.shape[-1] // gs
        x_g = x_reshaped.reshape(*x_reshaped.shape[:-1], n_groups, gs)
        scale = x_g.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / 127.0
        x_q = (x_g / scale).round().clamp(-127, 127).to(torch.int8)

        metadata = {
            "method": "int8",
            "scale": scale,
            "pad": pad,
            "original_shape": orig_shape,
            "original_dtype": x.dtype,
            "compression_ratio": 8 / 16 * (1 - pad / (sd + pad)) if sd + pad > 0 else 0.5,
        }
        return x_q, metadata

    def _dequantize_int8(self, x_q: torch.Tensor, metadata: Dict) -> torch.Tensor:
        scale = metadata["scale"]
        pad = metadata["pad"]
        orig_shape = metadata["original_shape"]
        x_f = x_q.to(torch.float32) * scale
        x_f = x_f.reshape(orig_shape[:-1] + (-1,))
        if pad > 0:
            x_f = x_f[..., :-pad]
        x_f = x_f.reshape(orig_shape)
        return x_f

    def _quantize_int4(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        gs = self.config.group_size
        orig_shape = x.shape
        x_reshaped = x.reshape(x.shape[0], x.shape[1], x.shape[2], -1)
        sd = x_reshaped.shape[-1]
        if sd % gs != 0:
            pad = gs - sd % gs
            x_reshaped = torch.nn.functional.pad(x_reshaped, (0, pad))
        else:
            pad = 0

        n_groups = x_reshaped.shape[-1] // gs
        x_g = x_reshaped.reshape(*x_reshaped.shape[:-1], n_groups, gs)
        scale = x_g.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5) / 7.0
        x_q = (x_g / scale).round().clamp(-7, 7).to(torch.int8)

        metadata = {
            "method": "int4",
            "scale": scale,
            "pad": pad,
            "original_shape": orig_shape,
            "original_dtype": x.dtype,
            "compression_ratio": 4 / 16 * (1 - pad / (sd + pad)) if sd + pad > 0 else 0.25,
        }
        return x_q, metadata

    def _dequantize_int4(self, x_q: torch.Tensor, metadata: Dict) -> torch.Tensor:
        scale = metadata["scale"]
        pad = metadata["pad"]
        orig_shape = metadata["original_shape"]
        x_f = x_q.to(torch.float32) * scale
        x_f = x_f.reshape(orig_shape[:-1] + (-1,))
        if pad > 0:
            x_f = x_f[..., :-pad]
        x_f = x_f.reshape(orig_shape)
        return x_f
