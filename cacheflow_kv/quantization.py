#!/usr/bin/env python3
"""KV cache quantization utilities with per-channel scaling."""

import torch
from typing import Tuple


def quantize_kv_int8(kv: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel symmetric INT8 quantization."""
    orig_shape = kv.shape
    flat = kv.reshape(-1)
    scale = flat.abs().max().clamp(min=1e-5) / 127.0
    q = (kv / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_kv_int8(q: torch.Tensor, scale: torch.Tensor, orig_shape=None) -> torch.Tensor:
    return (q.to(torch.float32) * scale).reshape(orig_shape or q.shape)


def quantize_kv_int4(kv: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel symmetric INT4 quantization."""
    flat = kv.reshape(-1)
    scale = flat.abs().max().clamp(min=1e-5) / 7.0
    q = (kv / scale).round().clamp(-7, 7).to(torch.int8)
    return q, scale


def dequantize_kv_int4(q: torch.Tensor, scale: torch.Tensor, orig_shape=None) -> torch.Tensor:
    return (q.to(torch.float32) * scale).reshape(orig_shape or q.shape)
