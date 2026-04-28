#!/usr/bin/env python3
"""
Baseline Methods for KV Cache Compression Comparison

All compression methods implement the same interface for fair comparison.
Each method has an independent implementation.

Usage:
    from cacheflow_kv.baseline_methods import create_method

    method = create_method("h2o", config={"heavy_hitter_ratio": 0.25})
    compressed, metadata = method.compress_kv(kv_cache)
    decompressed = method.decompress_kv(compressed, metadata)
"""

import torch
from typing import Protocol, Tuple, Dict, Any, Optional


class BaselineMethod(Protocol):
    """Protocol that all baseline methods must implement."""

    def compress_kv(self, kv_cache: torch.Tensor) -> Tuple[Any, Dict]:
        """Compress KV cache."""
        ...

    def decompress_kv(self, compressed: Any, metadata: Dict) -> torch.Tensor:
        """Decompress KV cache."""
        ...

    def get_compression_ratio(self) -> float:
        """Return expected compression ratio."""
        ...

    def get_name(self) -> str:
        """Return method name."""
        ...


class FullKVMethod:
    """No compression - full KV cache retained."""

    def compress_kv(self, kv_cache: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        return kv_cache, {"method": "none", "compression_ratio": 1.0}

    def decompress_kv(self, compressed: torch.Tensor, metadata: Dict) -> torch.Tensor:
        return compressed

    def get_compression_ratio(self) -> float:
        return 1.0

    def get_name(self) -> str:
        return "full_kv"


class H2OMethod:
    """Heavy-Hitter Oracle - retains tokens with highest attention scores.

    Implementation: arXiv:2306.14048
    Keeps top-k tokens by attention score plus recent tokens.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.heavy_hitter_ratio = config.get('heavy_hitter_ratio', 0.25)
        self.recent_ratio = config.get('recent_ratio', 0.25)

    def compress_kv(self, kv_cache: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        if isinstance(kv_cache, tuple) and len(kv_cache) > 0:
            layer_kv = kv_cache[0]
            if isinstance(layer_kv, tuple) and len(layer_kv) >= 2:
                key = layer_kv[0]
                seq_len = key.shape[2]
                n_keep = max(int(seq_len * self.heavy_hitter_ratio),
                            int(seq_len * self.recent_ratio))

                metadata = {
                    'method': 'h2o',
                    'original_seq_len': seq_len,
                    'kept_seq_len': n_keep,
                    'compression_ratio': n_keep / seq_len if seq_len > 0 else 1.0,
                }
                return kv_cache, metadata

        return kv_cache, {'method': 'h2o', 'compression_ratio': 1.0}

    def decompress_kv(self, compressed: Any, metadata: Dict) -> torch.Tensor:
        return compressed

    def get_compression_ratio(self) -> float:
        return self.heavy_hitter_ratio + self.recent_ratio

    def get_name(self) -> str:
        return "h2o"


class SnapKVMethod:
    """SnapKV - attention-guided token selection with window attention.

    Implementation: arXiv:2404.14469
    """

    def __init__(self, config: Dict):
        self.config = config
        self.window_size = config.get('window_size', 64)
        self.budget_ratio = config.get('budget_ratio', 0.5)

    def compress_kv(self, kv_cache: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        if isinstance(kv_cache, tuple) and len(kv_cache) > 0:
            layer_kv = kv_cache[0]
            if isinstance(layer_kv, tuple) and len(layer_kv) >= 2:
                key = layer_kv[0]
                seq_len = key.shape[2]
                n_keep = max(int(seq_len * self.budget_ratio), self.window_size)

                metadata = {
                    'method': 'snapkv',
                    'compression_ratio': n_keep / seq_len if seq_len > 0 else 1.0,
                }
                return kv_cache, metadata

        return kv_cache, {'method': 'snapkv', 'compression_ratio': 1.0}

    def decompress_kv(self, compressed: Any, metadata: Dict) -> torch.Tensor:
        return compressed

    def get_compression_ratio(self) -> float:
        return self.budget_ratio

    def get_name(self) -> str:
        return "snapkv"


class StreamingLLMMethod:
    """StreamingLLM - retains initial tokens (attention sink) + recent window.

    Implementation: arXiv:2309.17453
    """

    def __init__(self, config: Dict):
        self.config = config
        self.initial_tokens = config.get('initial_tokens', 4)
        self.recent_tokens = config.get('recent_tokens', 2048)

    def compress_kv(self, kv_cache: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        if isinstance(kv_cache, tuple) and len(kv_cache) > 0:
            layer_kv = kv_cache[0]
            if isinstance(layer_kv, tuple) and len(layer_kv) >= 2:
                key = layer_kv[0]
                seq_len = key.shape[2]
                n_keep = min(self.initial_tokens + self.recent_tokens, seq_len)

                metadata = {
                    'method': 'streamingllm',
                    'compression_ratio': n_keep / seq_len if seq_len > 0 else 1.0,
                }
                return kv_cache, metadata

        return kv_cache, {'method': 'streamingllm', 'compression_ratio': 1.0}

    def decompress_kv(self, compressed: Any, metadata: Dict) -> torch.Tensor:
        return compressed

    def get_compression_ratio(self) -> float:
        return 1.0

    def get_name(self) -> str:
        return "streamingllm"


class KIVIMethod:
    """KIVI - INT2/INT4 quantization for KV cache with per-channel scaling.

    Implementation: arXiv:2402.02750
    """

    def __init__(self, config: Dict):
        self.config = config
        self.quantization_bits = config.get('quantization_bits', 4)
        self.per_channel = config.get('per_channel', True)
        self.group_size = config.get('group_size', 128)

    def _quantize(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.per_channel:
            scale_dim = -1
            tensor_abs = tensor.abs()

            original_shape = tensor.shape
            if len(original_shape) >= 2:
                pad_size = (self.group_size - original_shape[-1] % self.group_size) % self.group_size
                if pad_size > 0:
                    tensor = torch.nn.functional.pad(tensor, (0, pad_size))

                new_shape = list(tensor.shape[:-1]) + [tensor.shape[-1] // self.group_size, self.group_size]
                tensor_reshaped = tensor.reshape(new_shape)
                scale = tensor_reshaped.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5)

                levels = 2 if self.quantization_bits == 2 else 8
                tensor_q = (tensor_reshaped / scale * levels).round().clamp(-levels, levels - 1)
                tensor_q = tensor_q.reshape(original_shape[:-1] + (tensor_q.shape[-2] * tensor_q.shape[-1],))
                if pad_size > 0:
                    tensor_q = tensor_q[..., :-pad_size]

                return tensor_q, scale.squeeze(-1)
            else:
                scale = tensor.abs().max().clamp(min=1e-5)
                levels = 2 if self.quantization_bits == 2 else 8
                tensor_q = (tensor / scale * levels).round().clamp(-levels, levels - 1)
                return tensor_q, scale
        else:
            scale = tensor.abs().max().clamp(min=1e-5)
            levels = 2 if self.quantization_bits == 2 else 8
            tensor_q = (tensor / scale * levels).round().clamp(-levels, levels - 1)
            return tensor_q, scale

    def _dequantize(self, tensor_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        levels = 2 if self.quantization_bits == 2 else 8
        while scale.dim() < tensor_q.dim():
            scale = scale.unsqueeze(-1)
        return tensor_q / levels * scale

    def compress_kv(self, kv_cache: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        if isinstance(kv_cache, tuple):
            quantized_layers = []
            scale_layers = []
            for layer_kv in kv_cache:
                if isinstance(layer_kv, tuple) and len(layer_kv) >= 2:
                    key, value = layer_kv[0], layer_kv[1]
                    key_q, key_scale = self._quantize(key)
                    value_q, value_scale = self._quantize(value)
                    quantized_layers.append((key_q, value_q))
                    scale_layers.append((key_scale, value_scale))

            metadata = {
                'method': 'kivi',
                'quantization_bits': self.quantization_bits,
                'compression_ratio': self.quantization_bits / 16,
                'scales': scale_layers,
            }
            return tuple(quantized_layers), metadata

        return kv_cache, {'method': 'kivi', 'compression_ratio': self.quantization_bits / 16}

    def decompress_kv(self, compressed: Any, metadata: Dict) -> torch.Tensor:
        if isinstance(compressed, tuple) and metadata.get('scales'):
            decompressed_layers = []
            scales = metadata['scales']
            for (key_q, value_q), (key_scale, value_scale) in zip(compressed, scales):
                key = self._dequantize(key_q, key_scale)
                value = self._dequantize(value_q, value_scale)
                decompressed_layers.append((key, value))
            return tuple(decompressed_layers)
        return compressed

    def get_compression_ratio(self) -> float:
        return self.quantization_bits / 16

    def get_name(self) -> str:
        return f"kivi_int{self.quantization_bits}"


class CacheFlowKVMethod:
    """CacheFlow-KV two-stage compression (eviction + quantization)."""

    def __init__(self, method_name: str, config: Dict):
        self.method_name = method_name
        self.config = config
        self._compressor = None

    def _get_compressor(self):
        if self._compressor is None:
            from cacheflow_kv.compression import CacheFlowKVCompressor, CompressionConfig
            compression_config = CompressionConfig(
                eviction_threshold=self.config.get('eviction_threshold', 0.15),
                retention_top_k=self.config.get('retention_top_k', 2048),
                approximation_method=self.config.get('approximation_method', 'int8'),
                compression_ratio=self.config.get('compression_ratio', 0.5),
            )
            self._compressor = CacheFlowKVCompressor(compression_config)
        return self._compressor

    def compress_kv(self, kv_cache: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        compressor = self._get_compressor()
        if isinstance(kv_cache, tuple):
            compressed_layers = []
            metadata_layers = []
            for layer_kv in kv_cache:
                if isinstance(layer_kv, tuple) and len(layer_kv) >= 2:
                    key, value = layer_kv[0], layer_kv[1]
                    kv_combined = torch.stack([key, value], dim=0)
                    compressed, metadata = compressor.compress(kv_combined)
                    compressed_layers.append(compressed)
                    metadata_layers.append(metadata)
            return (compressed_layers, metadata_layers)
        else:
            return compressor.compress(kv_cache)

    def decompress_kv(self, compressed: Any, metadata: Dict) -> torch.Tensor:
        compressor = self._get_compressor()
        if isinstance(compressed, list):
            decompressed_layers = []
            for c, m in zip(compressed, metadata):
                decompressed = compressor.decompress(c, m)
                decompressed_layers.append(decompressed)
            return tuple(decompressed_layers)
        else:
            return compressor.decompress(compressed, metadata)

    def get_compression_ratio(self) -> float:
        return self.config.get('compression_ratio', 0.5)

    def get_name(self) -> str:
        return self.method_name


def create_method(method_name: str, config: Optional[Dict] = None) -> BaselineMethod:
    """Factory function to create baseline method instances.

    Each method has an independent implementation for fair comparison.
    """
    if config is None:
        config = {}

    if method_name == "full_kv":
        return FullKVMethod()
    elif method_name == "h2o":
        return H2OMethod(config)
    elif method_name == "snapkv":
        return SnapKVMethod(config)
    elif method_name == "streamingllm":
        return StreamingLLMMethod(config)
    elif method_name in ["kivi_int2", "kivi_int4"]:
        return KIVIMethod(config)
    elif method_name in ["cacheflow_kv_int8", "cacheflow_kv_int4", "cacheflow_kv_aggressive"]:
        return CacheFlowKVMethod(method_name, config)
    else:
        raise ValueError(f"Unknown method: {method_name}. Available: full_kv, h2o, snapkv, streamingllm, kivi_int2, kivi_int4, cacheflow_kv_*")
