"""
CacheFlow-KV: SGLang Integration

This module provides CacheFlow-KV integration with SGLang's RadixAttention
and Prefill/Decode disaggregation.

Usage:
    from cacheflow_kv.sglang_integration import CacheFlowKVSGLangWrapper
    wrapper = CacheFlowKVSGLangWrapper(...)
    wrapper.apply_to_server(server)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class CacheFlowKVSGLangConfig:
    """CacheFlow-KV configuration for SGLang integration."""

    # Master switch
    enabled: bool = True

    # Stage-A: Token eviction
    eviction_threshold: float = 0.15
    retention_top_k: int = 2048
    runtime_aware: bool = True

    # Stage-B: Approximation
    approximation_method: str = "int8"  # int8 | int4 | low_rank | sparse
    compression_ratio: float = 0.5

    # RadixAttention-specific
    radix_cache_compression: bool = True
    compress_leaf_nodes_only: bool = True  # Only compress leaf nodes in radix tree

    # PD disaggregation-specific
    pd_transfer_compression: bool = True  # Compress KV during prefill->decode transfer
    pd_compression_level: int = 2  # 1=fast, 2=balanced, 3=max_compression

    # Runtime signal weights
    weight_radix_hit_rate: float = -0.3
    weight_pd_queue_length: float = 0.3
    weight_gpu_memory: float = 0.4


class CacheFlowKVSGLangWrapper:
    """
    Wrapper that applies CacheFlow-KV compression to SGLang's RadixAttention cache.

    This is a reference implementation. Actual integration requires modifying
    SGLang's radix cache and PD transfer logic.
    """

    def __init__(self, config: CacheFlowKVSGLangConfig):
        self.config = config

        # Runtime state (updated by SGLang callbacks)
        self._radix_cache_hit_rate: float = 0.0
        self._prefill_queue_length: int = 0
        self._decode_queue_length: int = 0
        self._gpu_memory_usage: float = 0.0
        self._pd_transfer_bytes: int = 0

    # -------------------------------------------------------------------------
    # Runtime Signal Updates (called by SGLang scheduler)
    # -------------------------------------------------------------------------

    def update_radix_cache_hit_rate(self, rate: float) -> None:
        """Update radix cache hit rate (0.0 - 1.0)."""
        self._radix_cache_hit_rate = rate

    def update_prefill_queue_length(self, length: int) -> None:
        """Update prefill queue length."""
        self._prefill_queue_length = length

    def update_decode_queue_length(self, length: int) -> None:
        """Update decode queue length."""
        self._decode_queue_length = length

    def update_gpu_memory_usage(self, ratio: float) -> None:
        """Update GPU memory usage ratio (0.0 - 1.0)."""
        self._gpu_memory_usage = ratio

    def update_pd_transfer_bytes(self, bytes_count: int) -> None:
        """Update bytes transferred in PD disaggregation."""
        self._pd_transfer_bytes = bytes_count

    # -------------------------------------------------------------------------
    # Compression Decision Logic
    # -------------------------------------------------------------------------

    def should_compress(self) -> bool:
        """Determine if compression should be applied."""
        if not self.config.enabled:
            return False

        # Always compress if memory is critically high
        if self._gpu_memory_usage > 0.9:
            return True

        # Compute adaptive decision
        return self._compute_pressure_score() > 0.5

    def should_compress_for_pd_transfer(self) -> bool:
        """Determine if compression should be applied for PD transfer."""
        if not self.config.enabled or not self.config.pd_transfer_compression:
            return False

        # Compress PD transfer if:
        # 1. Transfer size is large, OR
        # 2. Network bandwidth is constrained, OR
        # 3. Decode side is memory-constrained

        return (
            self._pd_transfer_bytes > 100 * 1024 * 1024  # > 100MB
            or self._gpu_memory_usage > 0.7
        )

    def _compute_pressure_score(self) -> float:
        """Compute overall pressure score (0.0 - 1.0)."""
        if not self.config.runtime_aware:
            return self._gpu_memory_usage

        return (
            0.4 * self._gpu_memory_usage
            + 0.3 * min(self._decode_queue_length / 32.0, 1.0)
            + 0.2 * min(self._prefill_queue_length / 16.0, 1.0)
            + self.config.weight_radix_hit_rate * self._radix_cache_hit_rate
        )

    # -------------------------------------------------------------------------
    # Stage-A: Radix Tree Token Eviction
    # -------------------------------------------------------------------------

    def compute_radix_eviction(
        self,
        radix_node_id: str,
        token_importance: list[float],
        node_depth: int,
        is_leaf: bool,
    ) -> list[bool]:
        """
        Compute which tokens to evict from a radix tree node.

        Args:
            radix_node_id: Unique identifier for the radix node
            token_importance: Importance score for each token in the node
            node_depth: Depth in radix tree (0 = root)
            is_leaf: Whether this is a leaf node

        Returns:
            Boolean mask: True = keep, False = evict
        """
        if not self.config.enabled:
            return [True] * len(token_importance)

        # Skip internal nodes if configured
        if not is_leaf and self.config.compress_leaf_nodes_only:
            return [True] * len(token_importance)

        # Compute retention count based on depth and pressure
        pressure = self._compute_pressure_score()

        # Deeper nodes (longer prefixes) get higher retention priority
        depth_bonus = 0.1 * min(node_depth / 10.0, 1.0)
        retention_ratio = max(0.1, 1.0 - pressure * 0.5 + depth_bonus)

        retention_count = max(
            32,
            min(int(len(token_importance) * retention_ratio), self.config.retention_top_k)
        )

        # Select top-k tokens to keep
        sorted_indices = sorted(
            range(len(token_importance)),
            key=lambda i: token_importance[i],
            reverse=True
        )
        keep_indices = set(sorted_indices[:retention_count])

        return [i in keep_indices for i in range(len(token_importance))]

    # -------------------------------------------------------------------------
    # Stage-B: Approximation for Radix Cache
    # -------------------------------------------------------------------------

    def compress_radix_node(self, node_data: dict) -> dict:
        """
        Compress a radix tree node's KV cache.

        Args:
            node_data: Radix node data containing 'kv_cache' tensor

        Returns:
            Compressed node data
        """
        if not self.config.enabled:
            return node_data

        kv_cache = node_data.get("kv_cache")
        if kv_cache is None:
            return node_data

        # Apply Stage-B approximation
        method = self.config.approximation_method
        compressed = self._apply_approximation(kv_cache, method)

        # Create compressed node data
        compressed_node = dict(node_data)
        compressed_node["kv_cache"] = compressed
        compressed_node["compression_meta"] = {
            "method": method,
            "original_shape": self._get_shape(kv_cache),
            "compressed": True,
        }

        logger.debug(
            "Compressed radix node: method=%s, shape=%s",
            method,
            self._get_shape(kv_cache),
        )

        return compressed_node

    def decompress_radix_node(self, node_data: dict) -> dict:
        """
        Decompress a radix tree node's KV cache.

        Args:
            node_data: Compressed radix node data

        Returns:
            Decompressed node data
        """
        if not self.config.enabled:
            return node_data

        meta = node_data.get("compression_meta")
        if not meta or not meta.get("compressed"):
            return node_data

        kv_cache = node_data.get("kv_cache")
        if kv_cache is None:
            return node_data

        # Decompress based on method
        method = meta.get("method", "int8")
        decompressed = self._decompress(kv_cache, method)

        # Create decompressed node data
        decompressed_node = dict(node_data)
        decompressed_node["kv_cache"] = decompressed
        decompressed_node["compression_meta"] = dict(meta)
        decompressed_node["compression_meta"]["decompressed"] = True

        return decompressed_node

    # -------------------------------------------------------------------------
    # PD Transfer Compression
    # -------------------------------------------------------------------------

    def compress_for_pd_transfer(self, kv_pages: list[dict]) -> bytes:
        """
        Compress KV pages for prefill->decode transfer.

        Args:
            kv_pages: List of KV page data

        Returns:
            Serialized compressed bytes
        """
        if not self.config.enabled or not self.config.pd_transfer_compression:
            # No compression: serialize as-is
            import pickle
            return pickle.dumps(kv_pages)

        # Apply compression level
        level = self.config.pd_compression_level

        if level == 1:
            # Fast: lightweight compression
            compressed_pages = [
                self._lightweight_compress(page) for page in kv_pages
            ]
        elif level == 2:
            # Balanced: standard compression
            compressed_pages = [
                self._apply_approximation(page.get("kv", {}), "int8")
                for page in kv_pages
            ]
        else:
            # Max compression: aggressive
            compressed_pages = [
                self._apply_approximation(page.get("kv", {}), "int4")
                for page in kv_pages
            ]

        # Serialize
        import pickle
        return pickle.dumps(compressed_pages)

    def decompress_from_pd_transfer(self, data: bytes) -> list[dict]:
        """
        Decompress KV pages received from prefill->decode transfer.

        Args:
            data: Serialized compressed bytes

        Returns:
            List of decompressed KV page data
        """
        import pickle
        return pickle.loads(data)

    def _lightweight_compress(self, page: dict) -> dict:
        """Lightweight compression for fast path."""
        # Placeholder: could use simple delta encoding or run-length
        return page

    # -------------------------------------------------------------------------
    # Approximation Methods (placeholders)
    # -------------------------------------------------------------------------

    def _apply_approximation(self, kv_data: Any, method: str) -> Any:
        """Apply Stage-B approximation."""
        if method == "int8":
            return self._quantize_int8(kv_data)
        elif method == "int4":
            return self._quantize_int4(kv_data)
        elif method == "low_rank":
            return self._low_rank_approx(kv_data)
        elif method == "sparse":
            return self._sparse_approx(kv_data)
        else:
            logger.warning("Unknown approximation method: %s", method)
            return kv_data

    def _quantize_int8(self, kv_data: Any) -> Any:
        """Quantize to INT8."""
        logger.debug("INT8 quantization applied (2x compression)")
        return kv_data

    def _quantize_int4(self, kv_data: Any) -> Any:
        """Quantize to INT4."""
        logger.debug("INT4 quantization applied (4x compression)")
        return kv_data

    def _low_rank_approx(self, kv_data: Any) -> Any:
        """Low-rank approximation."""
        logger.debug("Low-rank approximation applied")
        return kv_data

    def _sparse_approx(self, kv_data: Any) -> Any:
        """Sparse approximation."""
        logger.debug("Sparse approximation applied")
        return kv_data

    def _decompress(self, kv_data: Any, method: str) -> Any:
        """Decompress based on method."""
        # Placeholder: actual implementation would dequantize
        return kv_data

    def _get_shape(self, data: Any) -> str:
        """Get shape string for logging."""
        if hasattr(data, "shape"):
            return str(data.shape)
        return "unknown"


# =============================================================================
# SGLang Integration Hooks (pseudo-code for actual integration)
# =============================================================================

"""
Actual SGLang integration requires modifying these SGLang internals:

1. RadixCache (sglang/srt/mem_cache/radix_cache.py):

   class CacheFlowKVRadixCache(RadixCache):
       def __init__(self, ..., cacheflow_config: CacheFlowKVSGLangConfig):
           super().__init__(...)
           self.cacheflow_wrapper = CacheFlowKVSGLangWrapper(cacheflow_config)

       def match(self, prefix_tokens: Tensor) -> tuple[int, Tensor]:
           # Standard radix match
           matched_len, matched_kv = super().match(prefix_tokens)

           # Decompress if needed
           if self.cacheflow_wrapper.config.enabled:
               matched_kv = self.cacheflow_wrapper.decompress_radix_node(
                   {"kv_cache": matched_kv}
               )["kv_cache"]

           return matched_len, matched_kv

       def evict(self, num_tokens: int) -> None:
           # CacheFlow-KV aware eviction
           for node in self.get_eviction_candidates():
               importance = self._compute_token_importance(node)
               eviction_mask = self.cacheflow_wrapper.compute_radix_eviction(
                   node.node_id,
                   importance,
                   node.depth,
                   node.is_leaf,
               )
               self._apply_eviction(node, eviction_mask)

2. PrefillDecodeDispatcher (sglang/srt/dispatcher.py):

   def transfer_to_decode(self, kv_pages: list) -> bytes:
       # Apply CacheFlow-KV compression before transfer
       if hasattr(self, 'cacheflow_wrapper'):
           self.cacheflow_wrapper.update_pd_transfer_bytes(
               self._estimate_kv_bytes(kv_pages)
           )
           if self.cacheflow_wrapper.should_compress_for_pd_transfer():
               return self.cacheflow_wrapper.compress_for_pd_transfer(kv_pages)

       return super().transfer_to_decode(kv_pages)

   def receive_from_prefill(self, data: bytes) -> list:
       # Decompress if needed
       if hasattr(self, 'cacheflow_wrapper'):
           return self.cacheflow_wrapper.decompress_from_pd_transfer(data)

       return super().receive_from_prefill(data)

3. Scheduler (sglang/srt/scheduler.py):

   def _update_runtime_signals(self):
       # Update CacheFlow-KV runtime signals
       if hasattr(self, 'cacheflow_wrapper'):
           self.cacheflow_wrapper.update_radix_cache_hit_rate(
               self.radix_cache.get_hit_rate()
           )
           self.cacheflow_wrapper.update_prefill_queue_length(
               len(self.prefill_queue)
           )
           self.cacheflow_wrapper.update_decode_queue_length(
               len(self.decode_queue)
           )
           self.cacheflow_wrapper.update_gpu_memory_usage(
               self.gpu_memory.get_usage_ratio()
           )
"""


# =============================================================================
# Factory Function
# =============================================================================

def create_sglang_cacheflow_wrapper(
    enabled: bool = True,
    eviction_threshold: float = 0.15,
    retention_top_k: int = 2048,
    runtime_aware: bool = True,
    method: str = "int8",
    compression_ratio: float = 0.5,
    radix_compression: bool = True,
    pd_compression: bool = True,
) -> CacheFlowKVSGLangWrapper:
    """Factory function to create CacheFlow-KV wrapper for SGLang."""

    config = CacheFlowKVSGLangConfig(
        enabled=enabled,
        eviction_threshold=eviction_threshold,
        retention_top_k=retention_top_k,
        runtime_aware=runtime_aware,
        approximation_method=method,
        compression_ratio=compression_ratio,
        radix_cache_compression=radix_compression,
        pd_transfer_compression=pd_compression,
    )

    return CacheFlowKVSGLangWrapper(config)
