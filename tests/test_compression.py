"""
Unit tests for CacheFlow-KV compression module.
"""

import pytest
import torch
from cacheflow_kv.compression import (
    CompressionConfig,
    StageACompressor,
    StageBCompressor,
    CacheFlowKVCompressor,
)


class TestStageACompressor:
    """Tests for Stage-A token eviction."""

    def test_compute_importance(self):
        """Test importance score computation."""
        config = CompressionConfig()
        compressor = StageACompressor(config)

        # Create dummy attention scores
        attention_scores = torch.rand(1, 32, 100, 1)

        # Compute importance
        importance = compressor.compute_importance(attention_scores, sequence_length=100)

        assert importance.shape == attention_scores.shape
        assert importance.min() >= 0
        assert importance.max() <= 2.0  # Attention + recency bonus

    def test_compute_eviction_mask(self):
        """Test eviction mask computation."""
        config = CompressionConfig(
            eviction_threshold=0.2,
            retention_top_k=50,
        )
        compressor = StageACompressor(config)

        # Create dummy importance scores
        importance = torch.rand(1, 32, 100, 1)

        # Compute mask with no pressure
        mask_no_pressure = compressor.compute_eviction_mask(importance, runtime_pressure=0.0)

        # Compute mask with high pressure
        mask_high_pressure = compressor.compute_eviction_mask(importance, runtime_pressure=0.8)

        # High pressure should evict more tokens
        assert mask_high_pressure.sum() <= mask_no_pressure.sum()

        # Mask should have correct shape
        assert mask_no_pressure.shape == importance.shape
        assert mask_no_pressure.dtype == torch.bool

    def test_evict_tokens(self):
        """Test token eviction."""
        config = CompressionConfig()
        compressor = StageACompressor(config)

        # Create dummy KV cache
        kv_cache = torch.randn(1, 32, 100, 128)

        # Create keep mask (keep first 50 tokens)
        keep_mask = torch.zeros(1, 32, 100, 1, dtype=torch.bool)
        keep_mask[:, :, :50, :] = True

        # Evict tokens
        compressed = compressor.evict_tokens(kv_cache, keep_mask)

        # Check compressed shape
        assert compressed.shape == (1, 32, 50, 128)


class TestStageBCompressor:
    """Tests for Stage-B approximation."""

    def test_compress_int8(self):
        """Test INT8 quantization."""
        config = CompressionConfig(approximation_method="int8")
        compressor = StageBCompressor(config)

        # Create dummy KV cache
        kv_cache = torch.randn(1, 32, 50, 128, dtype=torch.float16)

        # Compress
        compressed, metadata = compressor.compress(kv_cache)

        # Check compressed dtype
        assert compressed.dtype == torch.int8

        # Check metadata
        assert metadata["method"] == "int8"
        assert metadata["scale"] is not None
        assert metadata["original_shape"] == kv_cache.shape

    def test_decompress_int8(self):
        """Test INT8 dequantization."""
        config = CompressionConfig(approximation_method="int8")
        compressor = StageBCompressor(config)

        # Create dummy KV cache
        kv_cache = torch.randn(1, 32, 50, 128, dtype=torch.float16)

        # Compress and decompress
        compressed, metadata = compressor.compress(kv_cache)
        decompressed = compressor.decompress(compressed, metadata)

        # Check decompressed shape and dtype
        assert decompressed.shape == kv_cache.shape
        assert decompressed.dtype == kv_cache.dtype

        # Check reconstruction error (should be small)
        error = (kv_cache - decompressed).abs().mean()
        assert error < 0.1  # INT8 should have low error

    def test_compress_int4(self):
        """Test INT4 quantization."""
        config = CompressionConfig(approximation_method="int4")
        compressor = StageBCompressor(config)

        # Create dummy KV cache
        kv_cache = torch.randn(1, 32, 50, 128, dtype=torch.float16)

        # Compress
        compressed, metadata = compressor.compress(kv_cache)

        # Check compressed dtype (packed uint8)
        assert compressed.dtype == torch.uint8

        # Check size reduction (should be ~4x smaller than original)
        original_size = kv_cache.numel() * kv_cache.element_size()
        compressed_size = compressed.numel() * compressed.element_size()
        assert compressed_size < original_size * 0.5

    def test_compress_low_rank(self):
        """Test low-rank approximation."""
        config = CompressionConfig(approximation_method="low_rank", compression_ratio=0.5)
        compressor = StageBCompressor(config)

        # Create dummy KV cache
        kv_cache = torch.randn(1, 32, 50, 128, dtype=torch.float16)

        # Compress
        compressed, metadata = compressor.compress(kv_cache)

        # Check metadata
        assert metadata["method"] == "low_rank"
        assert metadata["V"] is not None
        assert metadata["rank"] < kv_cache.shape[-1]

    def test_compress_sparse(self):
        """Test sparse compression."""
        config = CompressionConfig(approximation_method="sparse", compression_ratio=0.5)
        compressor = StageBCompressor(config)

        # Create dummy KV cache
        kv_cache = torch.randn(1, 32, 50, 128, dtype=torch.float16)

        # Compress
        compressed, metadata = compressor.compress(kv_cache)

        # Check metadata
        assert metadata["method"] == "sparse"
        assert metadata["mask"] is not None


class TestCacheFlowKVCompressor:
    """Tests for complete CacheFlow-KV compressor."""

    def test_full_compression(self):
        """Test full two-stage compression."""
        config = CompressionConfig(
            enabled=True,
            eviction_threshold=0.15,
            retention_top_k=1024,
            runtime_aware=True,
            approximation_method="int8",
            compression_ratio=0.5,
        )
        compressor = CacheFlowKVCompressor(config)

        # Create dummy inputs
        kv_cache = torch.randn(1, 32, 2048, 128, dtype=torch.float16)
        attention_scores = torch.rand(1, 32, 2048, 1)

        # Compress
        compressed, metadata = compressor.compress(
            kv_cache,
            attention_scores,
            runtime_pressure=0.5,
        )

        # Check metadata structure
        assert "stage_a" in metadata
        assert "stage_b" in metadata
        assert "compression_ratio" in metadata

        # Check compression achieved
        assert metadata["compression_ratio"] < 1.0

        # Decompress
        decompressed = compressor.decompress(compressed, metadata)

        # Check decompressed shape (may have fewer tokens due to Stage-A)
        assert decompressed.ndim == kv_cache.ndim
        assert decompressed.shape[-1] == kv_cache.shape[-1]

    def test_runtime_adaptation(self):
        """Test that compression adapts to runtime pressure."""
        config = CompressionConfig(
            enabled=True,
            eviction_threshold=0.15,
            retention_top_k=1024,
            runtime_aware=True,
            approximation_method="int8",
        )
        compressor = CacheFlowKVCompressor(config)

        # Create dummy inputs
        kv_cache = torch.randn(1, 32, 2048, 128, dtype=torch.float16)
        attention_scores = torch.rand(1, 32, 2048, 1)

        # Compress with low pressure
        _, meta_low = compressor.compress(kv_cache, attention_scores, runtime_pressure=0.1)

        # Compress with high pressure
        _, meta_high = compressor.compress(kv_cache, attention_scores, runtime_pressure=0.9)

        # High pressure should evict more tokens
        assert meta_high["stage_a"]["tokens_evicted"] >= meta_low["stage_a"]["tokens_evicted"]

    def test_compression_stats(self):
        """Test statistics tracking."""
        config = CompressionConfig()
        compressor = CacheFlowKVCompressor(config)

        # Initial stats
        stats = compressor.get_stats()
        assert stats["total_compressions"] == 0

        # Run some compressions
        kv_cache = torch.randn(1, 32, 1024, 128, dtype=torch.float16)
        attention_scores = torch.rand(1, 32, 1024, 1)

        for _ in range(5):
            compressor.compress(kv_cache, attention_scores)

        # Check stats updated
        stats = compressor.get_stats()
        assert stats["total_compressions"] == 5

        # Reset stats
        compressor.reset_stats()
        stats = compressor.get_stats()
        assert stats["total_compressions"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
