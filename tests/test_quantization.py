"""
Unit tests for CacheFlow-KV quantization module.
"""

import pytest
import torch
from cacheflow_kv.quantization import (
    quantize_kv_int8,
    dequantize_kv_int8,
    quantize_kv_int4,
    dequantize_kv_int4,
    quantize_kv,
    dequantize_kv,
    QuantizedTensor,
)


class TestINT8Quantization:
    """Tests for INT8 quantization."""

    def test_quantize_int8_basic(self):
        """Test basic INT8 quantization."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv_int8(kv)

        assert isinstance(qkv, QuantizedTensor)
        assert qkv.data.dtype == torch.int8
        assert qkv.dtype == "int8"
        assert qkv.data.shape == kv.shape

    def test_dequantize_int8_basic(self):
        """Test basic INT8 dequantization."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv_int8(kv)
        kv_reconstructed = dequantize_kv_int8(qkv)

        assert kv_reconstructed.shape == kv.shape
        assert kv_reconstructed.dtype == kv.dtype

    def test_quantization_error(self):
        """Test quantization reconstruction error."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv_int8(kv)
        kv_reconstructed = dequantize_kv_int8(qkv)

        # Mean absolute error should be small
        mae = (kv - kv_reconstructed).abs().mean()
        assert mae < 0.01  # INT8 should have very low error

        # Max error should also be reasonable
        max_error = (kv - kv_reconstructed).abs().max()
        assert max_error < 0.1

    def test_per_channel_quantization(self):
        """Test per-channel INT8 quantization."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv_int8(kv, per_channel=True)

        assert isinstance(qkv, QuantizedTensor)
        assert qkv.scale.shape[-1] == kv.shape[-1]

    def test_quantize_int8_range(self):
        """Test that quantized values are in valid INT8 range."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16) * 10  # Large values

        qkv = quantize_kv_int8(kv)

        assert qkv.data.min() >= -128
        assert qkv.data.max() <= 127


class TestINT4Quantization:
    """Tests for INT4 quantization."""

    def test_quantize_int4_basic(self):
        """Test basic INT4 quantization."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv_int4(kv)

        assert isinstance(qkv, QuantizedTensor)
        assert qkv.dtype == "int4"
        # Packed: 2 INT4 values per byte
        assert qkv.data.dtype == torch.uint8

    def test_dequantize_int4_basic(self):
        """Test basic INT4 dequantization."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv_int4(kv)
        kv_reconstructed = dequantize_kv_int4(qkv)

        assert kv_reconstructed.shape == kv.shape
        assert kv_reconstructed.dtype == kv.dtype

    def test_int4_quantization_error(self):
        """Test INT4 quantization reconstruction error."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv_int4(kv)
        kv_reconstructed = dequantize_kv_int4(qkv)

        # INT4 has higher error than INT8 but should still be reasonable
        # For standard normal distribution, INT4 MAE is typically ~0.14
        mae = (kv - kv_reconstructed).abs().mean()
        assert mae < 0.20  # INT4 error higher than INT8 (~0.01)

    def test_int4_size_reduction(self):
        """Test INT4 size reduction."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv_int4(kv)

        # INT4 packed should be ~4x smaller than float16
        original_bytes = kv.numel() * kv.element_size()
        compressed_bytes = qkv.data.numel() * qkv.data.element_size()

        assert compressed_bytes < original_bytes * 0.35  # Some overhead but ~4x reduction


class TestGenericQuantization:
    """Tests for generic quantization interface."""

    def test_quantize_kv_int8(self):
        """Test generic quantize_kv with int8."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv(kv, method="int8")

        assert qkv.dtype == "int8"

    def test_quantize_kv_int4(self):
        """Test generic quantize_kv with int4."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv = quantize_kv(kv, method="int4")

        assert qkv.dtype == "int4"

    def test_quantize_kv_invalid_method(self):
        """Test quantize_kv with invalid method."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        with pytest.raises(ValueError, match="Unknown quantization method"):
            quantize_kv(kv, method="invalid")

    def test_dequantize_kv(self):
        """Test generic dequantize_kv."""
        kv = torch.randn(2, 4, 100, 64, dtype=torch.float16)

        qkv_int8 = quantize_kv(kv, method="int8")
        reconstructed_int8 = dequantize_kv(qkv_int8)

        assert reconstructed_int8.shape == kv.shape

        qkv_int4 = quantize_kv(kv, method="int4")
        reconstructed_int4 = dequantize_kv(qkv_int4)

        assert reconstructed_int4.shape == kv.shape


class TestBlockQuantization:
    """Tests for block-wise quantization."""

    def test_quantize_kv_blocks(self):
        """Test block-wise quantization."""
        from cacheflow_kv.quantization import quantize_kv_blocks

        # Create block-structured KV cache
        kv_blocks = torch.randn(32, 64, 2, 8, 64, dtype=torch.float16)

        qkv_blocks, scales = quantize_kv_blocks(kv_blocks, method="int8", block_size=64)

        assert qkv_blocks.shape == kv_blocks.shape
        assert qkv_blocks.dtype == torch.int8
        assert scales.shape[0] == kv_blocks.shape[0]  # One scale per block


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
