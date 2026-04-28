"""
CacheFlow-KV: Co-Designed Two-Stage KV Cache Compression with Serving Runtime

This package provides:
- Evaluation harness for vLLM and SGLang
- Reference implementations for engine integration
- Configuration and benchmark utilities
"""

from .vllm_integration import (
    CacheFlowKVWrapper,
    CacheFlowKVConfig,
    create_vllm_cacheflow_wrapper,
)
from .sglang_integration import (
    CacheFlowKVSGLangWrapper,
    CacheFlowKVSGLangConfig,
    create_sglang_cacheflow_wrapper,
)

__version__ = "0.1.0"
__all__ = [
    # vLLM integration
    "CacheFlowKVWrapper",
    "CacheFlowKVConfig",
    "create_vllm_cacheflow_wrapper",
    # SGLang integration
    "CacheFlowKVSGLangWrapper",
    "CacheFlowKVSGLangConfig",
    "create_sglang_cacheflow_wrapper",
]
