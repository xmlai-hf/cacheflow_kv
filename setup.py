"""
CacheFlow-KV: Co-Designed Two-Stage KV Cache Compression with Serving Runtime Optimization

Setup script for installing the cacheflow_kv package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text(encoding="utf-8")
else:
    long_description = ""

# Package metadata
NAME = "cacheflow_kv"
VERSION = "0.1.0"
DESCRIPTION = "Co-Designed Two-Stage KV Cache Compression with Serving Runtime Optimization"
URL = "https://github.com/xmlai-hf/cacheflow_kv"
AUTHOR = "TianYi Lai"
LICENSE = "MIT"

# Minimum requirements
REQUIRED = [
    "torch>=2.0.0",
    "numpy>=1.24.0",
    "pyyaml>=6.0",
]

# Optional dependencies
EXTRAS = {
    "dev": [
        "pytest>=7.0.0",
        "matplotlib>=3.7.0",
    ],
    "eval": [
        "datasets>=2.14.0",
        "requests>=2.31.0",
    ],
    "vllm": [
        "vllm>=0.5.0",
    ],
    "sglang": [
        "sglang>=0.3.0",
    ],
}

# Python version requirement
PYTHON_REQUIRES = ">=3.9"

setup(
    name=NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=long_description,
    long_description_content_type="text/markdown",
    author=AUTHOR,
    url=URL,
    license=LICENSE,
    packages=find_packages(),
    python_requires=PYTHON_REQUIRES,
    install_requires=REQUIRED,
    extras_require=EXTRAS,
)
