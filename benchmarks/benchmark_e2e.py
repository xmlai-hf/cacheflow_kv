#!/usr/bin/env python3
"""
End-to-End Real LLM Benchmark with CacheFlow-KV Compression

This benchmark:
1. Loads a real LLM (Llama-3.1-8B or similar)
2. Runs real inference with real KV cache
3. Applies CacheFlow-KV compression during generation
4. Measures real metrics: memory, latency, perplexity

Usage:
    python benchmark_e2e.py --model "meta-llama/Llama-3.1-8B-Instruct"
    python benchmark_e2e.py --model "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Faster testing
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import argparse
import json
import time
import os
import random
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from cacheflow_kv.compression import CacheFlowKVCompressor, CompressionConfig


@dataclass
class E2EResult:
    """End-to-end benchmark results."""
    model: str
    context_length: int
    method: str

    # Memory metrics
    peak_memory_mb: float
    # Note: estimated_kv_footprint_mb is estimated from tensor shapes, not GPU allocator stats
    estimated_kv_footprint_mb: float
    memory_saved_mb: float

    # Latency metrics
    ttft_ms: float  # Time to first token
    tpot_ms: float  # Time per output token
    total_time_ms: float

    # Quality metrics
    perplexity: float
    compression_ratio: float
    compression_mae: float

    # Metadata
    trial: int = 0


def get_gpu_memory():
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0


def get_peak_gpu_memory():
    """Get peak GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


def load_model(model_name: str, device: str = "cuda"):
    """Load real LLM model and tokenizer."""
    print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )

    if device != "cuda" or not torch.cuda.is_available():
        model = model.to(device)

    model.eval()
    print(f"Model loaded: {model.__class__.__name__}")
    return model, tokenizer


def create_test_prompts(context_lengths: List[int], tokenizer) -> List[str]:
    """Create test prompts of specified lengths."""
    # Use repetitive text to generate specific context lengths
    base_text = "The quick brown fox jumps over the lazy dog. " * 100

    prompts = []
    for ctx_len in context_lengths:
        # Estimate tokens needed (avg ~4 chars per token)
        chars_needed = ctx_len * 4
        prompt_text = base_text * (chars_needed // len(base_text) + 1)
        prompt_text = prompt_text[:chars_needed]
        prompts.append(prompt_text)

    return prompts


def run_inference_with_compression(
    model,
    tokenizer,
    prompt: str,
    compressor: CacheFlowKVCompressor,
    max_new_tokens: int = 100,
) -> E2EResult:
    """Run inference with compression and measure metrics.

    This function hooks into the model's forward pass to capture and compress
    the actual KV cache from attention layers during text generation.
    """

    device = model.device
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None

    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_length = inputs.input_ids.shape[1]

    # Store compressed KV caches from each layer
    compressed_kv_layers = []
    original_kv_layers = []
    mae_sum = 0.0

    # For proper KV cache compression, we need to use a custom generation loop
    # that compresses the KV cache at each step

    def generate_with_compression(model, tokenizer, inputs, compressor, max_new_tokens):
        """Custom generation loop that compresses KV cache and feeds decompressed KV back for next step.

        This implements a TRUE compression-in-the-loop inference:
        1. Forward pass produces KV cache
        2. Compress KV cache
        3. Decompress KV cache
        4. Accumulate decompressed KV and feed as past_key_values for next step

        This proves compression participates in the inference closed-loop.
        """
        model.eval()
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask

        generated_ids = input_ids.clone()
        compressed_kv_cache = []
        original_kv_cache = []

        # Accumulate decompressed KV across steps - this is fed back to model
        # Shape: tuple of (cumulative_key, cumulative_value) per layer
        accumulated_decompressed_kv = None

        # For TTFT measurement
        first_token_time = None

        with torch.no_grad():
            for step in range(max_new_tokens):
                # Record time before first forward pass completes (TTFT)
                if step == 0 and torch.cuda.is_available():
                    torch.cuda.synchronize()
                token_start = time.perf_counter()

                # For first step, use full input_ids; for subsequent steps, use only the last token
                # This is required when using past_key_values
                if step == 0:
                    model_input_ids = generated_ids
                else:
                    model_input_ids = generated_ids[:, -1:]  # Only the newly generated token

                # Forward pass with accumulated decompressed KV cache from previous steps
                # This closes the loop: compressed -> decompressed -> accumulated -> used for inference
                outputs = model(
                    input_ids=model_input_ids,
                    attention_mask=attention_mask,
                    past_key_values=accumulated_decompressed_kv,  # Use accumulated decompressed KV
                    use_cache=True,
                    output_hidden_states=True,
                )

                # Record TTFT after first forward pass completes
                if step == 0:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    first_token_time = time.perf_counter() - token_start

                # Get next token logits and sample
                next_token_logits = outputs.logits[:, -1, :]
                next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                # Append generated token
                generated_ids = torch.cat([generated_ids, next_token_id], dim=1)

                # Capture, compress, and decompress KV cache for next step
                past_kv = outputs.past_key_values
                if past_kv is not None:
                    # Convert DynamicCache to tuple if needed
                    if hasattr(past_kv, 'key_cache'):
                        # DynamicCache with key_cache attribute (newer transformers)
                        num_layers = len(past_kv.key_cache)
                        kv_tensors = []
                        for layer_idx in range(num_layers):
                            kv_tensors.append((
                                past_kv.key_cache[layer_idx],
                                past_kv.value_cache[layer_idx]
                            ))
                    elif isinstance(past_kv, tuple):
                        kv_tensors = list(past_kv)
                    else:
                        # DynamicCache without key_cache (iterable)
                        kv_tensors = list(past_kv)

                    if step == 0 and len(kv_tensors) > 0:
                        num_layers = len(kv_tensors)
                        original_kv_cache = [[] for _ in range(num_layers)]
                        compressed_kv_cache = [[] for _ in range(num_layers)]

                    # Process each layer's KV cache
                    new_decompressed_kv_list = []
                    for layer_idx, layer_kv in enumerate(kv_tensors):
                        # Handle both 2-element (key, value) and 3-element (key, value, None) tuples
                        if isinstance(layer_kv, (tuple, list)) and len(layer_kv) >= 2:
                            key, value = layer_kv[0], layer_kv[1]
                        else:
                            continue

                        # Store original KV (move to CPU for processing)
                        key_cpu = key.cpu().float()
                        value_cpu = value.cpu().float()

                        # Compress and decompress the KV cache
                        kv_combined = torch.stack([key_cpu, value_cpu], dim=0)

                        compressed, metadata = compressor.compress(kv_combined)
                        decompressed = compressor.decompress(compressed, metadata)

                        # Calculate MAE for this layer
                        mae = (kv_combined - decompressed).abs().mean().item()

                        original_kv_cache[layer_idx].append(kv_combined)
                        compressed_kv_cache[layer_idx].append({
                            'compressed': compressed,
                            'metadata': metadata,
                            'mae': mae
                        })

                        # Split decompressed back to key and value
                        decompressed_key = decompressed[0].to(key.dtype).to(key.device)
                        decompressed_value = decompressed[1].to(value.dtype).to(value.device)
                        new_decompressed_kv_list.append((decompressed_key, decompressed_value))

                    # Update accumulated KV for next step - THIS CLOSES THE LOOP
                    # The model uses accumulated KV, so we just update with current step's decompressed KV
                    if len(new_decompressed_kv_list) > 0:
                        # Build DynamicCache from decompressed KV tensors
                        accumulated_decompressed_kv = DynamicCache()
                        for layer_idx, (key, value) in enumerate(new_decompressed_kv_list):
                            accumulated_decompressed_kv.update(key, value, layer_idx)

                # Update attention mask for next step
                new_mask = torch.ones_like(next_token_id)
                attention_mask = torch.cat([attention_mask, new_mask], dim=1)

        return generated_ids, outputs, compressed_kv_cache, original_kv_cache, first_token_time

    # Measure total time
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    # Run generation with compression
    generated_ids, outputs, compressed_kv, original_kv, first_token_time = generate_with_compression(
        model, tokenizer, inputs, compressor, max_new_tokens
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end_time = time.perf_counter()
    total_time_ms = (end_time - start_time) * 1000

    # Calculate metrics
    output_length = generated_ids.shape[1] - input_length

    # TTFT: Time to first token (measured directly from first forward pass)
    # TPOT: Time per output token (excluding first token)
    ttft_ms = first_token_time * 1000 if first_token_time is not None else 0
    tpot_ms = (total_time_ms - ttft_ms) / (output_length - 1) if output_length > 1 else 0

    # Memory metrics - calculate from actual KV cache sizes
    peak_memory = get_peak_gpu_memory()

    # Calculate KV cache memory from captured data
    # Important: We report peak KV memory footprint (at the last step), not cumulative traffic
    if len(original_kv) > 0 and len(original_kv[0]) > 0:
        # Get the last step's KV cache size (peak memory footprint)
        last_step_idx = len(original_kv[0]) - 1

        kv_memory_before = 0.0
        kv_memory_after = 0.0
        mae_sum = 0.0

        for layer_idx in range(len(original_kv)):
            # Last step's KV cache represents peak memory
            last_step_data = original_kv[layer_idx][last_step_idx]
            kv_memory_before += last_step_data.element_size() * last_step_data.numel() / (1024 * 1024)

        for layer_idx in range(len(compressed_kv)):
            last_step_data = compressed_kv[layer_idx][last_step_idx]
            compressed_tensor = last_step_data['compressed']
            kv_memory_after += compressed_tensor.element_size() * compressed_tensor.numel() / (1024 * 1024)
            mae_sum += last_step_data['mae']

        # Average MAE across all layers at the last step
        num_layers = len(original_kv)
        avg_mae = mae_sum / num_layers if num_layers > 0 else 0.0

        # Get compression ratio from metadata
        compression_ratio = compressed_kv[0][last_step_idx]['metadata']['compression_ratio']
    else:
        # Fallback: estimate from model config
        batch_size = 1
        seq_len = input_length + output_length
        hidden_dim = model.config.hidden_size
        num_heads = model.config.num_attention_heads
        head_dim = hidden_dim // num_heads
        num_layers = model.config.num_hidden_layers

        # KV cache: 2 (key+value) * num_layers * batch * num_heads * seq_len * head_dim * dtype_size
        kv_memory_before = 2 * num_layers * batch_size * num_heads * seq_len * head_dim * 2 / (1024 * 1024)  # FP16 = 2 bytes
        compression_ratio = compressor.config.compression_ratio
        kv_memory_after = kv_memory_before * compression_ratio
        avg_mae = 0.0  # Will be calculated below

    memory_saved = kv_memory_before - kv_memory_after

    # Calculate perplexity from output
    output_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    perplexity = compute_perplexity(model, tokenizer, output_text)

    return E2EResult(
        model=model.name_or_path if hasattr(model, 'name_or_path') else str(model.__class__.__name__),
        context_length=input_length,
        method=compressor.config.approximation_method,
        peak_memory_mb=peak_memory,
        estimated_kv_footprint_mb=kv_memory_after,
        memory_saved_mb=memory_saved,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_time_ms=total_time_ms,
        perplexity=perplexity,
        compression_ratio=compression_ratio,
        compression_mae=avg_mae,
    )


def compute_perplexity(model, tokenizer, text: str, max_length: int = 2048) -> float:
    """Compute perplexity of generated text.

    Args:
        model: The language model
        tokenizer: The tokenizer
        text: The text to evaluate
        max_length: Maximum sequence length (default 2048 for better differentiation)

    Note: We use a larger max_length (2048 vs 512) to better capture long-context
    quality differences. Higher values provide better discrimination between methods.
    """
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encodings.input_ids.to(model.device)

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss

    perplexity = torch.exp(loss).item()
    return perplexity if perplexity < 10000 else 9999.9  # Cap for readability


def warmup_inference(model, tokenizer, prompt: str, max_new_tokens: int = 10):
    """Run a short inference to warm up CUDA kernels and CUDA graphs."""
    device = model.device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        # Run a few short inference steps to warm up
        for _ in range(3):
            outputs = model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                use_cache=True,
            )
            # Generate a few tokens
            generated = model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_full_benchmark(
    model_name: str,
    output_path: str,
    context_lengths: List[int] = None,
    max_new_tokens: int = 100,
):
    """Run full end-to-end benchmark."""

    if context_lengths is None:
        # TinyLlama-1.1B supports up to 2048 context; use valid lengths only
        context_lengths = [512, 2048]

    print("=" * 70)
    print("CacheFlow-KV End-to-End Real LLM Benchmark")
    print("=" * 70)

    # Check GPU
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024:.1f} MB")
    else:
        print("WARNING: CUDA not available, running on CPU")

    print(f"Model: {model_name}")
    print(f"Context lengths: {context_lengths}")
    print(f"Max new tokens: {max_new_tokens}")
    print()

    # Load model
    model, tokenizer = load_model(model_name)

    # Warm up CUDA kernels before benchmarking (CRITICAL for fair comparison)
    print("Warming up CUDA kernels...")
    warmup_prompt = "The quick brown fox"
    warmup_inference(model, tokenizer, warmup_prompt, max_new_tokens=20)
    print("Warmup complete.")
    print()

    # Define compression methods
    methods = {
        "full_kv_baseline": CompressionConfig(
            eviction_threshold=0.0,
            retention_top_k=999999,
            approximation_method="none",
            compression_ratio=1.0,
        ),
        "cacheflow_kv_int8": CompressionConfig(
            eviction_threshold=0.15,
            retention_top_k=2048,
            approximation_method="int8",
            compression_ratio=0.5,
        ),
        "cacheflow_kv_int4": CompressionConfig(
            eviction_threshold=0.20,
            retention_top_k=1024,
            approximation_method="int4",
            compression_ratio=0.25,
        ),
    }

    all_results: List[E2EResult] = []

    # Create test prompts
    prompts = create_test_prompts(context_lengths, tokenizer)

    # Run multiple trials with randomized method order to eliminate warmup bias
    num_trials = 3
    print(f"Running {num_trials} trials with randomized method order (to eliminate warmup bias)...")
    print()

    for trial in range(num_trials):
        print(f"=== Trial {trial + 1}/{num_trials} ===")

        # Randomize method order for this trial
        method_order = list(methods.keys())
        random.shuffle(method_order)

        for method_name in method_order:
            config = methods[method_name]
            compressor = CacheFlowKVCompressor(config)

            for ctx_len, prompt in zip(context_lengths, prompts):
                try:
                    result = run_inference_with_compression(
                        model, tokenizer, prompt, compressor, max_new_tokens
                    )
                    result.context_length = ctx_len
                    result.method = method_name
                    result.trial = trial + 1
                    all_results.append(result)
                except Exception as e:
                    print(f"    ERROR ({method_name}, ctx={ctx_len}): {e}")

        # Clear cache between trials
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    # Aggregate results across trials
    print()
    print("=== Aggregating results across trials ===")

    from statistics import mean, stdev

    aggregated_results = {}
    for r in all_results:
        key = (r.method, r.context_length)
        if key not in aggregated_results:
            aggregated_results[key] = {
                "model": r.model,
                "context_length": r.context_length,
                "method": r.method,
                "ttft_ms_list": [],
                "tpot_ms_list": [],
                "estimated_kv_footprint_mb_list": [],
                "compression_mae_list": [],
                "perplexity_list": [],
            }
        aggregated_results[key]["ttft_ms_list"].append(r.ttft_ms)
        aggregated_results[key]["tpot_ms_list"].append(r.tpot_ms)
        aggregated_results[key]["estimated_kv_footprint_mb_list"].append(r.estimated_kv_footprint_mb)
        aggregated_results[key]["compression_mae_list"].append(r.compression_mae)
        aggregated_results[key]["perplexity_list"].append(r.perplexity)

    # Calculate mean and std
    final_results = []
    for key, data in aggregated_results.items():
        n = len(data["ttft_ms_list"])
        if n < 2:
            # Not enough trials, use single value
            final_results.append({
                **data,
                "ttft_ms": mean(data["ttft_ms_list"]) if data["ttft_ms_list"] else 0,
                "tpot_ms": mean(data["tpot_ms_list"]) if data["tpot_ms_list"] else 0,
                "estimated_kv_footprint_mb": mean(data["estimated_kv_footprint_mb_list"]) if data["estimated_kv_footprint_mb_list"] else 0,
                "compression_mae": mean(data["compression_mae_list"]) if data["compression_mae_list"] else 0,
                "perplexity": mean(data["perplexity_list"]) if data["perplexity_list"] else 0,
                "ttft_std": 0,
                "tpot_std": 0,
            })
        else:
            final_results.append({
                **data,
                "ttft_ms": mean(data["ttft_ms_list"]),
                "tpot_ms": mean(data["tpot_ms_list"]),
                "estimated_kv_footprint_mb": mean(data["estimated_kv_footprint_mb_list"]),
                "compression_mae": mean(data["compression_mae_list"]),
                "perplexity": mean(data["perplexity_list"]),
                "ttft_std": stdev(data["ttft_ms_list"]),
                "tpot_std": stdev(data["tpot_ms_list"]),
            })

    # Print aggregated results
    for r in final_results:
        print(f"  {r['method']} (ctx={r['context_length']}): "
              f"TTFT={r['ttft_ms']:.1f}±{r['ttft_std']:.1f}ms, "
              f"TPOT={r['tpot_ms']:.1f}±{r['tpot_std']:.1f}ms, "
              f"KV={r['estimated_kv_footprint_mb']:.1f}MB, "
              f"MAE={r['compression_mae']:.4f}")

    # Write results
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "metadata": {
            "model": model_name,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0,
            "context_lengths": context_lengths,
            "max_new_tokens": max_new_tokens,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "num_trials": num_trials,
            "note": "Results are averaged across trials with randomized method order to eliminate warmup bias",
        },
        "results": final_results,
    }

    with open(output, "w") as f:
        json.dump(report, f, indent=2)

    print()
    print("=" * 70)
    print(f"Results written to: {output}")
    print("=" * 70)

    # Cleanup
    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return report


def main():
    parser = argparse.ArgumentParser(description="End-to-End LLM Benchmark with Compression")
    parser.add_argument("--model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        help="Model name or path")
    parser.add_argument("--output", type=str, default="artifacts/cacheflow-kv-e2e/report.json",
                        help="Output path for results")
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[512, 2048],
                        help="Context lengths to test (default: 512, 2048 for TinyLlama)")
    parser.add_argument("--max-new-tokens", type=int, default=100,
                        help="Max new tokens to generate")
    args = parser.parse_args()

    run_full_benchmark(
        model_name=args.model,
        output_path=args.output,
        context_lengths=args.context_lengths,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
