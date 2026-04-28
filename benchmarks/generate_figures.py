#!/usr/bin/env python3
"""
Generate publication-quality figures from CacheFlow-KV benchmark results.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Set publication-quality style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman', 'DejaVu Serif'],
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.figsize': (8, 5),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.pad_inches': 0.05,
})

# Load results
results_path = Path("artifacts/cacheflow-kv-real/report.json")
with open(results_path) as f:
    data = json.load(f)

summary = data["summary"]
metadata = data["metadata"]

# Method display names and colors
method_names = {
    "full_kv_baseline": "Full-KV Baseline",
    "cacheflow_kv_full": "CacheFlow-KV-Full",
    "cacheflow_kv_aggressive": "CacheFlow-KV-Agg",
    "rocketkv_style": "RocketKV-Style",
}

method_colors = {
    "full_kv_baseline": "#4472C4",
    "cacheflow_kv_full": "#548235",
    "cacheflow_kv_aggressive": "#ED7D31",
    "rocketkv_style": "#A5A5A5",
}

context_lengths = metadata["context_lengths"]
context_labels = ["4K", "16K", "64K"]

# Extract methods from summary keys
methods = list(set(key.split("::")[0] for key in summary.keys()))

# =============================================================================
# Figure 1: Memory Usage Comparison (Bar Chart)
# =============================================================================
print("Generating Figure 1: Memory Usage Comparison...")

fig1, ax1 = plt.subplots(figsize=(7, 4.5))

x = np.arange(len(context_labels))
width = 0.2

for i, method in enumerate(methods):
    memories = [summary[f"{method}::{ctx}"]["memory_mean_mb"] for ctx in context_lengths]
    ax1.bar(x + i * width, memories, width,
            label=method_names[method],
            color=method_colors[method],
            edgecolor='black',
            linewidth=0.5)

ax1.set_xlabel("Context Length")
ax1.set_ylabel("GPU Memory Usage (MB)")
ax1.set_title("KV Cache Memory Usage Across Methods")
ax1.set_xticks(x + width * 1.5)
ax1.set_xticklabels(context_labels)
ax1.legend(loc="upper left", frameon=True, edgecolor='black', framealpha=0.9)
ax1.grid(axis='y', linestyle='--', alpha=0.3)

# Add value labels on bars
for i, method in enumerate(methods):
    memories = [summary[f"{method}::{ctx}"]["memory_mean_mb"] for ctx in context_lengths]
    for j, mem in enumerate(memories):
        ax1.text(x[j] + i * width, mem + 5, f'{mem:.0f}',
                 ha='center', va='bottom', fontsize=8)

plt.tight_layout()
output_dir = Path("artifacts/cacheflow-kv-real/figures")
output_dir.mkdir(parents=True, exist_ok=True)
fig1.savefig(output_dir / "memory_comparison.png", dpi=300)
fig1.savefig(output_dir / "memory_comparison.pdf", format='pdf', bbox_inches='tight')
plt.close(fig1)
print(f"  Saved: {output_dir / 'memory_comparison.png'} and .pdf")

# =============================================================================
# Figure 2: Quality Comparison - MAE (Line Plot)
# =============================================================================
print("Generating Figure 2: Quality Comparison (MAE)...")

fig2, ax2 = plt.subplots(figsize=(7, 4.5))

for method in methods:
    maes = [summary[f"{method}::{ctx}"]["mae_mean"] for ctx in context_lengths]
    marker = 'o' if method != "full_kv_baseline" else 's'
    ax2.plot(context_labels, maes, marker=marker, markersize=8,
             label=method_names[method],
             color=method_colors[method],
             linewidth=2,
             linestyle='-')

ax2.set_xlabel("Context Length")
ax2.set_ylabel("Mean Absolute Error (MAE)")
ax2.set_title("Reconstruction Quality Across Context Lengths")
ax2.legend(loc="upper right", frameon=True, edgecolor='black', framealpha=0.9)
ax2.grid(axis='both', linestyle='--', alpha=0.3)
ax2.set_yscale('log')

# Add value labels
for method in methods:
    maes = [summary[f"{method}::{ctx}"]["mae_mean"] for ctx in context_lengths]
    for j, mae in enumerate(maes):
        ax2.text(j, mae * 1.1, f'{mae:.4f}', ha='center', va='bottom', fontsize=7)

plt.tight_layout()
fig2.savefig(output_dir / "quality_comparison.png", dpi=300)
fig2.savefig(output_dir / "quality_comparison.pdf", format='pdf', bbox_inches='tight')
plt.close(fig2)
print(f"  Saved: {output_dir / 'quality_comparison.png'} and .pdf")

# =============================================================================
# Figure 3: Memory-Quality Tradeoff (Scatter Plot)
# =============================================================================
print("Generating Figure 3: Memory-Quality Tradeoff...")

fig3, ax3 = plt.subplots(figsize=(7, 5))

for method in methods:
    memories = []
    maes = []
    for ctx in context_lengths:
        key = f"{method}::{ctx}"
        memories.append(summary[key]["memory_mean_mb"])
        maes.append(summary[key]["mae_mean"])

    ax3.scatter(memories, maes,
                s=150,
                label=method_names[method],
                color=method_colors[method],
                edgecolors='black',
                linewidth=0.5,
                marker='o' if method != "full_kv_baseline" else 's')

    # Connect points for same method with line
    ax3.plot(memories, maes,
             color=method_colors[method],
             linestyle='--',
             alpha=0.4,
             linewidth=1)

ax3.set_xlabel("GPU Memory Usage (MB)")
ax3.set_ylabel("Mean Absolute Error (MAE)")
ax3.set_title("Memory-Quality Tradeoff")
ax3.legend(loc="upper right", frameon=True, edgecolor='black', framealpha=0.9)
ax3.grid(axis='both', linestyle='--', alpha=0.3)
ax3.set_xscale('log')
ax3.set_yscale('log')

# Annotate each point with context length
for method in methods:
    for j, ctx in enumerate(context_lengths):
        key = f"{method}::{ctx}"
        mem = summary[key]["memory_mean_mb"]
        mae = summary[key]["mae_mean"]
        ax3.annotate(f"{context_labels[j]}", (mem, mae),
                     textcoords="offset points",
                     xytext=(5, 5),
                     fontsize=8,
                     alpha=0.7)

plt.tight_layout()
fig3.savefig(output_dir / "tradeoff_analysis.png", dpi=300)
fig3.savefig(output_dir / "tradeoff_analysis.pdf", format='pdf', bbox_inches='tight')
plt.close(fig3)
print(f"  Saved: {output_dir / 'tradeoff_analysis.png'} and .pdf")

# =============================================================================
# Figure 4: Compression Latency Breakdown (Grouped Bar)
# =============================================================================
print("Generating Figure 4: Compression Latency...")

fig4, ax4 = plt.subplots(figsize=(7, 4.5))

x = np.arange(len(context_labels))
width = 0.2

for i, method in enumerate(methods):
    latencies = [summary[f"{method}::{ctx}"]["compress_time_mean_ms"] for ctx in context_lengths]
    ax4.bar(x + i * width, latencies, width,
            label=method_names[method],
            color=method_colors[method],
            edgecolor='black',
            linewidth=0.5)

ax4.set_xlabel("Context Length")
ax4.set_ylabel("Compression Latency (ms)")
ax4.set_title("Compression Overhead Across Methods")
ax4.set_yscale('log')
ax4.set_xticks(x + width * 1.5)
ax4.set_xticklabels(context_labels)
ax4.legend(loc="upper left", frameon=True, edgecolor='black', framealpha=0.9)
ax4.grid(axis='y', linestyle='--', alpha=0.3)

# Add value labels
for i, method in enumerate(methods):
    latencies = [summary[f"{method}::{ctx}"]["compress_time_mean_ms"] for ctx in context_lengths]
    for j, lat in enumerate(latencies):
        ax4.text(x[j] + i * width, lat * 1.5, f'{lat:.2f}',
                 ha='center', va='bottom', fontsize=7)

plt.tight_layout()
fig4.savefig(output_dir / "latency_comparison.png", dpi=300)
fig4.savefig(output_dir / "latency_comparison.pdf", format='pdf', bbox_inches='tight')
plt.close(fig4)
print(f"  Saved: {output_dir / 'latency_comparison.png'} and .pdf")

# =============================================================================
# Figure 5: Combined - Memory & Quality (Dual-axis)
# =============================================================================
print("Generating Figure 5: Combined Memory & Quality (16K context)...")

fig5, ax5 = plt.subplots(figsize=(8, 5))

# Focus on 16K context for clarity
ctx_focus = "16384"
ctx_label = "16K"

methods_order = ["full_kv_baseline", "rocketkv_style", "cacheflow_kv_full", "cacheflow_kv_aggressive"]
x_pos = np.arange(len(methods_order))

# Memory bars
memories = [summary[f"{m}::{ctx_focus}"]["memory_mean_mb"] for m in methods_order]
bars = ax5.bar(x_pos, memories, width=0.6,
               color=[method_colors[m] for m in methods_order],
               edgecolor='black', linewidth=0.5,
               label="Memory Usage")

ax5.set_xlabel("Method")
ax5.set_ylabel("GPU Memory (MB)", color=method_colors["full_kv_baseline"])
ax5.set_title(f"Memory & Quality Comparison ({ctx_label} Context)")
ax5.set_xticks(x_pos)
ax5.set_xticklabels([method_names[m] for m in methods_order], rotation=15, ha='right')
ax5.grid(axis='y', linestyle='--', alpha=0.3)

# MAE line on secondary axis
ax6 = ax5.twinx()
maes = [summary[f"{m}::{ctx_focus}"]["mae_mean"] for m in methods_order]
ax6.plot(x_pos, maes, color='#8B0000', marker='o', markersize=10,
         linewidth=2, label="MAE")
ax6.set_ylabel("Mean Absolute Error (MAE)", color='#8B0000')
ax6.set_yscale('log')

# Add value labels
for i, (mem, mae) in enumerate(zip(memories, maes)):
    ax5.text(i, mem + 3, f'{mem:.0f} MB', ha='center', va='bottom', fontsize=9)
    ax6.text(i, mae * 0.8, f'MAE={mae:.4f}', ha='center', va='top', fontsize=8, color='#8B0000')

# Combined legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color=method_colors["full_kv_baseline"], lw=4, label="Memory Usage"),
    Line2D([0], [0], color='#8B0000', marker='o', lw=2, label="MAE"),
]
ax5.legend(handles=legend_elements, loc="upper left", frameon=True, edgecolor='black', framealpha=0.9)

plt.tight_layout()
fig5.savefig(output_dir / "combined_16k.png", dpi=300)
fig5.savefig(output_dir / "combined_16k.pdf", format='pdf', bbox_inches='tight')
plt.close(fig5)
print(f"  Saved: {output_dir / 'combined_16k.png'} and .pdf")

print("\n" + "="*70)
print("All figures generated successfully!")
print(f"Output directory: {output_dir.absolute()}")
print("="*70)

# Print summary stats for paper
print("\nKey statistics for paper:")
print("-" * 70)
for method in methods_order:
    for ctx in context_lengths:
        key = f"{method}::{ctx}"
        s = summary[key]
        ctx_short = {4096: "4K", 16384: "16K", 65536: "64K"}[ctx]
        print(f"{method_names[method]:<25} {ctx_short}: Memory={s['memory_mean_mb']:.1f}MB, "
              f"MAE={s['mae_mean']:.6f}, Latency={s['compress_time_mean_ms']:.3f}ms")
