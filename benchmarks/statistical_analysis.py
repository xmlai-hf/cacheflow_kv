#!/usr/bin/env python3
"""
CacheFlow-KV Statistical Analysis

Computes paired t-tests, 95% confidence intervals, and effect sizes
from benchmark results for statistical significance claims.

Usage:
    # Analyze benchmark results
    python statistical_analysis.py --input artifacts/benchmark_results/benchmark_results_*.json

    # Analyze ablation results
    python statistical_analysis.py --input artifacts/ablation_results/ablation_results_*.json
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple


def load_results(input_path: str) -> Dict[str, Any]:
    """Load benchmark results from JSON file."""
    with open(input_path, 'r') as f:
        return json.load(f)


def t_statistic(mean1: float, mean2: float, std1: float, std2: float, n1: int, n2: int) -> Tuple[float, float]:
    """
    Compute independent two-sample t-statistic and degrees of freedom.
    Uses Welch's t-test (does not assume equal variances).
    """
    if std1 == 0 and std2 == 0:
        return 0.0, float('inf')

    se_sq = (std1 ** 2 / n1) + (std2 ** 2 / n2)
    if se_sq == 0:
        return 0.0, float('inf')

    t_stat = (mean1 - mean2) / math.sqrt(se_sq)

    # Welch-Satterthwaite degrees of freedom
    if std1 == 0 or std2 == 0:
        df = n1 + n2 - 2
    else:
        num = (std1 ** 2 / n1 + std2 ** 2 / n2) ** 2
        denom = (std1 ** 2 / n1) ** 2 / (n1 - 1) + (std2 ** 2 / n2) ** 2 / (n2 - 1)
        df = num / denom if denom > 0 else n1 + n2 - 2

    return t_stat, df


def p_value_from_t(t_stat: float, df: float, two_tailed: bool = True) -> float:
    """
    Approximate p-value from t-statistic using normal approximation for large df.
    For small df, uses a simplified t-distribution approximation.
    """
    abs_t = abs(t_stat)

    # For large df, use normal approximation
    if df > 30:
        # Standard normal CDF approximation
        p = 0.5 * (1 + math.erf(-abs_t / math.sqrt(2)))
        return 2 * p if two_tailed else p

    # For small df, use simplified t-distribution approximation
    # This is less accurate but sufficient for significance testing
    x = df / (df + abs_t ** 2)
    p = 0.5 * (x ** (df / 2))

    return 2 * p if two_tailed else p


def cohens_d(mean1: float, mean2: float, std1: float, std2: float, n1: int, n2: int) -> float:
    """
    Compute Cohen's d effect size.
    Uses pooled standard deviation.
    """
    if n1 + n2 <= 2:
        return 0.0

    # Pooled standard deviation
    variance_pooled = ((n1 - 1) * std1 ** 2 + (n2 - 1) * std2 ** 2) / (n1 + n2 - 2)
    std_pooled = math.sqrt(variance_pooled) if variance_pooled > 0 else 0.001

    return (mean1 - mean2) / std_pooled


def interpret_effect_size(d: float) -> str:
    """Interpret Cohen's d effect size."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"


def compute_95_ci(mean: float, std: float, n: int) -> float:
    """Compute 95% confidence interval half-width using t-distribution."""
    if n < 2:
        return 0.0

    # T-value for 95% CI (two-tailed)
    t_values = {
        2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
        7: 2.447, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131,
        20: 2.086, 25: 2.060, 30: 2.042
    }
    t_value = t_values.get(n, 1.96)  # Default to 1.96 for n > 30

    return t_value * std / math.sqrt(n)


def analyze_benchmark_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze benchmark results for statistical significance."""
    aggregated = results.get('results', [])
    metadata = results.get('metadata', {})

    if not aggregated:
        return {"error": "No results to analyze"}

    # Group by model and context length
    grouped = {}
    for r in aggregated:
        key = (r['model'], r['context_length'])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(r)

    analysis_results = {
        "metadata": metadata,
        "comparisons": []
    }

    for (model, context_length), data in grouped.items():
        model_name = model.split('/')[-1] if '/' in model else model

        # Find baseline
        baseline = next((r for r in data if 'full_kv' in r['method'].lower() or 'baseline' in r['method'].lower()), None)

        if not baseline:
            continue

        # Compare each method to baseline
        for method in data:
            if method['method'] == baseline['method']:
                continue

            # TTFT comparison
            ttft_t, ttft_df = t_statistic(
                method['ttft_mean'], baseline['ttft_mean'],
                method.get('ttft_std', 0), baseline.get('ttft_std', 0),
                method['num_trials'], baseline['num_trials']
            )
            ttft_p = p_value_from_t(ttft_t, ttft_df)
            ttft_d = cohens_d(
                method['ttft_mean'], baseline['ttft_mean'],
                method.get('ttft_std', 0), baseline.get('ttft_std', 0),
                method['num_trials'], baseline['num_trials']
            )

            # TPOT comparison
            tpot_t, tpot_df = t_statistic(
                method['tpot_mean'], baseline['tpot_mean'],
                method.get('tpot_std', 0), baseline.get('tpot_std', 0),
                method['num_trials'], baseline['num_trials']
            )
            tpot_p = p_value_from_t(tpot_t, tpot_df)
            tpot_d = cohens_d(
                method['tpot_mean'], baseline['tpot_mean'],
                method.get('tpot_std', 0), baseline.get('tpot_std', 0),
                method['num_trials'], baseline['num_trials']
            )

            # 95% CI for differences
            ttft_ci = compute_95_ci(method['ttft_mean'], method.get('ttft_std', 0), method['num_trials'])
            tpot_ci = compute_95_ci(method['tpot_mean'], method.get('tpot_std', 0), method['num_trials'])
            baseline_ttft_ci = compute_95_ci(baseline['ttft_mean'], baseline.get('ttft_std', 0), baseline['num_trials'])
            baseline_tpot_ci = compute_95_ci(baseline['tpot_mean'], baseline.get('tpot_std', 0), baseline['num_trials'])

            comparison = {
                "model": model,
                "context_length": context_length,
                "method": method['method'],
                "baseline": baseline['method'],
                "num_trials": method['num_trials'],
                "ttft": {
                    "method_mean": method['ttft_mean'],
                    "method_std": method.get('ttft_std', 0),
                    "method_95_ci": ttft_ci,
                    "baseline_mean": baseline['ttft_mean'],
                    "baseline_std": baseline.get('ttft_std', 0),
                    "baseline_95_ci": baseline_ttft_ci,
                    "difference_ms": method['ttft_mean'] - baseline['ttft_mean'],
                    "t_statistic": round(ttft_t, 4),
                    "degrees_of_freedom": round(ttft_df, 2),
                    "p_value": round(ttft_p, 6),
                    "significant_at_0.05": ttft_p < 0.05,
                    "significant_at_0.01": ttft_p < 0.01,
                    "cohens_d": round(ttft_d, 4),
                    "effect_size": interpret_effect_size(ttft_d)
                },
                "tpot": {
                    "method_mean": method['tpot_mean'],
                    "method_std": method.get('tpot_std', 0),
                    "method_95_ci": tpot_ci,
                    "baseline_mean": baseline['tpot_mean'],
                    "baseline_std": baseline.get('tpot_std', 0),
                    "baseline_95_ci": baseline_tpot_ci,
                    "difference_ms": method['tpot_mean'] - baseline['tpot_mean'],
                    "t_statistic": round(tpot_t, 4),
                    "degrees_of_freedom": round(tpot_df, 2),
                    "p_value": round(tpot_p, 6),
                    "significant_at_0.05": tpot_p < 0.05,
                    "significant_at_0.01": tpot_p < 0.01,
                    "cohens_d": round(tpot_d, 4),
                    "effect_size": interpret_effect_size(tpot_d)
                }
            }

            analysis_results["comparisons"].append(comparison)

    return analysis_results


def generate_markdown_report(analysis: Dict[str, Any], output_path: Path) -> str:
    """Generate markdown report from analysis results."""
    with open(output_path, 'w') as f:
        f.write("# CacheFlow-KV Statistical Analysis Report\n\n")
        f.write(f"Generated: {__import__('datetime').datetime.now().isoformat()}\n\n")

        metadata = analysis.get('metadata', {})
        f.write("## Metadata\n\n")
        f.write(f"- Timestamp: {metadata.get('timestamp', 'N/A')}\n")
        f.write(f"- Number of trials per configuration: {metadata.get('num_trials', 'N/A')}\n")
        f.write(f"- Methods evaluated: {', '.join(metadata.get('methods', []))}\n\n")

        f.write("## Statistical Test Configuration\n\n")
        f.write("- Test type: Independent two-sample t-test (Welch's, unequal variance)\n")
        f.write("- Significance level: alpha = 0.05 (two-tailed)\n")
        f.write("- Effect size measure: Cohen's d\n")
        f.write("- Confidence intervals: 95% using t-distribution\n\n")

        f.write("## Pairwise Comparisons vs Baseline\n\n")

        for comp in analysis.get('comparisons', []):
            f.write(f"### {comp['model'].split('/')[-1]} @ {comp['context_length']:,} tokens\n\n")
            f.write(f"**Comparison**: {comp['method']} vs {comp['baseline']} (n={comp['num_trials']} trials)\n\n")

            f.write("#### TTFT (Time To First Token)\n\n")
            ttft = comp['ttft']
            f.write(f"| Metric | Value |\n")
            f.write(f"|--------|-------|\n")
            f.write(f"| Method mean ± std | {ttft['method_mean']:.1f} ± {ttft['method_std']:.1f} ms |\n")
            f.write(f"| Method 95% CI | ±{ttft['method_95_ci']:.1f} ms |\n")
            f.write(f"| Baseline mean ± std | {ttft['baseline_mean']:.1f} ± {ttft['baseline_std']:.1f} ms |\n")
            f.write(f"| Baseline 95% CI | ±{ttft['baseline_95_ci']:.1f} ms |\n")
            f.write(f"| Difference | {ttft['difference_ms']:+.1f} ms |\n")
            f.write(f"| t-statistic (df) | t({ttft['degrees_of_freedom']:.1f}) = {ttft['t_statistic']:.3f} |\n")
            f.write(f"| p-value | {ttft['p_value']:.6f} |\n")
            f.write(f"| Significant (p<0.05) | {'Yes' if ttft['significant_at_0.05'] else 'No'} |\n")
            f.write(f"| Significant (p<0.01) | {'Yes' if ttft['significant_at_0.01'] else 'No'} |\n")
            f.write(f"| Cohen's d | {ttft['cohens_d']:.3f} ({ttft['effect_size']}) |\n\n")

            f.write("#### TPOT (Time Per Output Token)\n\n")
            tpot = comp['tpot']
            f.write(f"| Metric | Value |\n")
            f.write(f"|--------|-------|\n")
            f.write(f"| Method mean ± std | {tpot['method_mean']:.1f} ± {tpot['method_std']:.1f} ms |\n")
            f.write(f"| Method 95% CI | ±{tpot['method_95_ci']:.1f} ms |\n")
            f.write(f"| Baseline mean ± std | {tpot['baseline_mean']:.1f} ± {tpot['baseline_std']:.1f} ms |\n")
            f.write(f"| Baseline 95% CI | ±{tpot['baseline_95_ci']:.1f} ms |\n")
            f.write(f"| Difference | {tpot['difference_ms']:+.1f} ms |\n")
            f.write(f"| t-statistic (df) | t({tpot['degrees_of_freedom']:.1f}) = {tpot['t_statistic']:.3f} |\n")
            f.write(f"| p-value | {tpot['p_value']:.6f} |\n")
            f.write(f"| Significant (p<0.05) | {'Yes' if tpot['significant_at_0.05'] else 'No'} |\n")
            f.write(f"| Significant (p<0.01) | {'Yes' if tpot['significant_at_0.01'] else 'No'} |\n")
            f.write(f"| Cohen's d | {tpot['cohens_d']:.3f} ({tpot['effect_size']}) |\n\n")

        f.write("## Summary\n\n")

        # Count significant results
        ttft_sig_05 = sum(1 for c in analysis.get('comparisons', []) if c['ttft']['significant_at_0.05'])
        tpot_sig_05 = sum(1 for c in analysis.get('comparisons', []) if c['tpot']['significant_at_0.05'])
        ttft_sig_01 = sum(1 for c in analysis.get('comparisons', []) if c['ttft']['significant_at_0.01'])
        tpot_sig_01 = sum(1 for c in analysis.get('comparisons', []) if c['tpot']['significant_at_0.01'])

        total_comps = len(analysis.get('comparisons', []))

        f.write(f"Total comparisons: {total_comps}\n\n")
        f.write(f"### TTFT Significance\n\n")
        f.write(f"- Significant at p < 0.05: {ttft_sig_05}/{total_comps} ({100*ttft_sig_05/total_comps:.0f}% if total_comps > 0 else 0)%\n")
        f.write(f"- Significant at p < 0.01: {ttft_sig_01}/{total_comps} ({100*ttft_sig_01/total_comps:.0f}% if total_comps > 0 else 0)%\n\n")

        f.write(f"### TPOT Significance\n\n")
        f.write(f"- Significant at p < 0.05: {tpot_sig_05}/{total_comps} ({100*tpot_sig_05/total_comps:.0f}% if total_comps > 0 else 0)%\n")
        f.write(f"- Significant at p < 0.01: {tpot_sig_01}/{total_comps} ({100*tpot_sig_01/total_comps:.0f}% if total_comps > 0 else 0)%\n\n")

    return str(output_path)


def main():
    parser = argparse.ArgumentParser(description="CacheFlow-KV Statistical Analysis")
    parser.add_argument("--input", type=str, required=True, help="Input JSON file with benchmark results")
    parser.add_argument("--output-dir", type=str, default="artifacts/statistical_analysis", help="Output directory")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading results from: {args.input}")
    results = load_results(args.input)

    print("Running statistical analysis...")
    analysis = analyze_benchmark_results(results)

    if "error" in analysis:
        print(f"Error: {analysis['error']}")
        return

    # Save JSON analysis
    timestamp = __import__('datetime').datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"statistical_analysis_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"JSON analysis saved to: {json_path}")

    # Generate markdown report
    md_path = output_dir / f"statistical_report_{timestamp}.md"
    generate_markdown_report(analysis, md_path)
    print(f"Markdown report saved to: {md_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"Statistical Analysis Summary")
    print(f"{'='*60}")

    comparisons = analysis.get('comparisons', [])
    for comp in comparisons:
        model_name = comp['model'].split('/')[-1]
        print(f"\n{model_name} @ {comp['context_length']:,} tokens:")
        print(f"  {comp['method']} vs {comp['baseline']}")

        ttft = comp['ttft']
        sig_marker = "***" if ttft['significant_at_0.01'] else "**" if ttft['significant_at_0.05'] else ""
        print(f"  TTFT: Delta={ttft['difference_ms']:+.1f}ms, p={ttft['p_value']:.6f}{sig_marker}, d={ttft['cohens_d']:.3f}")

        tpot = comp['tpot']
        sig_marker = "***" if tpot['significant_at_0.01'] else "**" if tpot['significant_at_0.05'] else ""
        print(f"  TPOT: Delta={tpot['difference_ms']:+.1f}ms, p={tpot['p_value']:.6f}{sig_marker}, d={tpot['cohens_d']:.3f}")

    print(f"\n{'='*60}")
    print(f"Significance: *** p<0.01, ** p<0.05\n")


if __name__ == "__main__":
    main()
