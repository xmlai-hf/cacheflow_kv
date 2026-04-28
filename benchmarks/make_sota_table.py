#!/usr/bin/env python3
"""
Generate LaTeX table from sota_full_context.py results.

Usage:
    python make_sota_table.py --input artifacts/sota-full-context/report.json
"""

import argparse
import json
from pathlib import Path

TEMPLATE = r"""\begin{table}[H]
\tablesize{\small}
\caption{Head-to-head comparison at full-capacity context ({seq_len} tokens, Llama-3.1-8B dimensions, RTX 4090D, {trials} trials).}
\label{tabref:sota-full-context}
\begin{tabularx}{\textwidth}{@{}lcccc@{}}
\toprule
\textbf{Method} & \textbf{Eff. KB (MB)} & \textbf{Red.} & \textbf{MAE} & \textbf{Time (ms)} \\
\midrule
{rows}
\bottomrule
\end{tabularx}
\end{table}
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="artifacts/sota-full-context/report.json")
    args = parser.parse_args()

    with open(args.input) as f:
        report = json.load(f)

    seq_len = report["metadata"]["config"].split(",")[0].strip()
    trials = report["metadata"]["trials"]
    summary = report["summary"]

    rows = []
    for mname, s in summary.items():
        # Format display name
        display = {
            "Full-KV": "Full-KV",
            "H2O": "H2O",
            "SnapKV": "SnapKV",
            "StreamingLLM": "StreamingLLM",
            "KIVI-INT4": "KIVI-INT4",
            "CFKV-INT8": r"\textbf{CFKV-INT8}",
            "CFKV-INT4": r"\textbf{CFKV-INT4}",
        }.get(mname, mname)

        row = (f"{display} & {s['kv_effective_mb_mean']:.1f} & "
               f"{s['reduction_mean']:.1f}\\% & "
               f"{s['mae_mean']:.6f} & "
               f"{s['compress_ms_mean']:.2f} \\\\")
        rows.append(row)

    table = TEMPLATE
    table = table.replace("{seq_len}", seq_len)
    table = table.replace("{trials}", str(trials))
    table = table.replace("{rows}", "\n".join(rows))

    print(table)

    out = Path(args.input).with_suffix(".tex")
    with open(out, "w") as f:
        f.write(table)
    print(f"\nTable saved to: {out}")


if __name__ == "__main__":
    main()
