#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    csv_path = Path(args.input)
    pdf_path = Path(args.output)

    preferred_order = ["qft", "qpe", "ising", "w_state", "adder", "csla_mux", "hwb", "qcla_mod"]
    ratios = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bench = row["benchmark"].strip()
            if bench:
                ratios[bench] = float(row["reduction_ratio"])

    circuits = [c for c in preferred_order if c in ratios]
    circuits.extend(c for c in ratios if c not in circuits)
    reductions = [ratios[c] for c in circuits]

    plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "font.family": "sans-serif", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.375, 2.3))
    x = np.arange(len(circuits))
    ax.bar(x, reductions, width=0.5, color="#133E87", edgecolor="black", linewidth=0.5, zorder=2)
    ax.set_ylabel("Clifford Reduction")
    ax.set_xticks(x)
    ax.set_xticklabels(circuits, rotation=25, fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_ylim(0.1, 1.1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"])

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(pdf_path, bbox_inches="tight", dpi=1000, pad_inches=0.05)
    print(f"Wrote: {pdf_path}")


if __name__ == '__main__':
    main()
