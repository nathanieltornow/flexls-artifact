#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    data = defaultdict(dict)
    with Path(args.input).open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            data[row["circuit"]][int(row["weight"])] = float(row["proportion"])

    circuits = ["pbc", "taco"]
    labels = {"pbc": "PBC", "taco": "TACO"}
    colors = {"pbc": "#ACC9EE", "taco": "#133E87"}

    all_weights = sorted({w for c in circuits for w in data[c].keys()})
    x = np.arange(len(all_weights))
    width = 0.36

    plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "font.family": "sans-serif", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.375, 2.4))

    for idx, c in enumerate(circuits):
        vals = [max(data[c].get(w, 0.0) * 100.0, 1e-3) for w in all_weights]
        ax.bar(x + (idx - 0.5) * width, vals, width=width, color=colors[c], edgecolor="black", linewidth=0.5, label=labels[c], zorder=2)

    ax.set_yscale("log")
    ax.set_ylim(0.2, 150)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1%", "10%", "100%"])
    ax.set_xlabel("Operation weight (# qubits touched)")
    ax.set_ylabel("Proportion of gates (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in all_weights])
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.legend(frameon=False)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight", dpi=1000, pad_inches=0.05)
    print(f"Wrote: {out}")


if __name__ == "__main__":
    main()
