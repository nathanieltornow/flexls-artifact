#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from pathlib import Path

mpl.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["clifford_ratio"] = (
        out["original_clifford_gates"] /
        (out["original_clifford_gates"] + out["original_t_gates"])
    )
    return out


def make_one_column_figure(df: pd.DataFrame, prior_work: str, out_pdf: Path):
    df_sorted = df.sort_values("clifford_ratio", ascending=True).reset_index(drop=True)
    x = np.arange(1, len(df_sorted) + 1)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(3.375, 3),
        sharex=True,
        constrained_layout=True,
    )

    axes[0].plot(
        x, df_sorted["clifford_ratio"],
        linestyle="None",
        marker="o",
        markersize=3.5,
        markerfacecolor="black",
        markeredgecolor="black",
        markeredgewidth=0.3,
    )
    axes[0].axhline(0.50, linestyle="--", linewidth=0.9, color="red")
    axes[0].grid(axis="y", linestyle="--", linewidth=0.6)
    axes[0].set_ylabel(f"Clifford ratio\n({prior_work} circuits)")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(
        x, df_sorted["clifford_reduction_ratio"],
        linestyle="None",
        marker="o",
        markersize=3.5,
        markerfacecolor="black",
        markeredgecolor="black",
        markeredgewidth=0.3,
    )
    axes[1].axhline(0.50, linestyle="--", linewidth=0.9, color="red")
    axes[1].grid(axis="y", linestyle="--", linewidth=0.6)
    axes[1].set_ylabel("Clifford gates\neliminated by TACO")
    axes[1].set_xlabel("Sorted benchmark index")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[1].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    axes[1].set_xlim(0.5, len(df_sorted) + 0.5)
    axes[1].xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"Wrote: {out_pdf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--synthetiq-csv', required=True)
    ap.add_argument('--trasyn-csv', required=True)
    ap.add_argument('--fig21', required=True)
    ap.add_argument('--fig22', required=True)
    args = ap.parse_args()

    syn = prepare(pd.read_csv(args.synthetiq_csv))
    tra = prepare(pd.read_csv(args.trasyn_csv))

    make_one_column_figure(syn, 'Synthetiq', Path(args.fig21))
    make_one_column_figure(tra, 'TRASYN', Path(args.fig22))


if __name__ == '__main__':
    main()
