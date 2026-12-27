#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    n_qubits = []
    reduction_ratios = []
    with Path(args.input).open('r', encoding='utf-8', newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            n_qubits.append(int(row['qubits']))
            reduction_ratios.append(float(row['reduction_ratio']))

    plt.rcParams.update({'font.size': 7.5, 'figure.dpi': 200, 'font.family': 'sans-serif', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    colors = ['#133E87', '#608BC1', '#CBDCEB', '#F3F3E0']
    fig, ax = plt.subplots(1, 1, figsize=(3.2, 2.2))

    ax.bar(n_qubits, reduction_ratios, color=colors[0], width=8, zorder=3)
    ax.set_ylim(0.70, 1.00)
    ax.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_yticklabels(['0.70', '0.75', '0.80', '0.85', '0.90', '0.95', '1.00'])
    ax.set_xlabel('QFT Circuit Qubit Count')
    fig.text(0, 0.55, 'Clifford Reduction Ratio', va='center', rotation='vertical', fontsize=7.5)
    ax.grid(axis='y', linestyle='--', linewidth=1, color='black', zorder=0)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, bbox_inches='tight', dpi=1000, pad_inches=0.03)
    print(f'Wrote: {out}')


if __name__ == '__main__':
    main()
