#!/usr/bin/env python3
import argparse
import csv
import re
import subprocess
from pathlib import Path


def parse_gate_sections(text: str):
    sections = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if 'Gate Count Breakdown:' in lines[i]:
            i += 1
            counts = {}
            while i < len(lines):
                line = lines[i].strip()
                if not line or 'Derived Statistics:' in line:
                    break
                m = re.match(r'^([A-Za-z0-9_()+\-/]+):\s*([0-9]+)', line)
                if m:
                    counts[m.group(1)] = int(m.group(2))
                i += 1
            sections.append(counts)
        i += 1
    return sections


def original_t_count(sec):
    return sec.get('t', 0) + sec.get('tdg', 0) + sec.get('t_pauli', 0)


def original_clifford_count(sec):
    return (
        sec.get('h', 0)
        + sec.get('s', 0)
        + sec.get('sdg', 0)
        + sec.get('cx', 0)
        + sec.get('x', 0)
        + sec.get('y', 0)
        + sec.get('z', 0)
        + sec.get('sx', 0)
        + sec.get('sxdg', 0)
        + sec.get('swap', 0)
        + 8 * sec.get('ccx', 0)
    )


def final_clifford_count(sec):
    # user-requested: count s_pauli as clifford in PBC result
    return sec.get('s_pauli', 0)


def compute_for_folder(cli: Path, folder: Path, out_csv: Path):
    rows = []
    for qasm in sorted(folder.glob('*.qasm')):
        proc = subprocess.run(
            [str(cli), str(qasm), '--pbc', '--keep-cx', '--no-save'],
            capture_output=True,
            text=True,
            check=True,
        )
        log = proc.stdout + proc.stderr
        sections = parse_gate_sections(log)
        if not sections:
            raise RuntimeError(f'No gate breakdown found for {qasm}')

        first = sections[0]
        last = sections[-1]

        t_count = original_t_count(first)
        orig_cl = original_clifford_count(first)
        final_cl = final_clifford_count(last)

        clifford_ratio = (orig_cl / (orig_cl + t_count)) if (orig_cl + t_count) > 0 else 0.0
        reduction_ratio = ((orig_cl - final_cl) / orig_cl) if orig_cl > 0 else 0.0

        rows.append((qasm.name, t_count, orig_cl, final_cl, clifford_ratio, reduction_ratio))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['benchmark', 'original_t_gates', 'original_clifford_gates', 'final_clifford_gates', 'clifford_ratio', 'clifford_reduction_ratio'])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], f'{r[4]:.8f}', f'{r[5]:.8f}'])

    print(f'Wrote: {out_csv} ({len(rows)} rows)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cli', required=True)
    ap.add_argument('--synthetiq-dir', required=True)
    ap.add_argument('--trasyn-dir', required=True)
    ap.add_argument('--synthetiq-csv', required=True)
    ap.add_argument('--trasyn-csv', required=True)
    args = ap.parse_args()

    cli = Path(args.cli)
    if not cli.exists():
        raise SystemExit(f'CLI not found: {cli}')

    compute_for_folder(cli, Path(args.synthetiq_dir), Path(args.synthetiq_csv))
    compute_for_folder(cli, Path(args.trasyn_dir), Path(args.trasyn_csv))


if __name__ == '__main__':
    main()
