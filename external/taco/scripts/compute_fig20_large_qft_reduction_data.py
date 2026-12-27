#!/usr/bin/env python3
import argparse
import csv
import re
import subprocess
from pathlib import Path

QUBITS = [100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300]


def parse_gate_sections(log_text: str):
    sections = []
    lines = log_text.splitlines()
    i = 0
    while i < len(lines):
        if 'Gate Count Breakdown:' in lines[i]:
            i += 1
            counts = {}
            while i < len(lines):
                line = lines[i].strip()
                if not line or 'Derived Statistics:' in line:
                    break
                m = re.match(r'^([a-zA-Z0-9_]+):\s*([0-9]+)', line)
                if m:
                    counts[m.group(1)] = int(m.group(2))
                i += 1
            sections.append(counts)
        i += 1
    return sections


def clifford_count_baseline(sec):
    return sec.get('h', 0) + sec.get('s', 0) + sec.get('sdg', 0) + sec.get('cx', 0) + 8 * sec.get('ccx', 0)


def clifford_count_taco(sec):
    return sec.get('h', 0) + sec.get('s', 0) + sec.get('sdg', 0) + sec.get('cx', 0) + sec.get('sx', 0) + sec.get('sxdg', 0)


def run_command(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout + proc.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cli', required=True)
    ap.add_argument('--baseline-dir', required=True)
    ap.add_argument('--logs-dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    cli = Path(args.cli)
    if not cli.exists():
        raise SystemExit(f'CLI not found: {cli}')

    baseline_dir = Path(args.baseline_dir)
    logs_dir = Path(args.logs_dir)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    out_csv = Path(args.output)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for n in QUBITS:
        baseline_qasm = baseline_dir / f'qft_{n}.qasm'
        log_path = logs_dir / f'qft_{n}_cr.log'

        if args.force or not baseline_qasm.exists():
            run_command([str(cli), '--qft', str(n), '-o', str(baseline_qasm)])

        if args.force or not log_path.exists():
            log_text = run_command([str(cli), str(baseline_qasm), '--cr', '--keep-ccx', '--no-save'])
            log_path.write_text(log_text, encoding='utf-8')

        text = log_path.read_text(encoding='utf-8')
        sections = parse_gate_sections(text)
        if not sections:
            raise SystemExit(f'No gate breakdown found in {log_path}')

        base = clifford_count_baseline(sections[0])
        taco = clifford_count_taco(sections[-1])
        ratio = ((base - taco) / base) if base > 0 else float('nan')
        rows.append((n, base, taco, ratio))

    with out_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['qubits', 'baseline_clifford_count', 'taco_clifford_count', 'reduction_ratio'])
        for n, b, t, r in rows:
            w.writerow([n, b, t, f'{r:.12g}'])

    print(f'Wrote: {out_csv}')


if __name__ == '__main__':
    main()
