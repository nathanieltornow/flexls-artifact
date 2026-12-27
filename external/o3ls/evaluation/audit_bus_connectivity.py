"""Audit compiled schedules for disconnected routing buses.

``Board.shortest_bus`` seeds its Steiner tree with every cell of the
smallest terminal group; later groups may attach to different seed cells
without the seeds themselves being connected, so a returned bus can be
disconnected. This script recompiles a circuit suite with the bus
constructor wrapped and classifies every returned bus:

  connected  -- one 4-adjacent component touching every terminal group
  stray      -- disconnected, but a single component alone touches every
                group (a valid subset exists; only path_len is inflated)
  violation  -- no single component touches every group: the measurement
                is not implementable as one lattice-surgery merge, and the
                schedule is optimistic for that layer

Usage:
    python evaluation/audit_bus_connectivity.py --suite <manifest.toml> \
        --out audit_bus.csv [--jobs N]

The manifest is a TOML file with ``circuit_root`` and ``[[circuit]]``
entries carrying ``name`` and ``path`` (the format of the RushHour
benchmark suite this package is vendored into). Output is one CSV row per
(circuit, board) with the three counts and the compile's time_steps, so
``violation / time_steps`` bounds the worst-case makespan understatement.
"""
import argparse
import csv
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]


def _classify(cells, terminal_groups):
    comps, seen = [], set()
    for c in cells:
        if c in seen:
            continue
        stack, comp = [c], set()
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            r, co = x
            for nb in ((r + 1, co), (r - 1, co), (r, co + 1), (r, co - 1)):
                if nb in cells and nb not in comp:
                    stack.append(nb)
        seen |= comp
        comps.append(comp)
    gsets = [set(g) & cells for g in terminal_groups]
    if any(not g for g in gsets):
        return "violation"
    if not any(all(comp & g for g in gsets) for comp in comps):
        return "violation"
    return "connected" if len(comps) == 1 else "stray"


def _audit_one(name, path, distance, alpha_e, n_boards):
    sys.path.insert(0, str(PKG_ROOT))
    import o3ls.layout as L
    from o3ls import parse_qasm
    from o3ls.compiler import compile_circuit
    from o3ls.layout_search import feasible_boards

    counts = {"connected": 0, "stray": 0, "violation": 0}
    orig = L.Board.shortest_bus

    def patched(self, terminal_groups, forbidden=None):
        bus = orig(self, terminal_groups, forbidden)
        if bus is not None:
            counts[_classify(set(bus), terminal_groups)] += 1
        return bus

    L.Board.shortest_bus = patched
    circuit = parse_qasm(Path(path).read_text(), name=name)
    rows = []
    for board in feasible_boards(circuit.n, alpha_e, n_boards=n_boards):
        for k in counts:
            counts[k] = 0
        res = compile_circuit(circuit, layout=board, y_cancel=True,
                              loose=True, edge_map=True, alpha_e=alpha_e,
                              d=distance, compiler_name="O3LS")
        rows.append({"circuit": name, "tiles": res.board_tiles,
                     "time_steps": res.time_steps, **counts})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--distance", type=int, default=9)
    ap.add_argument("--alpha-e", type=float, default=0.2)
    ap.add_argument("--boards", type=int, default=5)
    args = ap.parse_args()

    manifest = tomllib.loads(Path(args.suite).read_text())
    root = Path(manifest["circuit_root"])
    if not root.is_absolute():
        root = (Path(args.suite).resolve().parents[2] / root
                if not (Path.cwd() / root).exists() else Path.cwd() / root)
    jobs = [(s["name"], str(root / s["path"])) for s in manifest["circuit"]]
    print(f"auditing {len(jobs)} circuits x {args.boards} boards", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(_audit_one, n, p, args.distance, args.alpha_e,
                            args.boards): n for n, p in jobs}
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:
                print(f"  {name}: FAILED ({exc})", flush=True)
                continue
            rows.extend(r)
            print(f"  {name}: violations="
                  f"{sum(x['violation'] for x in r)} "
                  f"stray={sum(x['stray'] for x in r)}", flush=True)
    rows.sort(key=lambda r: (r["circuit"], r["tiles"]))
    with Path(args.out).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tot = {k: sum(r[k] for r in rows)
           for k in ("connected", "stray", "violation")}
    print(f"TOTAL buses={sum(tot.values())} {tot}", flush=True)


if __name__ == "__main__":
    main()
