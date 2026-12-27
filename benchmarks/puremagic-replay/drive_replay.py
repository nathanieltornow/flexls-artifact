"""Run the PureMagic artifact over the pricing grid and replay each run's
schedule under RushHour's reaction-exact semantics (see semantics.md).

Per run: reaction lag t_r(d) = 10/d lcycles on every dependency edge leaving
a T product's qubits (target-patch rule), raw scheduled lcycle as a start
floor, trailing decode of the final T included. Emits replay.csv with the
stretched makespan L'(d) for the distances of the run's cultivation-occupancy
class, plus occupancy totals and sanity-bound margins.
"""
import csv, os, re, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

R = Path(__file__).resolve().parent
REPO = R.parents[1]
RERUN = R  # transpiled programs: extract transpiled-programs.tar.zst here
BIN = str(REPO / "external" / "puremagic-artifact" / "target" / "release" / "puremagic")
SEEDS = [29, 30, 31]
CULTS = [2, 3, 5, 9, 17, 43]
OMEGAS = [("1", "trans_w1"), ("2", "trans_w2"), ("inf", "trans_winf")]
TIMEOUT = 3600
# Occupancy classes (src/data/cultivation_table.tsv): rounds -> distances.
CLASS_DS = {43: [5], 17: [7], 9: [9], 5: [11], 3: [13], 2: [15, 17, 19, 21]}
DUR = {"T": 1, "M": 1, "CX": 2, "S": 3, "SX": 3}

circuits = [l.split("\t")[0] for l in (R / "circuits.tsv")
            .read_text().splitlines()]
tasks = [(c, o, td, k, s) for c in circuits for o, td in OMEGAS
         for k in CULTS for s in SEEDS]

PSCHED = re.compile(r"PSCHED (\d+) (\d+) (\S+) (\S*)")


def meas_depth_of_trans(path):
    """FLASQ measurement depth of a .trans: last-writer qubit-overlap DAG,
    longest path with T weighing 1 and everything else 0 (mirrors
    rushhour src/ler.rs measurement_depth_bound and PureMagic gen_deps,
    which skips X/Z lines)."""
    last = {}
    depth_at = []  # depth value per product in file order
    best = 0
    n_t = 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^[+-]([A-Z_]+)<([A-Za-z]+)>$", line)
        if not m:
            raise ValueError(f"bad trans line: {line!r}")
        paulis, gate = m.groups()
        if gate in ("X", "Z"):
            continue
        qubits = [i for i, ch in enumerate(paulis) if ch != "_"]
        at = 0
        for q in qubits:
            if q in last:
                at = max(at, depth_at[last[q]])
        if gate == "T":
            at += 1
            n_t += 1
        idx = len(depth_at)
        depth_at.append(at)
        for q in qubits:
            last[q] = idx
        best = max(best, at)
    return best, n_t


# Precompute meas depth per (circuit, omega) once, in the parent.
MD = {}
for c in circuits:
    for o, td in OMEGAS:
        MD[(c, o)] = meas_depth_of_trans(RERUN / td / f"{c}.trans")


def replay(products, order, ds, lcycles):
    """products: id -> (gate, qubits, start, dur). order: ids by start.
    Returns {d: L'}, using per-qubit reaction clocks with the raw start as
    a floor (RushHour collect_exposure rule, src/ler.rs:461-485). The
    artifact may overlap same-qubit products on disjoint patches (X vs Z
    data node of one logical qubit, e.g. a correction S with the next S);
    RushHour serializes per patch, not per logical qubit, so the raw
    overlap is preserved (subtracted as an allowance) while reaction lags
    stay fully charged."""
    out = {}
    for d in ds:
        tr = 10.0 / d
        free = {}  # qubit -> (raw_end, replay_end + lag)
        mk = 0.0
        for pid in order:
            gate, qs, s, dur = products[pid]
            start = s
            for q in qs:
                v = free.get(q)
                if v is not None:
                    raw_end, repl = v
                    allowance = raw_end - s
                    if allowance < 0.0:
                        allowance = 0.0
                    cons = repl - allowance
                    if cons > start:
                        start = cons
            end = start + dur
            lag = tr if gate == "T" else 0.0
            nf = end + lag
            for q in qs:
                free[q] = (s + dur, nf)
            if nf > mk:
                mk = nf
        out[d] = mk
    return out


def run(task):
    name, omega, tdir, cult, seed = task
    wd = R / "runs" / f"{name}__w{omega}__c{cult}__s{seed}"
    wd.mkdir(parents=True, exist_ok=True)
    trans = wd / f"{name}.trans"
    if not trans.exists():
        shutil.copy(RERUN / tdir / f"{name}.trans", trans)
    env = dict(os.environ, PM_FIXED_CULT=str(cult))
    t0 = time.time()
    try:
        p = subprocess.run(
            [BIN, "--circuit", f"{name}.trans", "--use-magic-routing",
             "--rseed", str(seed)],
            cwd=wd, env=env, capture_output=True, text=True, timeout=TIMEOUT)
        out = p.stdout + p.stderr
        status = "ok" if p.returncode == 0 else f"rc{p.returncode}"
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + (e.stderr or "")
        status = "timeout"
    wall = time.time() - t0
    for f in wd.glob("*.schedule"):
        f.unlink()

    def grab(pat, default=""):
        m = re.search(pat, out)
        return int(m.group(1)) if m else default

    row = {"circuit": name, "omega": omega, "cult": cult, "seed": seed,
           "status": status, "wall_s": round(wall, 2),
           "n_products": grab(r"Loaded circuit with (\d+) products"),
           "n_data": grab(r"data:\s+(\d+)"),
           "n_bus": grab(r"bus:\s+(\d+)"),
           "n_magic": grab(r"magic:\s+(\d+)"),
           "n_total": grab(r"total:\s+(\d+)"),
           "lcycles": grab(r"Scheduled \d+ in (\d+) logical cycles"),
           "occ_data": grab(r"Occupancy totals: data (\d+)"),
           "occ_bus": grab(r"bus (\d+) magic"),
           "occ_magic": grab(r"magic (\d+)")}
    for d in (5, 7, 9, 11, 13, 15, 17, 19, 21):
        row[f"lp_d{d}"] = ""
    row.update({"t_gates_sched": "", "n_corr": "", "meas_depth": "",
                "raw_end": "", "bound_viol": ""})
    if status != "ok" or row["lcycles"] == "":
        return row

    # Parse PSCHED occurrences.
    prods = {}
    order = []
    for m in PSCHED.finditer(out):
        lc, pid, gate, qs = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        if pid not in prods:
            prods[pid] = [gate, tuple(int(x) for x in qs.split(",")) if qs else (),
                          lc - 1, 1, lc]
            order.append(pid)
        else:
            e = prods[pid]
            assert lc == e[4] + 1, f"non-contiguous occurrences for {pid}"
            e[3] += 1
            e[4] = lc
    n_loaded = row["n_products"]
    t_sched = sum(1 for e in prods.values() if e[0] == "T")
    n_corr = sum(1 for pid in prods if pid >= n_loaded)
    # duration check against gate class
    for pid, e in prods.items():
        assert e[3] == DUR[e[0]], f"{pid}: {e[0]} dur {e[3]}"
    products = {pid: (e[0], e[1], e[2], e[3]) for pid, e in prods.items()}
    order.sort(key=lambda pid: products[pid][2])
    raw_end = max(e[2] + e[3] for e in products.values())
    md, n_t_trans = MD[(name, omega)]
    ds = CLASS_DS[cult]
    lps = replay(products, order, ds, row["lcycles"])
    viol = []
    L = row["lcycles"]
    for d in ds:
        lp = lps[d]
        row[f"lp_d{d}"] = f"{lp:.4f}"
        lo, hi = L, L + (10.0 / d) * md
        if lp < lo - 1e-6 or lp > hi + 1e-6:
            viol.append(f"d{d}:{lp:.2f} not in [{lo},{hi:.2f}]")
    row.update({"t_gates_sched": t_sched, "n_corr": n_corr, "meas_depth": md,
                "raw_end": raw_end,
                "bound_viol": ";".join(viol)})
    if raw_end != L:
        row["bound_viol"] = (row["bound_viol"] + ";" if row["bound_viol"]
                             else "") + f"raw_end {raw_end} != lcycles {L}"
    if t_sched != n_t_trans:
        row["bound_viol"] = (row["bound_viol"] + ";" if row["bound_viol"]
                             else "") + f"t_sched {t_sched} != trans {n_t_trans}"
    return row


if __name__ == "__main__":
    fields = ["circuit", "omega", "cult", "seed", "status", "wall_s",
              "n_products", "n_data", "n_bus", "n_magic", "n_total",
              "lcycles", "occ_data", "occ_bus", "occ_magic",
              "t_gates_sched", "n_corr", "meas_depth", "raw_end",
              "bound_viol"] + [f"lp_d{d}" for d in (5, 7, 9, 11, 13, 15, 17, 19, 21)]
    done = 0
    with open(R / "replay.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        with ProcessPoolExecutor(max_workers=64) as pool:
            futs = {pool.submit(run, t): t for t in tasks}
            for fut in as_completed(futs):
                try:
                    w.writerow(fut.result())
                except Exception as e:
                    t = futs[fut]
                    w.writerow({"circuit": t[0], "omega": t[1], "cult": t[3],
                                "seed": t[4], "status": f"err:{e}"})
                fh.flush()
                done += 1
                if done % 100 == 0:
                    print(f"{done}/{len(tasks)}", file=sys.stderr, flush=True)
    print(f"done {done}/{len(tasks)}", file=sys.stderr)
