"""Turn replay.csv into (1) shipped-schema PureMagic CSVs + shadow data dir
with reaction-exact makespans, and (2) a per-distance sidecar for exact
repricing.

Shipped-schema rows carry one timesteps value per (circuit, omega,
occupancy class); for the multi-distance class (cultivation_cycles = 2,
d in {15,17,19,21}) the class representative distance is d = 15 (largest
t_r in class -> conservative for the larger distances). The sidecar
replay_med.csv keeps the exact per-d values.

Charging (mirrors RushHour's own rules; see semantics.md):
  timesteps  -> L'(d_rep)  (reaction-exact replay makespan)
  occupied   -> n_data*L + occ_bus + occ_magic         (raw exposure)
                + n_data*(L'(d_rep) - L)               (stall idle, stretch rule)
                + m * 10/d_rep                          (eps_react fold)
Per-seed quantities are computed first, then the median over seeds is taken
per quantity. A no-eps_react variant of the shadow dir is emitted too.
"""
import csv, os, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))
from combine_arms import combine  # noqa: E402

R = Path(__file__).resolve().parent
REPO = R.parents[1]
RERUN = R
DATA = REPO / "benchmarks" / "data"

CLASS_DS = {43: [5], 17: [7], 9: [9], 5: [11], 3: [13], 2: [15, 17, 19, 21]}
REP_D = {43: 5, 17: 7, 9: 9, 5: 11, 3: 13, 2: 15}

ts = {(r["circuit"], r["omega"]): r
      for r in csv.DictReader(open(RERUN / "trans_stats.csv"))}

grid = {}
viol = []
for r in csv.DictReader(open(R / "replay.csv")):
    if r["status"] != "ok":
        viol.append(("STATUS", r["circuit"], r["omega"], r["cult"], r["seed"],
                     r["status"]))
        continue
    if r["bound_viol"]:
        viol.append(("BOUND", r["circuit"], r["omega"], r["cult"], r["seed"],
                     r["bound_viol"]))
    grid.setdefault((r["circuit"], r["omega"], int(r["cult"])), []).append(r)

if viol:
    print(f"{len(viol)} violations/failures:")
    for v in viol:
        print("  ", *v)

FIELDS = ["circuit", "mode", "omega", "cultivation_cycles", "circuit_qubits",
          "t_gates", "ppm_depth", "meas_depth", "n_patches", "n_data_cells",
          "timesteps", "volume", "occupied_blocks", "wall_clock_s"]


def med(vals):
    return statistics.median(vals)


# ---- sidecar: exact per-d medians ----
side_rows = []
for (c, o, k), runs in sorted(grid.items()):
    t = ts[(c, o)]
    m = int(t["t_gates"])
    n_data = int(runs[0]["n_data"])
    tiles = int(runs[0]["n_total"])
    assert all(int(r["n_data"]) == n_data and int(r["n_total"]) == tiles
               for r in runs)
    for d in CLASS_DS[k]:
        tr = 10.0 / d
        lps, occ_raw, occ_str = [], [], []
        for r in runs:
            L = int(r["lcycles"])
            lp = float(r[f"lp_d{d}"])
            occ = n_data * L + int(r["occ_bus"]) + int(r["occ_magic"])
            lps.append(lp)
            occ_raw.append(occ)
            occ_str.append(occ + n_data * (lp - L))
        side_rows.append({
            "circuit": c, "omega": o, "cult": k, "d": d,
            "tiles": tiles, "n_data": n_data, "t_gates": m,
            "meas_depth": t["meas_depth"], "n_qubits": t["n_qubits"],
            "lraw_med": med(sorted(int(r["lcycles"]) for r in runs)),
            "lp_med": med(sorted(lps)),
            "occ_raw_med": med(sorted(occ_raw)),
            "occ_stretch_med": med(sorted(occ_str)),
            "eps_react_blocks": m * tr,
        })
with open(R / "replay_med.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(side_rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(side_rows)

side = {(r["circuit"], r["omega"], r["cult"], r["d"]): r for r in side_rows}


# ---- shipped-schema CSVs ----
def rows_for(omega, cult, with_react):
    out = []
    for (c, o, k), runs in sorted(grid.items()):
        if o != omega or k != cult:
            continue
        d = REP_D[k]
        s = side[(c, o, k, d)]
        t = ts[(c, omega)]
        occ = s["occ_stretch_med"] + (s["eps_react_blocks"] if with_react else 0.0)
        mid = sorted(runs, key=lambda r: int(r["lcycles"]))[len(runs) // 2]
        out.append({
            "circuit": c, "mode": "puremagic", "omega": omega,
            "cultivation_cycles": float(cult),
            "circuit_qubits": t["n_qubits"], "t_gates": t["t_gates"],
            "ppm_depth": t["meas_depth"], "meas_depth": t["meas_depth"],
            "n_patches": s["tiles"], "n_data_cells": s["n_data"],
            "timesteps": f"{s['lp_med']:.4f}",
            "volume": f"{s['tiles'] * s['lp_med']:.1f}",
            "occupied_blocks": f"{occ:.1f}",
            "wall_clock_s": mid["wall_s"]})
    return out


# Arms of the shipped puremagic.csv: the published windows first, then their
# per-(omega, cycles) occupancy re-simulations in name order, which is the
# row order the pricing pools them in. omega = 2 is written under arms/ but
# not shipped.
WINDOW_ARMS = {"1": "w1", "2": "w2", "inf": "winf"}
SHIPPED_ARMS = ["w1", "winf"] + sorted(
    f"{WINDOW_ARMS[omega]}_c{cult}"
    for omega in ("1", "inf") for cult in (3, 5, 9, 17, 43))

for tag, with_react in (("", True), ("_noreact", False)):
    OUT = R / f"artifact_csvs{tag}"
    SHADOW = R / f"shadow_data{tag}"
    OUT.mkdir(exist_ok=True)
    (OUT / "arms").mkdir(exist_ok=True)

    # The shipped rows also carry the unstretched makespan and occupancy
    # (the no-reaction replay of the same schedule), which the pricing uses
    # to rescale the measured decode stall with the reaction time.
    fields = FIELDS + (["timesteps_raw", "occupied_blocks_raw"] if with_react else [])

    def shipped_rows(omega, cult):
        rows = rows_for(omega, cult, with_react)
        if with_react:
            raw = {(r["circuit"], r["mode"]): r for r in rows_for(omega, cult, False)}
            for r in rows:
                base = raw[(r["circuit"], r["mode"])]
                r["timesteps_raw"] = base["timesteps"]
                r["occupied_blocks_raw"] = base["occupied_blocks"]
        return rows

    def write(path, rows):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    for omega, arm in WINDOW_ARMS.items():
        write(OUT / "arms" / f"{arm}.csv", shipped_rows(omega, 2))
        for cult in (3, 5, 9, 17, 43):
            write(OUT / "arms" / f"{arm}_c{cult}.csv", shipped_rows(omega, cult))
    combine([(arm, OUT / "arms" / f"{arm}.csv") for arm in SHIPPED_ARMS],
            OUT / "puremagic.csv")

    # A data directory the pricing can be pointed at: every shipped file,
    # with the PureMagic rows replaced by this replay's.
    if SHADOW.exists():
        import shutil
        shutil.rmtree(SHADOW)
    SHADOW.mkdir()
    for entry in os.listdir(DATA):
        if entry != "puremagic.csv":
            (SHADOW / entry).symlink_to(DATA / entry)
    (SHADOW / "puremagic.csv").symlink_to(OUT / "puremagic.csv")
    print("wrote", OUT, "and", SHADOW)
