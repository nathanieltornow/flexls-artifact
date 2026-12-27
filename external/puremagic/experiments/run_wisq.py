"""Run wisq (DASCOT) mapping/routing on exported Clifford+T circuits.

Runs in wisq's own environment (it has heavy, conflicting dependencies), not the
PureMagic environment.  For each QASM file under ``data/dascot_qasm/`` it invokes
``wisq --mode scmr`` with a wall-clock timeout and records the number of time
steps and the device dimensions from the resulting schedule, writing one JSON per
circuit under ``results/wisq/``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QASM_DIR = ROOT / "data" / "dascot_qasm"
OUT_DIR = ROOT / "results" / "wisq"


def run_one(qasm: Path, timeout_s: int) -> dict | None:
    out_json = OUT_DIR / f"{qasm.stem}.out.json"
    start = time.time()
    try:
        subprocess.run(
            ["wisq", str(qasm), "--mode", "scmr", "-op", str(out_json)],
            check=True,
            timeout=timeout_s,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        return {"circuit": qasm.stem, "status": "timeout", "timeout_s": timeout_s}
    except subprocess.CalledProcessError as exc:
        return {"circuit": qasm.stem, "status": "error",
                "stderr": exc.stderr.decode()[-500:]}
    data = json.loads(out_json.read_text())
    arch = data["arch"]
    return {
        "circuit": qasm.stem,
        "status": "ok",
        "time_steps": len(data["steps"]),
        "height": arch["height"],
        "width": arch["width"],
        "n_magic": len(arch.get("magic_states", [])),
        "runtime_s": round(time.time() - start, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=14400, help="per-circuit seconds")
    ap.add_argument("--circuits", nargs="*")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    qasms = sorted(QASM_DIR.glob("*.qasm"), key=lambda q: q.stat().st_size)
    if args.circuits:
        wanted = set(args.circuits)
        qasms = [q for q in qasms if q.stem in wanted]
    for qasm in qasms:
        print(f"== wisq scmr {qasm.stem} ==", flush=True)
        result = run_one(qasm, args.timeout)
        (OUT_DIR / f"{qasm.stem}.json").write_text(json.dumps(result))
        print(f"   {result}", flush=True)


if __name__ == "__main__":
    main()
