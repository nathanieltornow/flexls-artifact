"""Parallel full-benchmark sweep across cores, populating the result cache.

Enumerates every (circuit, weight limit, layout, T-failure) configuration the
figures need, lowers all circuits once serially to avoid cache races, then runs
the simulations in a process pool.  The figure scripts afterward read the cache
and only plot.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from common import RECURSION, cached_run, circuit_set
from puremagic.circuits import lower_benchmark

INF = float("inf")


def _configs(circuits: list[str]) -> list[tuple[str, dict]]:
    cfgs: list[tuple[str, dict]] = []
    for name in circuits:
        for omega in (1, INF):
            for mode in ("bus", "puremagic"):
                cfgs.append(("eff", dict(name=name, omega=omega, mode=mode)))
            # T-failure: PureMagic with and without injection failures.
            cfgs.append(("tf", dict(name=name, omega=omega, mode="puremagic")))
            cfgs.append(("tf", dict(name=name, omega=omega, mode="puremagic",
                                    model_t_failures=True)))
        # Cultivation distribution at omega=1 (both layouts).
        cfgs.append(("fig13", dict(name=name, omega=1, mode="bus")))
        cfgs.append(("fig13", dict(name=name, omega=1, mode="puremagic")))
        # FLASQ comparison reuses omega=1 volumes.
        cfgs.append(("flasq", dict(name=name, omega=1, mode="bus")))
        cfgs.append(("flasq", dict(name=name, omega=1, mode="puremagic")))
    return cfgs


def _work(item: tuple[str, dict]) -> str:
    tag, kwargs = item
    res = cached_run(tag, **kwargs)
    return f"{tag} {kwargs['name']} o{kwargs['omega']} {kwargs['mode']}" \
           f"{'+tf' if kwargs.get('model_t_failures') else ''}: cyc={res.cycles_median:.0f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=min(32, (os.cpu_count() or 8)))
    args = ap.parse_args()

    circuits = circuit_set(args.full)
    print(f"recursion={RECURSION}, circuits={len(circuits)}, workers={args.workers}")

    print("== pre-lowering circuits serially ==", flush=True)
    for name in circuits:
        lc = lower_benchmark(name, recursion_degree=RECURSION)
        print(f"  {name}: {lc.n_qubits}q {len(lc.gates)} gates", flush=True)

    cfgs = _configs(circuits)
    print(f"== {len(cfgs)} simulation configs ==", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_work, c): c for c in cfgs}
        for fut in as_completed(futures):
            done += 1
            try:
                msg = fut.result()
            except Exception as exc:  # keep going; report the failure
                c = futures[fut]
                msg = f"FAILED {c[0]} {c[1].get('name')}: {exc!r}"
            print(f"[{done}/{len(cfgs)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
