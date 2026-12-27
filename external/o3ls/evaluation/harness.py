"""Shared evaluation utilities: benchmark suites and compiler runners."""

from __future__ import annotations

from typing import Dict, List

from o3ls import compile_lapbc, compile_o3ls, compile_spc, compile_sparo
from o3ls.benchmarks import get

# A representative subset of the FT algorithm families the paper evaluates,
# sized to keep the full sweep tractable on a laptop.  Larger instances
# (adder_n118, multiplier_n45, ...) compile too, just more slowly.
SUITE: List[str] = [
    "adder_n4",
    "adder_n28",
    "bell_n4",
    "cat_n22",
    "qft_n4",
    "ising_n26",
    "ising_n34",
    "knn_n25",
    "multiplier_n15",
    "swap_test_n25",
    "wstate_n27",
    "seca_n11",
    "hs_n4",
    "dnn_n8",
]

COMPILERS = {
    "SPC": lambda c: compile_spc(c, layout="compact"),
    "SPC-std": lambda c: compile_spc(c, layout="standard"),
    "LAPBC": compile_lapbc,
    "SPARO": compile_sparo,
    "O3LS": compile_o3ls,
}


def run_suite(names: List[str] = None, compilers: Dict = None) -> Dict[str, Dict[str, object]]:
    """Compile every benchmark with every compiler; return ``results[name][tag]``."""
    names = names or SUITE
    compilers = compilers or COMPILERS
    out: Dict[str, Dict[str, object]] = {}
    for name in names:
        circuit = get(name)
        out[name] = {tag: fn(circuit) for tag, fn in compilers.items()}
    return out


def relative_ler(results: Dict[str, Dict[str, object]], baselines: List[str]) -> Dict[str, Dict[str, float]]:
    """Per-benchmark relative LER: each compiler's LER divided by the worst among
    the given set (so the worst is 1.0), matching the paper's RLER figures."""
    rel: Dict[str, Dict[str, float]] = {}
    for name, res in results.items():
        worst = max(res[b].logical_error_rate for b in baselines)
        worst = worst or 1.0
        rel[name] = {tag: r.logical_error_rate / worst for tag, r in res.items()}
    return rel


def reduction(o3ls_val: float, base_val: float) -> float:
    return 100.0 * (1.0 - o3ls_val / base_val) if base_val else 0.0
