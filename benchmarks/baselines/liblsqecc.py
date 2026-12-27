"""liblsqecc baseline shim.

Calls the upstream ``lsqecc_slicer`` C++ binary (built from sources in
``external/liblsqecc/``), feeds it an OpenQASMmin file, and parses the
``-f stats`` output. Independent of the rushhour IR.

Build prerequisite:

    cd external/liblsqecc && git submodule update --init --recursive --depth 1 \
        && mkdir -p build && cd build \
        && cmake -DCMAKE_BUILD_TYPE=Release .. && cmake --build . -j

The binary lands at ``external/liblsqecc/build/lsqecc_slicer``.

Provenance of parsed metrics (per ``src/patches/slice_stats.cpp``). The slicer
streams slices through a visitor and accumulates these Σ-volume totals on the fly
(``slice_stats.totals += compute_volume_counts(s)``), so they are produced WITHOUT
retaining or serializing any slice:
  - ``Total volume`` = Σ_slices (furthest_row+1) × (furthest_col+1)
  - ``Distillation volume`` = factory + (reserved) PreparedState cells
  - ``Unused routing volume`` = empty cells
  - ``Dead volume`` = Dead-typed cells
  - ``Other active volume``  = data + active routing/ancilla

Default (``materialize_slices=False``): invoke ``-f stats --noslices`` and read
the Σ-volumes straight from stdout. Nothing is written or parsed per slice, so a
multi-million-volume circuit costs constant memory instead of a multi-GB JSON.
This is all the routing-volume comparison needs (``volume_excl_magic`` = Total −
Distillation).

Exact mode (``materialize_slices=True``): also write the slice JSON and recover the
true grid shape + slice count. Needed only when per-step geometry is wanted, and
only safe on small circuits — the JSON is O(spacetime volume). The printed
``Slices N`` (``DensePatchComputationResult::slice_count_``) is NOT the true depth:
the visitor also fires on wait/stall slices and the final slice, which
``slice_count_`` skips, so it is a *lower bound*. The true slice count is
``len(JSON)`` = ``Total volume / (grid_h × grid_w)``.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from qiskit import QuantumCircuit, qasm2

from benchmarks.baselines._artifact import read_json, write_json

ARTIFACT_SUFFIX = ".lsqecc.json"

REPO_ROOT = Path(__file__).resolve().parents[2]
SLICER_BIN = REPO_ROOT / "external" / "liblsqecc" / "build" / "lsqecc_slicer"

_STATS_PATTERNS: dict[str, re.Pattern[str]] = {
    "slices": re.compile(r"^Slices\s+(\d+)\s*$", re.MULTILINE),
    "total_volume": re.compile(r"^Total volume:\s+(\d+)\s*$", re.MULTILINE),
    "distillation_volume": re.compile(r"^Distillation volume:\s+(\d+)", re.MULTILINE),
    "unused_routing_volume": re.compile(r"^Unused routing volume:\s+(\d+)", re.MULTILINE),
    "dead_volume": re.compile(r"^Dead volume:\s+(\d+)", re.MULTILINE),
    "other_active_volume": re.compile(r"^Other active volume:\s+(\d+)", re.MULTILINE),
    "ls_instructions": re.compile(r"^LS Instructions read\s+(\d+)\s*$", re.MULTILINE),
}


def measure(
    circuit: QuantumCircuit,
    *,
    artifact_path: Path,
    architecture: str = "compact",
    timeout: int = 120,
    seed: int = 0,  # noqa: ARG001 — liblsqecc is deterministic; accepted for API parity
    materialize_slices: bool = False,
    extra_args: tuple[str, ...] = (),
) -> dict[str, float]:
    """Run lsqecc_slicer on the circuit and report Σ-volume patch metrics.

    Args:
        circuit: A Qiskit QuantumCircuit in the Clifford+T basis (cx, h, x,
            z, s, sdg, t, tdg).  Continuous rotations must be synthesized
            upstream.
        architecture: One of ``"compact"`` (Litinski), ``"compact_no_clogging"``,
            ``"edpc"``. Passed as ``-L <arch>``.
        timeout: Subprocess wall-clock timeout (s). Also forwarded as ``-t``.
        materialize_slices: If True, also write + parse the per-slice JSON and
            cross-check it against the streamed stats. O(spacetime volume)
            memory/disk — debugging only. The stats stream already carries the
            exact geometry for the generated compact layouts: the slicer walks
            every slice under ``--noslices`` (only serialization is skipped),
            so the true depth is ``total_volume`` divided by the layout's tile
            count, which is a closed formula of the qubit count.
        extra_args: Additional CLI flags appended verbatim (e.g.
            ``("--numlanes", "2")``, ``("--disttime", "1")``).

    Returns:
        Dict with the Σ-volume breakdown (``total_volume``, ``distillation_volume``,
        ``unused_routing_volume``, ``dead_volume``, ``other_active_volume``,
        ``volume_excl_magic``), ``ls_instructions``, ``reported_slices`` (the
        exact slice count), ``num_steps``/``total_tiles``, ``grid_height``/
        ``grid_width`` for the generated compact layouts, ``architecture``, and
        ``materialized``.
    """
    if not SLICER_BIN.exists():
        msg = (
            f"lsqecc_slicer binary not found at {SLICER_BIN}. "
            "Build with:\n"
            "  cd external/liblsqecc && git submodule update --init --recursive --depth 1\n"
            "  && mkdir -p build && cd build && cmake -DCMAKE_BUILD_TYPE=Release ..\n"
            "  && cmake --build . -j --target lsqecc_slicer"
        )
        raise RuntimeError(msg)

    if not isinstance(circuit, QuantumCircuit):
        msg = "liblsqecc measurement expects a Qiskit QuantumCircuit."
        raise TypeError(msg)

    stripped = _strip_to_openqasmmin(circuit)

    with tempfile.TemporaryDirectory() as tmp_dir:
        qasm_path = Path(tmp_dir) / "input.qasm"
        json_path = Path(tmp_dir) / "slices.json"
        qasm2.dump(stripped, qasm_path)

        cmd = [str(SLICER_BIN), "-q", "-i", str(qasm_path), "-L", architecture]
        # `--noslices` streams the stats without serializing any slice; the exact
        # path additionally dumps the slice JSON to recover grid + true depth.
        cmd += ["-o", str(json_path)] if materialize_slices else ["--noslices"]
        cmd += ["-f", "stats", "-t", str(timeout), "--graceful", *extra_args]

        try:
            completed = subprocess.run(  # noqa: S603
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout + 30,
            )
        except subprocess.TimeoutExpired as exc:
            msg = f"lsqecc_slicer timed out after {timeout + 30} s."
            raise RuntimeError(msg) from exc

        if completed.returncode != 0:
            msg = (
                f"lsqecc_slicer failed (exit {completed.returncode}): "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
            raise RuntimeError(msg)

        slices = json.loads(json_path.read_text(encoding="utf-8")) if materialize_slices else None
        artifact = _write_artifact(
            artifact_path=artifact_path,
            stats_text=completed.stdout,
            slices=slices,
            architecture=architecture,
            n_qubits=stripped.num_qubits,
        )
        return _parse_result(
            stats_text=completed.stdout,
            slices=slices,
            architecture=architecture,
            n_qubits=stripped.num_qubits,
            artifact=artifact,
        )


def _write_artifact(
    *,
    artifact_path: Path,
    stats_text: str,
    slices: list | None,
    architecture: str,
    n_qubits: int | None = None,
) -> Path:
    out = artifact_path.with_suffix(ARTIFACT_SUFFIX) if artifact_path.suffix != ARTIFACT_SUFFIX else artifact_path
    payload: dict[str, Any] = {
        "architecture": architecture,
        "n_qubits": n_qubits,
        "stats": stats_text,
        "materialized": slices is not None,
    }
    if slices is not None:
        payload["slices"] = slices
    write_json(out, payload)
    return out


def extract(artifact_path: Path | str) -> dict[str, Any]:
    """Re-derive metrics from a saved lsqecc artifact (stats-only or full)."""
    payload = read_json(artifact_path)
    return _parse_result(
        stats_text=payload["stats"],
        slices=payload.get("slices"),
        architecture=payload["architecture"],
        artifact=Path(artifact_path),
        n_qubits=payload.get("n_qubits"),
    )


def _compact_dims(architecture: str, n_qubits: int | None) -> tuple[int, int] | None:
    """Grid dims of the generated compact layouts: 3 rows; the data columns
    (``ceil(n/2)``) plus the S-ancilla/routing strip, plus the 5-column
    T-distillation region unless no_clogging drops it. Mirrors
    ``make_compact_layout`` in liblsqecc."""
    if n_qubits is None:
        return None
    if architecture == "compact":
        return 3, math.ceil(n_qubits / 2) + 8
    if architecture == "compact_no_clogging":
        return 3, math.ceil(n_qubits / 2) + 3
    return None


def _parse_result(
    *,
    stats_text: str,
    slices: list[list[list[object]]] | None,
    architecture: str,
    artifact: Path,
    n_qubits: int | None = None,
) -> dict[str, float]:
    """Parse the streamed Σ-volume stats into exact geometry and depth."""
    parsed: dict[str, int] = {}
    for key, pat in _STATS_PATTERNS.items():
        m = pat.search(stats_text)
        if not m:
            msg = f"Missing stats field {key!r} in lsqecc output:\n{stats_text}"
            raise ValueError(msg)
        parsed[key] = int(m.group(1))

    total_v = parsed["total_volume"]
    if total_v <= 0:
        msg = f"Degenerate lsqecc volume {total_v}"
        raise ValueError(msg)

    result: dict[str, Any] = {
        "total_volume": float(total_v),
        "distillation_volume": float(parsed["distillation_volume"]),
        "unused_routing_volume": float(parsed["unused_routing_volume"]),
        "dead_volume": float(parsed["dead_volume"]),
        "other_active_volume": float(parsed["other_active_volume"]),
        # Logical routing volume: everything except the (possibly unused) factory.
        "volume_excl_magic": float(total_v - parsed["distillation_volume"]),
        "ls_instructions": int(parsed["ls_instructions"]),
        # The slicer's printed slice count batches instructions and undershoots
        # the true depth; the depth is recovered as total_volume / tile count.
        "reported_slices": int(parsed["slices"]),
        "architecture": architecture,
        "materialized": slices is not None,
        "artifact": str(artifact),
    }

    if slices is not None:
        if not isinstance(slices, list) or not slices:
            msg = "Unexpected slice array shape from lsqecc"
            raise ValueError(msg)
        n_slices = len(slices)
        grid_h = len(slices[0])
        grid_w = len(slices[0][0]) if grid_h and isinstance(slices[0][0], list) else 0
        per_slice = grid_h * grid_w
        if per_slice == 0 or n_slices * per_slice != total_v:
            msg = (
                f"Slice grid mismatch: json={n_slices}×{grid_h}×{grid_w} "
                f"({n_slices * per_slice}) vs stats total volume {total_v}"
            )
            raise ValueError(msg)
        result.update(
            grid_height=int(grid_h),
            grid_width=int(grid_w),
            total_tiles=int(per_slice),
            num_steps=int(n_slices),  # true depth = Total volume / per-slice tiles
        )
    else:
        dims = _compact_dims(architecture, n_qubits)
        if dims is not None:
            area = dims[0] * dims[1]
            num_steps, rem = divmod(total_v, area)
            if rem:
                msg = (
                    f"total volume {total_v} not divisible by the "
                    f"{dims[0]}x{dims[1]} = {area}-tile layout for "
                    f"{architecture}, n={n_qubits}"
                )
                raise ValueError(msg)
            result.update(
                grid_height=dims[0],
                grid_width=dims[1],
                total_tiles=int(area),
                num_steps=int(num_steps),
            )
    return result


_OPENQASMMIN_GATES = {"h", "x", "z", "s", "sdg", "t", "tdg", "cx"}


def _strip_to_openqasmmin(circuit: QuantumCircuit) -> QuantumCircuit:
    """Drop measurements/barriers/classical regs; keep only OpenQASMmin gates.

    Raises:
        ValueError: If the circuit contains gates outside the supported set
            (e.g. ``y``, ``sx``). Caller is expected to pre-synthesize to
            the Clifford+T basis first.
    """
    stripped = QuantumCircuit(circuit.num_qubits)
    for inst in circuit.data:
        name = inst.operation.name
        if name in {"barrier", "measure", "reset"}:
            continue
        if name not in _OPENQASMMIN_GATES:
            msg = (
                f"liblsqecc baseline received unsupported gate {name!r}. "
                f"Pre-synthesize to the Clifford+T basis first; supported gates are "
                f"{sorted(_OPENQASMMIN_GATES)}."
            )
            raise ValueError(msg)
        qidx = tuple(circuit.find_bit(q).index for q in inst.qubits)
        if name == "cx":
            stripped.cx(int(qidx[0]), int(qidx[1]))
        else:
            getattr(stripped, name)(int(qidx[0]))
    return stripped


__all__ = ["measure", "SLICER_BIN"]
