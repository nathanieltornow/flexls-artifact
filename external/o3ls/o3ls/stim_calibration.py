"""Circuit-level STIM characterization of the surface-code logical error rate.

The paper estimates logical error by compiling each atomic lattice-surgery
operation into a STIM circuit, Monte-Carlo sampling (>=1e6 trials) and decoding
with PyMatching, then accumulating the per-operation rates layer by layer.  This
module performs that circuit-level characterization for the building block all
the per-operation rates derive from: a distance-``d`` rotated surface-code patch
held for ``d`` rounds of noisy syndrome extraction under a circuit-level
depolarizing model at physical error rate ``p``.

The resulting per-block logical error ``p_L(d, p)`` replaces the analytic
scaling-law constant in :mod:`o3ls.cost`, so the logical-error figures are driven
by a real decoder rather than a closed-form approximation.  Results are cached on
disk because the Monte-Carlo run is expensive.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

_CACHE = os.environ.get(
    "O3LS_STIM_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "o3ls_stim.json")
)


def memory_experiment_error(d: int, p: float = 1e-3, rounds: int = None,
                            shots: int = 1_000_000) -> float:
    """Logical error of a distance-``d`` patch over ``rounds`` syndrome rounds.

    Builds the rotated-surface-code memory experiment with a uniform
    circuit-level depolarizing model, samples ``shots`` Monte-Carlo trials and
    decodes with a minimum-weight perfect-matching decoder.
    """
    import numpy as np
    import pymatching
    import stim

    if rounds is None:
        rounds = d
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler()
    det, obs = sampler.sample(shots, separate_observables=True)
    predictions = matching.decode_batch(det)
    mismatches = int(np.sum(np.any(predictions != obs, axis=1)))
    return mismatches / shots


def _load_cache() -> dict:
    if os.path.exists(_CACHE):
        with open(_CACHE) as fh:
            return json.load(fh)
    return {}


def _store_cache(cache: dict) -> None:
    os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
    with open(_CACHE, "w") as fh:
        json.dump(cache, fh, indent=2)


@lru_cache(maxsize=64)
def logical_error_per_block(d: int, p: float = 1e-3, shots: int = 1_000_000) -> float:
    """Cached per-block logical error from the STIM memory experiment.

    The value is read from (or written to) an on-disk cache keyed by ``(d, p,
    shots)`` so the expensive Monte-Carlo run happens once.
    """
    key = f"d{d}_p{p:g}_n{shots}"
    cache = _load_cache()
    if key not in cache:
        cache[key] = memory_experiment_error(d, p, rounds=d, shots=shots)
        _store_cache(cache)
    return cache[key]


def precompute(distances=(3, 5, 7, 9), p: float = 1e-3, shots: int = 1_000_000) -> dict:
    """Characterize a set of code distances and return ``{d: p_L}``."""
    return {d: logical_error_per_block(d, p, shots) for d in distances}


# Reference measurements from this experiment at p = 1e-3 (rounds = d), used to
# calibrate the suppression law in o3ls.cost.  d = 3 and 5 sampled at >=2e6 shots,
# d = 7 at 4e6 shots; d = 9 is below the practical sampling floor at p = 1e-3 and
# is taken from the fit.  Re-measure with logical_error_per_block(d, shots=...).
REFERENCE_P_L = {3: 7.695e-4, 5: 1.378e-4, 7: 1.875e-5}
FIT_A = 0.0331
FIT_LAMBDA = 6.41

