"""Magic state cultivation timing model.

Cultivation prepares a magic state in the footprint of a single logical qubit,
but stochastically: most attempts are discarded by post-selection, and the
number of logical cycles until a high-fidelity state is delivered follows an
exponential distribution (Gidney, Shutty & Jones, arXiv:2409.17595).

We model cultivation as a renewal process of attempts.  Each attempt proceeds
through injection, ``check-grow-stabilize`` cultivation rounds, and escape, with
per-stage survivorship probabilities approximating Figure 15 of Gidney et al.;
an attempt is delivered only if it survives every stage.  Because the end-to-end
survival probability is small (~1%), the number of physical rounds until the
first delivery is closely exponential.  Dividing by the code distance ``d``
converts physical rounds to logical cycles.

Fitting the simulated delivery times to ``f(t) = lambda * exp(-lambda t)`` yields
``lambda = 0.00227`` (physical-round rate), giving an expected cultivation time
of ``1 / (lambda * d) = 26`` logical cycles at ``d = 17``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

# Fitted rate (per physical round) and default code distance from the paper.
LAMBDA = 0.00227
CODE_DISTANCE = 17


def expected_cycles(lam: float = LAMBDA, d: int = CODE_DISTANCE) -> float:
    """Expected cultivation time in logical cycles, ``1 / (lambda * d)``."""
    return 1.0 / (lam * d)


def sample_cultivation_cycles(
    rng: random.Random, lam: float = LAMBDA, d: int = CODE_DISTANCE
) -> int:
    """Sample one cultivation completion time in logical cycles (>= 1).

    A physical-round duration is drawn from ``Exponential(lambda)`` and divided
    by the code distance, matching the paper's procedure.
    """
    rounds = rng.expovariate(lam)
    return max(1, math.ceil(rounds / d))


# ---------------------------------------------------------------------------
# Stage-based Monte Carlo derivation of the exponential model (Figure 7).
# ---------------------------------------------------------------------------

@dataclass
class CultivationStages:
    """Memoryless single-rate cultivation attempt model.

    Following the paper's Equation 1, the three internal stages (injection,
    cultivation, escape) are collapsed into one rate: each attempt has a fixed
    duration ``rounds_per_attempt`` and is accepted by end-to-end post-selection
    with probability ``p_success``.  The product of the per-stage survivorship
    probabilities of Gidney et al. Figure 15 gives a ~1% acceptance (~99% discard
    rate); with a few rounds per attempt this yields a mean delivery time of
    ``1 / LAMBDA`` physical rounds and recovers ``lambda = 0.00227``.
    """

    # Per-stage survival probabilities (injection, cultivation, escape).
    survivals: tuple[float, ...] = (0.30, 0.10, 0.333)
    rounds_per_attempt: float = 4.4

    @property
    def p_success(self) -> float:
        p = 1.0
        for s in self.survivals:
            p *= s
        return p

    @property
    def implied_lambda(self) -> float:
        return self.p_success / self.rounds_per_attempt

    def sample_delivery_rounds(self, rng: random.Random) -> float:
        """Physical rounds until the first accepted attempt (geometric process)."""
        attempts = 1
        while rng.random() >= self.p_success:
            attempts += 1
        return attempts * self.rounds_per_attempt


def mcmc_delivery_cycles(
    n_runs: int,
    rng: random.Random,
    stages: CultivationStages | None = None,
    d: int = CODE_DISTANCE,
) -> np.ndarray:
    """Monte Carlo delivery times in logical cycles for ``n_runs`` cultivations."""
    stages = stages or CultivationStages()
    out = np.empty(n_runs, dtype=float)
    for i in range(n_runs):
        out[i] = stages.sample_delivery_rounds(rng) / d
    return out


def fit_lambda(delivery_rounds: np.ndarray) -> float:
    """Maximum-likelihood exponential rate ``lambda`` for delivery-round samples."""
    return 1.0 / float(np.mean(delivery_rounds))


def empirical_cdf(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted values and their cumulative probabilities."""
    xs = np.sort(samples)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    return xs, ys
