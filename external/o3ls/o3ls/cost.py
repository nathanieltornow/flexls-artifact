"""Cost model: time steps, ancilla path length, and analytical logical error.

Per-operation time costs follow Fig. 3 of the paper, in units of code-cycle
rounds (the symbol ``odot``):

    initialisation / shrink   0
    expansion / move          1
    multi-patch measurement   1
    patch rotation            3   (deformation + corner movement + translation)

The logical error rate is estimated with the layer-wise accumulation model of
Section IV-A (following SPARO):

    p_total ~= sum_t [ 1 - (1 - P_PPM) (1 - P_PR) (1 - P_idle) ]

where for each scheduled layer ``t`` the Pauli-product-measurement term scales
with the routing-path length and the number of patches measured, the
patch-rotation term with the number of rotating patches (three slices each), and
the idling term with the number of idle patches and the layer duration.  Each
term is built from the per-patch surface-code logical error of a distance-``d``
code over one ``d``-round block,

    p_L(d) = A * (p / p_th)^((d+1)/2),

the standard exponential suppression below threshold.  Absolute constants cancel
in the relative-LER comparisons that the paper's figures report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

# Fig. 3 time costs (rounds).
COST_INIT = 0
COST_SHRINK = 0
COST_EXPAND = 1
COST_MOVE = 1
COST_MEASURE = 1
COST_ROTATION = 3


# Surface-code logical-error suppression, calibrated from the circuit-level STIM
# rotated-surface-code memory experiment (distances 3/5/7, depolarizing
# p = 1e-3, >=4e6 Monte-Carlo shots, minimum-weight-matching decoding via
# PyMatching): p_L(d) = A * Lambda^(-(d+1)/2), with the fit below.  See
# o3ls.stim_calibration; the per-call STIM run is avoided by using the fit.
_STIM_A = 0.0331
_STIM_LAMBDA = 6.41  # per-two-distance suppression factor at p = 1e-3
_STIM_P = 1e-3


def logical_error_per_block(d: int, p: float = 1e-3) -> float:
    """Surface-code logical error per patch per ``d``-round block.

    Uses the STIM-calibrated suppression law at the calibration point
    ``p = 1e-3``; for other physical error rates the suppression factor is scaled
    so ``Lambda`` tracks ``p_th / p`` (``p_th`` implied by the calibration).
    """
    p_th = _STIM_LAMBDA * _STIM_P  # implied threshold from the calibrated Lambda
    return _STIM_A * (p / p_th) ** ((d + 1) / 2.0)


@dataclass
class Layer:
    """One scheduled time layer and the quantities its error depends on."""

    kind: str  # 'measure' | 'rotate' | 'move'
    time_cost: int
    n_measured_patches: int = 0
    path_len: int = 0
    n_rotating_patches: int = 0
    n_idle_patches: int = 0


@dataclass
class Schedule:
    """Result of scheduling: aggregate metrics plus the per-layer breakdown."""

    layers: List[Layer] = field(default_factory=list)
    n_total_patches: int = 0
    board_tiles: int = 0

    # -- aggregate metrics ---------------------------------------------------
    @property
    def time_steps(self) -> int:
        return sum(l.time_cost for l in self.layers)

    @property
    def path_length(self) -> int:
        return sum(l.path_len for l in self.layers)

    @property
    def avg_path_length(self) -> float:
        """Mean routing-bus length per measurement layer (the Fig. 10 metric)."""
        meas = [l for l in self.layers if l.kind == "measure"]
        if not meas:
            return 0.0
        return sum(l.path_len for l in meas) / len(meas)

    @property
    def n_rotations(self) -> int:
        return sum(l.n_rotating_patches for l in self.layers)

    @property
    def n_measure_layers(self) -> int:
        return sum(1 for l in self.layers if l.kind == "measure")

    def rotation_time_fraction(self) -> float:
        rot = sum(l.time_cost for l in self.layers if l.kind == "rotate")
        total = self.time_steps
        return rot / total if total else 0.0

    def occupied_blocks(self) -> int:
        """Tile-timesteps holding live logical information, summed over layers:
        measured patches plus their routing bus for each measurement layer,
        three slices per rotating patch, and idle data patches for the layer's
        duration. Empty routing tiles carry no logical qubit and contribute
        nothing. This is the same exposure that ``logical_error_rate`` prices,
        as raw blocks. Each layer is capped at the board's capacity: the
        congestion-fallback layers estimate their bus by Manhattan distance,
        which can exceed the tiles that physically exist, and a forced layer
        means the routing region is saturated anyway."""
        return sum(
            min(
                l.n_measured_patches + l.path_len
                + 3 * l.n_rotating_patches
                + l.n_idle_patches * l.time_cost,
                self.board_tiles * l.time_cost,
            )
            for l in self.layers
        )

    # -- analytical logical error rate --------------------------------------
    def logical_error_rate(self, d: int = 9, p: float = 1e-3) -> float:
        pL = logical_error_per_block(d, p)
        total = 0.0
        for l in self.layers:
            p_ppm = _clip((l.n_measured_patches + l.path_len) * pL)
            p_pr = _clip(3 * l.n_rotating_patches * pL)
            p_idle = _clip(l.n_idle_patches * pL * l.time_cost)
            total += 1.0 - (1.0 - p_ppm) * (1.0 - p_pr) * (1.0 - p_idle)
        return total


def _clip(x: float) -> float:
    return 0.0 if x < 0 else (1.0 if x > 1 else x)


def space_time_volume(schedule: Schedule) -> int:
    """Space-time volume = board tiles x time steps (paper's overhead proxy)."""
    return schedule.board_tiles * schedule.time_steps
