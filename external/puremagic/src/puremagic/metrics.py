"""Spacetime-volume metrics.

The spacetime volume of a scheduled circuit is ``V = N * L`` where ``N`` is the
number of patches in the layout and ``L`` is the number of logical cycles.  The
success probability of a computation decays exponentially with spacetime volume,
so efficiency is defined as its inverse, ``E = 1 / V``: higher efficiency means
lower error.
"""

from __future__ import annotations


def volume(n_patches: int, cycles: int) -> int:
    return n_patches * cycles


def efficiency(n_patches: int, cycles: int) -> float:
    v = volume(n_patches, cycles)
    return 1.0 / v if v else 0.0


def efficiency_improvement(baseline_volume: float, improved_volume: float) -> float:
    """Fractional efficiency gain of ``improved`` over ``baseline``.

    Efficiency is inverse volume, so the improvement is
    ``baseline_volume / improved_volume - 1``.
    """
    if improved_volume <= 0:
        return 0.0
    return baseline_volume / improved_volume - 1.0
