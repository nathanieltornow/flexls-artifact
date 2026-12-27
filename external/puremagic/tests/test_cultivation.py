"""Cultivation timing model: lambda recovery and exponential shape."""

from __future__ import annotations

import random

import numpy as np

from puremagic.cultivation import (
    CODE_DISTANCE,
    CultivationStages,
    LAMBDA,
    expected_cycles,
    fit_lambda,
    mcmc_delivery_cycles,
    sample_cultivation_cycles,
)


def test_implied_lambda_matches_paper():
    assert abs(CultivationStages().implied_lambda - LAMBDA) < 1e-4


def test_expected_cycles_is_26():
    assert abs(expected_cycles() - 26) < 1.0


def test_mcmc_recovers_lambda_and_mean():
    rng = random.Random(0)
    cyc = mcmc_delivery_cycles(200_000, rng)
    assert abs(cyc.mean() - 26) < 1.5
    assert abs(fit_lambda(cyc * CODE_DISTANCE) - LAMBDA) < 1e-4


def test_raw_distribution_matches_bus_routing_percentiles():
    """Unmitigated cultivation matches the paper's bus-routing distribution."""
    rng = random.Random(1)
    cyc = mcmc_delivery_cycles(300_000, rng)
    assert abs(np.median(cyc) - 18) < 1.5      # paper Fig. 13 median 18
    assert abs(np.percentile(cyc, 90) - 60) < 5  # paper Fig. 13 90th pct 60


def test_direct_sampler_mean():
    rng = random.Random(2)
    s = np.array([sample_cultivation_cycles(rng) for _ in range(100_000)])
    assert abs(s.mean() - 26) < 1.5
    assert s.min() >= 1
