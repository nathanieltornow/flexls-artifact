import math

from lsqca.floorplan import Conventional, LineSAM, PointSAM


def test_point_density_approaches_one():
    # Point-SAM: n data + 1 scan + 6 CR.
    fp = PointSAM(n=400)
    assert fp.aux_cells == 1
    assert fp.cr_cells == 6
    assert fp.memory_density == 400 / 407
    assert PointSAM(n=10_000).memory_density > 0.999


def test_line_density_matches_reference_multiplier():
    # n=400 line-SAM lands near the paper's 400/462 ~= 0.865.
    fp = LineSAM(n=400)
    assert 0.85 < fp.memory_density < 0.88


def test_conventional_is_half():
    assert Conventional(n=400).memory_density == 0.5


def test_line_aux_is_a_full_column():
    fp = LineSAM(n=400)
    side = math.isqrt(400 - 1) + 1
    assert fp.aux_cells == side  # one scan line of grid height


def test_load_costs_more_than_inmem_seek():
    fp = PointSAM(n=64)
    fp.reset([f"q{i}" for i in range(64)])
    far = "q63"  # last cell, far corner
    seek = fp.inmem_latency(far)
    fp.reset([f"q{i}" for i in range(64)])
    load = fp.load_latency(far)
    assert load > seek  # a load adds the expensive port move


def test_locality_aware_store_picks_near_port():
    fp = LineSAM(n=64)
    fp.reset([f"q{i}" for i in range(63)])  # one empty cell remains far out
    fp.load_latency("q0")  # free a near-port cell
    near = fp.store_latency("qx", bank=0, locality_aware=True)
    fp.reset([f"q{i}" for i in range(63)])
    fp.load_latency("q0")
    far = fp.store_latency("qx", bank=0, locality_aware=False)
    assert near <= far
