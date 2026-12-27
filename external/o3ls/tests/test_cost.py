from o3ls.cost import Layer, Schedule, logical_error_per_block
from o3ls.stim_calibration import FIT_A, FIT_LAMBDA, REFERENCE_P_L


def test_per_block_error_matches_stim_calibration():
    """The cost model's per-block error reproduces the STIM-calibrated fit and is
    close to the directly measured reference points at p = 1e-3."""
    for d, measured in REFERENCE_P_L.items():
        fit = FIT_A * FIT_LAMBDA ** (-(d + 1) / 2)
        model = logical_error_per_block(d, p=1e-3)
        assert abs(model - fit) / fit < 1e-6           # model == calibrated fit
        assert 0.5 < model / measured < 2.0            # within 2x of measurement


def test_per_block_error_decreases_with_distance():
    vals = [logical_error_per_block(d) for d in (3, 5, 7, 9, 11)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_schedule_ler_accumulates_layers():
    s = Schedule(n_total_patches=4, board_tiles=16)
    s.layers = [
        Layer("measure", 1, n_measured_patches=2, path_len=5, n_idle_patches=2),
        Layer("rotate", 3, n_rotating_patches=1, n_idle_patches=3),
    ]
    ler = s.logical_error_rate(d=9)
    # two layers, each contributes a positive increment
    assert ler > 0
    # dropping a layer lowers the total
    s2 = Schedule(n_total_patches=4, board_tiles=16)
    s2.layers = s.layers[:1]
    assert s2.logical_error_rate(d=9) < ler
