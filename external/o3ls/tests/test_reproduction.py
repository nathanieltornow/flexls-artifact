"""Reproduction of the paper's Fig. 4 worked example (Zhu et al.,
arXiv:2604.15099): the Z0 Z1 Z2 Z3 Z4 measurement on the compact-style layout,
with the published time-step and tile counts."""

from o3ls.layout import ANCILLA, Board, Z_EW, Z_NS
from o3ls.pauli import MEASURE, Pauli, Rotation
from o3ls.scheduling import schedule


def _fig4_compact_board() -> Board:
    """The 4x4 compact-style board of Fig. 4 (middle panel): ancilla patch in
    the top-left corner, q3 and q5 in the top row, and q0, q1, q2, q4 packed
    along the bottom row with their Z boundaries facing the neighbouring
    patches / board edge, so all four must rotate before the measurement."""
    b = Board(4, 4)
    b.place((0, 0), ANCILLA, Z_NS)
    b.place((0, 2), 3, Z_NS)
    b.place((0, 3), 5, Z_NS)
    for col, q in enumerate((0, 1, 2, 4)):
        b.place((3, col), q, Z_EW)
    return b


def test_fig4_compact_measurement_costs_four_time_steps():
    """The compact panel's published counts are reproduced.

    Fig. 4 (middle) annotates the Z0 Z1 Z2 Z3 Z4 measurement with "Rotate 4",
    "Time Overhead: 4", "Space Overhead: 16 tiles", "Routing Space Used: 6
    tiles": one parallel rotation layer of the four bottom-row patches
    (3 time steps, Fig. 3) followed by the multi-patch measurement (1 step).
    Time steps, rotation count, and board tiles are exact integer
    reproductions (zero tolerance). Routing space is allowed to be one tile
    under the figure: the drawn ancilla region spans 6 tiles, while Dijkstra
    finds the minimal 5-tile Steiner tree over the same routing rows.
    """
    op = Rotation(Pauli.from_dict(6, {q: "Z" for q in range(5)}), MEASURE, 1)
    sched = schedule(_fig4_compact_board(), [op], loose=True)
    assert sched.time_steps == 4
    assert sched.n_rotations == 4
    assert sched.board_tiles == 16
    assert 5 <= sched.path_length <= 6
    assert [l.kind for l in sched.layers] == ["rotate", "measure"]
