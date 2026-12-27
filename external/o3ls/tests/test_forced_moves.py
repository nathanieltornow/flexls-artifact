"""Move pricing for deadlocked (force-scheduled) operations.

When routing deadlocks, the scheduler prices the patch moves that would make
the operation routable — one move per extra routing pocket in a greedy cover,
one per patch whose needed boundary touches no routing tile in any
orientation — as a ``move`` layer before the forced measurement.
"""

from o3ls.cost import COST_MEASURE
from o3ls.layout import Board, Z_EW
from o3ls.pauli import PI_8, Pauli, Rotation
from o3ls.scheduling import _forced_move_cost, schedule


def _rot(n: int, zs: list[int]) -> Rotation:
    return Rotation(Pauli.from_dict(n, {q: "Z" for q in zs}), PI_8, +1)


def test_shared_pocket_costs_one_move():
    # 3x5 board, wall of patches at column 2. Both wall patches in the Z_EW
    # orientation expose Z into the west AND east pockets, so a single pocket
    # covers the product: the charge is the minimum of one move.
    board = Board(3, 5)
    for r in range(3):
        board.place((r, 2), r, Z_EW)
    assert _forced_move_cost(board, _rot(3, [0, 2])) == 1


def test_three_disjoint_pockets_cost_two_moves():
    # 3x7 board, walls at columns 2 and 4 make three pockets: west (cols
    # 0-1), middle (col 3), east (cols 5-6). Each data patch reaches exactly
    # one pocket, so covering the product takes three pockets = two moves.
    board = Board(3, 7)
    for r in range(3):
        board.place((r, 2), 10 + r)
        board.place((r, 4), 20 + r)
    board.place((0, 0), 0)  # Z accesses: S=(1,0) west pocket only
    board.place((0, 3), 1)  # Z accesses: S=(1,3) middle pocket only
    board.place((0, 6), 2)  # Z accesses: S=(1,6) east pocket only
    assert _forced_move_cost(board, _rot(3, [0, 1, 2])) == 2


def test_unexposable_patch_adds_a_move():
    # 3x3 board: patch 1 is enclosed on all four sides (no orientation
    # exposes Z to any routing tile), and patches 0 and 2 reach disjoint
    # pockets — top corners vs bottom corners, all singletons.
    board = Board(3, 3)
    board.place((0, 1), 0, Z_EW)  # Z edges: (0,0) and (0,2)
    board.place((1, 0), 10)
    board.place((1, 1), 1)        # enclosed: N/S/E/W are all patches
    board.place((1, 2), 11)
    board.place((2, 1), 2, Z_EW)  # Z edges: (2,0) and (2,2)
    # patch 1 alone with patch 0: one pocket pick, +1 unexposable = 1.
    assert _forced_move_cost(board, _rot(2, [0, 1])) == 1
    # disjoint pockets (0 vs 2) contribute one bridging move, the enclosed
    # patch another: 2 total.
    assert _forced_move_cost(board, _rot(3, [0, 1, 2])) == 2


def test_scheduler_prices_moves_on_deadlock():
    # Patches whose only exposures live in different singleton pockets: the
    # bus cannot exist and no rotation helps, so the run must contain a move
    # layer and still complete.
    board = Board(3, 3)
    board.place((0, 1), 0, Z_EW)  # Z edges: (0,0) and (0,2)
    board.place((1, 0), 10)
    board.place((1, 1), 11)
    board.place((1, 2), 12)
    board.place((2, 1), 1, Z_EW)  # Z edges: (2,0) and (2,2)
    sched = schedule(board, [_rot(2, [0, 1])], loose=True)
    kinds = [layer.kind for layer in sched.layers]
    assert "move" in kinds
    move = next(layer for layer in sched.layers if layer.kind == "move")
    assert move.time_cost >= 1
    assert sched.time_steps >= move.time_cost + COST_MEASURE
    assert sched.occupied_blocks() <= sched.board_tiles * sched.time_steps
