"""Magic State Factory supply model.

Each factory produces one distilled magic state every ``period`` code beats
(15 by default, per Litinski). ``n_factories`` run in parallel and feed a shared
buffer of capacity ``buffer_size`` — two per factory in the reference (Sec.
VI-A: "the number of magic-state buffers is set to 2n for a given number of
factories n"). Because preparation can run ahead of consumption, the buffer is
full at program start, so the first ``buffer_size`` magic states are available
immediately and later ones are rate-limited by total throughput
``n_factories / period``.

Reference: Kobori et al., LSQCA, HPCA 2025, Sec. VI-A (arXiv:2412.20486);
D. Litinski, "Magic State Distillation: Not as Costly as You Think," Quantum 3,
205 (2019).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MagicStateSupply:
    n_factories: int = 1
    buffer_size: int | None = None  # None -> 2 * n_factories
    period: int = 15

    _consumed: int = 0

    def reset(self) -> None:
        self._consumed = 0

    def ready_time(self, index: int) -> float:
        """Earliest code beat at which the ``index``-th magic state is ready.

        States ``0 .. buffer_size-1`` are pre-buffered (ready at t=0); each
        subsequent batch of ``n_factories`` becomes ready every ``period`` beats.
        """
        buffer_size = (
            self.buffer_size
            if self.buffer_size is not None
            else 2 * self.n_factories
        )
        if index < buffer_size:
            return 0.0
        beyond = index - buffer_size
        return (beyond // self.n_factories + 1) * self.period

    def consume(self) -> float:
        t = self.ready_time(self._consumed)
        self._consumed += 1
        return t
