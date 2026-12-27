"""Code-beat-accurate timing model for LSQCA programs.

The simulator list-schedules the instruction stream in program order and splits
every instruction's cost into three
channels:

* **compute** -- logical operations executed in the CR (and the in-place op part
  of in-memory instructions), constrained by their logical operands.
* **magic** -- ``PM`` waits for a distilled magic state. Distillation runs in the
  background, so a ``PM`` only stalls (``clock = max(clock, ready_time)``) when
  the buffer is empty; otherwise it is free.
* **memory** -- LD/ST and the scan-positioning part of in-memory ops, serialized
  within each SAM bank while accesses to different banks may overlap.

The makespan is the latest scheduled instruction completion. The concealment is
emergent rather than a closed form: in a magic-bound circuit the repeated waits
stalls dominate, and the comparatively small memory cost mostly fits inside
those stalls (it shrinks the next stall instead of extending the makespan), so
overhead is small. In a Clifford-only circuit there are no magic stalls, so
every memory beat lands directly on the critical path and is exposed in full --
the central qualitative result of the reference. The conventional baseline runs
the *same* program on a floorplan whose LD/ST/positioning cost nothing, with the
same magic schedule, isolating the load/store overhead.

Reference: Kobori et al., LSQCA, HPCA 2025, Sec. VI (arXiv:2412.20486).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .floorplan import Floorplan
from .isa import Instruction, Opcode, OperandKind
from .msf import MagicStateSupply
from .program import Program

# Opcodes whose target is taken in the path with "more instructions" -- here, SK
# never skips (we always execute the conditioned op), per the reference's
# branch assumption.
_COMPUTE_BEATS = {
    Opcode.HD_C: 3,
    Opcode.PH_C: 2,
    Opcode.HD_M: 3,
    Opcode.PH_M: 2,
    Opcode.MXX_C: 1,
    Opcode.MZZ_C: 1,
    Opcode.MXX_M: 1,
    Opcode.MZZ_M: 1,
    Opcode.CX: 1,
}

# Opcodes whose memory cost is a scan-positioning move on the target SAM cell.
_INMEM_TARGET = {
    Opcode.HD_M,
    Opcode.PH_M,
    Opcode.MXX_M,
    Opcode.MZZ_M,
}


@dataclass
class SimResult:
    makespan: float
    n_instructions: int
    compute_beats: float
    magic_wait: float
    memory_per_bank: list[float]
    exposed_memory: float
    n_magic: int

    @property
    def cpi(self) -> float:
        return self.makespan / self.n_instructions if self.n_instructions else 0.0

    @property
    def memory_critical(self) -> float:
        return max(self.memory_per_bank, default=0.0)


@dataclass
class Simulator:
    floorplan: Floorplan
    supply: MagicStateSupply
    locality_aware_store: bool = True

    _home_bank: dict[str, int] = field(default_factory=dict, init=False)

    def run(self, program: Program) -> SimResult:
        fp = self.floorplan
        variables = program.variables
        fp.reset(variables)
        self.supply.reset()
        self._home_bank = {v: fp.bank_of(v) for v in variables}

        n_banks = max(1, fp.n_banks)
        # Source order is retained, but independent instructions are placed at
        # their earliest legal beat. This is the paper's no-reordering policy
        # while still exposing target-disjoint and multi-bank parallelism.
        bank_free = [0.0] * n_banks
        memory_per_bank = [0.0] * n_banks
        operand_ready: dict[str, float] = {}
        makespan = 0.0
        compute_beats = 0.0
        magic_wait = 0.0
        n_instr = 0
        n_magic = 0

        for instr in self._executed(program):
            n_instr += 1
            comp, memory_work, is_magic = self._resolve(instr)
            start = max((operand_ready.get(o, 0.0) for o in instr.operands), default=0.0)
            if is_magic:
                n_magic += 1
                ready = self.supply.consume()
                if ready > start:
                    magic_wait += ready - start
                    start = ready
            active_banks = [b for b in memory_work if b >= 0]
            if active_banks:
                start = max(start, *(bank_free[b] for b in active_banks))
            finish = start + comp + sum(memory_work.values())
            for bank, work in memory_work.items():
                if bank >= 0:
                    bank_free[bank] = finish
                    memory_per_bank[bank] += work
            for operand in instr.operands:
                operand_ready[operand] = finish
            makespan = max(makespan, finish)
            compute_beats += comp

        return SimResult(
            makespan=makespan,
            n_instructions=n_instr,
            compute_beats=compute_beats,
            magic_wait=magic_wait,
            memory_per_bank=memory_per_bank,
            exposed_memory=sum(memory_per_bank),
            n_magic=n_magic,
        )

    # --- helpers ---------------------------------------------------------
    def _executed(self, program: Program):
        """Yield the executed instruction stream (SK never skips its target)."""
        return iter(program.instructions)

    def _resolve(self, instr: Instruction) -> tuple[float, dict[int, float], bool]:
        """Return compute beats, memory work by bank, and magic consumption."""
        op = instr.opcode
        fp = self.floorplan
        comp = float(_COMPUTE_BEATS.get(op, 0))

        if op is Opcode.LD:
            var = instr.operands_of(OperandKind.MEM)[0]
            bank = fp.bank_of(var)
            return comp, {bank: float(fp.load_latency(var))}, False
        if op is Opcode.ST:
            var = instr.operands_of(OperandKind.MEM)[0]
            bank = self._home_bank.get(var, 0)
            lat = fp.store_latency(var, bank, self.locality_aware_store)
            return comp, {bank: float(lat)}, False
        if op is Opcode.PM:
            return comp + 1.0, {}, True  # move magic from MSF to CR
        if op is Opcode.CX:
            first, second = instr.operands_of(OperandKind.MEM)
            work = fp.cnot_memory_work(first, second, self.locality_aware_store)
            return comp, {bank: float(beats) for bank, beats in work.items()}, False
        if op in _INMEM_TARGET:
            var = instr.operands_of(OperandKind.MEM)[0]
            try:
                bank = fp.bank_of(var)
                mem = float(fp.inmem_latency(var))
            except KeyError:
                bank, mem = self._home_bank.get(var, 0), 0.0
            return comp, {bank: mem}, False
        return comp, {}, False
