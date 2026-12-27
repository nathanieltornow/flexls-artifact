"""O3LS-IR: the Pauli Directed Acyclic Graph (PDAG).

Each Pauli operation (a ``pi/8`` rotation or a measurement) is a node.  A
directed edge ``P_i -> P_j`` exists iff there is a qubit ``q`` on which both act
non-trivially and no operation between them touches ``q`` (paper, Section III-B).
The PDAG therefore encodes execution dependencies: a node with in-degree zero is
executable, and disjoint-support operations on the current frontier run in
parallel.  The IR also exposes the per-qubit rotation demand used by the
edge-aware initial mapping (Module 4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from .pauli import Rotation


@dataclass
class PDAGNode:
    idx: int
    rot: Rotation
    preds: Set[int] = field(default_factory=set)
    succs: Set[int] = field(default_factory=set)


class PDAG:
    """Pauli DAG built from an ordered PBC instruction stream."""

    def __init__(self, stream: List[Rotation]):
        self.nodes: List[PDAGNode] = [PDAGNode(i, r) for i, r in enumerate(stream)]
        self.n_qubits = stream[0].pauli.n if stream else 0
        self._build_edges()

    def _build_edges(self) -> None:
        last: Dict[int, int] = {}  # qubit -> index of most recent node touching it
        for node in self.nodes:
            for q in node.rot.pauli.support:
                if q in last:
                    p = last[q]
                    self.nodes[p].succs.add(node.idx)
                    node.preds.add(p)
                last[q] = node.idx

    # -- frontier / scheduling support --------------------------------------
    def frontier(self, removed: Set[int]) -> List[int]:
        """Indices whose predecessors are all removed (executable now)."""
        out = []
        for node in self.nodes:
            if node.idx in removed:
                continue
            if all(p in removed for p in node.preds):
                out.append(node.idx)
        return out

    def topological_order(self) -> List[int]:
        indeg = {nd.idx: len(nd.preds) for nd in self.nodes}
        ready = [i for i, d in indeg.items() if d == 0]
        order: List[int] = []
        while ready:
            i = ready.pop(0)
            order.append(i)
            for s in sorted(self.nodes[i].succs):
                indeg[s] -= 1
                if indeg[s] == 0:
                    ready.append(s)
        return order

    # -- Module 4 support ---------------------------------------------------
    def rotation_demand(self) -> Dict[int, int]:
        """Estimate, per qubit, how often it switches between exposing an X and a
        Z operator across the operations touching it.

        A switch implies a costly patch rotation when the qubit's patch exposes
        only one boundary type, so qubits with high switch counts are the ones
        the edge-aware mapping wants on corner patches (Module 4).
        """
        seq: Dict[int, List[str]] = {q: [] for q in range(self.n_qubits)}
        for node in self.topological_order():
            pauli = self.nodes[node].rot.pauli
            for q in pauli.support:
                label = pauli.label_at(q)
                # Y exposes both; treat as a switch-inducing demand on its own.
                seq[q].append(label)
        demand: Dict[int, int] = {}
        for q, labels in seq.items():
            switches = 0
            prev = None
            for lab in labels:
                if lab == "Y":
                    switches += 1
                elif prev is not None and lab != prev and prev != "Y":
                    switches += 1
                prev = lab
            demand[q] = switches
        return demand

    def __len__(self) -> int:
        return len(self.nodes)
