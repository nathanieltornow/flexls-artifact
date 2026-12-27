//! The ready frontier of the circuit DAG.
//!
//! Tracks which gates have all their predecessors served and are therefore
//! eligible to run. The lowering loop serves gates off the frontier and calls
//! [`complete`](Frontier::complete) to advance it.

use crate::ir::dag::Dag;
use crate::ir::logical::LogicalOp;

/// The merge duration a gate lowers to, used to weight the criticality path: a CNOT
/// is a distance-2 merge, a T/S a distance-1 merge, local Cliffords are free.
fn merge_weight(op: LogicalOp) -> f64 {
    match op {
        LogicalOp::Cnot { .. } => 2.0,
        LogicalOp::T { .. } | LogicalOp::S { .. } => 1.0,
        LogicalOp::H { .. } | LogicalOp::X { .. } | LogicalOp::Z { .. } => 0.0,
    }
}

/// Readiness state over a DAG: which nodes can run now, advanced as gates serve.
/// Holds the DAG it traverses, so consumers need only the frontier to read both
/// the ready set and each node's op.
pub struct Frontier<'a> {
    /// The DAG being traversed.
    dag: &'a Dag<LogicalOp>,
    /// Unsatisfied predecessor count per node; a node is ready at zero.
    remaining: Vec<usize>,
    /// Successor lists (the DAG stores only predecessors).
    succs: Vec<Vec<usize>>,
    /// Nodes ready to run and not yet served.
    ready: Vec<usize>,
    /// Per-node criticality (bottom level): the longest weighted path from the node
    /// to a sink. Serving high-criticality gates first shortens the makespan.
    crit: Vec<f64>,
    /// Nodes not yet completed.
    left: usize,
}

impl<'a> Frontier<'a> {
    pub fn new(dag: &'a Dag<LogicalOp>) -> Self {
        let n = dag.len();
        let mut remaining = vec![0usize; n];
        let mut succs = vec![Vec::new(); n];
        for node in dag.nodes() {
            remaining[node.idx] = node.preds.len();
            for &p in &node.preds {
                succs[p].push(node.idx);
            }
        }
        // Bottom level over the merge-weighted DAG. Nodes are in topological order,
        // so a single reverse pass over successors suffices.
        let mut crit = vec![0.0f64; n];
        for idx in (0..n).rev() {
            let succ_max = succs[idx].iter().map(|&s| crit[s]).fold(0.0f64, f64::max);
            crit[idx] = merge_weight(dag.nodes()[idx].op) + succ_max;
        }
        let ready = (0..n).filter(|&i| remaining[i] == 0).collect();
        Self {
            dag,
            remaining,
            succs,
            ready,
            crit,
            left: n,
        }
    }

    /// Nodes eligible to run now.
    pub fn ready(&self) -> &[usize] {
        &self.ready
    }

    /// Ready nodes most-critical first (ties broken by node id for determinism) —
    /// the order the scheduler should attempt to route them in.
    pub fn by_criticality(&self) -> Vec<usize> {
        let mut order = self.ready.clone();
        order.sort_unstable_by(|&a, &b| {
            self.crit[b]
                .partial_cmp(&self.crit[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        order
    }

    /// The logical op of a node.
    pub fn op(&self, node: usize) -> LogicalOp {
        self.dag.nodes()[node].op
    }

    /// Whether every gate has been completed.
    pub fn done(&self) -> bool {
        self.left == 0
    }

    /// Mark `node` served: drop it from the ready set and release successors
    /// whose last predecessor it was. A no-op if `node` is not currently ready
    /// (already completed, or never released), so a double-complete can't
    /// underflow the outstanding count.
    pub fn complete(&mut self, node: usize) {
        let Some(pos) = self.ready.iter().position(|&x| x == node) else {
            return;
        };
        self.ready.swap_remove(pos);
        self.left -= 1;
        let succs = std::mem::take(&mut self.succs[node]);
        for s in succs {
            self.remaining[s] -= 1;
            if self.remaining[s] == 0 {
                self.ready.push(s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::logical::LogicalQubit;

    fn h(q: u32) -> LogicalOp {
        LogicalOp::h(LogicalQubit(q))
    }
    fn cx(c: u32, t: u32) -> LogicalOp {
        LogicalOp::cnot(LogicalQubit(c), LogicalQubit(t))
    }

    #[test]
    fn chain_releases_one_at_a_time() {
        // h q0; cx q0,q1; cx q1,q2 — a strict chain on shared qubits.
        let dag = Dag::from_ops([h(0), cx(0, 1), cx(1, 2)]);
        let mut f = Frontier::new(&dag);
        assert_eq!(f.ready(), &[0]);
        f.complete(0);
        assert_eq!(f.ready(), &[1]);
        f.complete(1);
        assert_eq!(f.ready(), &[2]);
        f.complete(2);
        assert!(f.done());
    }

    #[test]
    fn independent_gates_are_ready_together() {
        // h q0; h q1 — disjoint qubits, both ready at once.
        let dag = Dag::from_ops([h(0), h(1)]);
        let f = Frontier::new(&dag);
        let mut ready = f.ready().to_vec();
        ready.sort();
        assert_eq!(ready, vec![0, 1]);
        assert!(!f.done());
    }

    #[test]
    fn double_complete_is_a_no_op() {
        let dag = Dag::from_ops([h(0), h(1)]);
        let mut f = Frontier::new(&dag);
        f.complete(0);
        f.complete(0); // must not underflow the outstanding count
        assert_eq!(f.ready(), &[1]);
        f.complete(1);
        assert!(f.done());
    }
}
