//! Generic DAG over an [`Operation`] trait.
//!
//! Adding an op wires predecessor edges to the most recent prior ops that
//! touched any shared resource. Nodes are appended in topological order:
//! every predecessor index is strictly less than its node's own index.

use std::collections::HashMap;
use std::hash::Hash;

use smallvec::SmallVec;

pub trait Operation: Clone {
    type Resource: Eq + Hash + Clone;
    fn operands(&self) -> SmallVec<[Self::Resource; 4]>;
    fn duration(&self) -> f64;
}

#[derive(Debug, Clone)]
pub struct Node<Op: Operation> {
    pub op: Op,
    pub idx: usize,
    pub preds: SmallVec<[usize; 4]>,
}

#[derive(Debug, Clone, Default)]
pub struct Dag<Op: Operation> {
    nodes: Vec<Node<Op>>,
    last_writer: HashMap<Op::Resource, usize>,
}

impl<Op: Operation> Dag<Op> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            last_writer: HashMap::new(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            last_writer: HashMap::with_capacity(cap),
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn nodes(&self) -> &[Node<Op>] {
        &self.nodes
    }

    pub fn add(&mut self, op: Op) -> usize {
        let idx = self.nodes.len();
        let mut preds: SmallVec<[usize; 4]> = SmallVec::new();
        let operands = op.operands();
        for res in operands.iter() {
            if let Some(&prev) = self.last_writer.get(res) {
                if !preds.contains(&prev) {
                    preds.push(prev);
                }
            }
        }
        self.nodes.push(Node {
            op: op.clone(),
            idx,
            preds,
        });
        for res in operands.into_iter() {
            self.last_writer.insert(res, idx);
        }
        idx
    }

    pub fn topo(&self) -> impl Iterator<Item = &Node<Op>> {
        self.nodes.iter()
    }

    pub fn from_ops<I: IntoIterator<Item = Op>>(ops: I) -> Self {
        let mut dag = Self::new();
        for op in ops {
            dag.add(op);
        }
        dag
    }

    /// Makespan of the ASAP schedule: max end-time across all nodes. Each node
    /// starts as early as its predecessors permit and runs for `op.duration`.
    pub fn timespan(&self) -> f64 {
        self.timespan_by(|op| op.duration())
    }

    /// Makespan of the ASAP schedule under a caller-supplied duration model.
    /// Used where the metric's cost model differs from the scheduler's (e.g.
    /// the logical floor prices a CNOT at one round — the teleported
    /// realization's chain advance — while the DAG's own duration keeps the
    /// corridor cost the router plans with).
    pub fn timespan_by(&self, duration: impl Fn(&Op) -> f64) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut end_time = vec![0.0f64; self.nodes.len()];
        let mut latest = 0.0f64;
        for node in &self.nodes {
            let mut start = 0.0f64;
            for &p in &node.preds {
                if end_time[p] > start {
                    start = end_time[p];
                }
            }
            let finish = start + duration(&node.op);
            end_time[node.idx] = finish;
            if finish > latest {
                latest = finish;
            }
        }
        latest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::smallvec;

    #[derive(Clone)]
    struct FakeOp {
        ops: SmallVec<[u32; 4]>,
        d: f64,
    }
    impl Operation for FakeOp {
        type Resource = u32;
        fn operands(&self) -> SmallVec<[u32; 4]> {
            self.ops.clone()
        }
        fn duration(&self) -> f64 {
            self.d
        }
    }

    #[test]
    fn empty_dag_has_zero_timespan() {
        let dag: Dag<FakeOp> = Dag::new();
        assert_eq!(dag.timespan(), 0.0);
    }

    #[test]
    fn single_op_resource_chain() {
        let mut dag: Dag<FakeOp> = Dag::new();
        let a = dag.add(FakeOp {
            ops: smallvec![0],
            d: 1.0,
        });
        let b = dag.add(FakeOp {
            ops: smallvec![0],
            d: 2.0,
        });
        let c = dag.add(FakeOp {
            ops: smallvec![0],
            d: 1.0,
        });
        assert!(dag.nodes()[a].preds.is_empty());
        assert_eq!(dag.nodes()[b].preds.as_slice(), &[a]);
        assert_eq!(dag.nodes()[c].preds.as_slice(), &[b]);
        assert_eq!(dag.timespan(), 4.0);
    }

    #[test]
    fn parallel_resources_have_no_edges() {
        let mut dag: Dag<FakeOp> = Dag::new();
        dag.add(FakeOp {
            ops: smallvec![0],
            d: 2.0,
        });
        dag.add(FakeOp {
            ops: smallvec![1],
            d: 3.0,
        });
        assert_eq!(dag.timespan(), 3.0);
    }

    #[test]
    fn dedup_preds_when_op_touches_same_writer_twice() {
        let mut dag: Dag<FakeOp> = Dag::new();
        let a = dag.add(FakeOp {
            ops: smallvec![0, 1],
            d: 1.0,
        });
        // op touches both resources; both last-writer = a; preds should be [a] once.
        let b = dag.add(FakeOp {
            ops: smallvec![0, 1],
            d: 1.0,
        });
        assert_eq!(dag.nodes()[b].preds.as_slice(), &[a]);
    }
}
