//! ASAP timing clock for physical ops.
//!
//! A [`Clock`] tracks when each patch next becomes free and the running
//! makespan. It is the single definition of the as-soon-as-possible schedule:
//! an op starts once the latest of its operand patches is free and holds them
//! for its duration. The live compiler and the validation oracle share it so
//! they cannot disagree about timing.

use std::collections::HashMap;

use crate::ir::dag::Operation;
use crate::ir::physical::{PhysicalOp, PhysicalQubit};

/// ASAP schedule over physical ops. A patch never touched is free at time 0.
#[derive(Debug, Clone)]
pub struct Clock {
    free_time: HashMap<PhysicalQubit, f64>,
    timespan: f64,
    /// Scheduling occupancy of one `CultivateMagic`, in logical timesteps
    /// (see [`PhysicalOp::duration_with`]). Fixed at construction so every
    /// tick of a schedule prices cultivation identically.
    cult_rounds: f64,
}

impl Default for Clock {
    fn default() -> Self {
        Self::with_cult_rounds(2.0)
    }
}

impl Clock {
    /// A clock at the legacy cultivation occupancy of 2.0 rounds.
    pub fn new() -> Self {
        Self::default()
    }

    /// A clock pricing `CultivateMagic` at `cult_rounds` logical timesteps.
    pub fn with_cult_rounds(cult_rounds: f64) -> Self {
        Self {
            free_time: HashMap::new(),
            timespan: 0.0,
            cult_rounds,
        }
    }

    /// The cultivation occupancy this clock schedules with.
    pub fn cult_rounds(&self) -> f64 {
        self.cult_rounds
    }

    /// When `patch` next becomes free (0.0 if it has never been touched).
    pub fn free_time(&self, patch: PhysicalQubit) -> f64 {
        self.free_time.get(&patch).copied().unwrap_or(0.0)
    }

    /// The makespan: latest free time over every op scheduled so far.
    pub fn timespan(&self) -> f64 {
        self.timespan
    }

    /// Schedule `op` and advance the clock; returns its end time.
    pub fn tick(&mut self, op: &PhysicalOp) -> f64 {
        let operands = op.operands();
        let start = operands
            .iter()
            .map(|&p| self.free_time(p))
            .fold(0.0f64, f64::max);
        let end = start + op.duration_with(self.cult_rounds);
        for &p in operands.iter() {
            self.free_time.insert(p, end);
        }
        if end > self.timespan {
            self.timespan = end;
        }
        end
    }
}
