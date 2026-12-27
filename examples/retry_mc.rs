//! Cultivation retry nondeterminism, composed into makespan (Monte Carlo).
//!
//! Magic-state cultivation is repeat-until-success: each 2-round attempt
//! accepts with probability p. The static op stream stalls dependents of a
//! failed cultivation and lets everything else proceed — exactly the list
//! schedule the Clock replays. This experiment answers whether retry
//! *variance* inflates makespan beyond the honest deterministic pricing at
//! the *expected* attempt count (order statistics across concurrent
//! cultivations vs. per-op means):
//!
//!   R_mean = E[makespan | stochastic retries] / makespan(dur = 2/p)
//!   R_p95  = P95[...] / makespan(dur = 2/p)
//!
//! R ~ 1.0 means schedule slack absorbs the variance and expected-value
//! pricing is sound; R >> 1 would vindicate the order-statistics objection.
//!
//!   cargo run --release --example retry_mc

use rushhour::compile::InteractionSpread;
use rushhour::ir::dag::Operation;
use rushhour::ir::physical::PhysicalOp;
use rushhour::optimize::compile_rect_with;
use rushhour::qasm::parse_qasm;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Attempts until first success, success probability `p`.
    fn geometric(&mut self, p: f64) -> u64 {
        1 + (self.f64().ln() / (1.0 - p).ln()).floor() as u64
    }
}

/// Manual ASAP clock (mirrors ir::clock semantics) with per-op duration hook.
fn replay(ops: &[PhysicalOp], mut cult_dur: impl FnMut(usize) -> f64) -> f64 {
    use std::collections::HashMap;
    let mut free: HashMap<rushhour::ir::physical::PhysicalQubit, f64> = HashMap::new();
    let mut makespan = 0.0f64;
    for (i, op) in ops.iter().enumerate() {
        let d = if matches!(op, PhysicalOp::CultivateMagic { .. }) {
            cult_dur(i)
        } else {
            op.duration()
        };
        let operands = op.operands();
        let start = operands
            .iter()
            .map(|p| free.get(p).copied().unwrap_or(0.0))
            .fold(0.0f64, f64::max);
        let end = start + d;
        for p in operands {
            free.insert(p, end);
        }
        if end > makespan {
            makespan = end;
        }
    }
    makespan
}

fn main() {
    let suite = [
        (
            "cdkm_n64",
            "benchmarks/suite/circuits/mqt_cdkm_ripple_carry_adder_n64_s0.qasm",
            64u32,
        ),
        (
            "draper_n80",
            "benchmarks/suite/circuits/mqt_draper_qft_adder_n80_s0.qasm",
            80,
        ),
        (
            "qft_n96",
            "benchmarks/suite/circuits/mqt_qft_n96_s0.qasm",
            96,
        ),
        (
            "qaoa_n80",
            "benchmarks/suite/circuits/mqt_qaoa_n80_s0.qasm",
            80,
        ),
    ];
    let trials = 200;
    println!(
        "{:<12} {:>8} {:>7} | {:>6} {:>7} {:>7} | {:>6} {:>7} {:>7}",
        "circuit", "slack", "cults", "p=0.5", "R_mean", "R_p95", "p=0.33", "R_mean", "R_p95"
    );
    for (name, path, q) in suite {
        let src = std::fs::read_to_string(path).expect(path);
        let circuit = parse_qasm(&src).unwrap();
        for slack in [1.3f64, 2.0, 4.0] {
            let area = (q as f64 * slack) as u32;
            let n = (area as f64).sqrt().floor() as u32;
            let m = area.div_ceil(n.max(1));
            let Some(ops) = compile_rect_with(&circuit, n, m, Box::new(InteractionSpread), 2.0)
            else {
                continue;
            };
            let n_cult = ops
                .iter()
                .filter(|o| matches!(o, PhysicalOp::CultivateMagic { .. }))
                .count();
            print!("{:<12} {:>7.1}x {:>7}", name, slack, n_cult);
            for p in [0.5f64, 1.0 / 3.0] {
                let det = replay(&ops, |_| 2.0 / p); // expected-attempts pricing
                let mut samples: Vec<f64> = (0..trials)
                    .map(|t| {
                        let mut rng = Rng(0x9E3779B97F4A7C15u64.wrapping_mul(t as u64 + 1) | 1);
                        replay(&ops, |_| 2.0 * rng.geometric(p) as f64)
                    })
                    .collect();
                samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mean = samples.iter().sum::<f64>() / trials as f64;
                let p95 = samples[(trials as f64 * 0.95) as usize];
                print!(" | {:>6.2} {:>7.3} {:>7.3}", 2.0 / p, mean / det, p95 / det);
            }
            println!();
        }
    }
    println!("\nR_mean/R_p95 = stochastic makespan over deterministic expected-attempts pricing.");
}
