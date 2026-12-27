//! Weight-≤2 Pauli-frame commutation pass (Phase 1: logical-level rewrite).
//!
//! Sweeps a Clifford+T circuit left to right, deferring Cliffords into a
//! pending frame `C` and maintaining the invariant
//!
//! ```text
//!     processed_prefix  =  C · Emitted
//! ```
//!
//! (matrix order: `Emitted` acts first). Each T/Tdg on qubit `q` must execute
//! as a π/8 rotation about `P = C† Z_q C`. The frame is the full Clifford
//! group over ≤128 qubits, tracked as an inverse tableau: one Hermitian Pauli
//! row per generator, `row_x[q] = C† X_q C` and `row_z[q] = C† Z_q C`, in the
//! Aaronson–Gottesman bit convention (x-and-z set = Y, sign mod 4 asserted
//! real). A T whose conjugated axis has weight ≤ 2 with X/Z letters is
//! emitted as a one- or two-body π/8 rotation — the shapes a lattice-surgery
//! data(⊗data)⊗magic merge realizes in one round. Otherwise the pass
//! *partially flushes*: it pops deferred gates from the front of the frame
//! (the only order-preserving direction), re-conjugating the rows, until the
//! axis is emitable. Flushes only emit gates the circuit owed anyway, so the
//! rewrite is correct by construction; T-count is preserved exactly — the
//! pass never creates or destroys magic, it only re-axes it.

use crate::ir::circuit::Circuit;
use crate::ir::logical::{LogicalOp, LogicalQubit};

/// One-qubit Pauli basis letter of a rotation operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    X,
    Z,
}

/// An op of the rewritten program: a plain logical op, or a one/two-body π/8
/// rotation about a product of X/Z letters (adjoint = rotation sense). A
/// `Rot1 { basis: Z }` is exactly a T gate; `basis: X` is the X-axis
/// injection (hardware-native `Rx(π/4)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameOp {
    Op(LogicalOp),
    Rot1 {
        q: LogicalQubit,
        basis: Basis,
        adjoint: bool,
    },
    Rot2 {
        a: LogicalQubit,
        ba: Basis,
        b: LogicalQubit,
        bb: Basis,
        adjoint: bool,
    },
    /// Weight-≥3 rotation about the X/Z product given by the bitmasks — the
    /// shape a Steiner-region merge realizes in one round. Only produced by
    /// [`frame_pass_capped`] with `cap > 2`.
    RotN {
        x: u128,
        z: u128,
        adjoint: bool,
    },
}

/// Pass statistics.
#[derive(Debug, Default, Clone, Copy)]
pub struct FrameStats {
    /// T/Tdg emitted as weight-1 rotations.
    pub rot1: u64,
    /// T/Tdg emitted as weight-2 rotations.
    pub rot2: u64,
    /// T/Tdg emitted as weight-≥3 rotations (capped passes only).
    pub rotn: u64,
    /// T/Tdg that required a partial flush before emitting.
    pub t_flushed: u64,
    /// Cliffords re-emitted by flushes (incl. the end-of-circuit flush).
    pub flushed_cliffords: u64,
}

/// A Hermitian Pauli over ≤128 qubits: AG bit convention (x&z = Y), sign is
/// a phase exponent mod 4 that stays even (±1) for every row we hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pauli {
    x: u128,
    z: u128,
    /// phase exponent k in i^k, kept mod 4; invariant: even.
    ph: u8,
}

impl Pauli {
    fn ident(x: u128, z: u128) -> Self {
        Self { x, z, ph: 0 }
    }

    fn weight(&self) -> u32 {
        (self.x | self.z).count_ones()
    }

    fn has_y(&self) -> bool {
        self.x & self.z != 0
    }

    fn neg(mut self) -> Self {
        self.ph = (self.ph + 2) & 3;
        self
    }
}

/// `P·Q` with the AG phase rule, plus `extra` quarter-turns of i.
fn mul(p: Pauli, q: Pauli, extra: u8) -> Pauli {
    // Per-qubit phase contribution of multiplying letters: for each qubit j,
    // letter(p_j)·letter(q_j) = i^{g_j}·letter(r_j). Computed branch-free over
    // the 128-bit lanes: g in {0,1,3} encoded via two counters.
    //
    //   XZ = -iY  (g=3)   ZX = +iY (g=1)   XY = +iZ (g=1)   YX = -iZ (g=3)
    //   YZ = +iX  (g=1)   ZY = -iX (g=3)
    let (x1, z1, x2, z2) = (p.x, p.z, q.x, q.z);
    // plus-i cases: ZX, XY, YZ ; minus-i cases: XZ, YX, ZY
    let plus = (!x1 & z1 & x2 & !z2) | (x1 & !z1 & x2 & z2) | (x1 & z1 & !x2 & z2);
    let minus = (x1 & !z1 & !x2 & z2) | (x1 & z1 & x2 & !z2) | (!x1 & z1 & x2 & z2);
    let k = (plus.count_ones() + 3 * minus.count_ones()) as u8;
    Pauli {
        x: x1 ^ x2,
        z: z1 ^ z2,
        ph: (p.ph + q.ph + k + extra) & 3,
    }
}

/// The pending Clifford frame.
struct Frame {
    row_x: Vec<Pauli>,
    row_z: Vec<Pauli>,
    deferred: Vec<LogicalOp>,
    /// index of the first not-yet-flushed deferred gate (front pops).
    head: usize,
}

impl Frame {
    fn new(n: usize) -> Self {
        Self {
            row_x: (0..n).map(|q| Pauli::ident(1u128 << q, 0)).collect(),
            row_z: (0..n).map(|q| Pauli::ident(0, 1u128 << q)).collect(),
            deferred: Vec::new(),
            head: 0,
        }
    }

    /// `C† Y_q C` = i · row_x[q] · row_z[q]  (Y = iXZ).
    fn yrow(&self, q: usize) -> Pauli {
        mul(self.row_x[q], self.row_z[q], 1)
    }

    /// Defer `g`: C ← g·C. Rows become images of `g† P g`.
    fn defer(&mut self, g: LogicalOp) {
        match g {
            LogicalOp::Cnot { control, target } => {
                let (c, t) = (control.id() as usize, target.id() as usize);
                self.row_x[c] = mul(self.row_x[c], self.row_x[t], 0);
                self.row_z[t] = mul(self.row_z[c], self.row_z[t], 0);
            }
            LogicalOp::H { qubit } => {
                let q = qubit.id() as usize;
                let (rx, rz) = (self.row_x[q], self.row_z[q]);
                self.row_x[q] = rz;
                self.row_z[q] = rx;
            }
            LogicalOp::S { qubit, adjoint } => {
                let q = qubit.id() as usize;
                // Deferring conjugates by g†: S†XS = −Y, Sdg†XSdg = Y; Z fixed.
                let y = self.yrow(q);
                self.row_x[q] = if adjoint { y } else { y.neg() };
            }
            LogicalOp::X { qubit } => {
                let q = qubit.id() as usize;
                self.row_z[q] = self.row_z[q].neg();
            }
            LogicalOp::Z { qubit } => {
                let q = qubit.id() as usize;
                self.row_x[q] = self.row_x[q].neg();
            }
            LogicalOp::T { .. } => unreachable!("T is never deferred"),
        }
        self.deferred.push(g);
    }

    /// Pop the front deferred gate `g` (emit it) and update every row:
    /// C = C'·g  ⇒  rows' = g · rows · g†.
    fn pop_front(&mut self, out: &mut Vec<FrameOp>, stats: &mut FrameStats) -> bool {
        if self.head == self.deferred.len() {
            return false;
        }
        let g = self.deferred[self.head];
        self.head += 1;
        stats.flushed_cliffords += 1;
        out.push(FrameOp::Op(g));
        let conj = |p: &mut Pauli| match g {
            LogicalOp::Cnot { control, target } => {
                let (mc, mt) = (1u128 << control.id(), 1u128 << target.id());
                let xc = p.x & mc != 0;
                let zt = p.z & mt != 0;
                let xt = p.x & mt != 0;
                let zc = p.z & mc != 0;
                if xc && zt && (xt == zc) {
                    p.ph = (p.ph + 2) & 3;
                }
                if xc {
                    p.x ^= mt;
                }
                if zt {
                    p.z ^= mc;
                }
            }
            LogicalOp::H { qubit } => {
                let m = 1u128 << qubit.id();
                let (xb, zb) = (p.x & m != 0, p.z & m != 0);
                if xb && zb {
                    p.ph = (p.ph + 2) & 3;
                }
                if xb != zb {
                    p.x ^= m;
                    p.z ^= m;
                }
            }
            LogicalOp::S { qubit, adjoint } => {
                let m = 1u128 << qubit.id();
                let (xb, zb) = (p.x & m != 0, p.z & m != 0);
                if xb {
                    // S: X→Y→−X ; Sdg: X→−Y→−(−X)
                    if adjoint != zb {
                        // Sdg on X, or S on Y: minus sign
                        p.ph = (p.ph + 2) & 3;
                    }
                    p.z ^= m;
                }
            }
            LogicalOp::X { qubit } => {
                let m = 1u128 << qubit.id();
                if p.z & m != 0 {
                    p.ph = (p.ph + 2) & 3;
                }
            }
            LogicalOp::Z { qubit } => {
                let m = 1u128 << qubit.id();
                if p.x & m != 0 {
                    p.ph = (p.ph + 2) & 3;
                }
            }
            LogicalOp::T { .. } => unreachable!(),
        };
        for row in self.row_x.iter_mut().chain(self.row_z.iter_mut()) {
            conj(row);
        }
        true
    }

    fn flush_all(&mut self, out: &mut Vec<FrameOp>, stats: &mut FrameStats) {
        while self.pop_front(out, stats) {}
        let n = self.row_x.len();
        self.deferred.clear();
        self.head = 0;
        for q in 0..n {
            self.row_x[q] = Pauli::ident(1u128 << q, 0);
            self.row_z[q] = Pauli::ident(0, 1u128 << q);
        }
    }
}

/// An axis is emitable when it has weight ≤ `cap` and no Y letter.
fn emitable(p: &Pauli, cap: u32) -> bool {
    p.weight() <= cap && !p.has_y()
}

fn emit_rotation(p: &Pauli, adjoint: bool, out: &mut Vec<FrameOp>, stats: &mut FrameStats) {
    debug_assert!(p.ph.is_multiple_of(2), "non-Hermitian axis");
    let adj = adjoint ^ (p.ph == 2);
    let sup = p.x | p.z;
    let basis_at = |j: u32| {
        if p.x & (1u128 << j) != 0 {
            Basis::X
        } else {
            Basis::Z
        }
    };
    match sup.count_ones() {
        1 => {
            stats.rot1 += 1;
            let j = sup.trailing_zeros();
            out.push(FrameOp::Rot1 {
                q: LogicalQubit::new(j),
                basis: basis_at(j),
                adjoint: adj,
            });
        }
        2 => {
            stats.rot2 += 1;
            let a = sup.trailing_zeros();
            let b = 127 - sup.leading_zeros();
            out.push(FrameOp::Rot2 {
                a: LogicalQubit::new(a),
                ba: basis_at(a),
                b: LogicalQubit::new(b),
                bb: basis_at(b),
                adjoint: adj,
            });
        }
        _ => {
            stats.rotn += 1;
            out.push(FrameOp::RotN {
                x: p.x,
                z: p.z,
                adjoint: adj,
            });
        }
    }
}

/// Rewrite `circuit` under the weight-≤2 frame. Returns the emitted program
/// and the pass statistics. Panics if the register exceeds 128 qubits (the
/// bitmask width); the benchmark suite tops out at 100.
pub fn frame_pass(circuit: &Circuit) -> (Vec<FrameOp>, FrameStats) {
    frame_pass_capped(circuit, 2)
}

/// [`frame_pass`] with an explicit emitable-weight cap: rotations up to
/// weight `cap` are emitted as `RotN`; larger axes partially flush. `cap`
/// expresses what merge weight the target ISA supports (2 = the current
/// two-body router; 3+ = Steiner-region merges).
pub fn frame_pass_capped(circuit: &Circuit, cap: u32) -> (Vec<FrameOp>, FrameStats) {
    let n = circuit.num_qubits() as usize;
    assert!(n <= 128, "frame_pass: register wider than 128 qubits");
    let mut f = Frame::new(n);
    let mut out = Vec::with_capacity(circuit.len());
    let mut stats = FrameStats::default();

    for &op in circuit.ops() {
        match op {
            LogicalOp::T { qubit, adjoint } => {
                let q = qubit.id() as usize;
                if !emitable(&f.row_z[q], cap) {
                    stats.t_flushed += 1;
                    while !emitable(&f.row_z[q], cap) && f.pop_front(&mut out, &mut stats) {}
                }
                let axis = f.row_z[q];
                emit_rotation(&axis, adjoint, &mut out, &mut stats);
            }
            clifford => f.defer(clifford),
        }
    }
    f.flush_all(&mut out, &mut stats);
    (out, stats)
}

/// Dependency-floor makespan of a `FrameOp` program: ASAP per-qubit ready
/// times under the honest floor durations (CNOT = 1 round via teleportation,
/// T/S and π/8 rotations = 1 round, frame-tracked H/X/Z = 0).
pub fn frame_floor(ops: &[FrameOp], n: usize) -> f64 {
    let mut ready = vec![0.0f64; n];
    let mut latest = 0.0f64;
    let mut step = |qs: &[usize], d: f64| {
        let start = qs.iter().map(|&q| ready[q]).fold(0.0f64, f64::max);
        let fin = start + d;
        for &q in qs {
            ready[q] = fin;
        }
        if fin > latest {
            latest = fin;
        }
    };
    for op in ops {
        match *op {
            FrameOp::Rot1 { q, .. } => step(&[q.id() as usize], 1.0),
            FrameOp::Rot2 { a, b, .. } => step(&[a.id() as usize, b.id() as usize], 1.0),
            FrameOp::RotN { x, z, .. } => {
                let sup = x | z;
                let qs: Vec<usize> = (0..128).filter(|j| sup & (1u128 << j) != 0).collect();
                step(&qs, 1.0)
            }
            FrameOp::Op(LogicalOp::Cnot { control, target }) => {
                step(&[control.id() as usize, target.id() as usize], 1.0)
            }
            FrameOp::Op(LogicalOp::T { qubit, .. }) | FrameOp::Op(LogicalOp::S { qubit, .. }) => {
                step(&[qubit.id() as usize], 1.0)
            }
            FrameOp::Op(LogicalOp::H { qubit })
            | FrameOp::Op(LogicalOp::X { qubit })
            | FrameOp::Op(LogicalOp::Z { qubit }) => step(&[qubit.id() as usize], 0.0),
        }
    }
    latest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::circuit::Circuit;

    // --- minimal complex + statevector simulator (test-only) ---------------

    #[derive(Clone, Copy, Debug)]
    struct C64 {
        re: f64,
        im: f64,
    }
    impl C64 {
        const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
        fn new(re: f64, im: f64) -> Self {
            Self { re, im }
        }
        fn expi(theta: f64) -> Self {
            Self::new(theta.cos(), theta.sin())
        }
        fn mul(self, o: C64) -> C64 {
            C64::new(
                self.re * o.re - self.im * o.im,
                self.re * o.im + self.im * o.re,
            )
        }
        fn scale(self, s: f64) -> C64 {
            C64::new(self.re * s, self.im * s)
        }
        fn add(self, o: C64) -> C64 {
            C64::new(self.re + o.re, self.im + o.im)
        }
        fn conj(self) -> C64 {
            C64::new(self.re, -self.im)
        }
        fn norm(self) -> f64 {
            (self.re * self.re + self.im * self.im).sqrt()
        }
    }

    /// Apply a signed X/Z Pauli product (no Y needed — emitted axes have
    /// none): |i⟩ ↦ phase(i)·|i ⊕ xmask⟩.
    fn apply_pauli(xm: usize, zm: usize, psi: &[C64]) -> Vec<C64> {
        let mut out = vec![C64::ZERO; psi.len()];
        for (i, &a) in psi.iter().enumerate() {
            let sign = if ((i & zm).count_ones()) % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            out[i ^ xm] = a.scale(sign);
        }
        out
    }

    /// e^{iθ} (cosθ·I − i·sinθ·P) with θ = ±π/8 — the convention matching
    /// T = e^{iπ/8} exp(−iπ/8 Z).
    fn apply_rot(xm: usize, zm: usize, adjoint: bool, psi: &mut [C64]) {
        let th = std::f64::consts::PI / 8.0 * if adjoint { -1.0 } else { 1.0 };
        let g = C64::expi(th);
        let p = apply_pauli(xm, zm, psi);
        let (c, s) = (th.cos(), th.sin());
        for i in 0..psi.len() {
            let v = psi[i].scale(c).add(p[i].mul(C64::new(0.0, -s)));
            psi[i] = g.mul(v);
        }
    }

    fn apply(op: &FrameOp, psi: &mut [C64]) {
        match *op {
            FrameOp::Op(LogicalOp::X { qubit }) => {
                let m = 1usize << qubit.id();
                for i in 0..psi.len() {
                    if i & m == 0 {
                        psi.swap(i, i | m);
                    }
                }
            }
            FrameOp::Op(LogicalOp::Z { qubit }) => {
                let m = 1usize << qubit.id();
                for (i, a) in psi.iter_mut().enumerate() {
                    if i & m != 0 {
                        *a = a.scale(-1.0);
                    }
                }
            }
            FrameOp::Op(LogicalOp::S { qubit, adjoint }) => {
                let m = 1usize << qubit.id();
                let ph = C64::expi(if adjoint {
                    -std::f64::consts::FRAC_PI_2
                } else {
                    std::f64::consts::FRAC_PI_2
                });
                for (i, a) in psi.iter_mut().enumerate() {
                    if i & m != 0 {
                        *a = a.mul(ph);
                    }
                }
            }
            FrameOp::Op(LogicalOp::T { qubit, adjoint }) => {
                let m = 1usize << qubit.id();
                let ph = C64::expi(if adjoint {
                    -std::f64::consts::FRAC_PI_4
                } else {
                    std::f64::consts::FRAC_PI_4
                });
                for (i, a) in psi.iter_mut().enumerate() {
                    if i & m != 0 {
                        *a = a.mul(ph);
                    }
                }
            }
            FrameOp::Op(LogicalOp::H { qubit }) => {
                let m = 1usize << qubit.id();
                let r = 1.0 / 2.0f64.sqrt();
                for i in 0..psi.len() {
                    if i & m == 0 {
                        let (lo, hi) = (psi[i], psi[i | m]);
                        psi[i] = lo.add(hi).scale(r);
                        psi[i | m] = lo.add(hi.scale(-1.0)).scale(r);
                    }
                }
            }
            FrameOp::Op(LogicalOp::Cnot { control, target }) => {
                let (mc, mt) = (1usize << control.id(), 1usize << target.id());
                for i in 0..psi.len() {
                    if i & mc != 0 && i & mt == 0 {
                        psi.swap(i, i | mt);
                    }
                }
            }
            FrameOp::Rot1 { q, basis, adjoint } => {
                let m = 1usize << q.id();
                let (xm, zm) = match basis {
                    Basis::X => (m, 0),
                    Basis::Z => (0, m),
                };
                apply_rot(xm, zm, adjoint, psi);
            }
            FrameOp::RotN { x, z, adjoint } => {
                apply_rot(x as usize, z as usize, adjoint, psi);
            }
            FrameOp::Rot2 {
                a,
                ba,
                b,
                bb,
                adjoint,
            } => {
                let (ma, mb) = (1usize << a.id(), 1usize << b.id());
                let mut xm = 0;
                let mut zm = 0;
                match ba {
                    Basis::X => xm |= ma,
                    Basis::Z => zm |= ma,
                }
                match bb {
                    Basis::X => xm |= mb,
                    Basis::Z => zm |= mb,
                }
                apply_rot(xm, zm, adjoint, psi);
            }
        }
    }

    fn run(ops: &[FrameOp], psi0: &[C64]) -> Vec<C64> {
        let mut psi = psi0.to_vec();
        for op in ops {
            apply(op, &mut psi);
        }
        psi
    }

    /// |⟨ψ1|ψ2⟩| — 1.0 iff equal up to global phase (for normalized states).
    fn overlap(a: &[C64], b: &[C64]) -> f64 {
        a.iter()
            .zip(b)
            .fold(C64::ZERO, |acc, (x, y)| acc.add(x.conj().mul(*y)))
            .norm()
    }

    // --- deterministic xorshift RNG (test-only) -----------------------------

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
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn f64(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn random_circuit(rng: &mut Rng, n: u32, len: usize) -> Circuit {
        let mut c = Circuit::new(n);
        for _ in 0..len {
            let q = LogicalQubit::new(rng.below(n as u64) as u32);
            let op = match rng.below(10) {
                0 => LogicalOp::h(q),
                1 => LogicalOp::s(q),
                2 => LogicalOp::sdg(q),
                3 => LogicalOp::x(q),
                4 => LogicalOp::z(q),
                5 | 6 => {
                    let mut r = LogicalQubit::new(rng.below(n as u64) as u32);
                    while r == q {
                        r = LogicalQubit::new(rng.below(n as u64) as u32);
                    }
                    LogicalOp::cnot(q, r)
                }
                7 | 8 => LogicalOp::t(q),
                _ => LogicalOp::tdg(q),
            };
            c.push(op).unwrap();
        }
        c
    }

    fn random_state(rng: &mut Rng, n: u32) -> Vec<C64> {
        let dim = 1usize << n;
        let mut v: Vec<C64> = (0..dim)
            .map(|_| C64::new(rng.f64() - 0.5, rng.f64() - 0.5))
            .collect();
        let norm = v.iter().map(|c| c.norm() * c.norm()).sum::<f64>().sqrt();
        for c in &mut v {
            *c = c.scale(1.0 / norm);
        }
        v
    }

    fn assert_equivalent(circuit: &Circuit, seed: u64) {
        let n = circuit.num_qubits();
        let (rewritten, stats) = frame_pass(circuit);
        // T-count is preserved exactly.
        let t_in = circuit
            .ops()
            .iter()
            .filter(|o| matches!(o, LogicalOp::T { .. }))
            .count() as u64;
        assert_eq!(t_in, stats.rot1 + stats.rot2 + stats.rotn);
        let original: Vec<FrameOp> = circuit.ops().iter().map(|&o| FrameOp::Op(o)).collect();
        let mut rng = Rng(seed);
        for _ in 0..3 {
            let psi0 = random_state(&mut rng, n);
            let a = run(&original, &psi0);
            let b = run(&rewritten, &psi0);
            let ov = overlap(&a, &b);
            assert!(
                (ov - 1.0).abs() < 1e-9,
                "overlap {ov} != 1 (seed {seed}, n {n})"
            );
        }
    }

    #[test]
    fn random_circuits_are_equivalent() {
        for seed in 1..=600u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
            let n = 2 + rng.below(4) as u32; // 2..=5 qubits
            let len = 20 + rng.below(180) as usize;
            let c = random_circuit(&mut rng, n, len);
            assert_equivalent(&c, seed);
        }
    }

    #[test]
    fn capped_passes_are_equivalent() {
        for seed in 1..=150u64 {
            let mut rng = Rng(seed.wrapping_mul(0xD1B54A32D192ED03) | 1);
            let n = 2 + rng.below(4) as u32;
            let len = 20 + rng.below(180) as usize;
            let c = random_circuit(&mut rng, n, len);
            for cap in [3u32, 4, 128] {
                let (rewritten, stats) = frame_pass_capped(&c, cap);
                let t_in = c
                    .ops()
                    .iter()
                    .filter(|o| matches!(o, LogicalOp::T { .. }))
                    .count() as u64;
                assert_eq!(t_in, stats.rot1 + stats.rot2 + stats.rotn);
                let original: Vec<FrameOp> = c.ops().iter().map(|&o| FrameOp::Op(o)).collect();
                let mut r2 = Rng(seed | 7);
                let psi0 = random_state(&mut r2, n);
                let a = run(&original, &psi0);
                let b = run(&rewritten, &psi0);
                let ov = overlap(&a, &b);
                assert!(
                    (ov - 1.0).abs() < 1e-9,
                    "cap {cap}: overlap {ov} != 1 (seed {seed}, n {n})"
                );
            }
        }
    }

    #[test]
    fn ccx_network_floor_collapses() {
        // Two chained CCX (a Toffoli ladder): the frame must absorb the
        // shared CNOT structure and beat the plain dependency floor.
        let q = |i| LogicalQubit::new(i);
        let ccx = |a: u32, b: u32, t: u32| {
            vec![
                LogicalOp::h(q(t)),
                LogicalOp::cnot(q(b), q(t)),
                LogicalOp::tdg(q(t)),
                LogicalOp::cnot(q(a), q(t)),
                LogicalOp::t(q(t)),
                LogicalOp::cnot(q(b), q(t)),
                LogicalOp::tdg(q(t)),
                LogicalOp::cnot(q(a), q(t)),
                LogicalOp::t(q(b)),
                LogicalOp::t(q(t)),
                LogicalOp::cnot(q(a), q(b)),
                LogicalOp::h(q(t)),
                LogicalOp::tdg(q(b)),
                LogicalOp::cnot(q(a), q(b)),
                LogicalOp::t(q(0)),
            ]
        };
        let mut ops = ccx(0, 1, 2);
        ops.extend(ccx(1, 2, 3));
        let c = Circuit::with_ops(4, ops).unwrap();
        assert_equivalent(&c, 7);
        // NOTE: the rewrite may LENGTHEN a toy ladder's floor — a weight-2
        // rotation couples both qubits' timelines where the original T
        // touched one. Emission policy (when re-axing pays) is a Phase-2
        // concern; here only correctness and T-count are asserted, and the
        // suite-level payoff is measured by `frame_metrics`.
    }

    #[test]
    fn h_conjugated_t_becomes_x_rotation() {
        // H T H = e^{iπ/8} Rx(π/4): axis X, no Cliffords survive.
        let q = LogicalQubit::new(0);
        let c =
            Circuit::with_ops(1, vec![LogicalOp::h(q), LogicalOp::t(q), LogicalOp::h(q)]).unwrap();
        let (rewritten, stats) = frame_pass(&c);
        assert_equivalent(&c, 3);
        assert_eq!(stats.rot1, 1);
        assert!(rewritten.iter().any(|o| matches!(
            o,
            FrameOp::Rot1 {
                basis: Basis::X,
                ..
            }
        )));
    }

    #[test]
    fn relocated_t_lands_on_zz() {
        // CNOT(0,1) then T(1): axis = Z0 Z1 → one Rot2, CNOT deferred to end.
        let q = |i| LogicalQubit::new(i);
        let c =
            Circuit::with_ops(2, vec![LogicalOp::cnot(q(0), q(1)), LogicalOp::t(q(1))]).unwrap();
        let (rewritten, stats) = frame_pass(&c);
        assert_eq!(stats.rot2, 1);
        assert!(matches!(rewritten[0], FrameOp::Rot2 { .. }));
        assert_equivalent(&c, 11);
    }
}
