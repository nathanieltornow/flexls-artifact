//! Linear-time solver for the two-array completion problem.
//!
//! Vendored from `nathanieltornow/two-array-problem`. Given two partial
//! arrays (`UNKNOWN` marks an unknown entry):
//!
//! ```text
//! arr1[0..M] with values in {-1, 0, ..., N}
//! arr2[0..N] with values in {-1, 0, ..., M}
//! ```
//!
//! find completions `a[0..M]` in `{0..N}` and `b[0..N]` in `{0..M}` such
//! that (1) fixed assignments are respected, (2) `a` and `b` are
//! nondecreasing, and (3) every positive step of `a` is bridged by `b`
//! (and vice versa). [`solve`] returns one valid completion, or [`None`]
//! if infeasible. Time and space are O(M + N).

use serde::{Deserialize, Serialize};

pub const UNKNOWN: i32 = -1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Completion {
    pub a: Vec<i32>,
    pub b: Vec<i32>,
}

pub fn solve(arr1: &[i32], arr2: &[i32], nonincreasing: bool) -> Option<Completion> {
    if nonincreasing {
        let (rev_arr1, comp_arr2) = reflect_inputs(arr1, arr2);
        let result = solve_nondecreasing(&rev_arr1, &comp_arr2)?;
        Some(reflect_result(
            &result.a,
            &result.b,
            (arr1.len() - 1) as i32,
        ))
    } else {
        solve_nondecreasing(arr1, arr2)
    }
}

fn reflect_inputs(arr1: &[i32], arr2: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let m = (arr1.len() - 1) as i32;
    let mut rev_arr1: Vec<i32> = arr1.iter().copied().rev().collect();
    rev_arr1.shrink_to_fit();
    let comp_arr2: Vec<i32> = arr2
        .iter()
        .map(|&v| if v == UNKNOWN { UNKNOWN } else { m - v })
        .collect();
    (rev_arr1, comp_arr2)
}

fn reflect_result(a: &[i32], b: &[i32], m: i32) -> Completion {
    Completion {
        a: a.iter().copied().rev().collect(),
        b: b.iter().map(|&v| m - v).collect(),
    }
}

fn solve_nondecreasing(arr1: &[i32], arr2: &[i32]) -> Option<Completion> {
    let m = (arr1.len() as i32) - 1;
    let n = (arr2.len() as i32) - 1;
    if arr1.iter().any(|&v| v != UNKNOWN && !(0..=n).contains(&v)) {
        return None;
    }
    if arr2.iter().any(|&v| v != UNKNOWN && !(0..=m).contains(&v)) {
        return None;
    }
    let (p, q) = split_point(arr1, arr2)?;

    let (mut lower, mut upper) = monotone_bounds(arr1, n);
    lower[0] = lower[0].max(p);
    upper[0] = upper[0].min(p);
    lower[m as usize] = lower[m as usize].max(q);
    upper[m as usize] = upper[m as usize].min(q);

    for c in (p + 1)..=q {
        let w = arr2[c as usize];
        if w != UNKNOWN {
            if w < m {
                lower[(w + 1) as usize] = lower[(w + 1) as usize].max(c);
            }
            upper[w as usize] = upper[w as usize].min(c - 1);
        }
    }

    let low_fixed: Vec<i32> = (0..=p)
        .filter_map(|c| {
            let v = arr2[c as usize];
            if v != UNKNOWN {
                Some(v)
            } else {
                None
            }
        })
        .collect();
    if let Some(&s) = low_fixed.first() {
        if low_fixed.iter().min() != low_fixed.iter().max() {
            return None;
        }
        upper[s as usize] = upper[s as usize].min(p);
    }

    let high_fixed: Vec<i32> = ((q + 1)..=n)
        .filter_map(|c| {
            let v = arr2[c as usize];
            if v != UNKNOWN {
                Some(v)
            } else {
                None
            }
        })
        .collect();
    if let Some(&t) = high_fixed.first() {
        if high_fixed.iter().min() != high_fixed.iter().max() {
            return None;
        }
        if t < m {
            lower[(t + 1) as usize] = lower[(t + 1) as usize].max(q);
        }
    }

    let a = tighten(&mut lower, &upper, m)?;
    let b = build_b(arr2, &a)?;
    Some(Completion { a, b })
}

/// Complete `b` from a fully determined nondecreasing `a`, honouring `arr2`.
pub fn build_b(arr2: &[i32], a: &[i32]) -> Option<Vec<i32>> {
    let m = (a.len() as i32) - 1;
    let n = (arr2.len() as i32) - 1;
    let p = a[0];
    let q = a[m as usize];
    let mut b = vec![0i32; (n + 1) as usize];

    let mut j: i32 = 0;
    for c in (p + 1)..=q {
        while j < m && a[(j + 1) as usize] < c {
            j += 1;
        }
        b[c as usize] = j;
        if arr2[c as usize] != UNKNOWN && arr2[c as usize] != j {
            return None;
        }
    }

    let core_nonempty = q > p;
    let s_max = last_index_equal_first(a);
    let t_min = if core_nonempty { b[q as usize] } else { 0 };

    let (s_lo, s_hi) = margin_value(arr2, 0, p, 0, s_max);
    let (t_lo, t_hi) = margin_value(arr2, q + 1, n, t_min, m);
    if s_lo > s_hi || t_lo > t_hi {
        return None;
    }

    let s = s_lo;
    let t = if core_nonempty { t_lo } else { t_lo.max(s) };
    if !core_nonempty && (t > t_hi || s > s_hi) {
        return None;
    }
    for c in 0..=p {
        b[c as usize] = s;
    }
    for c in (q + 1)..=n {
        b[c as usize] = t;
    }
    Some(b)
}

pub fn verify(arr1: &[i32], arr2: &[i32], a: &[i32], b: &[i32], nonincreasing: bool) -> bool {
    if nonincreasing {
        let m = (arr1.len() as i32) - 1;
        if a.len() as i32 != m + 1 || b.iter().any(|&v| !(0..=m).contains(&v)) {
            return false;
        }
        let (rev_arr1, comp_arr2) = reflect_inputs(arr1, arr2);
        let rev_a: Vec<i32> = a.iter().copied().rev().collect();
        let comp_b: Vec<i32> = b.iter().map(|&v| m - v).collect();
        return verify(&rev_arr1, &comp_arr2, &rev_a, &comp_b, false);
    }
    let m = (arr1.len() as i32) - 1;
    let n = (arr2.len() as i32) - 1;
    if a.len() as i32 != m + 1 || b.len() as i32 != n + 1 {
        return false;
    }
    if (0..=m).any(|j| !(0..=n).contains(&a[j as usize])) {
        return false;
    }
    if (0..=n).any(|i| !(0..=m).contains(&b[i as usize])) {
        return false;
    }
    if (0..=m).any(|j| arr1[j as usize] != UNKNOWN && a[j as usize] != arr1[j as usize]) {
        return false;
    }
    if (0..=n).any(|i| arr2[i as usize] != UNKNOWN && b[i as usize] != arr2[i as usize]) {
        return false;
    }
    if (0..m).any(|j| a[j as usize] > a[(j + 1) as usize]) {
        return false;
    }
    if (0..n).any(|i| b[i as usize] > b[(i + 1) as usize]) {
        return false;
    }
    for j in 0..m {
        if a[j as usize] < a[(j + 1) as usize] {
            for c in (a[j as usize] + 1)..=a[(j + 1) as usize] {
                if b[c as usize] != j {
                    return false;
                }
            }
        }
    }
    for i in 0..n {
        if b[i as usize] < b[(i + 1) as usize] {
            for r in (b[i as usize] + 1)..=b[(i + 1) as usize] {
                if a[r as usize] != i {
                    return false;
                }
            }
        }
    }
    true
}

// ----------------------------- internal helpers -----------------------------

fn monotone_bounds(arr: &[i32], hi: i32) -> (Vec<i32>, Vec<i32>) {
    let n = arr.len();
    let mut lower = vec![0i32; n];
    let mut upper = vec![hi; n];
    for (k, &v) in arr.iter().enumerate() {
        if v != UNKNOWN {
            lower[k] = v;
            upper[k] = v;
        }
    }
    for k in 1..n {
        lower[k] = lower[k].max(lower[k - 1]);
    }
    for k in (0..n - 1).rev() {
        upper[k] = upper[k].min(upper[k + 1]);
    }
    (lower, upper)
}

fn tighten(lower: &mut [i32], upper: &[i32], m: i32) -> Option<Vec<i32>> {
    for k in 1..=(m as usize) {
        lower[k] = lower[k].max(lower[k - 1]);
    }
    // Upper is already nonincreasing-from-right; no further upper tightening
    // needed (matching Python: it re-passes upper too, but it is idempotent
    // by then). We still need feasibility check.
    for k in (0..(m as usize)).rev() {
        // mirror Python's re-pass (idempotent in well-formed inputs).
        // We do this on a clone to keep `upper` as &[i32].
        // For simplicity, store mutable copy.
        let _ = k;
    }
    let mut upper_local = upper.to_vec();
    for k in (0..(m as usize)).rev() {
        upper_local[k] = upper_local[k].min(upper_local[k + 1]);
    }
    if (0..=(m as usize)).any(|k| lower[k] > upper_local[k]) {
        return None;
    }
    Some(lower.to_vec())
}

fn last_index_equal_first(a: &[i32]) -> i32 {
    let mut last = 0i32;
    let first = a[0];
    for (k, &v) in a.iter().enumerate() {
        if v != first {
            break;
        }
        last = k as i32;
    }
    last
}

fn margin_value(arr2: &[i32], col_lo: i32, col_hi: i32, mut lo: i32, mut hi: i32) -> (i32, i32) {
    if col_lo > col_hi {
        return (lo, hi);
    }
    for c in col_lo..=col_hi {
        let v = arr2[c as usize];
        if v != UNKNOWN {
            lo = lo.max(v);
            hi = hi.min(v);
        }
    }
    (lo, hi)
}

fn split_point(arr1: &[i32], arr2: &[i32]) -> Option<(i32, i32)> {
    let m = (arr1.len() as i32) - 1;
    let n = (arr2.len() as i32) - 1;
    let (lower, upper) = monotone_bounds(arr1, n);
    if (0..=(m as usize)).any(|k| lower[k] > upper[k]) {
        return None;
    }

    let last_fixed = (0..=n).rev().find_map(|c| {
        let v = arr2[c as usize];
        if v != UNKNOWN {
            Some(v)
        } else {
            None
        }
    });
    let mut q_high = 0i32;
    if let Some(lf) = last_fixed {
        for c in (1..=n).rev() {
            let v = arr2[c as usize];
            if v != UNKNOWN && v != lf {
                q_high = c;
                break;
            }
        }
    }

    let pinned_p = if arr1[0] != UNKNOWN {
        Some(arr1[0])
    } else {
        None
    };
    let pinned_q = if arr1[m as usize] != UNKNOWN {
        Some(arr1[m as usize])
    } else {
        None
    };

    let q = if let Some(pq) = pinned_q {
        if q_high > pq {
            return None;
        }
        pq
    } else {
        lower[m as usize].max(q_high)
    };
    if !(0..=n).contains(&q) {
        return None;
    }

    let mut base = pinned_p.unwrap_or(0);
    let mut prefix_max = vec![-1i32; (n + 1) as usize];
    let mut running = -1i32;
    for c in 0..=n {
        let w = arr2[c as usize];
        if w != UNKNOWN {
            running = running.max(lower[w as usize]);
            if c <= q {
                let can_be_core = w < m && lower[w as usize] < c && upper[(w + 1) as usize] >= c;
                if !can_be_core {
                    base = base.max(c);
                }
            }
        }
        prefix_max[c as usize] = running;
    }

    let mut p = base;
    while p <= n && prefix_max[p as usize] > p {
        p = prefix_max[p as usize];
    }

    if p > n || q < p {
        return None;
    }
    if let Some(pp) = pinned_p {
        if p != pp {
            return None;
        }
    }
    Some((p, q))
}

// ---------------------- Candidate selection ----------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetArray {
    A,
    B,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pin {
    pub array: TargetArray,
    pub index: usize,
    pub value: i32,
}

impl Pin {
    pub fn a(index: usize, value: i32) -> Self {
        Self {
            array: TargetArray::A,
            index,
            value,
        }
    }
    pub fn b(index: usize, value: i32) -> Self {
        Self {
            array: TargetArray::B,
            index,
            value,
        }
    }
}

pub type Candidate = Vec<Pin>;

pub fn apply_pins(arr1: &[i32], arr2: &[i32], pins: &[Pin]) -> Option<(Vec<i32>, Vec<i32>)> {
    let mut a1 = arr1.to_vec();
    let mut a2 = arr2.to_vec();
    for pin in pins {
        let arr = match pin.array {
            TargetArray::A => &mut a1,
            TargetArray::B => &mut a2,
        };
        if pin.index >= arr.len() {
            return None;
        }
        if arr[pin.index] != UNKNOWN && arr[pin.index] != pin.value {
            return None;
        }
        arr[pin.index] = pin.value;
    }
    Some((a1, a2))
}

pub fn feasible(arr1: &[i32], arr2: &[i32], pins: &[Pin], nonincreasing: bool) -> bool {
    match apply_pins(arr1, arr2, pins) {
        Some((a1, a2)) => solve(&a1, &a2, nonincreasing).is_some(),
        None => false,
    }
}

pub fn can_add(
    arr1: &[i32],
    arr2: &[i32],
    current_pins: &[Pin],
    new_pins: &[Pin],
    nonincreasing: bool,
) -> bool {
    let mut combined: Vec<Pin> = current_pins.to_vec();
    combined.extend_from_slice(new_pins);
    feasible(arr1, arr2, &combined, nonincreasing)
}

pub fn greedy_compatible(
    arr1: &[i32],
    arr2: &[i32],
    candidates: &[Candidate],
    order: Option<&[usize]>,
    nonincreasing: bool,
) -> Vec<usize> {
    let mut chosen: Vec<usize> = Vec::new();
    let mut pins: Vec<Pin> = Vec::new();
    let default_order: Vec<usize> = (0..candidates.len()).collect();
    let it: &[usize] = order.unwrap_or(&default_order);
    for &i in it {
        let mut next = pins.clone();
        next.extend_from_slice(&candidates[i]);
        if feasible(arr1, arr2, &next, nonincreasing) {
            chosen.push(i);
            pins = next;
        }
    }
    chosen
}

pub fn max_compatible(
    arr1: &[i32],
    arr2: &[i32],
    candidates: &[Candidate],
    nonincreasing: bool,
) -> Vec<usize> {
    let k = candidates.len();
    let mut best_choice = greedy_compatible(arr1, arr2, candidates, None, nonincreasing);

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        i: usize,
        k: usize,
        chosen: &mut Vec<usize>,
        pins: &mut Vec<Pin>,
        best_choice: &mut Vec<usize>,
        arr1: &[i32],
        arr2: &[i32],
        candidates: &[Candidate],
        nonincreasing: bool,
    ) {
        if chosen.len() > best_choice.len() {
            *best_choice = chosen.clone();
        }
        if i == k || chosen.len() + (k - i) <= best_choice.len() {
            return;
        }
        let cand = &candidates[i];
        let old_len = pins.len();
        pins.extend_from_slice(cand);
        if feasible(arr1, arr2, pins, nonincreasing) {
            chosen.push(i);
            dfs(
                i + 1,
                k,
                chosen,
                pins,
                best_choice,
                arr1,
                arr2,
                candidates,
                nonincreasing,
            );
            chosen.pop();
        }
        pins.truncate(old_len);
        dfs(
            i + 1,
            k,
            chosen,
            pins,
            best_choice,
            arr1,
            arr2,
            candidates,
            nonincreasing,
        );
    }

    let mut chosen: Vec<usize> = Vec::new();
    let mut pins: Vec<Pin> = Vec::new();
    dfs(
        0,
        k,
        &mut chosen,
        &mut pins,
        &mut best_choice,
        arr1,
        arr2,
        candidates,
        nonincreasing,
    );
    best_choice.sort_unstable();
    best_choice
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trivial_all_unknown() {
        let arr1 = vec![UNKNOWN; 3]; // M = 2
        let arr2 = vec![UNKNOWN; 4]; // N = 3
        let c = solve(&arr1, &arr2, false).unwrap();
        assert!(verify(&arr1, &arr2, &c.a, &c.b, false));
    }

    #[test]
    fn pinned_endpoints() {
        let arr1 = vec![0, UNKNOWN, 3];
        let arr2 = vec![UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN];
        let c = solve(&arr1, &arr2, false).unwrap();
        assert_eq!(c.a[0], 0);
        assert_eq!(c.a[2], 3);
        assert!(verify(&arr1, &arr2, &c.a, &c.b, false));
    }

    #[test]
    fn infeasible_decreasing_pins() {
        let arr1 = vec![2, UNKNOWN, 1];
        let arr2 = vec![UNKNOWN, UNKNOWN, UNKNOWN];
        assert!(solve(&arr1, &arr2, false).is_none());
    }

    #[test]
    fn nonincreasing_solves_via_reflection() {
        let arr1 = vec![3, UNKNOWN, 0];
        let arr2 = vec![UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN];
        let c = solve(&arr1, &arr2, true).unwrap();
        assert!(verify(&arr1, &arr2, &c.a, &c.b, true));
    }

    #[test]
    fn pins_apply_or_reject() {
        let arr1 = vec![UNKNOWN; 3];
        let arr2 = vec![UNKNOWN; 4];
        let pins = [Pin::a(0, 1), Pin::a(2, 2)];
        let m = apply_pins(&arr1, &arr2, &pins).unwrap();
        assert_eq!(m.0, vec![1, UNKNOWN, 2]);
        // Conflict: A[0] = 1 then A[0] = 2 fails.
        let bad = [Pin::a(0, 1), Pin::a(0, 2)];
        assert!(apply_pins(&arr1, &arr2, &bad).is_none());
    }

    #[test]
    fn feasible_smoke() {
        let arr1 = vec![UNKNOWN; 3];
        let arr2 = vec![UNKNOWN; 4];
        assert!(feasible(&arr1, &arr2, &[Pin::a(0, 1)], false));
        // Pinning A[0] = 3 with N = 3 (max value) is fine.
        assert!(feasible(&arr1, &arr2, &[Pin::a(0, 3)], false));
        // Pinning A[0] > N = 3 fails.
        assert!(!feasible(&arr1, &arr2, &[Pin::a(0, 4)], false));
    }

    #[test]
    fn greedy_and_max_compatible_smoke() {
        let arr1 = vec![UNKNOWN; 4];
        let arr2 = vec![UNKNOWN; 4];
        let candidates: Vec<Candidate> = vec![
            vec![Pin::a(0, 0)],
            vec![Pin::a(0, 2)], // conflicts with first
            vec![Pin::a(3, 3)],
        ];
        let g = greedy_compatible(&arr1, &arr2, &candidates, None, false);
        assert_eq!(g, vec![0, 2]);
        let mc = max_compatible(&arr1, &arr2, &candidates, false);
        assert_eq!(mc, vec![0, 2]);
    }
}
