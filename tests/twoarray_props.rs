//! Property-based tests for the two-array solver.

use proptest::collection::vec;
use proptest::prelude::*;
use rushhour::twoarray::{solve, verify, UNKNOWN};

fn instance(m: usize, n: usize) -> impl Strategy<Value = (Vec<i32>, Vec<i32>)> {
    let arr1 = vec(prop_oneof![Just(UNKNOWN), 0i32..=(n as i32)], m + 1);
    let arr2 = vec(prop_oneof![Just(UNKNOWN), 0i32..=(m as i32)], n + 1);
    (arr1, arr2)
}

proptest! {
    #[test]
    fn nondecreasing_solutions_verify(
        (a1, a2) in (1usize..6, 1usize..6).prop_flat_map(|(m, n)| instance(m, n))
    ) {
        if let Some(c) = solve(&a1, &a2, false) {
            prop_assert!(verify(&a1, &a2, &c.a, &c.b, false));
        }
    }

    #[test]
    fn nonincreasing_solutions_verify(
        (a1, a2) in (1usize..6, 1usize..6).prop_flat_map(|(m, n)| instance(m, n))
    ) {
        if let Some(c) = solve(&a1, &a2, true) {
            prop_assert!(verify(&a1, &a2, &c.a, &c.b, true));
        }
    }
}
