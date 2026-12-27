//! End-to-end: parse QASM → compile → certify.

use rushhour::compile::compile;
use rushhour::ir::certify::certify;
use rushhour::qasm::parse_qasm;
use rushhour::Rigor;

#[test]
fn qasm_compiles_and_certifies() {
    let src = r#"
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[4];
        h q[0];
        cx q[0], q[1];
        t q[1];
        cx q[2], q[3];
        h q[2];
        tdg q[3];
        s q[0];
    "#;
    let circuit = parse_qasm(src).expect("parse");
    assert_eq!(circuit.num_qubits(), 4);

    // Physical 3x3 patch grid -> 2x2 = 4 data qubits.
    let result = compile(&circuit, 3, 3).expect("compile");
    assert!(!result.is_empty());

    let dag = circuit.to_dag();
    let (lx, ly) = rushhour::eval::lattice_extent(&result);
    certify(&result, &dag, lx, ly, Rigor::Boundary).expect("certify");
}

#[test]
fn qasm_only_cliffordt_basis_compiles() {
    let src = r#"
        OPENQASM 2.0;
        qreg q[4];
        h q[0]; x q[0]; z q[0]; s q[0]; sdg q[1]; t q[2]; tdg q[3];
        cx q[0], q[1];
        cx q[2], q[3];
    "#;
    let circuit = parse_qasm(src).expect("parse");
    let result = compile(&circuit, 3, 3).expect("compile");
    let dag = circuit.to_dag();
    let (lx, ly) = rushhour::eval::lattice_extent(&result);
    certify(&result, &dag, lx, ly, Rigor::Boundary).expect("certify");
}

#[test]
fn non_square_grid_compiles_and_certifies() {
    // A rectangular patch grid (3x5) with a qubit count that fills a non-square
    // data region (2x3), so an axis transpose between the geometry and IR frames
    // would surface here where the square-grid tests can't see it.
    let mut src = String::from("OPENQASM 2.0;\nqreg q[6];\n");
    for pair in [(0, 5), (1, 3), (2, 4)] {
        src.push_str(&format!("cx q[{}], q[{}];\n", pair.0, pair.1));
    }
    src.push_str("t q[0]; h q[2]; s q[5]; tdg q[4];\n");

    let circuit = parse_qasm(&src).expect("parse");
    let result = compile(&circuit, 3, 5).expect("compile");
    // certify replays the ops on the lattice; a transpose between the geometry
    // and IR frames on this non-square grid would surface as a replay failure.
    let dag = circuit.to_dag();
    let (lx, ly) = rushhour::eval::lattice_extent(&result);
    certify(&result, &dag, lx, ly, Rigor::Boundary).expect("certify");
}

#[test]
fn larger_grid_compiles() {
    let mut src = String::from("OPENQASM 2.0;\nqreg q[9];\n");
    for pair in [(0, 4), (1, 5), (2, 8)] {
        src.push_str(&format!("cx q[{}], q[{}];\n", pair.0, pair.1));
    }
    src.push_str("t q[0]; t q[4]; tdg q[8]; h q[1]; s q[5];\n");

    let circuit = parse_qasm(&src).expect("parse");
    // 9 data qubits -> 4x4 patch grid (3x3 data region).
    let result = compile(&circuit, 4, 4).expect("compile");
    let dag = circuit.to_dag();
    let (lx, ly) = rushhour::eval::lattice_extent(&result);
    certify(&result, &dag, lx, ly, Rigor::Boundary).expect("certify");
}

#[test]
fn rotation_mismatch_on_one_row_compiles_via_patch_rotation() {
    // After `h q[0]`, the control's Z boundary and the target's X boundary sit
    // on the same (W/E) edge pair; with both qubits on one row of a packed 3x3
    // region at distance 2, the two-array corridor cannot host that merge, so
    // the compiler must rotate one operand before merging.
    let src = "OPENQASM 2.0;\nqreg q[9];\nh q[0];\ncx q[0], q[2];\n";
    let circuit = parse_qasm(src).expect("parse");
    let result = compile(&circuit, 4, 4).expect("compile");
    assert!(
        result
            .iter()
            .any(|op| matches!(op, rushhour::PhysicalOp::Rotate { .. })),
        "expected a patch rotation to unlock the same-row cross merge"
    );
    let dag = circuit.to_dag();
    let (lx, ly) = rushhour::eval::lattice_extent(&result);
    certify(&result, &dag, lx, ly, Rigor::Boundary).expect("certify");
}

#[test]
fn aspect_matched_density_compiles_and_certifies() {
    // A 4:1 aspect carves a wide rectangular data region instead of a square. Both
    // placements must produce a translation-valid program on the rectangle.
    use rushhour::compile::{
        Arch, Density, DensityPlacement, InteractionSpread, Pipeline, StrategyKind,
    };

    let mut src = String::from("OPENQASM 2.0;\nqreg q[16];\n");
    for i in 0..15 {
        src.push_str(&format!("cx q[{}], q[{}];\n", i, i + 1));
    }
    for i in (1..16).step_by(2) {
        src.push_str(&format!("cx q[{}], q[{}];\n", i - 1, i));
    }
    src.push_str("t q[0]; t q[5]; t q[10]; t q[15];\n");
    let circuit = parse_qasm(&src).expect("parse");
    let dag = circuit.to_dag();

    let load: Box<dyn rushhour::compile::PlacementPass> = Box::new(DensityPlacement);
    let interaction: Box<dyn rushhour::compile::PlacementPass> = Box::new(InteractionSpread);
    for placement in [load, interaction] {
        let pipeline = Pipeline {
            arch: Arch::Free,
            layout: Box::new(Density {
                rho: 4.0,
                aspect: 4.0,
            }),
            placement,
            routing: StrategyKind::Greedy.build(),
        };
        let (arch, ops) = pipeline.compile(&circuit).expect("aspect compile");
        // The region followed the 4:1 aspect: the compiled patch grid is rectangular.
        assert_ne!(
            arch.n, arch.m,
            "aspect-matched region should be rectangular: {}x{}",
            arch.n, arch.m
        );
        let (lx, ly) = rushhour::eval::lattice_extent(&ops);
        certify(&ops, &dag, lx, ly, Rigor::Boundary).expect("aspect certify");
    }
}

#[test]
fn serial_cnot_chain_pipelines_via_teleportation() {
    // A ripple chain CNOT(q0,q1); CNOT(q1,q2); ... shares a qubit between
    // consecutive gates, so the corridor realization costs two rounds per
    // gate. Teleportation pays the Bell prep off the critical path and holds
    // the shared qubit for one round only.
    let mut src = String::from("OPENQASM 2.0;\nqreg q[9];\n");
    for i in 0..8 {
        src.push_str(&format!("cx q[{}], q[{}];\n", i, i + 1));
    }
    let circuit = parse_qasm(&src).expect("parse");
    // A region with free lanes, so the Bell preps have idle cells to hide on.
    let result = rushhour::optimize::compile_rect_with(
        &circuit,
        5,
        5,
        Box::new(rushhour::compile::InteractionSpread),
        2.0,
    )
    .expect("compile");
    assert!(
        result
            .iter()
            .any(|op| matches!(op, rushhour::PhysicalOp::TeleCnot { .. })),
        "expected teleported CNOTs on the chain"
    );
    let dag = circuit.to_dag();
    let (lx, ly) = rushhour::eval::lattice_extent(&result);
    certify(&result, &dag, lx, ly, Rigor::Boundary).expect("certify");
    // Replay the ASAP schedule: 8 chained gates at one round each, plus the
    // pipeline fill (first prep) — well under the 16 rounds of the corridor
    // realization.
    let mut state = rushhour::LatticeState::strict(lx, ly).expect("state");
    for op in &result {
        state.apply(op).expect("replay");
    }
    assert!(
        state.timespan() <= 12.0,
        "chain should pipeline at ~1 round/gate, got {}",
        state.timespan()
    );
}

#[test]
fn fully_packed_region_compiles_and_certifies() {
    // 9 qubits on a 4x4 patch grid: the 3x3 data region is fully occupied, so
    // the only free space is the sliding corridor staircase. With no cell for
    // a Bell prep to hide on, the completion comparison may pick corridors
    // throughout — what matters is that the packed region compiles and every
    // realization the router mixes passes strict boundary validation.
    let mut src = String::from("OPENQASM 2.0;\nqreg q[9];\n");
    for i in 0..8 {
        src.push_str(&format!("cx q[{}], q[{}];\n", i, i + 1));
    }
    src.push_str("t q[0]; t q[8];\n");
    let circuit = parse_qasm(&src).expect("parse");
    let result = compile(&circuit, 4, 4).expect("compile");
    let dag = circuit.to_dag();
    let (lx, ly) = rushhour::eval::lattice_extent(&result);
    certify(&result, &dag, lx, ly, Rigor::Boundary).expect("certify");
}

#[test]
fn cultivation_occupancy_threads_from_compile_to_eval() {
    // Compile at the occupancy class of d=5 and price at d=5: the replayed
    // cultivation must hold its patch for exactly that class's rounds, and
    // the priced cultivation volume must count them.
    let src = r#"
        OPENQASM 2.0;
        qreg q[2];
        t q[0];
        cx q[0], q[1];
        t q[1];
    "#;
    let circuit = parse_qasm(src).expect("parse");
    let noise = rushhour::ler::NoiseParams::default();
    let d = 5;
    let rounds = noise.cult_occupancy_rounds(d);
    assert!(rounds > 2.0);
    let ops = rushhour::optimize::compile_rect_with(
        &circuit,
        2,
        2,
        Box::new(rushhour::compile::EvenPlacement),
        rounds,
    )
    .expect("compile");
    let eval = rushhour::eval::evaluate(&circuit, &ops, d, &noise, Rigor::Boundary).expect("eval");
    assert_eq!(
        eval.space.cult_blocks,
        rounds * eval.demand.magic_count as f64
    );
    assert_eq!(eval.ler.eps_magic, noise.p_mag(d) * 2.0);
}
