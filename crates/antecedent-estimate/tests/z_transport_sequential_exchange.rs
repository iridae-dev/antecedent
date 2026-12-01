//! Known-truth evidence for recursive z-transport derivations with two source
//! exchanges, where the second exchanged coordinate is summed over.
//!
//! The structural models are asymmetric on purpose: `P(Y = 1 | do(x, z))`
//! varies with `z`, so a formula that evaluated the inner factor at one fixed
//! `z` would miss the truth. An earlier fixture used XOR mechanisms whose
//! interventional risk was one half at every level and could not tell the two
//! apart.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::z_scm::{
    Scm, bit, build, diagram, evaluate_risk, family_specs, identify_and_bind, query,
};

// 0=X, 1=Z, 2=V, 3=Y, 4=R. X→Z→Y; X↔Z (e0), X↔Y (e1), Z↔V (e2), R (e3); private e4..e6.
fn asymmetric_two_exchange_scm() -> Scm {
    Scm {
        n: 5,
        exo_p: vec![0.3, 0.6, 0.5, 0.5, 0.4, 0.7, 0.25],
        f: vec![
            Box::new(|_, e| bit(e[0] == 1) ^ bit(e[1] == 1 && e[4] == 1)),
            Box::new(|v, e| bit(v[0] == 1 && e[5] == 1) ^ bit(e[0] == 1)),
            Box::new(|v, e| bit(v[1] == 1) ^ bit(e[2] == 1)),
            Box::new(|v, e| bit((v[1] == 1 && e[1] == 1) || e[6] == 1)),
            Box::new(|_, e| e[3]),
        ],
    }
}

fn two_exchange_diagram() -> antecedent_graph::SelectionDiagram {
    diagram(5, &[(0, 1), (1, 3)], &[(0, 1), (0, 3), (1, 2)], &[])
}

#[test]
fn recursive_formula_uses_two_source_exchange_factors_and_matches_exact_scm_truth() {
    let scm = asymmetric_two_exchange_scm();
    let diagram = two_exchange_diagram();
    let query = query(3, 0, &[0, 1], &[(0, false), (1, false)]);
    let specs = family_specs("source", &[0, 1], &["target", "source"]);
    let (catalog, data) = build(&|_| &scm, 5, &specs, &["source", "target"]);
    let (derivation, bound) = identify_and_bind(&diagram, &query, &catalog);
    let rules = derivation.to_record().rules;
    assert_eq!(
        rules.iter().filter(|rule| rule.contains("line10.source_exchange")).count(),
        2,
        "each exchange factor must remain explicit in the recursive proof: {rules:?}"
    );
    // The treatment is bound by the request and the second exchanged coordinate
    // by the enclosing summation, so neither is fixed at a declared level.
    assert!(rules.iter().any(|rule| rule.contains("[(0, None)]")), "{rules:?}");
    assert!(rules.iter().any(|rule| rule.contains("[(0, None), (1, None)]")), "{rules:?}");
    // Independent truth from the structural equations, and its frozen value.
    let truth = [scm.risk(&[(0, 0)], 3), scm.risk(&[(0, 1)], 3)];
    assert!((truth[0] - 0.385).abs() < 5e-4 && (truth[1] - 0.511).abs() < 5e-4, "{truth:?}");
    let fixed = scm.risk(&[(0, 0), (1, 0)], 3);
    assert!((fixed - truth[0]).abs() > 0.05, "the fixture must separate a fixed z from the sum");
    for (level, expected) in [(false, truth[0]), (true, truth[1])] {
        let risk = evaluate_risk(&bound, &data, 0, level).unwrap();
        assert!((risk - expected).abs() < 1e-12, "P(Y=1 | do(X={level}))={risk} != {expected}");
    }
}

