//! Engineering tests of the surface `z_transport_c_factor_exchange.rs` covers. `z_transport_c_factor_exchange.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_core::RegimeKind;
use common::z_scm::{Scm, Spec, bit, build, diagram, evaluate_risk, identify_and_bind, query};

// Surrogate graph 0=W, 1=Z, 2=X, 3=Y: W→Z, Z→X, X→Y, W→Y; W↔Y (e0), Z↔Y (e1),
// Z↔X (e2); private e3..e6. The target's Z mechanism differs.
fn surrogate_scm(target: bool) -> Scm {
    Scm {
        n: 4,
        exo_p: vec![0.35, 0.6, 0.45, 0.3, 0.55, 0.2, 0.4],
        f: vec![
            Box::new(|_, e| bit(e[0] == 1 || e[3] == 1)),
            Box::new(move |v, e| {
                if target {
                    bit(v[0] == 1) ^ bit(e[1] == 1) ^ bit(e[2] == 1)
                } else {
                    bit((v[0] == 1 && e[1] == 1) || (e[2] == 1 && e[4] == 1))
                }
            }),
            Box::new(|v, e| bit(v[1] == 1) ^ bit(e[2] == 1 && e[5] == 1)),
            Box::new(|v, e| {
                bit((v[2] == 1) && (v[0] == 1 || e[0] == 1)) ^ bit(e[1] == 1 && e[6] == 1)
            }),
        ],
    }
}

#[test]
fn rule3_is_the_identity_and_a_selected_controllable_needs_no_target_law() {
    let source = surrogate_scm(false);
    let target = surrogate_scm(true);
    let pick = |population: &str| if population == "target" { &target } else { &source };
    let diagram = diagram(4, &[(0, 1), (1, 2), (2, 3), (0, 3)], &[(0, 3), (1, 3), (1, 2)], &[1]);
    let query = query(3, 2, &[1], &[(1, false)]);
    let experiments = vec![
        Spec { population: "source", kind: RegimeKind::Experimental, assignments: vec![(1, 0)] },
        Spec { population: "source", kind: RegimeKind::Experimental, assignments: vec![(1, 1)] },
    ];
    let truth = [target.risk(&[(2, 0)], 3), target.risk(&[(2, 1)], 3)];
    // Only the two source do(Z) laws: the formula Σ_w P^s_z(y | w, x) P^s_z(w)
    // cites no target factor, so no target law is required.
    let (catalog, data) = build(&pick, 4, &experiments, &["source", "target"]);
    let (derivation, bound) = identify_and_bind(&diagram, &query, &catalog);
    let rules = derivation.to_record().rules;
    assert!(rules.iter().any(|rule| rule == "ztr.line3.enlarge"), "{rules:?}");
    assert!(!rules.iter().any(|rule| rule == "ztr.line3.kernel_weighted"), "{rules:?}");
    let inspection = derivation.inspect_proof(&catalog);
    assert!(
        inspection.factors.iter().all(|factor| factor.population == "source"),
        "{inspection:?}"
    );
    for (level, expected) in [(false, truth[0]), (true, truth[1])] {
        let risk = evaluate_risk(&bound, &data, 2, level).unwrap();
        assert!((risk - expected).abs() < 1e-12, "P*(Y=1 | do(X={level}))={risk} != {expected}");
    }
    // A target observational law in the catalog changes nothing.
    let mut with_target =
        vec![Spec { population: "target", kind: RegimeKind::Observational, assignments: vec![] }];
    with_target.extend(experiments);
    let (catalog, data) = build(&pick, 4, &with_target, &["source", "target"]);
    let (_, bound) = identify_and_bind(&diagram, &query, &catalog);
    for (level, expected) in [(false, truth[0]), (true, truth[1])] {
        assert!((evaluate_risk(&bound, &data, 2, level).unwrap() - expected).abs() < 1e-12);
    }
}
