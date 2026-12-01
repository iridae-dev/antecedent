//! Transported static path-specific counterfactual: hand-derived oracle,
//! enumeration over a finite exogenous space, refusals and the nonrecoverability witness.
//!
//! Structural model (covariate Z, treatment A, mediator M, outcome Y):
//!   `M = 0.5 Z + (2 - 0.5 Z) A + U_M`
//!   `Y = (3 + 0.75 Z) A + 4 M + 1.5 Z + U_Y`
//! with a1 = 2, a0 = 0.5 (so a1 - a0 = 1.5). By hand, per unit with covariate z:
//!   NDE(z) = (3 + 0.75 z) * 1.5            = 4.5 + 1.125 z
//!   NIE(z) = 4 * (2 - 0.5 z) * 1.5         = 12 - 3 z
//!   total  = NDE + NIE                     = 16.5 - 1.875 z
//! Target law {0: 0.25, 1: 0.75} (E z = 0.75); source law {0: 0.4, 1: 0.4, 2: 0.2}
//! (E z = 0.8).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_counterfactual::transported_gate::{PopulationRole, RegimeFactorKey};
use antecedent_counterfactual::transported_path_specific::{
    AdditiveLinearScm, Affine, CovariateLaw, DeclaredAssumptions, EdgeAssignment, LinearMechanism,
    PathSpecificQuery, PathSpecificSelectionDiagram, SelectionNode, TransportedPathSpecificInput,
    TransportedPathSpecificRefusal, TransportedPathSpecificResult,
    evaluate_transported_path_specific,
};

const TOL: f64 = 1e-12;

fn aff(constant: f64, slopes: &[(&str, f64)]) -> Affine {
    Affine {
        constant,
        covariate_slopes: slopes.iter().map(|(n, s)| ((*n).to_owned(), *s)).collect(),
    }
}

fn model() -> AdditiveLinearScm {
    let m = LinearMechanism {
        intercept: Affine::constant(0.0),
        parents: vec![("z".to_owned(), aff(0.5, &[])), ("a".to_owned(), aff(2.0, &[("z", -0.5)]))],
    };
    let y = LinearMechanism {
        intercept: Affine::constant(0.0),
        parents: vec![
            ("a".to_owned(), aff(3.0, &[("z", 0.75)])),
            ("m".to_owned(), aff(4.0, &[])),
            ("z".to_owned(), aff(1.5, &[])),
        ],
    };
    AdditiveLinearScm {
        treatment: "a".to_owned(),
        covariates: vec!["z".to_owned()],
        mechanisms: vec![("m".to_owned(), m), ("y".to_owned(), y)],
    }
}

fn law(points: &[(f64, f64)]) -> CovariateLaw {
    CovariateLaw {
        points: points.iter().map(|(z, w)| (BTreeMap::from([("z".to_owned(), *z)]), *w)).collect(),
    }
}

fn target() -> CovariateLaw {
    law(&[(0.0, 0.25), (1.0, 0.75)])
}

fn source() -> CovariateLaw {
    law(&[(0.0, 0.4), (1.0, 0.4), (2.0, 0.2)])
}

fn query(plus: EdgeAssignment, minus: EdgeAssignment) -> PathSpecificQuery {
    PathSpecificQuery {
        outcome: "y".to_owned(),
        treated_value: 2.0,
        control_value: 0.5,
        plus,
        minus,
    }
}

fn nde() -> PathSpecificQuery {
    query(EdgeAssignment::treated_on(["y"]), EdgeAssignment::all_control())
}

fn nie() -> PathSpecificQuery {
    query(EdgeAssignment::treated_on(["m", "y"]), EdgeAssignment::treated_on(["y"]))
}

fn declared() -> DeclaredAssumptions {
    DeclaredAssumptions {
        additive_noise: true,
        noise_laws_shared: true,
        cross_world_independence: true,
    }
}

fn factor(role: PopulationRole) -> RegimeFactorKey {
    RegimeFactorKey { role, regime: "observational".to_owned() }
}

fn evidence() -> BTreeMap<RegimeFactorKey, String> {
    [PopulationRole::Source, PopulationRole::Target]
        .into_iter()
        .map(|role| (factor(role), "evidence".to_owned()))
        .collect()
}

fn selection(label: &str, target: &str) -> PathSpecificSelectionDiagram {
    PathSpecificSelectionDiagram {
        selections: vec![SelectionNode { label: label.to_owned(), target: target.to_owned() }],
    }
}

type Outcome = Result<TransportedPathSpecificResult, Box<TransportedPathSpecificRefusal>>;

fn run_full(
    model: &AdditiveLinearScm,
    diagram: &PathSpecificSelectionDiagram,
    source: &CovariateLaw,
    target: &CovariateLaw,
    query: &PathSpecificQuery,
    assumptions: DeclaredAssumptions,
    factors: &BTreeMap<RegimeFactorKey, String>,
) -> Outcome {
    evaluate_transported_path_specific(&TransportedPathSpecificInput {
        model,
        diagram,
        source_law: source,
        target_law: target,
        query,
        assumptions,
        supplied_factors: factors,
    })
}

fn run(query: &PathSpecificQuery, target: &CovariateLaw) -> Outcome {
    run_full(&model(), &selection("S", "z"), &source(), target, query, declared(), &evidence())
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < TOL, "{a} != {b}");
}

/// Independent oracle: enumerate the exogenous space `(z, u_M, u_Y)` of the target
/// population with its own nested counterfactual code, not the evaluator's.
#[test]
fn enumeration_over_the_noise_space_matches_and_noise_cancels() {
    let m_fn = |z: f64, a: f64, u: f64| 0.5 * z + (2.0 - 0.5 * z) * a + u;
    let y_fn = |z: f64, a: f64, m: f64, u: f64| (3.0 + 0.75 * z) * a + 4.0 * m + 1.5 * z + u;
    let (a1, a0) = (2.0, 0.5);
    let (mut nde_sum, mut nie_sum) = (0.0, 0.0);
    for (z, pz) in [(0.0, 0.25), (1.0, 0.75)] {
        for (um, pm) in [(-1.0, 0.5), (1.0, 0.5)] {
            for (uy, py) in [(0.0, 0.5), (2.0, 0.5)] {
                let p = pz * pm * py;
                let (m1, m0) = (m_fn(z, a1, um), m_fn(z, a0, um));
                nde_sum += p * (y_fn(z, a1, m0, uy) - y_fn(z, a0, m0, uy));
                nie_sum += p * (y_fn(z, a1, m1, uy) - y_fn(z, a1, m0, uy));
            }
        }
    }
    close(run(&nde(), &target()).unwrap().target_contrast, nde_sum);
    close(run(&nie(), &target()).unwrap().target_contrast, nie_sum);
}

#[test]
fn target_law_change_moves_the_answer_by_exactly_the_hand_amount() {
    let base = run(&nde(), &target()).unwrap().target_contrast;
    // Move mass from z=1 to z=0: E z goes 0.75 -> 0.5, NDE slope is 1.125.
    let moved = run(&nde(), &law(&[(0.0, 0.5), (1.0, 0.5)])).unwrap().target_contrast;
    close(moved - base, 1.125 * (0.5 - 0.75));
    close(moved - base, -0.28125);
    // The same law as the source gives the source answer: the evaluator reads the target law.
    let as_source = run(&nde(), &source()).unwrap();
    close(as_source.target_contrast, 4.5 + 1.125 * 0.8);
    close(as_source.source_contrast, 5.4);
}

