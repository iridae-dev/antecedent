//! Transport of fitted mechanisms into a target-population composition against
//! the closed-form moments of the shared fixture, with the refusals each
//! inadmissible carry owes.
//!
//! The hand-computed oracle is written beside the fixture
//! (`transport_fixture/mod.rs`): with `x` refitted in the target and `y`
//! carried, `E[x]=3`, `E[y]=6.5`, `Var x=2`, `Var y=14`, `Cov(x,y)=5`, and
//! `E[y | do(x=1)] - E[y | do(x=0)] = 2`.

mod transport_fixture;

use antecedent_model::compose::{
    ContrastArm, MeanContrast, PosteriorDependence,
};
use antecedent_model::mechanism_transport::{
    MechanismTransportRequest, transport_linear_gaussian,
};
use transport_fixture::{
    Selection, diagram, edges, outcome_invariance, source_x, source_y, target_context, target_x,
    target_y,
};

const TOL: f64 = 1e-12;

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

fn request(selection: Selection) -> MechanismTransportRequest {
    MechanismTransportRequest {
        target: target_context(),
        diagram: diagram(selection),
        source_mechanisms: vec![source_x(), source_y()],
        target_mechanisms: vec![target_x()],
        edges: edges(),
        invariances: vec![outcome_invariance()],
        dependence: PosteriorDependence::Unknown,
    }
}

fn effect_of_x() -> MeanContrast {
    MeanContrast {
        outcome: "y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("x".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("x".into(), 0.0)] },
        ],
    }
}

#[test]
fn a_native_target_mechanism_takes_precedence_over_an_invariant_carried_one() {
    let mut req = request(Selection::TreatmentSelected);
    req.target_mechanisms.push(target_y());
    let model = transport_linear_gaussian(&req).unwrap();
    assert!(model.transported_variables().is_empty());
    near(model.mean_contrast(&effect_of_x()).unwrap(), 1.5);
}

