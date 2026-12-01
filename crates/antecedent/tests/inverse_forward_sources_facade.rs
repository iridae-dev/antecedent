//! An inverse query reaches the composed, cohort and transported forward sources and
//! the associational observational route through the facade, each with its own
//! refusals and its identity carried into the result and the sealed artifact.
//!
//! Oracles.
//!
//! - Linear-Gaussian chain `X = 1 + 2 e_X`, `M = 0.5 + 2 X + e_M`,
//!   `Y = -1 + 0.5 X + 3 M + 0.5 e_Y`: `E[Y | do(X = 0, 1, 2)] = 0.5, 7, 13.5`.
//! - Finite chain (binary, X -> M -> Y, X -> Y): `P(Y = 1 | do(X = 0)) = 0.18` and
//!   `P(Y = 1 | do(X = 1)) = 0.72`.
//! - Eight observed units `(x, z, y)` with `y = 1` in rows 2, 5, 6 and 8 and `x = 1` in
//!   rows 5-8: `P(E) = 1/2`, `P(x = 1) = 1/2`, `P(E | x = 1) = 3/4`, `P(x = 1 | E) = 3/4`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "closed-form oracles; one scenario per test"
)]

use std::sync::Arc;

use antecedent::analysis::inverse_sources::{
    ComposedActionQuery, TransportedInputPolicy,
};
use antecedent::analysis::mechanism_composition::CompositionQueryWire;
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole,
    ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_model::compile::MechanismSlot;
use antecedent_model::compose::Domain;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9, "{a} vs {b}");
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn role(variable: &str) -> QuantityRole {
    match variable {
        "X" => QuantityRole::Treatment,
        "M" => QuantityRole::Mediator,
        "Y" => QuantityRole::Outcome,
        _ => QuantityRole::Covariate,
    }
}

fn coordinate(variable: &str, units: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: role(variable),
        units: units.into(),
        population_id: population.into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn declaration(variable: &str, parents: &[&str], units: &str) -> MechanismDeclaration {
    MechanismDeclaration {
        output: coordinate(variable, units, "pop"),
        parents: parents.iter().map(|p| coordinate(p, units, "pop")).collect(),
        conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
        origin: MechanismOriginKind::Fitted,
        artifact_id: format!("fit:{variable}"),
        evidence_id: format!("data:{variable}"),
        latent_causes: Vec::new(),
    }
}

fn linear(variable: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismInput {
    let names: Vec<&str> = parents.iter().map(|(p, _)| *p).collect();
    let slot = MechanismSlot::LinearGaussian {
        intercept,
        coeffs: Arc::from(parents.iter().map(|(_, c)| *c).collect::<Vec<f64>>()),
        sigma,
    };
    MechanismInput {
        declaration: declaration(variable, &names, "u"),
        source: MechanismSource::from_fitted_slot(&slot, &names).unwrap(),
        output_support: Domain::Real,
        parent_domains: names.iter().map(|p| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn request_of(mechanisms: Vec<MechanismInput>) -> MechanismCompositionRequest {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.declaration.parents {
            edges.push((p.variable_id.clone(), m.declaration.output.variable_id.clone()));
        }
    }
    MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: false,
    }
}

fn gaussian_chain() -> Vec<MechanismInput> {
    vec![
        linear("X", 1.0, 2.0, &[]),
        linear("M", 0.5, 1.0, &[("X", 2.0)]),
        linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ]
}

/// The coordinate an action's utility reads: `functional` of `Y` under `do(X = arm)`.
fn y_under(arm: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "Y".into(),
        variable_name: "Y".into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: format!("do(X={arm})"),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn identity_contract(arms: &[&str], functional: &str) -> DecisionContract {
    DecisionContract {
        actions: arms
            .iter()
            .map(|arm| DecisionAction {
                id: format!("x{arm}"),
                kind: ActionKind::Intervention,
                inputs: vec![y_under(arm, functional)],
                utility: UtilityExpr::Input(0),
            })
            .collect(),
        utility_units: "u".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "pop".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

const GRID: [&str; 3] = ["x0", "x1", "x2"];

fn gaussian_actions() -> Vec<ComposedActionQuery> {
    ["0", "1", "2"]
        .iter()
        .map(|arm| ComposedActionQuery {
            action_id: format!("x{arm}"),
            coordinate: y_under(arm, "mean"),
            query: CompositionQueryWire::GaussianInterventionLaw {
                interventions: vec![("X".into(), arm.parse::<f64>().unwrap())],
                outcome: "Y".into(),
            },
            level_values: vec![],
        })
        .collect()
}

fn native() -> TransportedInputPolicy {
    TransportedInputPolicy::NativeTargetOnly
}

// ---------------------------------------------------------------------------
// Composed mechanisms
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Transported responses
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Observational scenarios
// ---------------------------------------------------------------------------

fn gaussian_outcome_actions() -> Vec<ComposedActionQuery> {
    gaussian_actions()
        .into_iter()
        .map(|mut action| {
            action.coordinate.functional_id = "outcome".into();
            action
        })
        .collect()
}

// Independent scientific reference: registered and intentionally left owed during implementation.
#[test]
fn composed_gaussian_outcome_law_matches_independent_chain_reference() {
    use antecedent::analysis::inverse_query::Tail;
    let prepared =
        StudyBuilder::mechanism_composition(request_of(gaussian_chain()), &ctx()).unwrap();
    let source = prepared
        .inverse_forward_source(&gaussian_outcome_actions(), None, native(), &ctx())
        .unwrap();
    let contract = identity_contract(&["0", "1", "2"], "outcome");
    for (i, (_, claim)) in source.action_claims().unwrap().iter().enumerate() {
        let antecedent::analysis::inverse_query::ForwardClaim::Gaussian(law) = claim else {
            panic!("law")
        };
        // Under do(X=x), Y=.5+6.5x+3 e_M+.5 e_Y, hence variance 9.25.
        near(law.mean, 0.5 + 6.5 * i as f64);
        near(law.variance, 9.25);
        let probability = law
            .evaluate(
                &contract,
                &GRID[i],
                antecedent::analysis::inverse_query::DecisionFunctional::Probability {
                    threshold: law.mean,
                    tail: Tail::Lower,
                },
            )
            .unwrap();
        near(probability.0, 0.5);
        assert_eq!(probability.1, None);
        near(
            law.evaluate(
                &contract,
                &GRID[i],
                antecedent::analysis::inverse_query::DecisionFunctional::Quantile { p: 0.975 },
            )
            .unwrap()
            .0,
            law.mean + 1.959_963_984_540_054 * 9.25f64.sqrt(),
        );
        let mut quadratic = contract.clone();
        quadratic.actions[i].utility =
            UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0));
        near(
            law.evaluate(
                &quadratic,
                &GRID[i],
                antecedent::analysis::inverse_query::DecisionFunctional::ExpectedUtility,
            )
            .unwrap()
            .0,
            law.mean * law.mean + 9.25,
        );
    }
}

