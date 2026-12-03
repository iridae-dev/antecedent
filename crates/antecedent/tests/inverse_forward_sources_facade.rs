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

use antecedent::analysis::inverse_sources::{ComposedActionQuery, TransportedInputPolicy};
use antecedent::analysis::mechanism_composition::CompositionQueryWire;
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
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

/// Answer through the compiled inverse route of the source's kind, the unit the test asserts
/// about, rather than the kernel below it; the kernel's own refusal is returned as it is.
fn evaluate(
    query: &antecedent::analysis::inverse_query::InverseQuery,
    source: &antecedent::analysis::inverse_sources::SupportedForwardSource,
    demand: antecedent::analysis::inverse_sources::InverseDemand,
) -> Result<
    antecedent::analysis::inverse_sources::SourcedInverseResult,
    antecedent::analysis::inverse_sources::ForwardSourceRefusal,
> {
    antecedent::analysis::input_decision_programs::compile_inverse_on_source(
        query.clone(),
        source.clone(),
        demand,
        &ctx(),
    )
    .expect("the compiler lowers the sourced inverse route")
    .execute(&ctx())
    .map_err(kernel_refusal)
}

/// Invert an observational law through the compiled `ObservationalScenarioInverse` route.
fn evaluate_observational(
    query: &antecedent::analysis::inverse_sources::ObservationalScenarioQuery,
    law: &antecedent_io::distribution_artifact::DistributionArtifact,
) -> Result<
    antecedent::analysis::inverse_sources::ObservationalScenarioResult,
    antecedent::analysis::inverse_sources::ObservationalScenarioError,
> {
    antecedent::analysis::input_decision_programs::compile_observational_scenarios(
        query.clone(),
        law.clone(),
        &ctx(),
    )
    .expect("the compiler lowers the observational scenario route")
    .execute(&ctx())
    .map_err(kernel_refusal)
}

fn kernel_refusal<E>(error: antecedent::analysis::input_decision_programs::TerminalError<E>) -> E {
    match error {
        antecedent::analysis::input_decision_programs::TerminalError::Kernel(refusal) => refusal,
        antecedent::analysis::input_decision_programs::TerminalError::Refused(error) => {
            panic!("the compiler refused the route: {error}")
        }
    }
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
/// Gaussian intervention outcome noise, median-tail probability and nonlinear quadratic utility
/// against an independently expanded structural chain; no parameter interval is claimed.
#[test]
fn composed_gaussian_outcome_law_matches_independent_chain_reference() {
    antecedent::evidence_unit!("capability", "propagation_chain.composed_forward_source");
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

// ---------------------------------------------------------------------------
// Transported responses and observational scenarios
// ---------------------------------------------------------------------------

fn grid_query(
    contract: DecisionContract,
    grid: &[&str],
    constraints: Vec<antecedent::analysis::inverse_query::InverseConstraint>,
) -> antecedent::analysis::inverse_query::InverseQuery {
    use antecedent::analysis::inverse_query::{GridScope, InverseQuery, SelectionRule};
    InverseQuery {
        contract,
        grid_order: grid.iter().map(|id| (*id).to_owned()).collect(),
        grid_scope: GridScope::FiniteEnumeration,
        constraints,
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    }
}

/// A supplied transported response of two actions with values 1 and 3 is a point source: a
/// consumer that accepts only native target data refuses it, and the target "mean at least 2"
/// is met by the second action alone, at the declared value 3.
#[test]
fn a_transported_point_response_answers_the_hand_target_and_refuses_what_a_point_cannot() {
    antecedent::evidence_unit!("capability", "propagation_chain.transported_source_inverse");
    use antecedent::analysis::inverse_query::{Comparison, FeasibilityStatus, InverseConstraint};
    use antecedent::analysis::inverse_sources::{
        ForwardSourceKind, ForwardSourceRefusal, InverseDemand, TransportDeclaration,
        TransportedResponse, TransportedRoute, transported_source,
    };
    let declaration = TransportDeclaration {
        route: TransportedRoute::Declared,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "pop".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: antecedent_core::SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(0.3),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    };
    let response = TransportedResponse::declared_point(
        vec![y_under("a", "mean"), y_under("b", "mean")],
        vec![1.0, 3.0],
        &declaration,
    )
    .unwrap();
    assert_eq!(
        transported_source(&response, native()).unwrap_err(),
        ForwardSourceRefusal::TransportedNotAccepted
    );
    let source = transported_source(&response, TransportedInputPolicy::AcceptsTransported).unwrap();
    assert_eq!(source.origin().kind, ForwardSourceKind::TransportedResponse);
    assert_eq!(source.origin().support, "extrapolative");

    let grid = ["xa", "xb"];
    let query = grid_query(
        identity_contract(&["a", "b"], "mean"),
        &grid,
        vec![InverseConstraint::TargetMean { target: 2.0, comparison: Comparison::AtLeast }],
    );
    let sourced = evaluate(&query, &source, InverseDemand::default()).unwrap();
    assert_eq!(sourced.result.actions[0].point, Some(FeasibilityStatus::Infeasible));
    assert_eq!(sourced.result.actions[1].point, Some(FeasibilityStatus::Feasible));
    near(sourced.result.actions[0].point_values[0].value.unwrap(), 1.0);
    near(sourced.result.actions[1].point_values[0].value.unwrap(), 3.0);
    // The source model's standard error is a diagnostic: no feasibility inherits it.
    assert_eq!(sourced.result.actions[1].point_values[0].standard_error, None);

    // A transported point supplies no law and no interval region.
    let quantile = grid_query(
        identity_contract(&["a", "b"], "mean"),
        &grid,
        vec![InverseConstraint::TargetQuantile {
            p: 0.5,
            target: 1.0,
            comparison: Comparison::AtLeast,
        }],
    );
    assert_eq!(
        evaluate(&quantile, &source, InverseDemand::default()).unwrap_err(),
        ForwardSourceRefusal::PointOnlyLawRequested {
            kind: ForwardSourceKind::TransportedResponse,
            needed: "quantile",
        }
    );
}

const OBSERVED_X: [f64; 8] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
const OBSERVED_Z: [f64; 8] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0];
const OBSERVED_Y: [f64; 8] = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];

fn covariate(name: &str) -> ScientificQuantity {
    ScientificQuantity { role: QuantityRole::Covariate, ..coordinate(name, "units", "target") }
}

fn observed_outcome() -> ScientificQuantity {
    ScientificQuantity { role: QuantityRole::Outcome, ..coordinate("y", "units", "target") }
}

fn observed_law(
    meaning: antecedent_io::quantity_wire::DistributionMeaningWire,
) -> antecedent_io::distribution_artifact::DistributionArtifact {
    use antecedent_io::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    let columns = [covariate("x"), covariate("z"), observed_outcome()];
    let identity = DistributionIdentity::new(
        meaning,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "observed-units".into(),
            provider_id: "enumerated".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .unwrap();
    let mut draws = Vec::with_capacity(24);
    for row in 0..8 {
        draws.extend([OBSERVED_X[row], OBSERVED_Z[row], OBSERVED_Y[row]]);
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [8, 3],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

/// Eight observed units `(x, z, y)` with `y = 1` in rows 2, 5, 6 and 8 and `x = 1` in rows 5-8:
/// `P(y = 1) = 1/2`, `P(x = 1) = 1/2`, `P(y = 1 | x = 1) = 3/4` and `P(x = 1 | y = 1) = 3/4`;
/// the answer is associational, never ranks actions and never reads as an intervention effect.
#[test]
fn observational_scenarios_are_the_hand_conditional_masses_and_stay_associational() {
    antecedent::evidence_unit!("capability", "propagation_chain.observational_scenario_inverse");
    use antecedent::analysis::inverse_sources::{
        ObservationalScenarioError, ObservationalScenarioQuery, OutcomeEvent, ScenarioCell,
        ScenarioCondition, verify_observational,
    };
    use antecedent_io::quantity_wire::DistributionMeaningWire;
    let query = ObservationalScenarioQuery {
        outcome: observed_outcome(),
        event: OutcomeEvent::AtLeast(1.0),
        scenarios: vec![ScenarioCell {
            id: "x_is_1".into(),
            conditions: vec![ScenarioCondition {
                coordinate: covariate("x"),
                lower: 1.0,
                upper: 1.0,
            }],
        }],
    };
    let law = observed_law(DistributionMeaningWire::EmpiricalOutcome);
    let result = evaluate_observational(&query, &law).unwrap();
    near(result.event_mass, 0.5);
    let x1 = &result.scenarios[0];
    near(x1.mass, 0.5);
    near(x1.event_given_scenario.unwrap(), 0.75);
    near(x1.scenario_given_event, 0.75);
    assert!(!result.ranks_actions);
    assert!(!result.is_intervention_effect);
    verify_observational(&result, &query, &law).unwrap();

    // A law whose meaning is interventional answers an intervention, not an observed population.
    let interventional = observed_law(DistributionMeaningWire::InterventionalPredictive);
    let error = evaluate_observational(&query, &interventional).unwrap_err();
    assert!(matches!(error, ObservationalScenarioError::MeaningNotObservational(_)));

    // A stored result of another law does not replay.
    let mut stored = result;
    stored.event_mass = 0.25;
    assert_eq!(
        verify_observational(&stored, &query, &law),
        Err(ObservationalScenarioError::ResultMismatch)
    );
}
