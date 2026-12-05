//! The decision and inverse routes over a supplied source, against hand values.
//!
//! * Cohort contrast: the noiseless fixture `Y(0) = 1 + z`, `Y(1) = 2 + 1 + 1.5 z` has the
//!   conditional effect `tau(z) = 2 + 0.5 z`; the cohort `z = (-1, 0.5, 1)` at weights
//!   `(0.2, 0.3, 0.5)` has the weighted mean contrast `0.2 * 1.5 + 0.3 * 2.25 + 0.5 * 2.5`, and
//!   the actions `2 x - 1` and `4 x - 1.5` are worth that mean through their own utility.
//! * Transported response: two actions declared at the values `1` and `3` against the target
//!   "mean at least 2" (only the second is feasible), and the utility `4 x - 1.5` at the
//!   transported effect `2` is `6.5`.
//! * Observational scenarios: eight observed units `(x, z, y)` with `y = 1` in rows 2, 5, 6 and
//!   8 and `x = 1` in rows 5 to 8, so `P(y = 1) = 1/2`, `P(x = 1) = 1/2`,
//!   `P(y = 1 | x = 1) = 3/4` and `P(x = 1 | y = 1) = 3/4`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::cohort_decision::{
    CohortBinding, CohortColumn, CohortDecisionSource, CohortOptions, FittedEffectModel,
};
use antecedent::analysis::input_decision_programs::{
    TerminalError, compile_inverse_on_source, compile_observational_scenarios,
    compile_transported_decision,
};
use antecedent::analysis::inverse_query::{
    Comparison, FeasibilityStatus, GridScope, InverseConstraint, InverseQuery, SelectionRule,
};
use antecedent::analysis::inverse_sources::{
    ForwardSourceKind, ForwardSourceRefusal, InverseDemand, ObservationalScenarioQuery,
    OutcomeEvent, ScenarioCell, ScenarioCondition, SourcedInverseResult, TransportDeclaration,
    TransportedInputPolicy, TransportedResponse, TransportedRoute, cohort_source,
    transported_source,
};
use antecedent::analysis::{SupportPolicy, TransportedDemand};
use antecedent::{RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{AverageEffectQuery, ExecutionContext, SupportStatus, VariableId};
use antecedent_data::TabularData;
use antecedent_design::composition_boundary::UnsupportedActionPolicy;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_estimate::DrLearner;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_learn::{LearnerSpec, LinearSpec};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(97)
}

/// Score one exact fixture of `unit`'s `product` and fail it on a miss.
fn score(
    unit: &str,
    product: &'static str,
    test: &'static str,
    query: &str,
    rows: u64,
    values: &[f64],
    passed: bool,
) {
    assert!(passed, "{test}: {values:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn flag(value: bool) -> f64 {
    f64::from(u8::from(value))
}

fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
    (actual - expected).abs() < tolerance
}

/// Answer through the compiled inverse route of the source's kind, so the measurement executes
/// the unit's route and not the kernel below it.
fn evaluate(
    query: &InverseQuery,
    source: &antecedent::analysis::inverse_sources::SupportedForwardSource,
) -> Result<SourcedInverseResult, ForwardSourceRefusal> {
    compile_inverse_on_source(query.clone(), source.clone(), InverseDemand::default(), &ctx())
        .expect("the compiler lowers the sourced inverse route")
        .execute(&ctx())
        .map_err(|error| match error {
            TerminalError::Kernel(refusal) => refusal,
            TerminalError::Refused(error) => panic!("the compiler refused the route: {error}"),
        })
}

fn mean_at_least(target: f64) -> Vec<InverseConstraint> {
    vec![InverseConstraint::TargetMean { target, comparison: Comparison::AtLeast }]
}

// ---------------------------------------------------------------------------------------------
// Cohort contrast
// ---------------------------------------------------------------------------------------------

/// The noiseless table of the cohort fixture: every (treatment, z) cell 40 times.
fn cohort_columns(effect: f64) -> Vec<(String, Vec<f64>)> {
    let (mut t, mut z, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..40 {
        for treatment in [0.0, 1.0] {
            for confounder in [-1.0, 1.0] {
                t.push(treatment);
                z.push(confounder);
                y.push(1.0 + confounder + treatment * (effect + 0.5 * confounder));
            }
        }
    }
    vec![("t".into(), t), ("y".into(), y), ("z".into(), z)]
}

/// The exported contracted result of a DR-learner fit carrying its full source table.
fn cohort_fit(effect: f64) -> Vec<u8> {
    let columns = cohort_columns(effect);
    let borrowed: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (name.as_str(), values.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let study = Study::tabular(data.clone())
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(
            DrLearner::new().with_outcome(LearnerSpec::Linear(LinearSpec::default())).with_folds(4),
        )
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = study.prepare(&ctx()).unwrap();
    let result = prepared.estimate(&data, &ctx()).unwrap();
    prepared.encode_contracted_result_with_source(&result, &data, "dr-fit", &ctx()).unwrap()
}

fn cohort_source_of(effect: f64) -> CohortDecisionSource {
    let binding = CohortBinding::new(
        "clinic-2026-q1",
        "target",
        vec!["patient-0".into(), "patient-1".into(), "patient-2".into()],
        vec!["z".into()],
        vec![CohortColumn::Numeric(vec![-1.0, 0.5, 1.0])],
        vec![0.2, 0.3, 0.5],
    )
    .unwrap();
    FittedEffectModel::load(&cohort_fit(effect))
        .unwrap()
        .decision_source(
            &binding,
            "mmHg",
            &CohortOptions { shift: None, expected_contrast_regime: None },
            &ctx(),
        )
        .unwrap()
}

fn cohort_query(source: &CohortDecisionSource) -> InverseQuery {
    let coordinate = source.quantity().clone();
    let action = |id: &str, slope: f64, offset: f64| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![coordinate.clone()],
        utility: UtilityExpr::sum(
            UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(slope)),
            UtilityExpr::Const(offset),
        ),
    };
    InverseQuery {
        contract: DecisionContract {
            actions: vec![action("halve", 2.0, -1.0), action("treat", 4.0, -1.5)],
            utility_units: "utility".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: vec![],
            target_population: coordinate.population_id.clone(),
            horizon: 0,
            structural_policy: StructuralPolicy::ReportOnly,
        },
        grid_order: vec!["halve".into(), "treat".into()],
        grid_scope: GridScope::FiniteEnumeration,
        constraints: mean_at_least(5.0),
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    }
}

#[doc = "antecedent-measurement-group 2535 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.cohort_source_inverse chain_measurement.cohort_source_inverse.1 cov.cohort_source_inverse.not_applicable.frequentist.none.l95.cohort_source_inverse_matches_the_weighted_contrast.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cohort_source_inverse_matches_the_weighted_contrast() {
    antecedent::evidence_unit!("capability", "propagation_chain.cohort_source_inverse");
    let source = cohort_source_of(2.0);
    let forward = cohort_source(&source, TransportedInputPolicy::NativeTargetOnly).unwrap();
    let result = evaluate(&cohort_query(&source), &forward).unwrap();
    // tau(z) = 2 + 0.5 z over the weighted cohort, then each action's own utility.
    let cohort = [(-1.0, 0.2), (0.5, 0.3), (1.0, 0.5)];
    let contrast: f64 = cohort.iter().map(|(z, w)| w * (2.0 + 0.5 * z)).sum();
    let hand = [2.0 * contrast - 1.0, 4.0 * contrast - 1.5];
    let got = [
        result.result.actions[0].point_values[0].value.unwrap(),
        result.result.actions[1].point_values[0].value.unwrap(),
    ];
    let selected_treat = result.result.selected.as_deref() == Some("treat");
    let kind = result.origin.kind == ForwardSourceKind::CohortContrast;
    let passed = close(contrast, 2.225, 1e-12)
        && close(source.mean_contrast(), contrast, 1e-7)
        && close(got[0], hand[0], 1e-7)
        && close(got[1], hand[1], 1e-7)
        && selected_treat
        && kind;
    score(
        "propagation_chain.cohort_source_inverse",
        "chain_measurement.cohort_source_inverse.1",
        "cohort_source_inverse_matches_the_weighted_contrast",
        "CohortSourceInverse",
        3,
        &[source.mean_contrast(), got[0], got[1], flag(selected_treat)],
        passed,
    );
}

// ---------------------------------------------------------------------------------------------
// Transported response
// ---------------------------------------------------------------------------------------------

fn effect() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "effect".into(),
        variable_name: "effect".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "clinic_b".into(),
        regime_id: "contrast:do(t=1)-do(t=0)".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn transport_declaration() -> TransportDeclaration {
    TransportDeclaration {
        route: TransportedRoute::Declared,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "clinic_b".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(0.3),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    }
}

/// `treat` earns `4 x - 1.5`; `wait` earns `0 x`.
fn transported_contract() -> DecisionContract {
    let action = |id: &str, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![effect()],
        utility,
    };
    DecisionContract {
        actions: vec![
            action(
                "treat",
                UtilityExpr::difference(
                    UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(4.0)),
                    UtilityExpr::Const(1.5),
                ),
            ),
            action("wait", UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0))),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "clinic_b".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

#[doc = "antecedent-measurement-group 2559 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.transported_source_decision chain_measurement.transported_source_decision.1 cov.transported_source_decision.not_applicable.frequentist.none.l95.transported_source_decision_matches_the_hand_utility.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn transported_source_decision_matches_the_hand_utility() {
    antecedent::evidence_unit!("capability", "propagation_chain.transported_source_decision");
    let transported_effect = 2.0;
    let response = TransportedResponse::declared_point(
        vec![effect()],
        vec![transported_effect],
        &transport_declaration(),
    )
    .unwrap();
    let accepting = SupportPolicy {
        unsupported: UnsupportedActionPolicy::RequireAllActions,
        weakest_support: SupportStatus::Extrapolative,
    };
    let program = compile_transported_decision(
        transported_contract(),
        response,
        TransportedDemand::ExpectedUtility,
        accepting,
        &ctx(),
    )
    .unwrap();
    let compiled = program.execute(&ctx()).unwrap();
    let treat = compiled.decision.outcomes[0].expected_utility;
    let wait = compiled.decision.outcomes[1].expected_utility;
    let hand = [4.0 * transported_effect - 1.5, 0.0];
    let passed = close(treat, hand[0], 1e-12) && close(wait, hand[1], 1e-12);
    score(
        "propagation_chain.transported_source_decision",
        "chain_measurement.transported_source_decision.1",
        "transported_source_decision_matches_the_hand_utility",
        "TransportedSourceDecision",
        1,
        &[treat, wait],
        passed,
    );
}

#[doc = "antecedent-measurement-group 2560 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.transported_source_inverse chain_measurement.transported_source_inverse.1 cov.transported_source_inverse.not_applicable.frequentist.none.l95.transported_source_inverse_matches_the_hand_target.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn transported_source_inverse_matches_the_hand_target() {
    antecedent::evidence_unit!("capability", "propagation_chain.transported_source_inverse");
    let action = |id: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![ScientificQuantity { regime_id: regime.into(), ..effect() }],
        utility: UtilityExpr::Input(0),
    };
    let coordinates: Vec<ScientificQuantity> = ["do(x=a)", "do(x=b)"]
        .iter()
        .map(|regime| ScientificQuantity { regime_id: (*regime).into(), ..effect() })
        .collect();
    let values = [1.0, 3.0];
    let response =
        TransportedResponse::declared_point(coordinates, values.to_vec(), &transport_declaration())
            .unwrap();
    let source = transported_source(&response, TransportedInputPolicy::AcceptsTransported).unwrap();
    let target = 2.0;
    let query = InverseQuery {
        contract: DecisionContract {
            actions: vec![action("xa", "do(x=a)"), action("xb", "do(x=b)")],
            utility_units: "units".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: vec![],
            target_population: "clinic_b".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::ReportOnly,
        },
        grid_order: vec!["xa".into(), "xb".into()],
        grid_scope: GridScope::FiniteEnumeration,
        constraints: mean_at_least(target),
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    };
    let result = evaluate(&query, &source).unwrap();
    let got = [
        result.result.actions[0].point_values[0].value.unwrap(),
        result.result.actions[1].point_values[0].value.unwrap(),
    ];
    let feasible = [
        result.result.actions[0].point == Some(FeasibilityStatus::Feasible),
        result.result.actions[1].point == Some(FeasibilityStatus::Feasible),
    ];
    let passed = close(got[0], values[0], 1e-12)
        && close(got[1], values[1], 1e-12)
        && feasible == [values[0] >= target, values[1] >= target]
        && result.origin.kind == ForwardSourceKind::TransportedResponse
        && result.result.actions[1].point_values[0].standard_error.is_none();
    score(
        "propagation_chain.transported_source_inverse",
        "chain_measurement.transported_source_inverse.1",
        "transported_source_inverse_matches_the_hand_target",
        "TransportedSourceInverse",
        2,
        &[got[0], got[1], flag(feasible[0]), flag(feasible[1])],
        passed,
    );
}

// ---------------------------------------------------------------------------------------------
// Observational scenarios
// ---------------------------------------------------------------------------------------------

const OBSERVED_X: [f64; 8] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
const OBSERVED_Z: [f64; 8] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0];
const OBSERVED_Y: [f64; 8] = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];

fn observed(name: &str, role: QuantityRole) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn observed_law() -> DistributionArtifact {
    let columns = [
        observed("x", QuantityRole::Covariate),
        observed("z", QuantityRole::Covariate),
        observed("y", QuantityRole::Outcome),
    ];
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::EmpiricalOutcome,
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

#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
#[doc = "antecedent-measurement-group 2544 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.observational_scenario_inverse chain_measurement.observational_scenario_inverse.1 cov.observational_scenario_inverse.not_applicable.frequentist.none.l95.observational_scenario_inverse_matches_the_enumerated_masses.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn observational_scenario_inverse_matches_the_enumerated_masses() {
    antecedent::evidence_unit!("capability", "propagation_chain.observational_scenario_inverse");
    let query = ObservationalScenarioQuery {
        outcome: observed("y", QuantityRole::Outcome),
        event: OutcomeEvent::AtLeast(1.0),
        scenarios: vec![ScenarioCell {
            id: "x_is_1".into(),
            conditions: vec![ScenarioCondition {
                coordinate: observed("x", QuantityRole::Covariate),
                lower: 1.0,
                upper: 1.0,
            }],
        }],
    };
    let result = compile_observational_scenarios(query, observed_law(), &ctx())
        .expect("the compiler lowers the observational scenario route")
        .execute(&ctx())
        .unwrap();
    // The masses counted from the eight rows written above, not read from the route.
    let units = 0..8;
    let count =
        |keep: &dyn Fn(usize) -> bool| units.clone().filter(|row| keep(*row)).count() as f64;
    let event = count(&|row| OBSERVED_Y[row] >= 1.0) / 8.0;
    let scenario = count(&|row| OBSERVED_X[row] == 1.0) / 8.0;
    let joint = count(&|row| OBSERVED_X[row] == 1.0 && OBSERVED_Y[row] >= 1.0) / 8.0;
    let hand = [event, scenario, joint / scenario, joint / event];
    let cell = &result.scenarios[0];
    let got = [
        result.event_mass,
        cell.mass,
        cell.event_given_scenario.unwrap(),
        cell.scenario_given_event,
    ];
    let passed = got.iter().zip(hand).all(|(got, want)| close(*got, want, 1e-12))
        && close(hand[2], 0.75, 1e-12)
        && !result.ranks_actions
        && !result.is_intervention_effect;
    score(
        "propagation_chain.observational_scenario_inverse",
        "chain_measurement.observational_scenario_inverse.1",
        "observational_scenario_inverse_matches_the_enumerated_masses",
        "ObservationalScenarioInverse",
        8,
        &got,
        passed,
    );
}
