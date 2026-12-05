//! The composed forward source against the laws written into its mechanisms.
//!
//! Finite chain: `P(Y = 1 | do(X = 0)) = 0.8 * 0.1 + 0.2 * 0.5 = 0.18` and
//! `P(Y = 1 | do(X = 1)) = 0.3 * 0.3 + 0.7 * 0.9 = 0.72`.
//! Gaussian chain `Y = -1 + 0.5 X + 3 M`: `E[Y | do(X = a)] = 0.5 + 6.5 a`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::input_decision_programs::{TerminalError, compile_inverse_on_source};
use antecedent::analysis::inverse_query::{
    Comparison, GridScope, InverseConstraint, InverseQuery, SelectionRule,
};
use antecedent::analysis::inverse_sources::{
    ComposedActionQuery, ForwardSourceRefusal, InverseDemand, SourcedInverseResult,
    SupportedForwardSource, TransportedInputPolicy,
};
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
use antecedent_model::compose::{Domain, TabularRow};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

/// Answer `query` on `source` through the compiled inverse route of the source's kind
/// (`ComposedSourceInverse` for a composed source), so the measurement executes that route.
fn evaluate(
    query: &InverseQuery,
    source: &SupportedForwardSource,
    demand: InverseDemand,
) -> Result<SourcedInverseResult, ForwardSourceRefusal> {
    let ctx = ExecutionContext::for_tests(1);
    compile_inverse_on_source(query.clone(), source.clone(), demand, &ctx)
        .expect("the compiler lowers the sourced inverse route")
        .execute(&ctx)
        .map_err(|error| match error {
            TerminalError::Kernel(refusal) => refusal,
            TerminalError::Refused(error) => panic!("the compiler refused the route: {error}"),
        })
}

fn score(
    unit: &str,
    test: &'static str,
    product: &'static str,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
        query: "ComposedForward".into(),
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
    };
    let (values, passed) = check();
    assert!(passed, "{values:?}");
    tally.bind_validation(
        &construction,
        ScopeFacts {
            row_count: 4,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn coordinate(variable: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: match variable {
            "X" => QuantityRole::Treatment,
            "M" => QuantityRole::Mediator,
            "Y" => QuantityRole::Outcome,
            _ => QuantityRole::Covariate,
        },
        units: units.into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn declaration(variable: &str, parents: &[&str], units: &str) -> MechanismDeclaration {
    MechanismDeclaration {
        output: coordinate(variable, units),
        parents: parents.iter().map(|parent| coordinate(parent, units)).collect(),
        conditioning_variable_ids: parents.iter().map(|parent| (*parent).to_owned()).collect(),
        origin: MechanismOriginKind::Fitted,
        artifact_id: format!("fit:{variable}"),
        evidence_id: format!("data:{variable}"),
        latent_causes: Vec::new(),
    }
}

fn request_of(mechanisms: Vec<MechanismInput>, declared: bool) -> MechanismCompositionRequest {
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: declared,
    }
}

fn linear(variable: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismInput {
    let names: Vec<&str> = parents.iter().map(|(parent, _)| *parent).collect();
    let slot = MechanismSlot::LinearGaussian {
        intercept,
        coeffs: Arc::from(parents.iter().map(|(_, coeff)| *coeff).collect::<Vec<f64>>()),
        sigma,
    };
    MechanismInput {
        declaration: declaration(variable, &names, "u"),
        source: MechanismSource::from_fitted_slot(&slot, &names).expect("slot"),
        output_support: Domain::Real,
        parent_domains: names.iter().map(|parent| ((*parent).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn table(variable: &str, parents: &[&str], rows: &[(&[&str], [f64; 2])]) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    MechanismInput {
        declaration: declaration(variable, parents, "category"),
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: rows
                .iter()
                .map(|(config, probability)| TabularRow {
                    parent_levels: parents
                        .iter()
                        .zip(config.iter())
                        .map(|(parent, level)| ((*parent).to_owned(), (*level).to_owned()))
                        .collect(),
                    probabilities: vec![
                        ("0".to_owned(), probability[0]),
                        ("1".to_owned(), probability[1]),
                    ],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parents
            .iter()
            .map(|parent| ((*parent).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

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

fn query(arms: &[&str], functional: &str, target: f64) -> InverseQuery {
    InverseQuery {
        contract: DecisionContract {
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
        },
        grid_order: arms.iter().map(|arm| format!("x{arm}")).collect(),
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![InverseConstraint::TargetMean {
            target,
            comparison: Comparison::AtLeast,
        }],
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    }
}

fn values_of(result: &antecedent::analysis::inverse_sources::SourcedInverseResult) -> Vec<f64> {
    result
        .result
        .actions
        .iter()
        .map(|action| action.point_values[0].value.expect("point"))
        .collect()
}

/// The finite and Gaussian chains answered through the compiled inverse route of a composed
/// source: the values and whether every one is within the hand tolerance of the enumeration.
fn composed_values() -> (Vec<f64>, bool) {
    let ctx = ExecutionContext::for_tests(1);
    let finite = request_of(
        vec![
            table("X", &[], &[(&[], [0.6, 0.4])]),
            table("M", &["X"], &[(&["0"], [0.8, 0.2]), (&["1"], [0.3, 0.7])]),
            table(
                "Y",
                &["M", "X"],
                &[
                    (&["0", "0"], [0.9, 0.1]),
                    (&["1", "0"], [0.5, 0.5]),
                    (&["0", "1"], [0.7, 0.3]),
                    (&["1", "1"], [0.1, 0.9]),
                ],
            ),
        ],
        true,
    );
    let gaussian = request_of(
        vec![
            linear("X", 1.0, 2.0, &[]),
            linear("M", 0.5, 1.0, &[("X", 2.0)]),
            linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
        ],
        false,
    );
    let native = TransportedInputPolicy::NativeTargetOnly;
    let Ok(finite_study) = StudyBuilder::mechanism_composition(finite, &ctx) else {
        return (Vec::new(), false);
    };
    let Ok(gaussian_study) = StudyBuilder::mechanism_composition(gaussian, &ctx) else {
        return (Vec::new(), false);
    };
    let levels = vec![("0".to_owned(), 0.0), ("1".to_owned(), 1.0)];
    let finite_actions: Vec<_> = ["0", "1"]
        .into_iter()
        .map(|arm| ComposedActionQuery {
            action_id: format!("x{arm}"),
            coordinate: y_under(arm, "outcome"),
            query: CompositionQueryWire::FiniteInterventionDistribution {
                interventions: vec![("X".into(), arm.to_owned())],
                outcome: "Y".into(),
            },
            level_values: levels.clone(),
        })
        .collect();
    let gaussian_actions: Vec<_> = ["0", "1", "2"]
        .into_iter()
        .map(|arm| ComposedActionQuery {
            action_id: format!("x{arm}"),
            coordinate: y_under(arm, "mean"),
            query: CompositionQueryWire::GaussianInterventionLaw {
                interventions: vec![("X".into(), arm.parse().unwrap())],
                outcome: "Y".into(),
            },
            level_values: vec![],
        })
        .collect();
    let Ok(finite_source) =
        finite_study.inverse_forward_source(&finite_actions, None, native, &ctx)
    else {
        return (Vec::new(), false);
    };
    let Ok(gaussian_source) =
        gaussian_study.inverse_forward_source(&gaussian_actions, None, native, &ctx)
    else {
        return (Vec::new(), false);
    };
    let Ok(finite_result) =
        evaluate(&query(&["0", "1"], "outcome", 0.5), &finite_source, InverseDemand::default())
    else {
        return (Vec::new(), false);
    };
    let Ok(gaussian_result) =
        evaluate(&query(&["0", "1", "2"], "mean", 5.0), &gaussian_source, InverseDemand::default())
    else {
        return (Vec::new(), false);
    };
    let mut values = values_of(&finite_result);
    values.extend(values_of(&gaussian_result));
    let expected = [0.18, 0.72, 0.5, 7.0, 13.5];
    let passed = values.len() == expected.len()
        && values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-9);
    (values, passed)
}

#[doc = "antecedent-measurement-group 2092 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.composed_forward_source inverse.composed_forward_source.values.1 cov.composed_forward.not_applicable.frequentist.none.l95.composed_forward_matches_the_enumerated_laws.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn composed_forward_matches_the_enumerated_laws() {
    antecedent::evidence_unit!("capability", "propagation_chain.composed_source_inverse");
    score(
        "propagation_chain.composed_forward_source",
        "composed_forward_matches_the_enumerated_laws",
        "inverse.composed_forward_source.values.1",
        composed_values,
    );
}

/// The same composed sources scored as the product of the compiled `ComposedSourceInverse`
/// route itself: every per-action value the route publishes against the enumerated laws.
#[doc = "antecedent-measurement-group 2536 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.composed_source_inverse chain_measurement.composed_source_inverse.1 cov.composed_forward.not_applicable.frequentist.none.l95.composed_source_inverse_matches_the_enumerated_laws.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn composed_source_inverse_matches_the_enumerated_laws() {
    antecedent::evidence_unit!("capability", "propagation_chain.composed_source_inverse");
    score(
        "propagation_chain.composed_source_inverse",
        "composed_source_inverse_matches_the_enumerated_laws",
        "chain_measurement.composed_source_inverse.1",
        composed_values,
    );
}

/// The composed-source inverse route answers on composed mechanisms with their enumerated laws:
/// on the binary chain `P(Y = 1 | do(X = 0)) = 0.8 * 0.1 + 0.2 * 0.5 = 0.18` and
/// `P(Y = 1 | do(X = 1)) = 0.3 * 0.3 + 0.7 * 0.9 = 0.72`; on the linear Gaussian chain
/// `E[Y | do(X = a)] = -1 + 0.5 a + 3 (0.5 + 2 a) = 0.5 + 6.5 a`. The first arm reaching each
/// target (0.5 and 5) is `x1`, and only arms at or above it are feasible.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_composed_source_inverse_answers_with_the_enumerated_laws() {
    antecedent::evidence_unit!("capability", "propagation_chain.composed_source_inverse");
    let ctx = ExecutionContext::for_tests(1);
    let finite = request_of(
        vec![
            table("X", &[], &[(&[], [0.6, 0.4])]),
            table("M", &["X"], &[(&["0"], [0.8, 0.2]), (&["1"], [0.3, 0.7])]),
            table(
                "Y",
                &["M", "X"],
                &[
                    (&["0", "0"], [0.9, 0.1]),
                    (&["1", "0"], [0.5, 0.5]),
                    (&["0", "1"], [0.7, 0.3]),
                    (&["1", "1"], [0.1, 0.9]),
                ],
            ),
        ],
        true,
    );
    let gaussian = request_of(
        vec![
            linear("X", 1.0, 2.0, &[]),
            linear("M", 0.5, 1.0, &[("X", 2.0)]),
            linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
        ],
        false,
    );
    let native = TransportedInputPolicy::NativeTargetOnly;
    let finite_study = StudyBuilder::mechanism_composition(finite, &ctx).unwrap();
    let gaussian_study = StudyBuilder::mechanism_composition(gaussian, &ctx).unwrap();
    let levels = vec![("0".to_owned(), 0.0), ("1".to_owned(), 1.0)];
    let finite_actions: Vec<_> = ["0", "1"]
        .into_iter()
        .map(|arm| ComposedActionQuery {
            action_id: format!("x{arm}"),
            coordinate: y_under(arm, "outcome"),
            query: CompositionQueryWire::FiniteInterventionDistribution {
                interventions: vec![("X".into(), arm.to_owned())],
                outcome: "Y".into(),
            },
            level_values: levels.clone(),
        })
        .collect();
    let gaussian_actions: Vec<_> = ["0", "1", "2"]
        .into_iter()
        .map(|arm| ComposedActionQuery {
            action_id: format!("x{arm}"),
            coordinate: y_under(arm, "mean"),
            query: CompositionQueryWire::GaussianInterventionLaw {
                interventions: vec![("X".into(), arm.parse().unwrap())],
                outcome: "Y".into(),
            },
            level_values: vec![],
        })
        .collect();
    let finite_source =
        finite_study.inverse_forward_source(&finite_actions, None, native, &ctx).unwrap();
    let gaussian_source =
        gaussian_study.inverse_forward_source(&gaussian_actions, None, native, &ctx).unwrap();
    let finite_result =
        evaluate(&query(&["0", "1"], "outcome", 0.5), &finite_source, InverseDemand::default())
            .unwrap();
    let gaussian_result =
        evaluate(&query(&["0", "1", "2"], "mean", 5.0), &gaussian_source, InverseDemand::default())
            .unwrap();
    for (result, want) in
        [(&finite_result, &[0.18, 0.72][..]), (&gaussian_result, &[0.5, 7.0, 13.5])]
    {
        let got = values_of(result);
        assert_eq!(got.len(), want.len());
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
        assert_eq!(result.result.selected.as_deref(), Some("x1"));
    }
    assert_eq!(finite_result.result.feasible_actions, ["x1"]);
    assert_eq!(gaussian_result.result.feasible_actions, ["x1", "x2"]);
}
