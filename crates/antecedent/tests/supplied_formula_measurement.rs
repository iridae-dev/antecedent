//! Three source-fixed formulas, each from its own publisher.
//!
//! A risk ratio 3.9 has E-value `3.9 + sqrt(3.9 * 2.9)`. Six positive matched pairs
//! bound the sign test by `(Γ / (1 + Γ))^6`. A saturated logistic on four treated
//! rows with three events is the proportion `3/4`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::analysis::supplied_sensitivity_programs::{
    MatchedDesign, MatchedSensitivityOutcome, SuppliedEValueOutcome, SuppliedEstimate,
    compile_matched_design_sensitivity, compile_supplied_estimate_evalue,
};
use antecedent::{DenseNodeId, StudyBuilder};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, RegimeBinding, RegimeId, RegimeKind, SamplingDesign,
    TargetSampling, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_estimate::{
    EmpiricalTableEstimator, EmpiricalTableOptions, LearnerSpec, LogisticSpec, RegimeSample,
    StatisticalTransportInput,
};
use antecedent_expr::{Assignment, ExactEvaluationLimits};
use antecedent_graph::{Admg, SelectionDiagram};
use antecedent_identify::{ClassicalTransportQuery, SidLimits, identify_classical_transport};
use antecedent_validate::target_native::{RefutationTarget, TargetFamily, TargetQuadrant};
use antecedent_validate::{EffectInterval, EffectScale};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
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
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn target() -> RefutationTarget {
    RefutationTarget::new(
        TargetFamily::ScalarAverageEffect,
        TargetQuadrant::STATIC_FREQUENTIST,
        ["effect"],
        [7_u8; 32],
    )
    .unwrap()
}

#[doc = "antecedent-measurement-group 2123 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.supplied_estimate_e_value sensitivity.supplied_estimate_evalue.values.1 cov.e_value.not_applicable.frequentist.none.l95.evalue_matches_the_vanderweele_ding_form.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn evalue_matches_the_vanderweele_ding_form() {
    let ctx = ExecutionContext::for_tests(0);
    let SuppliedEValueOutcome::Scalar { bounds, .. } = compile_supplied_estimate_evalue(
        SuppliedEstimate::Scalar {
            target: target(),
            interval: EffectInterval::Ratio { estimate: 3.9, lower: Some(1.8), upper: Some(8.7) },
            scale: EffectScale::RiskRatio,
        },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap() else {
        panic!("a scalar E-value");
    };
    let point = 3.9 + (3.9_f64 * 2.9).sqrt();
    let limit = 1.8 + (1.8_f64 * 0.8).sqrt();
    let got = [bounds.point, bounds.limit.unwrap()];
    assert!((got[0] - point).abs() < 1e-12 && (got[1] - limit).abs() < 1e-12, "{got:?}");
    score(
        "propagation_chain.supplied_estimate_e_value",
        "evalue_matches_the_vanderweele_ding_form",
        "sensitivity.supplied_estimate_evalue.values.1",
        "EValue",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2124 once"]
#[doc = "antecedent-measurement-assay capability:design_based.matched_design_sensitivity sensitivity.matched_hidden_bias.values.1 cov.matched_pairs.not_applicable.frequentist.none.l95.positive_pairs_match_the_gamma_power.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn positive_pairs_match_the_gamma_power() {
    let ctx = ExecutionContext::for_tests(0);
    let MatchedSensitivityOutcome::Pairs { analysis, .. } = compile_matched_design_sensitivity(
        MatchedDesign::Pairs {
            target: target(),
            differences: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            gammas: vec![1.0, 2.0],
            alpha: 0.05,
        },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap() else {
        panic!("a matched-pair bound");
    };
    let got = [analysis.grid[0].1, analysis.grid[1].1];
    let want = [0.5_f64.powi(6), (2.0_f64 / 3.0).powi(6)];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12), "{got:?}");
    score(
        "design_based.matched_design_sensitivity",
        "positive_pairs_match_the_gamma_power",
        "sensitivity.matched_hidden_bias.values.1",
        "MatchedPairs",
        &got,
    );
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn binary_env(identity: &str) -> Environment {
    Environment::try_new(
        identity,
        [0, 1]
            .into_iter()
            .map(|i| VariableCoordinate {
                variable: v(i),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>(),
        [v(1)],
    )
    .unwrap()
}

fn observational_xy()
-> (SelectionDiagram, antecedent_identify::BoundTransportFunctional, Assignment) {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, [v(1)]).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(1);
    let antecedent_identify::ClassicalTransportResult::Identified(proof) =
        identify_classical_transport(&diagram, &query, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("identified");
    };
    let catalog = EvidenceCatalog::try_new(
        [binary_env("target")],
        [EvidenceRegime::try_new(
            RegimeId::from_raw(0),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [v(0), v(1)],
            "target",
            DistributionAvailability::Joint,
        )
        .unwrap()],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from("obs"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        Some(TargetSampling::RepresentativeSample),
    )
    .unwrap();
    (
        diagram,
        proof.bind_catalog(&catalog).unwrap(),
        Assignment::from_pairs([(v(0), Value::Int64(1))]),
    )
}

#[doc = "antecedent-measurement-group 2125 once"]
#[doc = "antecedent-measurement-assay capability:structural.statistical_learned_categorical transport.statistical_learned_categorical.point.1 cov.learned_categorical.not_applicable.frequentist.none.l95.learned_categorical_matches_the_group_proportion.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_categorical_matches_the_group_proportion() {
    let (diagram, functional, request) = observational_xy();
    let table = RegimeSample {
        population: Arc::from("target"),
        regime: RegimeId::from_raw(0),
        snapshot_identity: Arc::from("obs"),
        interventions: Arc::from([]),
        columns: BTreeMap::from([
            (v(0), vec![Some(0.0); 4].into_iter().chain(vec![Some(1.0); 4]).collect()),
            (v(1), [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0].into_iter().map(Some).collect()),
        ]),
    };
    let ctx = ExecutionContext::for_tests(7);
    let reported = StudyBuilder::statistical_transport(
        diagram,
        functional,
        StatisticalTransportInput { supplied: vec![], samples: vec![table] },
        request,
        ExactEvaluationLimits::default(),
        EmpiricalTableOptions {
            estimator: EmpiricalTableEstimator::Learned(LearnerSpec::Logistic(LogisticSpec {
                ridge_lambda: 0.0,
            })),
            bootstrap_replicates: 0,
            ..EmpiricalTableOptions::default()
        },
        &ctx,
    )
    .unwrap()
    .estimate_retained(&ctx)
    .unwrap()
    .distribution()
    .mean(v(1))
    .unwrap();
    assert!((reported - 0.75).abs() < 1e-6, "{reported}");
    score(
        "structural.statistical_learned_categorical",
        "learned_categorical_matches_the_group_proportion",
        "transport.statistical_learned_categorical.point.1",
        "LearnedCategorical",
        &[reported],
    );
}
