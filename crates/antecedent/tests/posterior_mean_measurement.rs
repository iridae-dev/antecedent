//! Point records for the posterior means whose fixtures already pin a value.
//!
//! Each row calls the published function on the fixture from
//! `posterior_mean_linear.rs` and scores every returned component against that
//! pin. The tolerance is the one that test already uses. No interval is published.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::posterior_point;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
    StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::evaluate_functional;
use antecedent_design::inverse_query::{
    Comparison, FeasibilityStatus, ForwardClaim, ForwardEvidence, GridScope, InverseConstraint,
    InverseQuery, SelectionRule, evaluate_inverse_query,
};
use antecedent_estimate::categorical_treatment::{
    CategoricalTreatmentInput, CategoricalTreatmentSpec, LevelScale,
};
use antecedent_estimate::mechanism_discrepancy::{
    MechanismMeasurement, ParentSpec, PopulationSample, summarize_population,
};
use antecedent_estimate::posterior_mean::{
    DirichletNamespace, LocalQuadraticNamespace, PosteriorRequest, ScalarNamespace, ScoreNamespace,
};
use antecedent_estimate::scenario_covariance::covariance_estimator_moments;
use antecedent_estimate::vector_treatment::DesignSummary;
use antecedent_estimate::vector_treatment::{
    TreatmentColumn, VectorCovariance, VectorTreatmentInput,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_validate::msm_sensitivity::{MsmOutcomeLaw, MsmStratum};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const WIDE_PRIOR: f64 = 1_000.0;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score_components(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[f64],
    tolerance: f64,
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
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
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, want)| (got - want).abs() <= tolerance);
        assert!(matched, "{label}: {returned:?} vs {truth:?} ± {tolerance}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

fn wide() -> PosteriorRequest {
    PosteriorRequest::IndependentNormal { scale: WIDE_PRIOR }
}

fn treatment(name: &str, values: &[f64]) -> TreatmentColumn<'static> {
    TreatmentColumn {
        name: name.to_owned().into(),
        values: values.to_vec().into(),
        adjustment_set: vec![],
        row_snapshot: "snap".into(),
    }
}

fn line(at: f64, bandwidth: f64, namespace: LocalQuadraticNamespace) -> (f64, f64) {
    let dose: Vec<f64> = (0..24_i32).map(f64::from).collect();
    let outcome: Vec<f64> = dose.iter().map(|d| 1.0 + 2.0 * d).collect();
    posterior_point::local_quadratic(&dose, &outcome, at, bandwidth, wide(), namespace, &ctx())
        .unwrap()
}

#[doc = "antecedent-measurement-group 1981 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_bayesian estimate.vector_treatment.bayesian.point.1 cov.vector_coefficient.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.vector"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_bayesian estimate.categorical_treatment.bayesian.point.1 cov.categorical_coefficient.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.categorical"]
#[doc = "antecedent-measurement-assay capability:design_based.quadratic_dose_bayesian estimate.quadratic_dose.bayesian.point.1 cov.local_quadratic.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.quadratic_dose"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_functional_bayesian estimate.dose_grid_functional.bayesian.point.1 cov.dose_grid.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.dose_grid"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_mean_matches_the_fixture() {
    let input = VectorTreatmentInput {
        outcome: vec![3.0, 2.0, 5.0, 1.0, 0.0, 4.0].into(),
        row_snapshot: "snap".into(),
        adjustment: vec![],
        treatments: vec![
            treatment("t1", &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
            treatment("t2", &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        ],
    };
    score_components(
        "posterior_mean_matches_the_fixture",
        "vector",
        "design_based.vector_treatment_bayesian",
        "estimate.vector_treatment.bayesian.point.1",
        "six_row_joint_regression_wide_prior",
        "VectorCoefficient",
        6,
        || posterior_point::vector_treatment(&input, wide(), &ctx()).unwrap(),
        &[2.75, 0.75],
        1e-3,
    );

    let rows = [
        ("c", 9.0),
        ("a", 1.0),
        ("b", 4.0),
        ("c", 7.0),
        ("b", 6.0),
        ("a", 3.0),
        ("c", 11.0),
        ("b", 5.0),
        ("c", 9.0),
    ];
    let categorical_input = CategoricalTreatmentInput {
        outcome: rows.iter().map(|row| row.1).collect(),
        row_snapshot: "snap".into(),
        adjustment: vec![],
        levels: rows.iter().map(|row| row.0.to_string()).collect(),
    };
    let categorical_spec = CategoricalTreatmentSpec {
        declared_levels: ["a", "b", "c"].into_iter().map(str::to_string).collect(),
        scale: LevelScale::Unordered,
        reference: "a".into(),
        min_level_rows: 2,
        pairwise: vec![],
        monotonicity: None,
        covariance: VectorCovariance::ModelBased,
    };
    score_components(
        "posterior_mean_matches_the_fixture",
        "categorical",
        "design_based.categorical_treatment_bayesian",
        "estimate.categorical_treatment.bayesian.point.1",
        "three_group_hand_anchor_wide_prior",
        "CategoricalCoefficient",
        9,
        || {
            posterior_point::categorical_treatment(
                &categorical_input,
                &categorical_spec,
                wide(),
                &ctx(),
            )
            .unwrap()
        },
        &[3.0, 7.0],
        1e-3,
    );

    score_components(
        "posterior_mean_matches_the_fixture",
        "quadratic_dose",
        "design_based.quadratic_dose_bayesian",
        "estimate.quadratic_dose.bayesian.point.1",
        "line_y_equals_1_plus_2d_at_10",
        "LocalQuadratic",
        24,
        || {
            let (level, derivative) = line(10.0, 3.0, LocalQuadraticNamespace::QuadraticDose);
            vec![level, derivative]
        },
        &[21.0, 2.0],
        0.05,
    );

    score_components(
        "posterior_mean_matches_the_fixture",
        "dose_grid",
        "design_based.dose_grid_functional_bayesian",
        "estimate.dose_grid_functional.bayesian.point.1",
        "line_y_equals_1_plus_2d_at_8",
        "DoseGrid",
        24,
        || {
            let (level, derivative) = line(8.0, 2.5, LocalQuadraticNamespace::DoseGrid);
            vec![level, derivative]
        },
        &[17.0, 2.0],
        0.05,
    );
}

fn decision_quantity(regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn decision_law(weights: &[f64]) -> DistributionArtifact {
    let columns = [decision_quantity("do(a=A)"), decision_quantity("do(a=B)")];
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [2, 2],
            weights: Some(weights.to_vec()),
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![0.0, 1.0, 2.0, 1.0],
    )
    .unwrap()
}

fn decision_contract() -> DecisionContract {
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "Y".into(),
                kind: ActionKind::Intervention,
                inputs: vec![decision_quantity("do(a=A)")],
                utility: UtilityExpr::Input(0),
            },
            DecisionAction {
                id: "ref".into(),
                kind: ActionKind::Intervention,
                inputs: vec![decision_quantity("do(a=B)")],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn decision_expectation(weights: &[f64]) -> f64 {
    evaluate_functional(
        &decision_contract(),
        "Y",
        DecisionFunctional::Expectation,
        &decision_law(weights),
    )
    .unwrap()
    .value
}

/// The point feasibility of each action in grid order, 1 when feasible and 0 otherwise.
///
/// The mean target 1.2 separates the actions: under the posterior-mean weights `(1/4, 3/4)`
/// action `Y` pays `0 / 4 + 2 * 3 / 4 = 1.5` and is feasible, while `ref` pays 1 in both draws
/// and is not.
fn feasible_actions(weights: &[f64]) -> Vec<f64> {
    let evidence = ForwardEvidence {
        point: Some(ForwardClaim::Law(Box::new(decision_law(weights)))),
        ..ForwardEvidence::default()
    };
    let query = InverseQuery {
        contract: decision_contract(),
        grid_order: vec!["Y".into(), "ref".into()],
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![InverseConstraint::TargetMean {
            target: 1.2,
            comparison: Comparison::AtLeast,
        }],
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    };
    evaluate_inverse_query(&query, &evidence)
        .unwrap()
        .actions
        .into_iter()
        .map(|action| f64::from(u8::from(action.point == Some(FeasibilityStatus::Feasible))))
        .collect()
}

fn tiny_dirichlet(namespace: DirichletNamespace) -> Vec<f64> {
    posterior_point::dirichlet_mean(
        &[1.0, 3.0],
        PosteriorRequest::IndependentNormal { scale: 1e-8 },
        namespace,
        &ctx(),
    )
    .unwrap()
}

#[doc = "antecedent-measurement-group 1982 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_functionals_bayesian decision.functionals.bayesian.point.1 cov.decision_functional.not_applicable.frequentist.none.l95.decision_posterior_matches_the_fixture.v2_validation_not_applicable.functionals"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.functional_inverse_bayesian decision.functional_inverse.bayesian.point.1 cov.functional_inverse.not_applicable.frequentist.none.l95.decision_posterior_matches_the_fixture.v2_validation_not_applicable.functional_inverse"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.finite_action_inverse_bayesian decision.finite_action_inverse.bayesian.point.1 cov.finite_action_inverse.not_applicable.frequentist.none.l95.decision_posterior_matches_the_fixture.v2_validation_not_applicable.finite_action"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn decision_posterior_matches_the_fixture() {
    // Hand feasibility of (Y, ref) under the posterior-mean weights; see `feasible_actions`.
    let hand_feasibility = [1.0, 0.0];
    score_components(
        "decision_posterior_matches_the_fixture",
        "functionals",
        "propagation_chain.decision_functionals_bayesian",
        "decision.functionals.bayesian.point.1",
        "weights_1_3_tiny_dirichlet",
        "DecisionFunctional",
        2,
        || vec![decision_expectation(&tiny_dirichlet(DirichletNamespace::Decision))],
        &[1.5],
        1e-6,
    );
    score_components(
        "decision_posterior_matches_the_fixture",
        "functional_inverse",
        "propagation_chain.functional_inverse_bayesian",
        "decision.functional_inverse.bayesian.point.1",
        "weights_1_3_tiny_dirichlet",
        "FunctionalInverse",
        2,
        || feasible_actions(&tiny_dirichlet(DirichletNamespace::FunctionalInverse)),
        &hand_feasibility,
        0.0,
    );
    score_components(
        "decision_posterior_matches_the_fixture",
        "finite_action",
        "propagation_chain.finite_action_inverse_bayesian",
        "decision.finite_action_inverse.bayesian.point.1",
        "weights_1_3_tiny_dirichlet",
        "FiniteActionInverse",
        2,
        || feasible_actions(&tiny_dirichlet(DirichletNamespace::FiniteActionInverse)),
        &hand_feasibility,
        0.0,
    );
}

fn wide_prior() -> PosteriorRequest {
    PosteriorRequest::IndependentNormal { scale: 1.0e6 }
}

fn tiny_prior() -> PosteriorRequest {
    PosteriorRequest::IndependentNormal { scale: 1.0e-8 }
}

fn msm_stratum(mass: f64, propensity: f64, treated: f64, control: f64) -> MsmStratum {
    let law =
        |rate: f64| MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0 - rate, rate] };
    MsmStratum { mass, propensity, treated: law(treated), control: law(control) }
}

#[doc = "antecedent-measurement-group 1983 grid"]
#[doc = "antecedent-measurement-assay capability:temporal.new_period_refresh_bayesian temporal.new_period_refresh.bayesian.point.1 cov.refresh_mean.not_applicable.frequentist.none.l95.scalar_posterior_matches_the_fixture.v2_validation_not_applicable.refresh"]
#[doc = "antecedent-measurement-assay capability:temporal.effect_constancy_bayesian temporal.effect_constancy.bayesian.point.1 cov.constancy_contrast.not_applicable.frequentist.none.l95.scalar_posterior_matches_the_fixture.v2_validation_not_applicable.constancy"]
#[doc = "antecedent-measurement-assay capability:design_based.marginal_structural_model_bayesian sensitivity.marginal_structural_model.bayesian.point.1 cov.msm_ate.not_applicable.frequentist.none.l95.scalar_posterior_matches_the_fixture.v2_validation_not_applicable.msm"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn scalar_posterior_matches_the_fixture() {
    let strata = [msm_stratum(0.5, 0.5, 0.8, 0.4), msm_stratum(0.5, 0.25, 0.5, 0.3)];
    score_components(
        "scalar_posterior_matches_the_fixture",
        "refresh",
        "temporal.new_period_refresh_bayesian",
        "temporal.new_period_refresh.bayesian.point.1",
        "new_period_outcomes_3_5_10",
        "RefreshMean",
        3,
        || {
            vec![
                posterior_point::normal_mean(
                    &[3.0, 5.0, 10.0],
                    wide_prior(),
                    ScalarNamespace::Refresh,
                    &ctx(),
                )
                .unwrap(),
            ]
        },
        &[6.0],
        1e-6,
    );
    score_components(
        "scalar_posterior_matches_the_fixture",
        "constancy",
        "temporal.effect_constancy_bayesian",
        "temporal.effect_constancy.bayesian.point.1",
        "partitions_1_and_2_se_0_5",
        "ConstancyContrast",
        2,
        || {
            vec![
                posterior_point::known_variance(
                    -1.0,
                    0.5,
                    wide_prior(),
                    ScalarNamespace::Constancy,
                    &ctx(),
                )
                .unwrap(),
            ]
        },
        &[-1.0],
        1e-6,
    );
    score_components(
        "scalar_posterior_matches_the_fixture",
        "msm",
        "design_based.marginal_structural_model_bayesian",
        "sensitivity.marginal_structural_model.bayesian.point.1",
        "two_stratum_binary_outcome",
        "MsmAte",
        2,
        || vec![posterior_point::marginal_structural_model(&strata, tiny_prior(), &ctx()).unwrap()],
        &[0.3],
        1e-5,
    );
}

fn shrunk_score_contrast(namespace: ScoreNamespace) -> f64 {
    let control = [0.0, 1.0, 0.5];
    let treated = [1.0, 2.0, 2.5];
    posterior_point::score_contrast(
        &control,
        &treated,
        PosteriorRequest::IndependentNormal { scale: 1.0 },
        namespace,
        &ctx(),
    )
    .unwrap()
}

fn hand_shrunk_contrast() -> f64 {
    let contrast = [1.0, 1.0, 2.0];
    let mean = 4.0 / 3.0;
    let variance = contrast.iter().map(|value| (value - mean) * (value - mean)).sum::<f64>() / 2.0;
    let weight = (3.0 / variance) / (3.0 / variance + 1.0);
    weight * mean
}

#[doc = "antecedent-measurement-group 1984 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.mechanism_discrepancy_bayesian sensitivity.mechanism_discrepancy.bayesian.point.1 cov.mechanism_coefficient.not_applicable.frequentist.none.l95.coefficient_posterior_matches_the_fixture.v2_validation_not_applicable.mechanism"]
#[doc = "antecedent-measurement-assay capability:design_based.penalized_propensity_aipw_bayesian estimate.penalized_propensity_aipw.bayesian.point.1 cov.penalized_score.not_applicable.frequentist.none.l95.coefficient_posterior_matches_the_fixture.v2_validation_not_applicable.penalized"]
#[doc = "antecedent-measurement-assay capability:design_based.clustered_dml_aipw_bayesian estimate.clustered_dml_aipw.bayesian.point.1 cov.clustered_score.not_applicable.frequentist.none.l95.coefficient_posterior_matches_the_fixture.v2_validation_not_applicable.clustered"]
#[doc = "antecedent-measurement-assay capability:design_based.batch_retarget_covariance_bayesian estimate.batch_retarget_covariance.bayesian.point.1 cov.batch_retarget_score.not_applicable.frequentist.none.l95.coefficient_posterior_matches_the_fixture.v2_validation_not_applicable.batch_retarget"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn coefficient_posterior_matches_the_fixture() {
    let source = PopulationSample {
        label: "source".into(),
        measurement: MechanismMeasurement {
            node: "V".into(),
            node_unit: "mg".into(),
            parents: vec![ParentSpec { name: "x".into(), unit: "cm".into() }],
            protocol_id: "protocol-1".into(),
        },
        outcome: vec![1.0, 3.0, 2.0, 4.0],
        parent_values: vec![vec![0.0, 1.0, 2.0, 3.0]],
        unit_ids: vec![],
    };
    let summary = summarize_population(&source).unwrap();
    score_components(
        "coefficient_posterior_matches_the_fixture",
        "mechanism",
        "design_based.mechanism_discrepancy_bayesian",
        "sensitivity.mechanism_discrepancy.bayesian.point.1",
        "one_parent_ols_y_1_3_2_4",
        "MechanismCoefficient",
        4,
        || posterior_point::mechanism_coefficients(&summary, wide_prior(), &ctx()).unwrap(),
        &[1.3, 0.8],
        1e-9,
    );

    let want = hand_shrunk_contrast();
    for (label, unit, product, query, namespace) in [
        (
            "penalized",
            "design_based.penalized_propensity_aipw_bayesian",
            "estimate.penalized_propensity_aipw.bayesian.point.1",
            "PenalizedScore",
            ScoreNamespace::Penalized,
        ),
        (
            "clustered",
            "design_based.clustered_dml_aipw_bayesian",
            "estimate.clustered_dml_aipw.bayesian.point.1",
            "ClusteredScore",
            ScoreNamespace::Clustered,
        ),
        (
            "batch_retarget",
            "design_based.batch_retarget_covariance_bayesian",
            "estimate.batch_retarget_covariance.bayesian.point.1",
            "BatchRetargetScore",
            ScoreNamespace::BatchRetarget,
        ),
    ] {
        score_components(
            "coefficient_posterior_matches_the_fixture",
            label,
            unit,
            product,
            "scores_0_1_0_5_against_1_2_2_5",
            query,
            3,
            || vec![shrunk_score_contrast(namespace)],
            &[want],
            1e-12,
        );
    }
}

fn hand_two_score_mean() -> f64 {
    let (n, sample_mean, variance) = (2.0, 2.0, 2.0);
    let weight = (n / variance) / (n / variance + 1.0);
    weight * sample_mean
}

fn hand_dirichlet_pair() -> [f64; 2] {
    [2.0 / 6.0, 4.0 / 6.0]
}

#[doc = "antecedent-measurement-group 1985 grid"]
#[doc = "antecedent-measurement-assay capability:structural.learned_continuous_trial_bayesian transport.learned_continuous_trial.bayesian.point.1 cov.learned_continuous.not_applicable.frequentist.none.l95.transport_posterior_matches_the_fixture.v2_validation_not_applicable.learned_continuous"]
#[doc = "antecedent-measurement-assay capability:structural.smoothed_dose_response_bayesian transport.smoothed_dose_response.bayesian.point.1 cov.smoothed_dose.not_applicable.frequentist.none.l95.transport_posterior_matches_the_fixture.v2_validation_not_applicable.smoothed_dose"]
#[doc = "antecedent-measurement-assay capability:design_based.latent_class_effects_bayesian estimate.latent_class_effects.bayesian.point.1 cov.latent_class.not_applicable.frequentist.none.l95.transport_posterior_matches_the_fixture.v2_validation_not_applicable.latent_class"]
#[doc = "antecedent-measurement-assay capability:structural.admg_conditional_bayesian transport.admg_conditional.bayesian.point.1 cov.admg_conditional.not_applicable.frequentist.none.l95.transport_posterior_matches_the_fixture.v2_validation_not_applicable.admg"]
#[doc = "antecedent-measurement-assay capability:structural.multi_source_limited_experiment_bayesian transport.multi_source_limited_experiment.bayesian.point.1 cov.multi_source.not_applicable.frequentist.none.l95.transport_posterior_matches_the_fixture.v2_validation_not_applicable.multi_source"]
#[doc = "antecedent-measurement-assay capability:structural.two_step_temporal_bayesian transport.two_step_temporal.bayesian.point.1 cov.two_step.not_applicable.frequentist.none.l95.transport_posterior_matches_the_fixture.v2_validation_not_applicable.two_step"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn transport_posterior_matches_the_fixture() {
    let scale = PosteriorRequest::IndependentNormal { scale: 1.0 };
    let want = hand_two_score_mean();
    score_components(
        "transport_posterior_matches_the_fixture",
        "learned_continuous",
        "structural.learned_continuous_trial_bayesian",
        "transport.learned_continuous_trial.bayesian.point.1",
        "scores_1_and_3",
        "LearnedContinuous",
        2,
        || vec![posterior_point::learned_continuous(&[1.0, 3.0], scale, &ctx()).unwrap()],
        &[want],
        1e-12,
    );
    score_components(
        "transport_posterior_matches_the_fixture",
        "smoothed_dose",
        "structural.smoothed_dose_response_bayesian",
        "transport.smoothed_dose_response.bayesian.point.1",
        "scores_1_and_3",
        "SmoothedDose",
        2,
        || posterior_point::smoothed_dose(&[vec![1.0, 3.0]], scale, &ctx()).unwrap(),
        &[want],
        1e-12,
    );

    let penalty = 0.9;
    let det = 4.0 * (14.0 + penalty) - 36.0;
    let slope = (-6.0 * 10.0 + 4.0 * 19.0) / det;
    let designs = [DesignSummary {
        n_rows: 4,
        first_treatment: 1,
        gram: vec![4.0, 6.0, 6.0, 14.0],
        xty: vec![10.0, 19.0],
        rss: 1.8,
    }];
    score_components(
        "transport_posterior_matches_the_fixture",
        "latent_class",
        "design_based.latent_class_effects_bayesian",
        "estimate.latent_class_effects.bayesian.point.1",
        "one_class_normal_equations",
        "LatentClass",
        4,
        || posterior_point::latent_class(&designs, scale, &ctx()).unwrap(),
        &[slope],
        1e-9,
    );

    let pair = hand_dirichlet_pair();
    for (label, unit, product, query, namespace) in [
        (
            "admg",
            "structural.admg_conditional_bayesian",
            "transport.admg_conditional.bayesian.point.1",
            "AdmgConditional",
            DirichletNamespace::AdmgConditional,
        ),
        (
            "multi_source",
            "structural.multi_source_limited_experiment_bayesian",
            "transport.multi_source_limited_experiment.bayesian.point.1",
            "MultiSource",
            DirichletNamespace::MultiSource,
        ),
        (
            "two_step",
            "structural.two_step_temporal_bayesian",
            "transport.two_step_temporal.bayesian.point.1",
            "TwoStep",
            DirichletNamespace::TwoStepTemporal,
        ),
    ] {
        score_components(
            "transport_posterior_matches_the_fixture",
            label,
            unit,
            product,
            "weights_1_and_3",
            query,
            2,
            || posterior_point::dirichlet_supported(&[1.0, 3.0], scale, namespace, &ctx()).unwrap(),
            &pair,
            1e-12,
        );
    }
}

fn ridge_pair() -> [f64; 2] {
    let penalty = 0.9;
    let det = 4.0 * (14.0 + penalty) - 36.0;
    let beta0 = ((14.0 + penalty) * 10.0 - 6.0 * 19.0) / det;
    let beta1 = (-6.0 * 10.0 + 4.0 * 19.0) / det;
    [beta0, beta1]
}

#[doc = "antecedent-measurement-group 1986 grid"]
#[doc = "antecedent-measurement-assay capability:structural.nonlinear_mediation_bayesian estimate.nonlinear_mediation.bayesian.point.1 cov.mediation_coefficient.not_applicable.frequentist.none.l95.equation_posterior_matches_the_fixture.v2_validation_not_applicable.mediation"]
#[doc = "antecedent-measurement-assay capability:structural.shared_scenario_covariance_bayesian transport.shared_scenario_covariance.bayesian.point.1 cov.scenario_covariance.not_applicable.frequentist.none.l95.equation_posterior_matches_the_fixture.v2_validation_not_applicable.covariance"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn equation_posterior_matches_the_fixture() {
    let design = DesignSummary {
        n_rows: 4,
        first_treatment: 1,
        gram: vec![4.0, 6.0, 6.0, 14.0],
        xty: vec![10.0, 19.0],
        rss: 1.8,
    };
    let beta = ridge_pair();
    let scale = PosteriorRequest::IndependentNormal { scale: 1.0 };
    score_components(
        "equation_posterior_matches_the_fixture",
        "mediation",
        "structural.nonlinear_mediation_bayesian",
        "estimate.nonlinear_mediation.bayesian.point.1",
        "shared_normal_equations",
        "MediationCoefficient",
        4,
        || {
            let (mediator, outcome) =
                posterior_point::mediation_coefficients(&design, &design, scale, &ctx()).unwrap();
            let mut returned = mediator;
            returned.extend(outcome);
            returned
        },
        &[beta[0], beta[1], beta[0], beta[1]],
        1e-9,
    );

    let replicates = [0.0, 0.0, 1.0, 1.0, 3.0, 3.0];
    let (covariance, variance) =
        covariance_estimator_moments(&replicates, &[1.0, 1.0, 1.0], 2, 1.0, 3).unwrap();
    let dev = [-4.0 / 3.0, -1.0 / 3.0, 5.0 / 3.0];
    let products: Vec<f64> = dev.iter().map(|d| d * d).collect();
    let moment = products.iter().sum::<f64>() / 3.0;
    let kappa =
        products.iter().map(|product| (product - moment) * (product - moment)).sum::<f64>() / 3.0;
    let sampling_variance = kappa / 3.0;
    let weight = (1.0 / sampling_variance) / (1.0 / sampling_variance + 1.0);
    let want = vec![weight * moment; covariance.len()];
    score_components(
        "equation_posterior_matches_the_fixture",
        "covariance",
        "structural.shared_scenario_covariance_bayesian",
        "transport.shared_scenario_covariance.bayesian.point.1",
        "paired_replicates_0_1_3",
        "ScenarioCovariance",
        3,
        || posterior_point::covariance_entries(&covariance, &variance, scale, &ctx()).unwrap(),
        &want,
        1e-12,
    );
}

#[doc = "antecedent-measurement-group 2019 once"]
#[doc = "antecedent-measurement-assay capability:temporal.uncertain_initial_state_bayesian temporal.uncertain_initial_state.bayesian.point.1 cov.initial_state.not_applicable.frequentist.none.l95.initial_state_posterior_matches_the_fixture.v2_validation_not_applicable.hand_sum"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn initial_state_posterior_matches_the_fixture() {
    // Responses given s0 are 0.33 and 0.46. A concentration of 1e-8 updates
    // P(s0) = (0.3, 0.7) by (p + c) / (1 + 2c). The mixture is that finite sum.
    let concentration = 1e-8;
    let total = 1.0 + 2.0 * concentration;
    let absent = (0.3 + concentration) / total;
    let present = (0.7 + concentration) / total;
    let effect = absent * 0.33 + present * 0.46;
    score_components(
        "initial_state_posterior_matches_the_fixture",
        "hand_sum",
        "temporal.uncertain_initial_state_bayesian",
        "temporal.uncertain_initial_state.bayesian.point.1",
        "target_law_0.3_0.7",
        "InitialState",
        2,
        || {
            let mean = posterior_point::dirichlet_supported(
                &[0.3, 0.7],
                PosteriorRequest::IndependentNormal { scale: concentration },
                DirichletNamespace::InitialState,
                &ctx(),
            )
            .unwrap();
            vec![mean[0] * 0.33 + mean[1] * 0.46]
        },
        &[effect],
        1e-12,
    );
}
