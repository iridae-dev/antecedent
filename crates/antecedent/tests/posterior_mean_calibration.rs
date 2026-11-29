//! Point records for the posterior means whose fixtures already pin a value.
//!
//! Each row calls the published function on the fixture from
//! `posterior_mean_linear.rs` and scores every returned component against that
//! pin. The tolerance is the one that test already uses. No interval is published.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
    StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::evaluate_functional;
use antecedent_design::inverse_query::{
    Comparison, ForwardClaim, ForwardEvidence, GridScope, InverseConstraint, InverseQuery,
    SelectionRule, evaluate_inverse_query,
};
use antecedent_estimate::categorical_treatment::{
    CategoricalTreatmentInput, CategoricalTreatmentSpec, LevelScale,
};
use antecedent_estimate::mechanism_discrepancy::{
    MechanismMeasurement, ParentSpec, PopulationSample, summarize_population,
};
use antecedent_estimate::posterior_mean::{
    DirichletNamespace, LocalQuadraticNamespace, PosteriorRequest, ScalarNamespace, ScoreNamespace,
    categorical_treatment_posterior, covariance_entry_posterior, dirichlet_posterior_mean,
    dirichlet_supported_mean, known_variance_posterior, latent_class_effect_posterior,
    learned_continuous_score_posterior, local_quadratic_posterior, mechanism_coefficient_posterior,
    mediation_coefficient_posterior, normal_mean_posterior, score_contrast_posterior,
    smoothed_dose_score_posterior, vector_treatment_posterior,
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
use antecedent_validate::msm_sensitivity::{MsmOutcomeLaw, MsmStratum, msm_dirichlet_posterior};
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const WIDE_PRIOR: f64 = 1_000.0;

fn score_components(
    label: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    returned: &[f64],
    truth: &[f64],
    tolerance: f64,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test: "posterior_mean_matches_the_fixture", dgp, interval: "none" },
        LEVEL,
    )
    .labelled(label)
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
        unit: None,
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let matched = returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, want)| (got - want).abs() <= tolerance);
    let digest: Vec<f64> = returned.to_vec();
    for _ in map_replicates(n_sim(), |_| ()) {
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&digest, matched);
    }
    tally.assert_performance("every_component_within_the_fixture_tolerance");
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
    local_quadratic_posterior(&dose, &outcome, at, bandwidth, wide(), namespace).unwrap()
}

#[doc = "antecedent-calibration-group 1981 grid"]
#[doc = "antecedent-calibration-assay capability:estimate.vector_treatment.bayesian estimate.vector_treatment.bayesian.point.1 cov.vector_coefficient.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.vector"]
#[doc = "antecedent-calibration-assay capability:estimate.categorical_treatment.bayesian estimate.categorical_treatment.bayesian.point.1 cov.categorical_coefficient.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.categorical"]
#[doc = "antecedent-calibration-assay capability:estimate.quadratic_dose.bayesian estimate.quadratic_dose.bayesian.point.1 cov.local_quadratic.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.quadratic_dose"]
#[doc = "antecedent-calibration-assay capability:estimate.dose_grid_functional.bayesian estimate.dose_grid_functional.bayesian.point.1 cov.dose_grid.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.dose_grid"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn posterior_mean_matches_the_fixture() {
    let joint = vector_treatment_posterior(
        &VectorTreatmentInput {
            outcome: vec![3.0, 2.0, 5.0, 1.0, 0.0, 4.0].into(),
            row_snapshot: "snap".into(),
            adjustment: vec![],
            treatments: vec![
                treatment("t1", &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
                treatment("t2", &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
            ],
        },
        wide(),
    )
    .unwrap();
    score_components(
        "vector",
        "estimate.vector_treatment.bayesian.point.1",
        "six_row_joint_regression_wide_prior",
        "VectorCoefficient",
        6,
        &joint,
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
    let categorical = categorical_treatment_posterior(
        &CategoricalTreatmentInput {
            outcome: rows.iter().map(|row| row.1).collect(),
            row_snapshot: "snap".into(),
            adjustment: vec![],
            levels: rows.iter().map(|row| row.0.to_string()).collect(),
        },
        &CategoricalTreatmentSpec {
            declared_levels: ["a", "b", "c"].into_iter().map(str::to_string).collect(),
            scale: LevelScale::Unordered,
            reference: "a".into(),
            min_level_rows: 2,
            pairwise: vec![],
            monotonicity: None,
            covariance: VectorCovariance::ModelBased,
        },
        wide(),
    )
    .unwrap();
    score_components(
        "categorical",
        "estimate.categorical_treatment.bayesian.point.1",
        "three_group_hand_anchor_wide_prior",
        "CategoricalCoefficient",
        9,
        &categorical,
        &[3.0, 7.0],
        1e-3,
    );

    let (level, derivative) = line(10.0, 3.0, LocalQuadraticNamespace::QuadraticDose);
    score_components(
        "quadratic_dose",
        "estimate.quadratic_dose.bayesian.point.1",
        "line_y_equals_1_plus_2d_at_10",
        "LocalQuadratic",
        24,
        &[level, derivative],
        &[21.0, 2.0],
        0.05,
    );

    let (level, derivative) = line(8.0, 2.5, LocalQuadraticNamespace::DoseGrid);
    score_components(
        "dose_grid",
        "estimate.dose_grid_functional.bayesian.point.1",
        "line_y_equals_1_plus_2d_at_8",
        "DoseGrid",
        24,
        &[level, derivative],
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

fn selected_actions(weights: &[f64]) -> Vec<f64> {
    let evidence = ForwardEvidence {
        point: Some(ForwardClaim::Law(Box::new(decision_law(weights)))),
        ..ForwardEvidence::default()
    };
    let query = InverseQuery {
        contract: decision_contract(),
        grid_order: vec!["Y".into(), "ref".into()],
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![InverseConstraint::TargetMean {
            target: 1.0,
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
        .filter(|action| action.point.is_some())
        .map(|action| match action.id.as_str() {
            "Y" => 1.0,
            "ref" => 2.0,
            _ => 0.0,
        })
        .collect()
}

fn tiny_dirichlet(namespace: DirichletNamespace) -> Vec<f64> {
    dirichlet_posterior_mean(
        &[1.0, 3.0],
        PosteriorRequest::IndependentNormal { scale: 1e-8 },
        namespace,
    )
    .unwrap()
}

#[doc = "antecedent-calibration-group 1982 grid"]
#[doc = "antecedent-calibration-assay capability:decision.functionals.bayesian decision.functionals.bayesian.point.1 cov.decision_functional.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.functionals"]
#[doc = "antecedent-calibration-assay capability:decision.functional_inverse.bayesian decision.functional_inverse.bayesian.point.1 cov.functional_inverse.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.functional_inverse"]
#[doc = "antecedent-calibration-assay capability:decision.finite_action_inverse.bayesian decision.finite_action_inverse.bayesian.point.1 cov.finite_action_inverse.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.finite_action"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn decision_posterior_matches_the_fixture() {
    let weights = &[1.0, 3.0];
    let raw_actions = selected_actions(weights);
    let functional = tiny_dirichlet(DirichletNamespace::Decision);
    score_components(
        "functionals",
        "decision.functionals.bayesian.point.1",
        "weights_1_3_tiny_dirichlet",
        "DecisionFunctional",
        2,
        &[decision_expectation(&functional)],
        &[1.5],
        1e-6,
    );
    let inverse = tiny_dirichlet(DirichletNamespace::FunctionalInverse);
    score_components(
        "functional_inverse",
        "decision.functional_inverse.bayesian.point.1",
        "weights_1_3_tiny_dirichlet",
        "FunctionalInverse",
        2,
        &selected_actions(&inverse),
        &raw_actions,
        0.0,
    );
    let finite = tiny_dirichlet(DirichletNamespace::FiniteActionInverse);
    score_components(
        "finite_action",
        "decision.finite_action_inverse.bayesian.point.1",
        "weights_1_3_tiny_dirichlet",
        "FiniteActionInverse",
        2,
        &selected_actions(&finite),
        &raw_actions,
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

#[doc = "antecedent-calibration-group 1983 grid"]
#[doc = "antecedent-calibration-assay capability:temporal.new_period_refresh.bayesian temporal.new_period_refresh.bayesian.point.1 cov.refresh_mean.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.refresh"]
#[doc = "antecedent-calibration-assay capability:temporal.effect_constancy.bayesian temporal.effect_constancy.bayesian.point.1 cov.constancy_contrast.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.constancy"]
#[doc = "antecedent-calibration-assay capability:sensitivity.marginal_structural_model.bayesian sensitivity.marginal_structural_model.bayesian.point.1 cov.msm_ate.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.msm"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn scalar_posterior_matches_the_fixture() {
    let refreshed =
        normal_mean_posterior(&[3.0, 5.0, 10.0], wide_prior(), ScalarNamespace::Refresh).unwrap();
    score_components(
        "refresh",
        "temporal.new_period_refresh.bayesian.point.1",
        "new_period_outcomes_3_5_10",
        "RefreshMean",
        3,
        &[refreshed],
        &[6.0],
        1e-6,
    );
    let contrast =
        known_variance_posterior(-1.0, 0.5, wide_prior(), ScalarNamespace::Constancy).unwrap();
    score_components(
        "constancy",
        "temporal.effect_constancy.bayesian.point.1",
        "partitions_1_and_2_se_0_5",
        "ConstancyContrast",
        2,
        &[contrast],
        &[-1.0],
        1e-6,
    );
    let ate = msm_dirichlet_posterior(
        &[msm_stratum(0.5, 0.5, 0.8, 0.4), msm_stratum(0.5, 0.25, 0.5, 0.3)],
        tiny_prior(),
    )
    .unwrap();
    score_components(
        "msm",
        "sensitivity.marginal_structural_model.bayesian.point.1",
        "two_stratum_binary_outcome",
        "MsmAte",
        2,
        &[ate],
        &[0.3],
        1e-5,
    );
}

fn shrunk_score_contrast(namespace: ScoreNamespace) -> f64 {
    let control = [0.0, 1.0, 0.5];
    let treated = [1.0, 2.0, 2.5];
    score_contrast_posterior(
        &control,
        &treated,
        PosteriorRequest::IndependentNormal { scale: 1.0 },
        namespace,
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

#[doc = "antecedent-calibration-group 1984 grid"]
#[doc = "antecedent-calibration-assay capability:sensitivity.mechanism_discrepancy.bayesian sensitivity.mechanism_discrepancy.bayesian.point.1 cov.mechanism_coefficient.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.mechanism"]
#[doc = "antecedent-calibration-assay capability:estimate.penalized_propensity_aipw.bayesian estimate.penalized_propensity_aipw.bayesian.point.1 cov.penalized_score.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.penalized"]
#[doc = "antecedent-calibration-assay capability:estimate.clustered_dml_aipw.bayesian estimate.clustered_dml_aipw.bayesian.point.1 cov.clustered_score.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.clustered"]
#[doc = "antecedent-calibration-assay capability:estimate.batch_retarget_covariance.bayesian estimate.batch_retarget_covariance.bayesian.point.1 cov.batch_retarget_score.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.batch_retarget"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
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
    let coefficients = mechanism_coefficient_posterior(&summary, wide_prior()).unwrap();
    score_components(
        "mechanism",
        "sensitivity.mechanism_discrepancy.bayesian.point.1",
        "one_parent_ols_y_1_3_2_4",
        "MechanismCoefficient",
        4,
        &coefficients,
        &[1.3, 0.8],
        1e-9,
    );

    let want = hand_shrunk_contrast();
    for (label, product, query, namespace) in [
        (
            "penalized",
            "estimate.penalized_propensity_aipw.bayesian.point.1",
            "PenalizedScore",
            ScoreNamespace::Penalized,
        ),
        (
            "clustered",
            "estimate.clustered_dml_aipw.bayesian.point.1",
            "ClusteredScore",
            ScoreNamespace::Clustered,
        ),
        (
            "batch_retarget",
            "estimate.batch_retarget_covariance.bayesian.point.1",
            "BatchRetargetScore",
            ScoreNamespace::BatchRetarget,
        ),
    ] {
        score_components(
            label,
            product,
            "scores_0_1_0_5_against_1_2_2_5",
            query,
            3,
            &[shrunk_score_contrast(namespace)],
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

#[doc = "antecedent-calibration-group 1985 grid"]
#[doc = "antecedent-calibration-assay capability:transport.learned_continuous_trial.bayesian transport.learned_continuous_trial.bayesian.point.1 cov.learned_continuous.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.learned_continuous"]
#[doc = "antecedent-calibration-assay capability:transport.smoothed_dose_response.bayesian transport.smoothed_dose_response.bayesian.point.1 cov.smoothed_dose.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.smoothed_dose"]
#[doc = "antecedent-calibration-assay capability:estimate.latent_class_effects.bayesian estimate.latent_class_effects.bayesian.point.1 cov.latent_class.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.latent_class"]
#[doc = "antecedent-calibration-assay capability:transport.admg_conditional.bayesian transport.admg_conditional.bayesian.point.1 cov.admg_conditional.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.admg"]
#[doc = "antecedent-calibration-assay capability:transport.multi_source_limited_experiment.bayesian transport.multi_source_limited_experiment.bayesian.point.1 cov.multi_source.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.multi_source"]
#[doc = "antecedent-calibration-assay capability:transport.two_step_temporal.bayesian transport.two_step_temporal.bayesian.point.1 cov.two_step.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.two_step"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn transport_posterior_matches_the_fixture() {
    let scale = PosteriorRequest::IndependentNormal { scale: 1.0 };
    let want = hand_two_score_mean();
    let learned = learned_continuous_score_posterior(&[1.0, 3.0], scale).unwrap();
    score_components(
        "learned_continuous",
        "transport.learned_continuous_trial.bayesian.point.1",
        "scores_1_and_3",
        "LearnedContinuous",
        2,
        &[learned],
        &[want],
        1e-12,
    );
    let smoothed = smoothed_dose_score_posterior(&[vec![1.0, 3.0]], scale).unwrap();
    score_components(
        "smoothed_dose",
        "transport.smoothed_dose_response.bayesian.point.1",
        "scores_1_and_3",
        "SmoothedDose",
        2,
        &smoothed,
        &[want],
        1e-12,
    );

    let penalty = 0.9;
    let det = 4.0 * (14.0 + penalty) - 36.0;
    let slope = (-6.0 * 10.0 + 4.0 * 19.0) / det;
    let effects = latent_class_effect_posterior(
        &[DesignSummary {
            n_rows: 4,
            first_treatment: 1,
            gram: vec![4.0, 6.0, 6.0, 14.0],
            xty: vec![10.0, 19.0],
            rss: 1.8,
        }],
        scale,
    )
    .unwrap();
    score_components(
        "latent_class",
        "estimate.latent_class_effects.bayesian.point.1",
        "one_class_normal_equations",
        "LatentClass",
        4,
        &effects,
        &[slope],
        1e-9,
    );

    let pair = hand_dirichlet_pair();
    for (label, product, query, namespace) in [
        (
            "admg",
            "transport.admg_conditional.bayesian.point.1",
            "AdmgConditional",
            DirichletNamespace::AdmgConditional,
        ),
        (
            "multi_source",
            "transport.multi_source_limited_experiment.bayesian.point.1",
            "MultiSource",
            DirichletNamespace::MultiSource,
        ),
        (
            "two_step",
            "transport.two_step_temporal.bayesian.point.1",
            "TwoStep",
            DirichletNamespace::TwoStepTemporal,
        ),
    ] {
        let mean = dirichlet_supported_mean(&[1.0, 3.0], scale, namespace).unwrap();
        score_components(label, product, "weights_1_and_3", query, 2, &mean, &pair, 1e-12);
    }
}

fn ridge_pair() -> [f64; 2] {
    let penalty = 0.9;
    let det = 4.0 * (14.0 + penalty) - 36.0;
    let beta0 = ((14.0 + penalty) * 10.0 - 6.0 * 19.0) / det;
    let beta1 = (-6.0 * 10.0 + 4.0 * 19.0) / det;
    [beta0, beta1]
}

#[doc = "antecedent-calibration-group 1986 grid"]
#[doc = "antecedent-calibration-assay capability:estimate.nonlinear_mediation.bayesian estimate.nonlinear_mediation.bayesian.point.1 cov.mediation_coefficient.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.mediation"]
#[doc = "antecedent-calibration-assay capability:transport.shared_scenario_covariance.bayesian transport.shared_scenario_covariance.bayesian.point.1 cov.scenario_covariance.not_applicable.frequentist.none.l95.posterior_mean_matches_the_fixture.v2_validation_not_applicable.covariance"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn equation_posterior_matches_the_fixture() {
    let design = DesignSummary {
        n_rows: 4,
        first_treatment: 1,
        gram: vec![4.0, 6.0, 6.0, 14.0],
        xty: vec![10.0, 19.0],
        rss: 1.8,
    };
    let (mediator, outcome) = mediation_coefficient_posterior(
        &design,
        &design,
        PosteriorRequest::IndependentNormal { scale: 1.0 },
    )
    .unwrap();
    let beta = ridge_pair();
    let mut returned = mediator;
    returned.extend(outcome);
    score_components(
        "mediation",
        "estimate.nonlinear_mediation.bayesian.point.1",
        "shared_normal_equations",
        "MediationCoefficient",
        4,
        &returned,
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
    let posterior = covariance_entry_posterior(
        &covariance,
        &variance,
        PosteriorRequest::IndependentNormal { scale: 1.0 },
    )
    .unwrap();
    let want = vec![weight * moment; posterior.len()];
    score_components(
        "covariance",
        "transport.shared_scenario_covariance.bayesian.point.1",
        "paired_replicates_0_1_3",
        "ScenarioCovariance",
        3,
        &posterior,
        &want,
        1e-12,
    );
}
