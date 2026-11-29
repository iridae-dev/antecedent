//! Point records for the posterior means whose fixtures already pin a value.
//!
//! Each row calls the published function on the fixture from
//! `posterior_mean_linear.rs` and scores every returned component against that
//! pin. The tolerance is the one that test already uses. No interval is published.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_estimate::categorical_treatment::{
    CategoricalTreatmentInput, CategoricalTreatmentSpec, LevelScale,
};
use antecedent_estimate::posterior_mean::{
    LocalQuadraticNamespace, PosteriorRequest, categorical_treatment_posterior,
    local_quadratic_posterior, vector_treatment_posterior,
};
use antecedent_estimate::vector_treatment::{
    TreatmentColumn, VectorCovariance, VectorTreatmentInput,
};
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
