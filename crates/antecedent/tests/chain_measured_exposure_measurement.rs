//! Coverage of the Rubin-pooled interval of a measured exposure, through the imputation and
//! pooling routes.
//!
//! Each replicate plants `rows` units of the shared-misclassification scenario: a covariate `z`,
//! an exposure `x` caused by it, an outcome `y = 1 + 2 x + 0.5 z + e` and the exposure recorded
//! with sensitivity 0.85 and specificity 0.9, declared as such. The facade imputes 16 completed
//! exposure columns (`MeasuredExposureImputation`), the ordinary frequentist average-effect
//! study runs on every completed table and the effects are pooled by Rubin's rules
//! (`MeasuredExposurePooling`). The planted effect 2 must lie inside the pooled `t` interval at
//! the reported level in the stated share of replicates. The imputation unit is scored by the
//! interval the pooled completed tables give, the pooling unit by the interval itself; both are
//! measured on their own independent replicate streams.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::StudyBuilder;
use antecedent_core::ExecutionContext;
use common::measured_exposure_dgp::{Scenario, analyse, plant, request};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, grid_seed,
    map_replicates, n_sim,
};

const DRAWS: usize = 16;
const ROWS: usize = 600;

/// One replicate: `(truth, lower, upper)` of the pooled interval on an independent planted table.
fn pooled_interval(seed: u64, rows: usize) -> (f64, f64, f64) {
    let seed = grid_seed(seed);
    let planted = plant(Scenario::Shared, rows, seed);
    let ctx = ExecutionContext::for_tests(seed ^ 0x4D45_0001);
    let study = StudyBuilder::measured_exposure(
        &planted.declaration,
        planted.columns.clone(),
        request(DRAWS, seed ^ 0xA5),
        &ctx,
    )
    .unwrap();
    let estimate = study.estimate(|table| analyse(&planted, table, &ctx)).unwrap();
    let (lower, upper) = estimate.effect.interval(REPORTED_LEVEL);
    (planted.truth, lower, upper)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
fn measure(unit: &'static str, test: &'static str, product: &'static str, base: u64) {
    let rows = grid_n(ROWS);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "shared_misclassified_exposure", interval: "student_analytic" },
        REPORTED_LEVEL,
    )
    .measures("capability", unit)
    .for_product(product);
    for (truth, lower, upper) in map_replicates(n_sim(), |rep| pooled_interval(base + rep, rows)) {
        tally.bind_validation(
            &Construction {
                query: "AverageEffect".into(),
                graph_class: "Dag".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Frequentist".into(),
                estimator: String::new(),
                interval_method: "student_analytic".into(),
                se_kind: String::new(),
                dependence: "iid".into(),
                posterior: String::new(),
                functional: String::new(),
                identification: "point".into(),
                reported_level: REPORTED_LEVEL,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: rows as u64,
                replicates_ok: None,
                posterior_draws: Some(DRAWS as u32),
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some((lower, upper)), truth);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2541 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.measured_exposure_imputation measurement.measured_exposure_imputation.pooled_interval cov.average_effect.dag.frequentist.student_analytic.l95.measured_exposure_imputation_pooled_interval_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measured_exposure_imputation_pooled_interval_l95() {
    antecedent::evidence_unit!("capability", "propagation_chain.measured_exposure_imputation");
    measure(
        "propagation_chain.measured_exposure_imputation",
        "measured_exposure_imputation_pooled_interval_l95",
        "measurement.measured_exposure_imputation.pooled_interval",
        0x4D49_0000,
    );
}

#[doc = "antecedent-measurement-group 2542 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.measured_exposure_pooling measurement.measured_exposure_pooling.interval cov.average_effect.dag.frequentist.student_analytic.l95.measured_exposure_pooling_interval_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measured_exposure_pooling_interval_l95() {
    antecedent::evidence_unit!("capability", "propagation_chain.measured_exposure_pooling");
    measure(
        "propagation_chain.measured_exposure_pooling",
        "measured_exposure_pooling_interval_l95",
        "measurement.measured_exposure_pooling.interval",
        0x4D50_0000,
    );
}
