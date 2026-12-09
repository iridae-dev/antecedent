//! Engineering tests of the surface `multilevel_interval_measurement.rs` covers. `multilevel_interval_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::needless_range_loop,
    reason = "the interval is compared with its own arithmetic; the fixture indexes columns"
)]

mod common;

#[allow(deprecated)]
use antecedent::analysis::multi_level_treatment::multi_level_treatment_calibration;
use antecedent::analysis::multi_level_treatment::{
    AdjustmentColumn, MULTI_LEVEL_INTERVAL_NOT_MEASURED, MultiLevelSpecWire, MultiLevelTargetWire,
    MultiLevelTreatment, MultiLevelTreatmentRequest, multi_level_interval_basis,
};
use antecedent::result::REPORTED_SE_INTERVAL_LEVEL;
use antecedent_core::{ExecutionContext, StreamDomain};
use antecedent_kernels::standard_normal;
use common::measurement::{Construction, REPORTED_LEVEL};

const INTERVAL: &str = "analytic_se";
const LEVELS: [f64; 3] = [0.0, 1.0, 2.0];
const LEVEL_EFFECTS: [f64; 3] = [0.0, 0.4, 0.9];
/// Multinomial-logit intercept and slope of levels 1 and 2 against level 0.
const LOGIT: [(f64, f64); 2] = [(0.3, 0.6), (-0.2, -0.5)];
const OUTCOME_SLOPE: f64 = 0.6;
const FOLDS: usize = 5;
const BASE_SEED: u64 = 9_224_800;

/// One simulated dataset of `n` rows: the treatment level, the outcome and the covariate.
fn simulate(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x31);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        let weights =
            [1.0, (LOGIT[0].0 + LOGIT[0].1 * zi).exp(), (LOGIT[1].0 + LOGIT[1].1 * zi).exp()];
        let u = rng.next_f64() * weights.iter().sum::<f64>();
        let level = if u < weights[0] {
            0
        } else if u < weights[0] + weights[1] {
            1
        } else {
            2
        };
        z[i] = zi;
        t[i] = LEVELS[level];
        y[i] = LEVEL_EFFECTS[level] + OUTCOME_SLOPE * zi + 0.5 * standard_normal(&mut rng);
    }
    (t, y, z)
}

fn construction() -> Construction {
    Construction {
        query: "MultiLevelContrast".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "propensity.generalized_aipw".into(),
        interval_method: INTERVAL.into(),
        se_kind: "influence".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: format!(
            "multi_level.full_population.contrast;levels={};folds={FOLDS}",
            LEVELS.len()
        ),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

/// The design binds exactly the construction the route keys, at the route's reported level.
#[test]
fn the_design_construction_is_the_one_the_route_keys() {
    let basis = multi_level_interval_basis(MultiLevelTargetWire::FullPopulation, 3, FOLDS, 3000);
    let design = construction();
    let key = &basis.key;
    assert_eq!(key.query, design.query);
    assert_eq!(key.graph_class, design.graph_class);
    assert_eq!(key.structure, design.structure);
    assert_eq!(key.modality, design.modality);
    assert_eq!(key.inference, design.inference);
    assert_eq!(key.estimator, design.estimator);
    assert_eq!(key.interval_method, design.interval_method);
    assert_eq!(key.se_kind, design.se_kind);
    assert_eq!(key.dependence, design.dependence);
    assert_eq!(key.posterior, design.posterior);
    assert_eq!(key.functional, design.functional);
    assert_eq!(key.identification, design.identification);
    assert_eq!(key.level.to_bits(), REPORTED_SE_INTERVAL_LEVEL.to_bits());
    assert_eq!(design.reported_level.to_bits(), REPORTED_SE_INTERVAL_LEVEL.to_bits());
    assert_eq!(basis.scope.row_count, 3000);
}

/// The pairwise subpopulation target has no measurement design: its interval is reported and
/// annotated `not_measured`.
#[test]
fn the_pairwise_target_reports_its_interval_as_not_measured() {
    let (treatment, outcome, z) = simulate(1500, BASE_SEED);
    let report = MultiLevelTreatment::evaluate(
        &MultiLevelTreatmentRequest {
            outcome,
            treatment,
            adjustment: vec![AdjustmentColumn { name: "z".into(), values: z }],
            spec: MultiLevelSpecWire {
                target: MultiLevelTargetWire::PairwiseSubpopulation,
                active: 2.0,
                control: 0.0,
                levels: None,
                folds: None,
                seed: 1,
            },
        },
        &antecedent::prelude::ExecutionContext::production_default(1),
    )
    .expect("a pairwise fit");
    assert_eq!(report.adjustment_basis, "declared");
    assert!(report.interval.is_some());
    assert_eq!(report.interval_status, MULTI_LEVEL_INTERVAL_NOT_MEASURED);
    #[allow(deprecated)]
    let calibration = multi_level_treatment_calibration();
    assert_eq!(report.calibration, calibration);
}
