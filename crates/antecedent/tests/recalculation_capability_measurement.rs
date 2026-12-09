//! Known-law assays for recalculation products that publish an estimand and
//! have no source assay.
//!
//! Each test calls the product's public recalculation entry and scores the
//! fields that product declares. A fixed finite law is one exact comparison.
//! The two temporal products are repeated-sampling intervals for the enumerated
//! dynamic effect.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "finite-law algebra indexes small designs and reuses the DGP's own names"
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::recalc_adjusted::{
    AdjustedContrast, AdjustedModel, AdjustedRequest, AdjustedSession,
    execute_adjusted_with_receipt,
};
use antecedent::analysis::recalc_bayesian::{
    BayesianModel, BayesianRequest, BayesianSession, PosteriorSummarySpec,
    execute_bayesian_with_receipt,
};
use antecedent::analysis::recalc_cell::{
    CellRequest, CellSession, CellSpec, ScoreQuantity, ScoreResumeRequest, ScoreResumeSession,
    execute_cell_with_receipt, execute_resumed_retarget_in,
};
use antecedent::analysis::recalc_design::{
    DesignModel, DesignRequest, DesignRunError, DesignSession, execute_design_with_receipt,
};
use antecedent::analysis::recalc_dr::{DrEstimator, DrRequest, DrSession, execute_dr_with_receipt};
use antecedent::analysis::recalc_receipt::{
    Columns, LawValue, RecalcRequest, RecalcSession, TargetWeights, UtilitySpec,
    execute_with_receipt,
};
use antecedent::analysis::recalc_temporal::{
    TemporalFunctional, TemporalHistoryWire, TemporalRequest, TemporalSession, TemporalUnitWire,
    execute_temporal_with_receipt,
};
use antecedent::result::reported_se_interval_z;
use antecedent::{
    AverageEffectQuery, BayesianConfig, PublishedScalarUncertainty, RefuteSuite, Study,
};
use antecedent_core::{ExecutionContext, StreamDomain, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::temporal_dependent_interval::{DependentIntervalConfig, IntervalMethod};
use antecedent_estimate::vector_treatment::VectorCovariance;
use antecedent_estimate::{
    AipwAte, AnalyticSeKind, CellSaturatedAipw, DmlAte, DrLearner, GlmAdjustmentAte,
};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use antecedent_learn::{LearnerSpec, LinearSpec};
use antecedent_prob::{GaussianCoefficientPrior, PriorSet, PriorSpec};

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, grid_n, grid_seed, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-8
}

fn utility(benefit: f64, cost: f64) -> UtilitySpec {
    UtilitySpec { benefit_per_unit: benefit, cost }
}

fn on_large_stack<T: Send + 'static>(run: impl FnOnce() -> T + Send + 'static) -> T {
    antecedent::support::caller_thread()
        .stack_size(8 * 1024 * 1024)
        .spawn(run)
        .expect("bayesian stack")
        .join()
        .expect("bayesian fit")
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn exact(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    draws: Option<u32>,
    label: &'static str,
    cov: &'static str,
    tolerance: &'static str,
    check: impl Fn() -> (Vec<f64>, bool),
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
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(
        &construction,
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: draws,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    assert_eq!(tally.record_id().as_deref(), Some(cov));
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture(tolerance);
}

fn known_score_law(z: &[f64], weighted: bool) -> (f64, f64) {
    let weights: Vec<f64> =
        z.iter().map(|value| if weighted && *value > 0.0 { 3.0 } else { 1.0 }).collect();
    let total = weights.iter().sum::<f64>();
    let mean =
        z.iter().zip(&weights).map(|(z, weight)| (2.0 + 0.5 * z) * weight).sum::<f64>() / total;
    let n = z.len() as f64;
    let variance = n / (n - 1.0)
        * z.iter()
            .zip(&weights)
            .map(|(z, weight)| (weight / total * (2.0 + 0.5 * z - mean)).powi(2))
            .sum::<f64>();
    (mean, variance.sqrt())
}

fn balanced_binary(reps: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut treatment, mut outcome, mut confounder) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..reps {
        for treated in [0.0, 1.0] {
            for z in [-1.0, 1.0] {
                treatment.push(treated);
                confounder.push(z);
                outcome.push(1.0 + 0.3 * z + treated * (2.0 + 0.5 * z));
            }
        }
    }
    (treatment, outcome, confounder)
}

/// Orthogonal eight-row law `y = 1 + 2 t + 0.3 z + 0.4 e`.
/// Residual sum of squares is `8 * 0.16 = 1.28`, so `sigma² = 1.28 / 5`.
/// The treatment column has sum of squares 2, and `sigma² / 2 = 0.128`.
fn adjusted_linear() -> AdjustedRequest {
    let (mut treatment, mut confounder, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    for treated in [0.0, 1.0] {
        for z in [-1.0, 1.0] {
            for error in [-1.0, 1.0] {
                treatment.push(treated);
                confounder.push(z);
                outcome.push(1.0 + 2.0 * treated + 0.3 * z + 0.4 * error);
            }
        }
    }
    AdjustedRequest {
        columns: vec![("t".into(), treatment), ("y".into(), outcome), ("z".into(), confounder)]
            .into(),
        edges: vec![(2, 0), (2, 1), (0, 1)],
        treatments: vec![0],
        outcome: 1,
        adjustment: vec![2],
        model: AdjustedModel::Linear { covariance: VectorCovariance::ModelBased },
        contrast: AdjustedContrast::Numeric { active: vec![1.0], control: vec![0.0] },
        target: None,
        utility: utility(2.0, 0.5),
    }
}

fn design_request(
    model: DesignModel,
    columns: Vec<(String, Vec<f64>)>,
    edges: Vec<(u32, u32)>,
) -> DesignRequest {
    DesignRequest {
        columns: columns.into(),
        edges,
        treatment: 0,
        outcome: 1,
        model,
        utility: utility(2.0, 0.5),
    }
}

fn iv_request(strength: f64) -> DesignRequest {
    let (mut instrument, mut treatment, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..20 {
        for z in [0.0, 1.0] {
            for confounder in [-1.0, 1.0] {
                for error in [-1.0, 1.0] {
                    let treated = strength * z + confounder + 0.5;
                    instrument.push(z);
                    treatment.push(treated);
                    outcome.push(2.0 * treated + 0.3 * confounder + 0.4 * error);
                }
            }
        }
    }
    design_request(
        DesignModel::Iv2Sls { instrument: 2 },
        vec![("t".into(), treatment), ("y".into(), outcome), ("z".into(), instrument)],
        vec![(2, 0), (0, 1)],
    )
}

/// Intercept-only residual sum of squares against the instrument regression.
/// One excluded instrument and an intercept give `df2 = n - 2`.
fn first_stage_algebra(instrument: &[f64], treatment: &[f64]) -> (f64, f64) {
    let n = treatment.len() as f64;
    let mean_t = treatment.iter().sum::<f64>() / n;
    let mean_z = instrument.iter().sum::<f64>() / n;
    let restricted = treatment.iter().map(|value| (value - mean_t).powi(2)).sum::<f64>();
    let variance = instrument.iter().map(|value| (value - mean_z).powi(2)).sum::<f64>();
    let covariance = instrument
        .iter()
        .zip(treatment)
        .map(|(z, treated)| (z - mean_z) * (treated - mean_t))
        .sum::<f64>();
    let slope = covariance / variance;
    let intercept = mean_t - slope * mean_z;
    let full = instrument
        .iter()
        .zip(treatment)
        .map(|(z, treated)| (treated - (intercept + slope * z)).powi(2))
        .sum::<f64>();
    let statistic = ((restricted - full) / 1.0) / (full / (n - 2.0));
    (statistic, (restricted - full) / restricted)
}

fn rd_request() -> DesignRequest {
    let (mut treatment, mut running, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..20 {
        for value in [-0.5, -0.25, 0.25, 0.5] {
            for error in [-1.0, 1.0] {
                let treated = f64::from(value >= 0.0);
                treatment.push(treated);
                running.push(value);
                outcome
                    .push(1.0 + 2.5 * treated + 0.3 * value + 0.8 * treated * value + 0.4 * error);
            }
        }
    }
    design_request(
        DesignModel::Rd { running_variable: 2, cutoff: 0.0, bandwidth: 1.0 },
        vec![("t".into(), treatment), ("y".into(), outcome), ("r".into(), running)],
        vec![(2, 0), (0, 1), (2, 1)],
    )
}

fn front_door_request() -> DesignRequest {
    let (mut treatment, mut mediator, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..10 {
        for treated in [0.0, 1.0] {
            for disturbance in [-1.0, 1.0] {
                for error in [-1.0, 1.0] {
                    let mediated = 0.5 * treated + disturbance;
                    treatment.push(treated);
                    mediator.push(mediated);
                    outcome.push(3.0 * mediated + 0.4 * error);
                }
            }
        }
    }
    design_request(
        DesignModel::Frontdoor { mediator: 2 },
        vec![("t".into(), treatment), ("y".into(), outcome), ("m".into(), mediator)],
        vec![(0, 2), (2, 1)],
    )
}

fn gaussian_frame() -> (Vec<f64>, Vec<f64>) {
    let (mut treatment, mut outcome) = (Vec::new(), Vec::new());
    for _ in 0..64 {
        for action in [0.0, 1.0] {
            for noise in [-0.4, 0.4] {
                treatment.push(action);
                outcome.push(1.0 + 2.0 * action + noise);
            }
        }
    }
    (treatment, outcome)
}

/// Conjugate normal equations with the default coefficient precision `0.01`.
fn conjugate_treatment(treatment: &[f64], outcome: &[f64]) -> (f64, f64) {
    let mut precision = [[0.01, 0.0], [0.0, 0.01]];
    let mut moment = [0.0, 0.0];
    for (treated, y) in treatment.iter().zip(outcome) {
        let row = [1.0, *treated];
        for i in 0..2 {
            moment[i] += row[i] * y;
            for j in 0..2 {
                precision[i][j] += row[i] * row[j];
            }
        }
    }
    let determinant = precision[0][0] * precision[1][1] - precision[0][1] * precision[1][0];
    let mean = (precision[0][0] * moment[1] - precision[0][1] * moment[0]) / determinant;
    let variance = precision[0][0] / determinant;
    (mean, variance)
}

fn gaussian_request(draws: usize) -> BayesianRequest {
    let (treatment, outcome) = gaussian_frame();
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(2, 10.0)));
    prior.push(PriorSpec::KnownResidualVariance(1.0));
    BayesianRequest {
        columns: vec![("t".into(), treatment), ("y".into(), outcome)].into(),
        edges: vec![(0, 1)],
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(1),
        model: BayesianModel::Gaussian,
        inference: BayesianConfig::conjugate().n_draws(draws).prior(prior),
        summary: PosteriorSummarySpec::default(),
        utility: utility(1.0, 0.0),
    }
}

fn basis_frame() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut treatment, mut confounder, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..20 {
        for action in [0.0, 1.0] {
            for z in [-1.0, 0.0, 1.0] {
                for noise in [-0.2, 0.2] {
                    treatment.push(action);
                    confounder.push(z);
                    outcome.push(
                        1.0 + 2.0 * action + 0.5 * z + 0.4 * action * z + 0.3 * z * z + noise,
                    );
                }
            }
        }
    }
    (treatment, confounder, outcome)
}

fn invert(mut matrix: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut inverse = vec![vec![0.0; n]; n];
    for (i, row) in inverse.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for pivot in 0..n {
        let scale = matrix[pivot][pivot];
        assert!(scale.abs() > 1e-10, "singular basis precision");
        for column in 0..n {
            matrix[pivot][column] /= scale;
            inverse[pivot][column] /= scale;
        }
        for row in 0..n {
            if row == pivot {
                continue;
            }
            let factor = matrix[row][pivot];
            for column in 0..n {
                matrix[row][column] -= factor * matrix[pivot][column];
                inverse[row][column] -= factor * inverse[pivot][column];
            }
        }
    }
    inverse
}

/// Quadratic-basis normal equations plus the NIG(0.001, 0.001) effect variance.
fn basis_contrast(treatment: &[f64], confounder: &[f64], outcome: &[f64]) -> (f64, f64) {
    let design = treatment
        .iter()
        .zip(confounder)
        .map(|(treated, z)| [1.0, *treated, *z, treated * z, z * z])
        .collect::<Vec<_>>();
    let mut precision = vec![vec![0.0; 5]; 5];
    let mut moment = [0.0; 5];
    for (row, y) in design.iter().zip(outcome) {
        for i in 0..5 {
            moment[i] += row[i] * y;
            for j in 0..5 {
                precision[i][j] += row[i] * row[j];
            }
        }
    }
    for (i, row) in precision.iter_mut().enumerate() {
        row[i] += 0.01;
    }
    let inverse = invert(precision);
    let mean =
        (0..5).map(|i| (0..5).map(|j| inverse[i][j] * moment[j]).sum::<f64>()).collect::<Vec<_>>();
    let rss = design
        .iter()
        .zip(outcome)
        .map(|(row, y)| {
            let prediction =
                row.iter().zip(&mean).map(|(x, coefficient)| x * coefficient).sum::<f64>();
            (y - prediction).powi(2)
        })
        .sum::<f64>();
    let penalty = 0.01 * mean.iter().map(|coefficient| coefficient * coefficient).sum::<f64>();
    let variance = (0.001 + 0.5 * (rss + penalty)) / (0.001 + 120.0 - 1.0) * inverse[1][1];
    (mean[1], variance)
}

fn interaction_frame() -> (Columns, Vec<f64>) {
    const N: usize = 1200;
    let mut rng = ExecutionContext::for_tests(71).rng.stream_for(StreamDomain::Test, 0xC3);
    let (mut a, mut d, mut y, mut z) = (vec![0.0; N], vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    for i in 0..N {
        let zi = standard_normal(&mut rng);
        let propensity = 1.0 / (1.0 + (-(0.5 * zi)).exp());
        z[i] = zi;
        a[i] = f64::from(rng.next_f64() < propensity);
        d[i] = f64::from(rng.next_f64() < 0.5);
        y[i] = 1.5 * a[i] * d[i] + 0.5 * a[i] + 0.2 * zi;
    }
    let confounder = z.clone();
    (vec![("a".into(), a), ("d".into(), d), ("y".into(), y), ("z".into(), z)].into(), confounder)
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn cell_request(columns: Columns, confounder: &[f64], weighted: bool) -> CellRequest {
    let target = weighted.then(|| TargetWeights {
        weights: confounder.iter().map(|z| (0.4 * z).exp()).collect(),
        depends_on: vec![VariableId::from_raw(3)],
    });
    CellRequest {
        columns: columns.to_vec(),
        spec: CellSpec {
            edges: vec![(3, 0), (3, 1), (3, 2), (0, 2), (1, 2)],
            treatments: vec![0, 1],
            outcome: 2,
            adjustment: vec![3],
            estimator: CellSaturatedAipw::new(),
            quantity: ScoreQuantity::Interaction,
            target,
            utility: utility(2.0, 0.5),
        },
    }
}

fn constant_interaction(law: LawValue) -> bool {
    close(law.ate, 1.5) && law.std_error.abs() < 1e-6
}

fn temporal_request(n: usize, seed: u64, functional: TemporalFunctional) -> TemporalRequest {
    let mut state = seed;
    let mut uniform = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (state >> 11) as f64 / 2.0_f64.powi(53)
    };
    let mut units = Vec::with_capacity(n);
    for unit in 0..n {
        let shock = if uniform() < 0.5 { 0.1 } else { -0.1 };
        let mut histories = Vec::with_capacity(16);
        for s0 in 0..2 {
            for a1 in 0..2 {
                for l2 in 0..2 {
                    for a2 in 0..2 {
                        let probability = 0.3
                            + 0.1 * f64::from(l2)
                            + 0.1 * f64::from(s0)
                            + 0.2 * f64::from(s0 * l2)
                            + 0.05 * f64::from(a1 + a2)
                            + shock;
                        histories.push(TemporalHistoryWire::two_step(
                            3 * histories.len() as u64,
                            s0,
                            a1,
                            l2,
                            a2,
                            f64::from(uniform() < probability),
                        ));
                    }
                }
            }
        }
        units.push(TemporalUnitWire { unit_id: unit as u64, histories });
    }
    TemporalRequest {
        edges: vec![(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],
        bidirected: vec![],
        selection_targets: vec![0],
        horizon: 2,
        lag_alignment: vec![0, 1, 2, 2, 2],
        period: (0, 49),
        units,
        snapshot_id: format!("recalculation-temporal:{seed}"),
        initial_state: [0.3, 0.7],
        initial_state_id: "fixed_target_initial_law".into(),
        functional,
        benefit_per_unit: 1.0,
        cost: 0.0,
    }
}

fn cover_temporal(
    test: &'static str,
    query: &'static str,
    method: IntervalMethod,
    cov: &'static str,
) {
    let product = if method == IntervalMethod::Studentized {
        "temporal_recalculation.studentized"
    } else {
        "temporal_recalculation.paired_effect"
    };
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "binary_two_step_shared_shock", interval: method_name(method) },
        LEVEL,
    )
    .measures("capability", "propagation_chain.recalculation_temporal")
    .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "SelectionAdmg".into(),
        structure: "fixed".into(),
        modality: "temporal".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: method_name(method).into(),
        se_kind: String::new(),
        dependence: "whole_unit".into(),
        posterior: String::new(),
        functional: "effect".into(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some("capability\tpropagation_chain.recalculation_temporal".into()),
    };
    let functional = TemporalFunctional::Effect { active: vec![1, 1], control: vec![0, 0] };
    let n = grid_n(128);
    let returned = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(0x317b_0000 + rep);
        let ctx = ExecutionContext::for_tests(seed);
        let mut session = TemporalSession::new();
        execute_temporal_with_receipt(
            &mut session,
            &temporal_request(n, seed, functional.clone()),
            &ctx,
        )
        .ok()?;
        let measured = session
            .dependent_interval(&DependentIntervalConfig {
                method,
                seed: seed + 100_000,
                ..DependentIntervalConfig::default()
            })
            .ok()?;
        let scalar = measured.report().scalars.first()?;
        // The calibration slot annotates the interval from the records this test earns, so it
        // never selects the replicates that measure it.
        (scalar.name == "effect"
            && close(scalar.level, LEVEL)
            && scalar.lower <= scalar.point
            && scalar.point <= scalar.upper)
            .then_some((scalar.lower, scalar.upper))
    });
    let mut bound = false;
    for interval in returned {
        match interval {
            Some((lower, upper)) => {
                tally.bind_validation(
                    &construction,
                    ScopeFacts {
                        row_count: n as u64 * 16,
                        replicates_ok: Some(500),
                        posterior_draws: None,
                        unidentified_mass: 0.0,
                    },
                    "not_applicable",
                );
                bound = true;
                tally.record(Some((lower, upper)), 0.1);
            }
            None => tally.skip(),
        }
    }
    assert!(bound, "{test}: the measured scalar was not returned");
    assert_eq!(tally.record_id().as_deref(), Some(cov));
    tally.assert();
}

fn method_name(method: IntervalMethod) -> &'static str {
    match method {
        IntervalMethod::Percentile => "bootstrap_percentile",
        IntervalMethod::Basic => "bootstrap_basic",
        IntervalMethod::Studentized => "bootstrap_studentized",
    }
}

#[doc = "antecedent-measurement-group 2189 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_selective selective_recalculation.generic_five_fold_aipw cov.five_fold_law.not_applicable.frequentist.none.l95.five_fold_aipw_matches_the_known_scores.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn five_fold_aipw_matches_the_known_scores() {
    exact(
        "propagation_chain.recalculation_selective",
        "selective_recalculation.generic_five_fold_aipw",
        "five_fold_aipw_matches_the_known_scores",
        "balanced_heterogeneous_score",
        "FiveFoldLaw",
        400,
        None,
        "hand_value",
        "cov.five_fold_law.not_applicable.frequentist.none.l95.five_fold_aipw_matches_the_known_scores.v2_validation_not_applicable.hand_value",
        "within_1e-8_of_the_known_score_mean_and_variance",
        || {
            let (treatment, outcome, confounder) = balanced_binary(100);
            let expected = [false, true].map(|weighted| known_score_law(&confounder, weighted));
            let mut request = RecalcRequest {
                columns: vec![
                    ("t".into(), treatment),
                    ("y".into(), outcome),
                    ("z".into(), confounder.clone()),
                ]
                .into(),
                edges: vec![(2, 0), (2, 1), (0, 1)],
                treatment: 0,
                outcome: 1,
                estimator: AipwAte::new().with_bootstrap_replicates(0),
                target: None,
                utility: utility(1.0, 0.0),
            };
            let ctx = ExecutionContext::for_tests(97);
            let mut session = RecalcSession::new();
            let first = execute_with_receipt(&mut session, &request, &ctx);
            let Ok(first) = first else { return (Vec::new(), false) };
            request.target = Some(TargetWeights {
                weights: confounder.iter().map(|z| if *z > 0.0 { 3.0 } else { 1.0 }).collect(),
                depends_on: vec![VariableId::from_raw(2)],
            });
            let Ok(weighted) = execute_with_receipt(&mut session, &request, &ctx) else {
                return (Vec::new(), false);
            };
            let values =
                vec![first.law.ate, first.law.std_error, weighted.law.ate, weighted.law.std_error];
            let passed = first.receipt.totals().fold_fits == 10
                && weighted.receipt.totals().fold_fits == 0
                && close(first.law.ate, expected[0].0)
                && close(first.law.std_error, expected[0].1)
                && close(weighted.law.ate, expected[1].0)
                && close(weighted.law.std_error, expected[1].1);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2190 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_adjusted adjusted_recalculation.1 cov.adjusted_covariance.not_applicable.frequentist.none.l95.adjusted_covariance_matches_the_orthogonal_ols.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn adjusted_covariance_matches_the_orthogonal_ols() {
    exact(
        "propagation_chain.recalculation_adjusted",
        "adjusted_recalculation.1",
        "adjusted_covariance_matches_the_orthogonal_ols",
        "orthogonal_linear_adjustment",
        "AdjustedCovariance",
        8,
        None,
        "hand_value",
        "cov.adjusted_covariance.not_applicable.frequentist.none.l95.adjusted_covariance_matches_the_orthogonal_ols.v2_validation_not_applicable.hand_value",
        "treatment_variance_equals_sigma_squared_over_two",
        || {
            let ctx = ExecutionContext::for_tests(83);
            let mut session = AdjustedSession::new();
            let Ok(outcome) = execute_adjusted_with_receipt(&mut session, &adjusted_linear(), &ctx)
            else {
                return (Vec::new(), false);
            };
            let Some(covariance) = session.covariance().filter(|rows| rows.len() == 9) else {
                return (Vec::new(), false);
            };
            let values = vec![outcome.law.ate, outcome.law.std_error, covariance[8]];
            let passed = close(outcome.law.ate, 2.0)
                && close(outcome.law.std_error.powi(2), 0.128)
                && close(covariance[8], 0.128);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2191 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_doubly_robust dr_recalculation.1 cov.doubly_robust_score.not_applicable.frequentist.none.l95.doubly_robust_scores_match_the_structural_effect.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn doubly_robust_scores_match_the_structural_effect() {
    exact(
        "propagation_chain.recalculation_doubly_robust",
        "dr_recalculation.1",
        "doubly_robust_scores_match_the_structural_effect",
        "balanced_heterogeneous_score",
        "DoublyRobustScore",
        160,
        None,
        "hand_value",
        "cov.doubly_robust_score.not_applicable.frequentist.none.l95.doubly_robust_scores_match_the_structural_effect.v2_validation_not_applicable.hand_value",
        "within_1e-8_of_the_known_score_mean_and_variance",
        || {
            let (treatment, outcome, confounder) = balanced_binary(40);
            let learner = LearnerSpec::Linear(LinearSpec::default());
            let mut request = DrRequest {
                columns: vec![
                    ("t".into(), treatment),
                    ("y".into(), outcome),
                    ("z".into(), confounder.clone()),
                ]
                .into(),
                edges: vec![(2, 0), (2, 1), (0, 1)],
                treatment: 0,
                outcome: 1,
                estimator: DrEstimator::Dml(DmlAte::new().with_outcome(learner).with_folds(4)),
                target: None,
                utility: utility(2.0, 0.5),
            };
            let ctx = ExecutionContext::for_tests(97);
            let mut session = DrSession::new();
            let Ok(first) = execute_dr_with_receipt(&mut session, &request, &ctx) else {
                return (Vec::new(), false);
            };
            let unweighted = known_score_law(&confounder, false);
            request.estimator =
                DrEstimator::Cate(DrLearner::new().with_outcome(learner).with_folds(4));
            request.target = Some(TargetWeights {
                weights: confounder.iter().map(|z| if *z > 0.0 { 3.0 } else { 1.0 }).collect(),
                depends_on: vec![VariableId::from_raw(2)],
            });
            let mut cate = DrSession::new();
            let Ok(weighted) = execute_dr_with_receipt(&mut cate, &request, &ctx) else {
                return (Vec::new(), false);
            };
            let weighted_truth = known_score_law(&confounder, true);
            let values =
                vec![first.law.ate, first.law.std_error, weighted.law.ate, weighted.law.std_error];
            let passed = close(first.law.ate, unweighted.0)
                && close(first.law.std_error, unweighted.1)
                && close(weighted.law.ate, weighted_truth.0)
                && close(weighted.law.std_error, weighted_truth.1);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2192 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_design_specific design_recalculation.iv_ar cov.anderson_rubin_set.not_applicable.frequentist.none.l95.anderson_rubin_set_contains_the_structural_effect.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn anderson_rubin_set_contains_the_structural_effect() {
    exact(
        "propagation_chain.recalculation_design_specific",
        "design_recalculation.iv_ar",
        "anderson_rubin_set_contains_the_structural_effect",
        "balanced_binary_instrument",
        "AndersonRubinSet",
        160,
        None,
        "hand_value",
        "cov.anderson_rubin_set.not_applicable.frequentist.none.l95.anderson_rubin_set_contains_the_structural_effect.v2_validation_not_applicable.hand_value",
        "finite_set_contains_2_and_first_stage_matches_the_instrument_regression",
        || {
            let request = iv_request(1.0);
            let instrument = request.columns.column(2).map(|(_, values)| values.clone());
            let treatment = request.columns.column(0).map(|(_, values)| values.clone());
            let (Some(instrument), Some(treatment)) = (instrument, treatment) else {
                return (Vec::new(), false);
            };
            let (statistic, partial_r2) = first_stage_algebra(&instrument, &treatment);
            let ctx = ExecutionContext::for_tests(119);
            let mut session = DesignSession::new();
            let Ok(outcome) = execute_design_with_receipt(&mut session, &request, &ctx) else {
                return (Vec::new(), false);
            };
            let Some(diagnostics) = session
                .result()
                .and_then(|result| result.estimate().as_effect())
                .and_then(|effect| effect.diagnostics.first_stage.clone())
            else {
                return (Vec::new(), false);
            };
            let Some((lower, upper, level)) = diagnostics.anderson_rubin else {
                return (Vec::new(), false);
            };
            let weak =
                execute_design_with_receipt(&mut DesignSession::new(), &iv_request(0.005), &ctx);
            let withheld = matches!(
                weak,
                Err(DesignRunError::WeakInstrument { diagnostics, .. })
                    if !diagnostics.anderson_rubin.is_some_and(|(lo, hi, _)| lo.is_finite() && hi.is_finite())
            );
            let values = vec![
                outcome.law.ate,
                diagnostics.f_statistic,
                diagnostics.partial_r2,
                lower,
                upper,
            ];
            let passed = outcome.law.std_error.is_nan()
                && close(outcome.law.ate, 2.0)
                && diagnostics.df1 == 1
                && diagnostics.df2 == treatment.len() - 2
                && close(diagnostics.f_statistic, statistic)
                && close(diagnostics.partial_r2, partial_r2)
                && close(level, LEVEL)
                && lower.is_finite()
                && upper.is_finite()
                && lower <= 2.0
                && 2.0 <= upper
                && diagnostics.uncertainty_withheld.is_none()
                && withheld;
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2193 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_design_specific design_recalculation.rd_hc1 cov.local_linear_discontinuity.not_applicable.frequentist.none.l95.regression_discontinuity_se_matches_the_hc1_factor.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn regression_discontinuity_se_matches_the_hc1_factor() {
    exact(
        "propagation_chain.recalculation_design_specific",
        "design_recalculation.rd_hc1",
        "regression_discontinuity_se_matches_the_hc1_factor",
        "local_linear_window",
        "LocalLinearDiscontinuity",
        160,
        None,
        "hand_value",
        "cov.local_linear_discontinuity.not_applicable.frequentist.none.l95.regression_discontinuity_se_matches_the_hc1_factor.v2_validation_not_applicable.hand_value",
        "hc1_inflates_the_0_04_treatment_variance_by_160_over_156",
        || {
            let ctx = ExecutionContext::for_tests(119);
            let Ok(outcome) =
                execute_design_with_receipt(&mut DesignSession::new(), &rd_request(), &ctx)
            else {
                return (Vec::new(), false);
            };
            let values = vec![outcome.law.ate, outcome.law.std_error];
            let passed = close(outcome.law.ate, 2.5)
                && close(outcome.law.std_error.powi(2), 0.04 * 160.0 / 156.0);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2194 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_design_specific design_recalculation.frontdoor_hc0 cov.front_door_variance.not_applicable.frequentist.none.l95.front_door_se_matches_the_finite_sample_variance.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn front_door_se_matches_the_finite_sample_variance() {
    exact(
        "propagation_chain.recalculation_design_specific",
        "design_recalculation.frontdoor_hc0",
        "front_door_se_matches_the_finite_sample_variance",
        "balanced_linear_front_door",
        "FrontDoorVariance",
        80,
        None,
        "hand_value",
        "cov.front_door_variance.not_applicable.frequentist.none.l95.front_door_se_matches_the_finite_sample_variance.v2_validation_not_applicable.hand_value",
        "effect_1_5_and_hc0_variance_0_4505",
        || {
            let ctx = ExecutionContext::for_tests(119);
            let Ok(outcome) =
                execute_design_with_receipt(&mut DesignSession::new(), &front_door_request(), &ctx)
            else {
                return (Vec::new(), false);
            };
            let values = vec![outcome.law.ate, outcome.law.std_error];
            let passed =
                close(outcome.law.ate, 1.5) && close(outcome.law.std_error.powi(2), 0.4505);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2195 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_bayesian bayesian_recalculation.gaussian_summary cov.gaussian_posterior.not_applicable.frequentist.none.l95.gaussian_posterior_summaries_match_the_conjugate_law.v2_validation_not_applicable.posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn gaussian_posterior_summaries_match_the_conjugate_law() {
    exact(
        "propagation_chain.recalculation_bayesian",
        "bayesian_recalculation.gaussian_summary",
        "gaussian_posterior_summaries_match_the_conjugate_law",
        "conjugate_gaussian_effect",
        "GaussianPosterior",
        256,
        Some(16_384),
        "posterior",
        "cov.gaussian_posterior.not_applicable.frequentist.none.l95.gaussian_posterior_summaries_match_the_conjugate_law.v2_validation_not_applicable.posterior",
        "draw_summaries_within_the_conjugate_tolerance",
        || {
            let (treatment, outcome) = gaussian_frame();
            let (mean, variance) = conjugate_treatment(&treatment, &outcome);
            let law = on_large_stack(|| {
                let ctx = ExecutionContext::for_tests(41);
                let mut session = BayesianSession::new();
                execute_bayesian_with_receipt(&mut session, &gaussian_request(16_384), &ctx)
                    .map(|outcome| outcome.law)
            });
            let Ok(law) = law else { return (Vec::new(), false) };
            let values = vec![
                law.mean,
                law.standard_deviation.powi(2),
                law.lower_quantile,
                law.upper_quantile,
                law.probability_below,
            ];
            let deviation = variance.sqrt();
            let passed = law.draws == 16_384
                && (law.mean - mean).abs() < 0.06 * deviation
                && (law.standard_deviation / deviation - 1.0).abs() < 0.03
                && law.lower_quantile < mean
                && law.upper_quantile > mean
                && law.probability_below == 0.0;
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2196 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_bayesian bayesian_recalculation.basis_summary cov.basis_posterior.not_applicable.frequentist.none.l95.basis_posterior_summaries_match_the_nig_contrast.v2_validation_not_applicable.posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn basis_posterior_summaries_match_the_nig_contrast() {
    exact(
        "propagation_chain.recalculation_bayesian",
        "bayesian_recalculation.basis_summary",
        "basis_posterior_summaries_match_the_nig_contrast",
        "quadratic_basis_nig",
        "BasisPosterior",
        240,
        Some(16_384),
        "posterior",
        "cov.basis_posterior.not_applicable.frequentist.none.l95.basis_posterior_summaries_match_the_nig_contrast.v2_validation_not_applicable.posterior",
        "draw_summaries_within_the_nig_tolerance",
        || {
            let (treatment, confounder, outcome) = basis_frame();
            let (mean, variance) = basis_contrast(&treatment, &confounder, &outcome);
            let request = BayesianRequest {
                columns: vec![
                    ("t".into(), treatment),
                    ("z".into(), confounder),
                    ("y".into(), outcome),
                ]
                .into(),
                edges: vec![(0, 2), (1, 0), (1, 2)],
                treatment: VariableId::from_raw(0),
                outcome: VariableId::from_raw(2),
                model: BayesianModel::QuadraticBasis,
                inference: BayesianConfig::conjugate().n_draws(16_384),
                summary: PosteriorSummarySpec::default(),
                utility: utility(1.0, 0.0),
            };
            let law = on_large_stack(move || {
                let ctx = ExecutionContext::for_tests(47);
                execute_bayesian_with_receipt(&mut BayesianSession::new(), &request, &ctx)
                    .map(|outcome| outcome.law)
            });
            let Ok(law) = law else { return (Vec::new(), false) };
            let values = vec![
                law.mean,
                law.standard_deviation.powi(2),
                law.lower_quantile,
                law.upper_quantile,
                law.probability_below,
            ];
            let deviation = variance.sqrt();
            let passed = law.draws == 16_384
                && (law.mean - mean).abs() < 0.06 * deviation
                && (law.standard_deviation / deviation - 1.0).abs() < 0.03
                && law.lower_quantile < mean
                && law.upper_quantile > mean
                && law.probability_below == 0.0;
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2197 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_bayesian bayesian_recalculation.mapped_prior_summary cov.mapped_prior_posterior.not_applicable.frequentist.none.l95.mapped_prior_summaries_track_the_conjugate_target.v2_validation_not_applicable.posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mapped_prior_summaries_track_the_conjugate_target() {
    exact(
        "propagation_chain.recalculation_bayesian",
        "bayesian_recalculation.mapped_prior_summary",
        "mapped_prior_summaries_track_the_conjugate_target",
        "shifted_target_likelihood",
        "MappedPriorPosterior",
        256,
        Some(512),
        "posterior",
        "cov.mapped_prior_posterior.not_applicable.frequentist.none.l95.mapped_prior_summaries_track_the_conjugate_target.v2_validation_not_applicable.posterior",
        "mean_within_half_a_conjugate_sd_and_quantiles_bracket_it",
        || {
            let (treatment, source_outcome) = gaussian_frame();
            let shifted = source_outcome
                .iter()
                .zip(&treatment)
                .map(|(y, treated)| y + 2.0 * treated)
                .collect::<Vec<_>>();
            let mut xtx = [[0.0; 2]; 2];
            let mut source_moment = [0.0; 2];
            let mut target_moment = [0.0; 2];
            for (treated, y) in treatment.iter().zip(&source_outcome) {
                let row = [1.0, *treated];
                let shifted_y = y + 2.0 * treated;
                for i in 0..2 {
                    source_moment[i] += row[i] * y;
                    target_moment[i] += row[i] * shifted_y;
                    for j in 0..2 {
                        xtx[i][j] += row[i] * row[j];
                    }
                }
            }
            let source_precision = [[xtx[0][0] + 0.01, xtx[0][1]], [xtx[1][0], xtx[1][1] + 0.01]];
            let source_det = source_precision[0][0] * source_precision[1][1]
                - source_precision[0][1] * source_precision[1][0];
            let solved_source = [
                (source_precision[1][1] * source_moment[0]
                    - source_precision[0][1] * source_moment[1])
                    / source_det,
                (source_precision[0][0] * source_moment[1]
                    - source_precision[1][0] * source_moment[0])
                    / source_det,
            ];
            let target_precision = [
                [source_precision[0][0] + xtx[0][0], source_precision[0][1] + xtx[0][1]],
                [source_precision[1][0] + xtx[1][0], source_precision[1][1] + xtx[1][1]],
            ];
            let prior_moment = [
                source_precision[0][0] * solved_source[0]
                    + source_precision[0][1] * solved_source[1],
                source_precision[1][0] * solved_source[0]
                    + source_precision[1][1] * solved_source[1],
            ];
            let target_det = target_precision[0][0] * target_precision[1][1]
                - target_precision[0][1] * target_precision[1][0];
            let moment = [prior_moment[0] + target_moment[0], prior_moment[1] + target_moment[1]];
            let target_mean = (target_precision[0][0] * moment[1]
                - target_precision[0][1] * moment[0])
                / target_det;
            let target_variance = target_precision[0][0] / target_det;
            let treatment_for_fit = treatment.clone();
            let law = on_large_stack(move || {
                let ctx = ExecutionContext::for_tests(53);
                let mut source_session = BayesianSession::new();
                if execute_bayesian_with_receipt(&mut source_session, &gaussian_request(512), &ctx)
                    .is_err()
                {
                    return None;
                }
                let Ok(bytes) = source_session.export_prior_source() else { return None };
                let mut target = gaussian_request(512);
                target.columns =
                    vec![("t".into(), treatment_for_fit), ("y".into(), shifted)].into();
                target.inference.prior = None;
                target.inference.prior_artifact = Some(Arc::<[u8]>::from(bytes));
                execute_bayesian_with_receipt(&mut BayesianSession::new(), &target, &ctx)
                    .ok()
                    .map(|outcome| outcome.law)
            });
            let Some(law) = law else { return (Vec::new(), false) };
            let values = vec![
                law.mean,
                law.standard_deviation.powi(2),
                law.lower_quantile,
                law.upper_quantile,
                law.probability_below,
            ];
            let passed = law.standard_deviation.is_finite()
                && law.standard_deviation > 0.0
                && (law.mean - target_mean).abs() < 0.5 * target_variance.sqrt()
                && law.lower_quantile < target_mean
                && law.upper_quantile > target_mean
                && law.probability_below == 0.0;
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2198 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_frozen_scores cell_recalc_and_frozen_scores.1 cov.frozen_cell_score.not_applicable.frequentist.none.l95.frozen_cell_scores_match_the_constant_interaction.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn frozen_cell_scores_match_the_constant_interaction() {
    exact(
        "propagation_chain.recalculation_frozen_scores",
        "cell_recalc_and_frozen_scores.1",
        "frozen_cell_scores_match_the_constant_interaction",
        "noise_free_interaction",
        "FrozenCellScore",
        1200,
        None,
        "hand_value",
        "cov.frozen_cell_score.not_applicable.frequentist.none.l95.frozen_cell_scores_match_the_constant_interaction.v2_validation_not_applicable.hand_value",
        "interaction_1_5_and_zero_score_variance_before_and_after_reweighting",
        || {
            let (columns, confounder) = interaction_frame();
            let ctx = ExecutionContext::for_tests(71);
            let mut session = CellSession::new();
            let Ok(first) = execute_cell_with_receipt(
                &mut session,
                &cell_request(columns.clone(), &confounder, false),
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let Ok(weighted) = execute_cell_with_receipt(
                &mut session,
                &cell_request(columns, &confounder, true),
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let values =
                vec![first.law.ate, first.law.std_error, weighted.law.ate, weighted.law.std_error];
            (values, constant_interaction(first.law) && constant_interaction(weighted.law))
        },
    );
}

#[doc = "antecedent-measurement-group 2199 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_frozen_scores_artifact frozen_scores_artifact.1 cov.frozen_score_artifact.not_applicable.frequentist.none.l95.frozen_score_artifact_resumes_the_constant_interaction.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn frozen_score_artifact_resumes_the_constant_interaction() {
    exact(
        "propagation_chain.recalculation_frozen_scores_artifact",
        "frozen_scores_artifact.1",
        "frozen_score_artifact_resumes_the_constant_interaction",
        "noise_free_interaction",
        "FrozenScoreArtifact",
        1200,
        None,
        "hand_value",
        "cov.frozen_score_artifact.not_applicable.frequentist.none.l95.frozen_score_artifact_resumes_the_constant_interaction.v2_validation_not_applicable.hand_value",
        "exported_scores_resume_to_interaction_1_5_with_zero_variance",
        || {
            let (columns, confounder) = interaction_frame();
            let ctx = ExecutionContext::for_tests(71);
            let mut session = CellSession::new();
            if execute_cell_with_receipt(
                &mut session,
                &cell_request(columns.clone(), &confounder, false),
                &ctx,
            )
            .is_err()
            {
                return (Vec::new(), false);
            }
            let Ok(artifact) = session.export_scores_in(&ctx) else { return (Vec::new(), false) };
            let identity = artifact.identity().to_owned();
            let Ok(bytes) = artifact.to_bytes("cell-scores") else { return (Vec::new(), false) };
            let Ok(mut fresh) =
                ScoreResumeSession::resume_from_score_bytes(&bytes, Some(&identity))
            else {
                return (Vec::new(), false);
            };
            let weights = confounder.iter().map(|z| (0.4 * z).exp()).collect::<Vec<_>>();
            let request = ScoreResumeRequest {
                n_variables: 4,
                edges: vec![(3, 0), (3, 1), (3, 2), (0, 2), (1, 2)],
                target: Some(TargetWeights { weights, depends_on: vec![VariableId::from_raw(3)] }),
                target_row_ids: Some(
                    fresh.score_table().row_index.iter().map(|id| id.get()).collect(),
                ),
                utility: utility(2.0, 0.5),
                quantity: ScoreQuantity::Interaction,
                changed_inputs: Vec::new(),
            };
            let Ok(resumed) = execute_resumed_retarget_in(
                &mut fresh,
                &request,
                &antecedent_core::ExecutionContext::for_tests(0),
            ) else {
                return (Vec::new(), false);
            };
            let values = vec![resumed.law.ate, resumed.law.std_error];
            (values, resumed.receipt.totals().fold_fits == 0 && constant_interaction(resumed.law))
        },
    );
}

/// Four binomial cells and target weights 1:3. The standardized contrast is `21/80`.
fn fisher_target_variance() -> f64 {
    let cells = [(0.0, 0.0, 0.25), (1.0, 0.0, 0.5), (0.0, 1.0, 0.4), (1.0, 1.0, 2.0 / 3.0)];
    let mut info = [[0.0; 3]; 3];
    for (treated, z, probability) in cells {
        let row = [1.0, treated, z];
        for i in 0..3 {
            for j in 0..3 {
                info[i][j] += 60.0 * probability * (1.0 - probability) * row[i] * row[j];
            }
        }
    }
    let a = info[0][0];
    let b = info[0][1];
    let c = info[0][2];
    let d = info[1][1];
    let e = info[1][2];
    let f = info[2][2];
    let determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d);
    let inverse = [
        [d * f - e * e, c * e - b * f, b * e - c * d],
        [c * e - b * f, a * f - c * c, b * c - a * e],
        [b * e - c * d, b * c - a * e, a * d - b * b],
    ];
    let mut gradient = [0.0; 3];
    for (z, mass, control, active) in [(0.0, 0.25, 0.25, 0.5), (1.0, 0.75, 0.4, 2.0 / 3.0)] {
        gradient[0] += mass * (active * (1.0 - active) - control * (1.0 - control));
        gradient[1] += mass * active * (1.0 - active);
        gradient[2] += mass * z * (active * (1.0 - active) - control * (1.0 - control));
    }
    let mut variance = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            variance += gradient[i] * inverse[i][j] * gradient[j] / determinant;
        }
    }
    variance
}

#[doc = "antecedent-measurement-group 2201 once"]
#[doc = "antecedent-measurement-assay capability:design_based.prepared_adjusted_recalculation prepared_adjusted.fixed_target_normal_interval cov.prepared_adjusted_interval.not_applicable.frequentist.none.l95.prepared_adjusted_interval_matches_the_fisher_delta.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn prepared_adjusted_interval_matches_the_fisher_delta() {
    exact(
        "design_based.prepared_adjusted_recalculation",
        "prepared_adjusted.fixed_target_normal_interval",
        "prepared_adjusted_interval_matches_the_fisher_delta",
        "four_binomial_cells",
        "PreparedAdjustedInterval",
        240,
        None,
        "hand_value",
        "cov.prepared_adjusted_interval.not_applicable.frequentist.none.l95.prepared_adjusted_interval_matches_the_fisher_delta.v2_validation_not_applicable.hand_value",
        "contrast_21_over_80_and_normal_interval_from_the_fisher_delta_se",
        || {
            let (mut treatment, mut outcome, mut confounder, mut weights) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (treated, z, successes) in
                [(0.0, 0.0, 15), (1.0, 0.0, 30), (0.0, 1.0, 24), (1.0, 1.0, 40)]
            {
                for row in 0..60 {
                    treatment.push(treated);
                    confounder.push(z);
                    weights.push(if z > 0.5 { 3.0 } else { 1.0 });
                    outcome.push(f64::from(row < successes));
                }
            }
            let data = TabularData::from_f64_columns(vec![
                ("t", treatment.as_slice()),
                ("y", outcome.as_slice()),
                ("z", confounder.as_slice()),
            ]);
            let Ok(data) = data else { return (Vec::new(), false) };
            let mut graph = Dag::with_variables(3);
            for (from, to) in [(2, 0), (2, 1), (0, 1)] {
                if graph
                    .insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to))
                    .is_err()
                {
                    return (Vec::new(), false);
                }
            }
            let ctx = ExecutionContext::for_tests(31);
            let Ok(study) = Study::tabular(data)
                .graph(graph)
                .query(AverageEffectQuery::binary_ate(
                    VariableId::from_raw(0),
                    VariableId::from_raw(1),
                ))
                .refute(RefuteSuite::None)
                .estimator(
                    GlmAdjustmentAte::new()
                        .with_bootstrap_replicates(0)
                        .with_se_kind(AnalyticSeKind::Homoskedastic),
                )
                .build()
            else {
                return (Vec::new(), false);
            };
            let Ok(prepared) = study.prepare(&ctx) else { return (Vec::new(), false) };
            if prepared.estimate_retained(&ctx).is_err() {
                return (Vec::new(), false);
            }
            let Ok(result) = prepared.retarget(&weights, &[VariableId::from_raw(2)], &ctx) else {
                return (Vec::new(), false);
            };
            let Some(effect) = result.estimate().as_effect() else { return (Vec::new(), false) };
            let published = PublishedScalarUncertainty::select(effect);
            let Some((lower, upper)) = published.interval(effect) else {
                return (Vec::new(), false);
            };
            let variance = fisher_target_variance();
            let half = reported_se_interval_z() * variance.sqrt();
            let truth = 21.0 / 80.0;
            let values = vec![effect.ate, effect.uncertainty.analytic.se, lower, upper];
            let passed = close(effect.ate, truth)
                && close(effect.uncertainty.analytic.se, variance.sqrt())
                && close(lower, truth - half)
                && close(upper, truth + half);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2202 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_temporal temporal_recalculation.paired_effect cov.temporal_paired_effect.selection_admg.frequentist.bootstrap_basic.l95.paired_effect_basic_interval_covers_the_dynamic_effect.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn paired_effect_basic_interval_covers_the_dynamic_effect() {
    cover_temporal(
        "paired_effect_basic_interval_covers_the_dynamic_effect",
        "TemporalPairedEffect",
        IntervalMethod::Basic,
        "cov.temporal_paired_effect.selection_admg.frequentist.bootstrap_basic.l95.paired_effect_basic_interval_covers_the_dynamic_effect.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 2203 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_temporal temporal_recalculation.studentized cov.temporal_studentized_effect.selection_admg.frequentist.bootstrap_studentized.l95.studentized_effect_interval_covers_the_dynamic_effect.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn studentized_effect_interval_covers_the_dynamic_effect() {
    cover_temporal(
        "studentized_effect_interval_covers_the_dynamic_effect",
        "TemporalStudentizedEffect",
        IntervalMethod::Studentized,
        "cov.temporal_studentized_effect.selection_admg.frequentist.bootstrap_studentized.l95.studentized_effect_interval_covers_the_dynamic_effect.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 2291 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_selective selective_recalculation.1 cov.selective_decision.not_applicable.frequentist.none.l95.selective_reuse_keeps_the_known_net_benefit.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn selective_reuse_keeps_the_known_net_benefit() {
    // Balanced cells give the effect mean(2 + 0.5 z) = 2, and target weights 3 : 1 on
    // z = 1 give (1.5 + 3 * 2.5) / 4 = 2.25. The net benefit is benefit * effect - cost:
    // 2 * 2 - 0.5 = 3.5, 0.2 * 2 - 0.5 = -0.1 and 0.2 * 2.25 - 0.5 = -0.05. A utility
    // change and a retarget reuse the fitted folds.
    exact(
        "propagation_chain.recalculation_selective",
        "selective_recalculation.1",
        "selective_reuse_keeps_the_known_net_benefit",
        "balanced_heterogeneous_score",
        "SelectiveDecision",
        400,
        None,
        "hand_value",
        "cov.selective_decision.not_applicable.frequentist.none.l95.selective_reuse_keeps_the_known_net_benefit.v2_validation_not_applicable.hand_value",
        "net_benefit_is_benefit_times_the_known_effect_minus_cost_with_zero_refits",
        || {
            let (treatment, outcome, confounder) = balanced_binary(100);
            let mut request = RecalcRequest {
                columns: vec![
                    ("t".into(), treatment),
                    ("y".into(), outcome),
                    ("z".into(), confounder.clone()),
                ]
                .into(),
                edges: vec![(2, 0), (2, 1), (0, 1)],
                treatment: 0,
                outcome: 1,
                estimator: AipwAte::new().with_bootstrap_replicates(0),
                target: None,
                utility: utility(2.0, 0.5),
            };
            let ctx = ExecutionContext::for_tests(101);
            let mut session = RecalcSession::new();
            let Ok(first) = execute_with_receipt(&mut session, &request, &ctx) else {
                return (Vec::new(), false);
            };
            request.utility = utility(0.2, 0.5);
            let Ok(second) = execute_with_receipt(&mut session, &request, &ctx) else {
                return (Vec::new(), false);
            };
            request.target = Some(TargetWeights {
                weights: confounder.iter().map(|z| if *z > 0.0 { 3.0 } else { 1.0 }).collect(),
                depends_on: vec![VariableId::from_raw(2)],
            });
            let Ok(third) = execute_with_receipt(&mut session, &request, &ctx) else {
                return (Vec::new(), false);
            };
            let values = vec![
                first.law.ate,
                first.decision.net_benefit,
                second.law.ate,
                second.decision.net_benefit,
                third.law.ate,
                third.decision.net_benefit,
            ];
            let passed = first.receipt.totals().fold_fits == 10
                && second.receipt.totals().fold_fits == 0
                && third.receipt.totals().fold_fits == 0
                && close(first.law.ate, 2.0)
                && close(first.decision.net_benefit, 3.5)
                && first.decision.treat
                && close(second.law.ate, 2.0)
                && close(second.decision.net_benefit, -0.1)
                && !second.decision.treat
                && close(third.law.ate, 2.25)
                && close(third.decision.net_benefit, -0.05)
                && !third.decision.treat;
            (values, passed)
        },
    );
}

const RETARGET_TEST: &str = "prepared_score_retarget_interval_covers_the_tilted_effect";
const RETARGET_COV: &str = "cov.prepared_score_retarget.not_applicable.frequentist.analytic_se.l95.prepared_score_retarget_interval_covers_the_tilted_effect.v2_validation_not_applicable";

/// One prepared AIPW study, retargeted to the weights `exp(0.4 z)`.
///
/// `z ~ N(0, 1)`, `T ~ Bernoulli(logistic(0.5 z))` and `Y = 1 + z + T (2 + 0.5 z) +
/// N(0, 1)`. Tilting `N(0, 1)` by `exp(0.4 z)` gives `N(0.4, 1)`, so the target
/// effect is `2 + 0.5 * 0.4 = 2.2`.
fn retarget_replicate(seed: u64, n: usize) -> Option<(f64, f64)> {
    let ctx = ExecutionContext::for_tests(seed);
    let mut rng = ctx.rng.stream_for(StreamDomain::Test, 0x3310);
    let (mut t, mut y, mut z, mut weights) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        let treated = f64::from(rng.next_f64() < 1.0 / (1.0 + (-0.5 * zi).exp()));
        z[i] = zi;
        t[i] = treated;
        y[i] = 1.0 + zi + treated * (2.0 + 0.5 * zi) + standard_normal(&mut rng);
        weights[i] = (0.4 * zi).exp();
    }
    let data = TabularData::from_f64_columns(vec![
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .ok()?;
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).ok()?;
    }
    let prepared = Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .refute(RefuteSuite::None)
        .estimator(AipwAte::new().with_bootstrap_replicates(0))
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    prepared.estimate_retained(&ctx).ok()?;
    let result = prepared.retarget(&weights, &[VariableId::from_raw(2)], &ctx).ok()?;
    let effect = result.estimate().as_effect()?;
    PublishedScalarUncertainty::select(effect).interval(effect)
}

#[doc = "antecedent-measurement-group 2292 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.prepared_score_retarget prepared_score_retarget.weighted_score_interval cov.prepared_score_retarget.not_applicable.frequentist.analytic_se.l95.prepared_score_retarget_interval_covers_the_tilted_effect.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn prepared_score_retarget_interval_covers_the_tilted_effect() {
    let n = grid_n(800);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: RETARGET_TEST,
            dgp: "logistic_confounded_heterogeneous_effect_target_exp_0_4_z",
            interval: "analytic_se",
        },
        LEVEL,
    )
    .measures("capability", "design_based.prepared_score_retarget")
    .for_product("prepared_score_retarget.weighted_score_interval");
    let construction = Construction {
        query: "PreparedScoreRetarget".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "analytic_se".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "row_weights.mean".into(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some("capability\tdesign_based.prepared_score_retarget".into()),
    };
    let returned =
        map_replicates(n_sim(), |rep| retarget_replicate(grid_seed(0x3310_0000 + rep), n));
    for interval in returned {
        match interval {
            Some(interval) => {
                tally.bind_validation(
                    &construction,
                    ScopeFacts {
                        row_count: n as u64,
                        replicates_ok: None,
                        posterior_draws: None,
                        unidentified_mass: 0.0,
                    },
                    "not_applicable",
                );
                tally.record(Some(interval), 2.2);
            }
            None => tally.skip(),
        }
    }
    if let Some(id) = tally.record_id() {
        assert_eq!(id, RETARGET_COV);
    }
    tally.assert();
}
