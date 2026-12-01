//! Known-truth scores for transport capabilities that name a product and have no assay.
//!
//! The shared-row covariance is the multinomial covariance of two linear scores.
//! The joint Gaussian posterior is the conjugate precision update. The learned
//! joint posterior is that transport on a quadratic mechanism inside the degree-2
//! basis. Each comparison calls the estimator the capability record names. The
//! compiled facade refuses these units until they are admitted, so the assay
//! calls the estimator rather than the gate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "closed-form algebra uses short symbols and exact integer widths"
)]

mod common;

use std::sync::Arc;

use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_estimate::EstimationError;
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportFit, JointTransportModel,
    JointTransportOptions, PriorProvenance, SourceData, SourceDependence, SourceSharing,
    TargetData, TransportGraphClass, VaryingBlock, fit_joint_bayesian_transport,
};
use antecedent_estimate::learned_joint_transport::{
    LearnedJointFit, LearnedJointModel, fit_learned_joint_transport,
};
use antecedent_estimate::scenario_covariance::{
    CovarianceMethod, ExactEnumerationOptions, ScenarioRowEstimator, SharedRowBootstrapOptions,
    exact_or_bootstrap_covariance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{TransportFormula, TransportIdentification, TransportIdentifier};

use common::calibration::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const FEATURE: u32 = 1;
const DRAWS: usize = 32;
const PRIOR_VAR: f64 = 4.0;
const ROWS_N: usize = 60;

fn score_exact(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    record: &str,
    rows: u64,
    draws: Option<u32>,
    got: &[f64],
    want: &[(f64, f64)],
) {
    assert_eq!(got.len(), want.len(), "{test}: scored width");
    let matched = got.iter().zip(want).all(|(value, (truth, tol))| (value - truth).abs() <= *tol);
    assert!(matched, "{test}: {got:?} vs {want:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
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
    tally.record_exact_fixture(got, matched);
    assert_eq!(tally.record_id().as_deref(), Some(record));
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn proof() -> TransportIdentification {
    let mut graph = Admg::with_variables(3);
    for (from, to) in [(0, 2), (FEATURE, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(FEATURE)]).unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(2),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        }),
        "source",
        "target",
        [VariableId::from_raw(0)],
    );
    let identified = TransportIdentifier::new().identify(&diagram, &query).unwrap();
    assert!(matches!(
        &identified,
        TransportIdentification::Transportable {
            formula: TransportFormula::Standardize { .. },
            ..
        }
    ));
    identified
}

struct Sample {
    x: Vec<f64>,
    treated: Vec<bool>,
    y: Vec<f64>,
    noise: f64,
}

fn covariate(index: usize, offset: usize) -> f64 {
    let k = (index + offset) as f64;
    1.5 * (0.37 * k).sin() + 0.2
}

fn sample(n: usize, offset: usize, noise: f64, outcome: impl Fn(f64, bool) -> f64) -> Sample {
    let mut x = Vec::with_capacity(n);
    let mut treated = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let z = covariate(i, offset);
        let on = i % 2 == 0;
        y.push(outcome(z, on));
        x.push(z);
        treated.push(on);
    }
    Sample { x, treated, y, noise }
}

fn source_data(id: &str, sample: &Sample) -> SourceData {
    let n = sample.y.len();
    SourceData {
        id: id.into(),
        identity: DataIdentity {
            snapshot_digest: format!("snap-{id}"),
            datum_ids: (0..n).map(|i| format!("{id}-{i}")).collect(),
        },
        treatment: sample.treated.clone(),
        outcome: sample.y.clone(),
        covariates: vec![sample.x.clone()],
        noise_variance: sample.noise,
    }
}

fn target_covariate() -> Vec<f64> {
    (0..40).map(|j| 0.4 * (0.21 * f64::from(j)).cos() + 0.3).collect()
}

fn target_data() -> TargetData {
    let x = target_covariate();
    let n = x.len();
    TargetData {
        identity: DataIdentity {
            snapshot_digest: "target-snapshot".into(),
            datum_ids: (0..n).map(|j| format!("target-{j}")).collect(),
        },
        rows: n,
        covariates: vec![x],
    }
}

fn gaussian_model() -> JointTransportModel {
    JointTransportModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        varying: VaryingBlock::Intercept,
        sharing: SourceSharing::IndependentVaryingBlocks,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(3, 0.0, PRIOR_VAR, PriorProvenance::Declared),
            varying: GaussianPrior::isotropic(1, 0.0, PRIOR_VAR, PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    }
}

fn learned_model() -> LearnedJointModel {
    LearnedJointModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        basis_degree: 2,
        varying: VaryingBlock::Intercept,
        sharing: SourceSharing::IndependentVaryingBlocks,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(5, 0.0, 1.0e6, PriorProvenance::Declared),
            varying: GaussianPrior::isotropic(1, 0.0, 1.0e6, PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    }
}

fn options() -> JointTransportOptions {
    JointTransportOptions { draws: DRAWS, seed: 19 }
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(19)
}

/// Gauss-Jordan inverse. The joint posterior oracle never calls the engine.
fn invert(mut a: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut inv: Vec<Vec<f64>> =
        (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for col in 0..n {
        let pivot = (col..n).max_by(|&r, &s| a[r][col].abs().total_cmp(&a[s][col].abs())).unwrap();
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let scale = a[col][col];
        assert!(scale.abs() > 1e-12, "singular conjugate precision at column {col}");
        for j in 0..n {
            a[col][j] /= scale;
            inv[col][j] /= scale;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            for j in 0..n {
                a[r][j] -= factor * a[col][j];
                inv[r][j] -= factor * inv[col][j];
            }
        }
    }
    inv
}

/// Conjugate posterior of the intercept-varying Gaussian transport model.
///
/// One covariate. Parameter order is treatment, treatment-by-covariate,
/// covariate, then one intercept per source. The prior is isotropic on each block.
fn conjugate(samples: &[&Sample], theta_var: f64, gamma_var: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let q = 3;
    let dim = q + samples.len();
    let mut precision = vec![vec![0.0; dim]; dim];
    let mut rhs = vec![0.0; dim];
    for i in 0..q {
        precision[i][i] = 1.0 / theta_var;
    }
    for b in 0..samples.len() {
        precision[q + b][q + b] = 1.0 / gamma_var;
    }
    for (s, sample) in samples.iter().enumerate() {
        let weight = 1.0 / sample.noise;
        for i in 0..sample.y.len() {
            let a = if sample.treated[i] { 1.0 } else { 0.0 };
            let x = sample.x[i];
            let mut z = vec![0.0; dim];
            z[0] = a;
            z[1] = a * x;
            z[2] = x;
            z[q + s] = 1.0;
            for j in 0..dim {
                rhs[j] += weight * z[j] * sample.y[i];
                for k in 0..dim {
                    precision[j][k] += weight * z[j] * z[k];
                }
            }
        }
    }
    let covariance = invert(precision);
    let mean = (0..dim).map(|i| (0..dim).map(|j| covariance[i][j] * rhs[j]).sum()).collect();
    (mean, covariance)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

fn quadratic_form(cov: &[Vec<f64>], contrast: &[f64]) -> f64 {
    let mut total = 0.0;
    for (i, left) in contrast.iter().enumerate() {
        for (j, right) in contrast.iter().enumerate() {
            total += left * cov[i][j] * right;
        }
    }
    total
}

fn target_effect(mean: &[f64], cov: &[Vec<f64>]) -> (f64, f64) {
    let x = target_covariate();
    let xbar = x.iter().sum::<f64>() / x.len() as f64;
    let mut contrast = vec![0.0; mean.len()];
    contrast[0] = 1.0;
    contrast[1] = xbar;
    (dot(&contrast, mean), quadratic_form(cov, &contrast))
}

fn fit_joint(samples: &[Sample]) -> JointTransportFit {
    let sources: Vec<SourceData> = samples
        .iter()
        .enumerate()
        .map(|(i, sample)| source_data(&format!("s{}", i + 1), sample))
        .collect();
    fit_joint_bayesian_transport(
        &proof(),
        &gaussian_model(),
        &sources,
        Some(&target_data()),
        &options(),
        &ctx(),
    )
    .unwrap_or_else(|err| panic!("joint transport fit refused: {err:?}"))
}

fn linear_outcome(intercept: f64, effect: f64, slope: f64) -> impl Fn(f64, bool) -> f64 {
    move |x, treated| {
        let a = if treated { 1.0 } else { 0.0 };
        intercept + 0.5 * x + a * (effect + slope * x)
    }
}

/// Six rows `(z, x, y)`. The two scores are cell indicators, so their resampling
/// covariance is the closed multinomial formula `(E[ab] - E[a]E[b]) / n`.
const TABLE: [(u8, u8, u8); 6] = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 1, 1), (1, 1, 0)];

fn score_a(row: (u8, u8, u8)) -> f64 {
    match (row.1, row.2) {
        (1, 1) => 1.0,
        (0, 1) => -1.0,
        _ => 0.0,
    }
}

fn score_b(row: (u8, u8, u8)) -> f64 {
    match (row.1, row.2) {
        (1, 1) => 1.0,
        (1, 0) => -1.0,
        _ => 0.0,
    }
}

fn multinomial_covariance(left: fn((u8, u8, u8)) -> f64, right: fn((u8, u8, u8)) -> f64) -> f64 {
    let n = TABLE.len() as f64;
    let a: Vec<f64> = TABLE.into_iter().map(left).collect();
    let b: Vec<f64> = TABLE.into_iter().map(right).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let cross = a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>() / n;
    (cross - mean(&a) * mean(&b)) / n
}

fn row_estimator(
    id: &str,
    units: &[Arc<str>],
    score: fn((u8, u8, u8)) -> f64,
) -> ScenarioRowEstimator {
    let scores: Vec<f64> = TABLE.into_iter().map(score).collect();
    let n = scores.len();
    ScenarioRowEstimator::new(id, "snapshot:rows-v1", units.to_vec(), move |counts| {
        if counts.len() != scores.len() {
            return Err(EstimationError::unsupported("row multiplicities do not match the table"));
        }
        Ok(counts.iter().zip(&scores).map(|(c, s)| f64::from(*c) * s).sum::<f64>() / n as f64)
    })
}

#[doc = "antecedent-calibration-group 2183 once"]
#[doc = "antecedent-calibration-assay capability:transport.shared_scenario_covariance shared_scenario_covariance.1 cov.shared_scenario_covariance.not_applicable.frequentist.none.l95.shared_scenario_covariance_matches_the_multinomial.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn shared_scenario_covariance_matches_the_multinomial() {
    let units: Vec<Arc<str>> = (0..TABLE.len()).map(|i| Arc::from(format!("u{i}"))).collect();
    let family = vec![row_estimator("a", &units, score_a), row_estimator("b", &units, score_b)];
    let exact = ExactEnumerationOptions { max_compositions: 10_000, max_failure_mass: 0.0 };
    let bootstrap = SharedRowBootstrapOptions { replicates: 2, seed: 1, max_failure_fraction: 0.0 };
    let out = exact_or_bootstrap_covariance(&family, &exact, &bootstrap, &ctx())
        .unwrap_or_else(|err| panic!("scenario covariance refused: {err:?}"));
    assert_eq!(out.method, CovarianceMethod::ExactEnumeration);
    assert_eq!(out.failed_replicates, 0);
    let got = [
        out.entry(0, 0),
        out.entry(0, 1),
        out.entry(1, 0),
        out.entry(1, 1),
        out.means[0],
        out.means[1],
        out.failed_mass,
    ];
    let want = [
        (multinomial_covariance(score_a, score_a), 1e-12),
        (multinomial_covariance(score_a, score_b), 1e-12),
        (multinomial_covariance(score_b, score_a), 1e-12),
        (multinomial_covariance(score_b, score_b), 1e-12),
        (TABLE.into_iter().map(score_a).sum::<f64>() / TABLE.len() as f64, 1e-12),
        (TABLE.into_iter().map(score_b).sum::<f64>() / TABLE.len() as f64, 1e-12),
        (0.0, 0.0),
    ];
    score_exact(
        "transport.shared_scenario_covariance",
        "shared_scenario_covariance.1",
        "shared_scenario_covariance_matches_the_multinomial",
        "shared_scenario_covariance",
        "cov.shared_scenario_covariance.not_applicable.frequentist.none.l95.shared_scenario_covariance_matches_the_multinomial.v2_validation_not_applicable.hand_value",
        TABLE.len() as u64,
        None,
        &got,
        &want,
    );
}

#[doc = "antecedent-calibration-group 2184 once"]
#[doc = "antecedent-calibration-assay capability:transport.joint_bayesian joint_bayesian_transport.1 cov.joint_bayesian_transport.not_applicable.frequentist.none.l95.joint_bayesian_posterior_matches_the_conjugate.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_bayesian_posterior_matches_the_conjugate() {
    let rows = sample(ROWS_N, 0, 1.0, linear_outcome(1.0, 2.0, 0.3));
    let (mean, cov) = conjugate(&[&rows], PRIOR_VAR, PRIOR_VAR);
    let (effect, variance) = target_effect(&mean, &cov);
    let fit = fit_joint(&[rows]);
    assert_eq!(fit.posterior_mean.len(), mean.len());
    assert_eq!(fit.draws.n_draws, DRAWS);
    let mut got = fit.posterior_mean.clone();
    got.extend_from_slice(&fit.posterior_covariance);
    got.push(fit.target_effect_mean);
    got.push(fit.target_effect_variance);
    got.push(fit.effect_covariance[fit.effect_covariance.len() - 1]);
    got.push(fit.draws.n_draws as f64);
    let mut want: Vec<(f64, f64)> = mean.iter().map(|value| (*value, 1e-8)).collect();
    for row in &cov {
        want.extend(row.iter().map(|value| (*value, 1e-8)));
    }
    want.extend([(effect, 1e-8), (variance, 1e-8), (variance, 1e-8), (DRAWS as f64, 0.0)]);
    score_exact(
        "transport.joint_bayesian",
        "joint_bayesian_transport.1",
        "joint_bayesian_posterior_matches_the_conjugate",
        "joint_bayesian_transport",
        "cov.joint_bayesian_transport.not_applicable.frequentist.none.l95.joint_bayesian_posterior_matches_the_conjugate.v2_validation_not_applicable.hand_value",
        ROWS_N as u64,
        Some(DRAWS as u32),
        &got,
        &want,
    );
}

#[doc = "antecedent-calibration-group 2185 once"]
#[doc = "antecedent-calibration-assay capability:transport.joint_bayesian joint_bayesian_transport.2 cov.joint_bayesian_diagnostics.not_applicable.frequentist.none.l95.joint_bayesian_disagreement_matches_the_source_posteriors.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_bayesian_disagreement_matches_the_source_posteriors() {
    let left = sample(ROWS_N, 0, 1.0, linear_outcome(1.0, 2.0, 0.3));
    let right = sample(ROWS_N, 3, 1.0, linear_outcome(1.0, 0.0, 0.3));
    let (mean_l, cov_l) = conjugate(&[&left], PRIOR_VAR, PRIOR_VAR);
    let (mean_r, cov_r) = conjugate(&[&right], PRIOR_VAR, PRIOR_VAR);
    let (effect_l, var_l) = target_effect(&mean_l, &cov_l);
    let (effect_r, var_r) = target_effect(&mean_r, &cov_r);
    let z = (effect_l - effect_r) / (var_l + var_r).sqrt();
    let fit = fit_joint(&[left, right]);
    let disagreement = &fit.diagnostics.disagreement;
    assert_eq!(disagreement.per_source.len(), 2);
    assert_eq!(disagreement.pairs.len(), 1);
    assert!((disagreement.per_source[0].mean - effect_l).abs() < 1e-8);
    assert!((disagreement.per_source[1].mean - effect_r).abs() < 1e-8);
    assert!(fit.diagnostics.r_hat.is_none(), "exact iid draws report no split r-hat");
    let got = [
        disagreement.pairs[0].z,
        disagreement.max_abs_z,
        f64::from(u8::from(disagreement.flagged)),
        fit.diagnostics.effective_sample_size,
    ];
    let want = [
        (z, 1e-8),
        (z.abs(), 1e-8),
        (f64::from(u8::from(z.abs() > 3.0)), 0.0),
        (DRAWS as f64, 0.0),
    ];
    score_exact(
        "transport.joint_bayesian",
        "joint_bayesian_transport.2",
        "joint_bayesian_disagreement_matches_the_source_posteriors",
        "joint_bayesian_diagnostics",
        "cov.joint_bayesian_diagnostics.not_applicable.frequentist.none.l95.joint_bayesian_disagreement_matches_the_source_posteriors.v2_validation_not_applicable.hand_value",
        (ROWS_N * 2) as u64,
        Some(DRAWS as u32),
        &got,
        &want,
    );
}

#[doc = "antecedent-calibration-group 2186 once"]
#[doc = "antecedent-calibration-assay capability:transport.learned_joint learned_joint_transport.1 cov.learned_joint_transport.not_applicable.frequentist.none.l95.learned_joint_posterior_matches_the_quadratic_truth.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_joint_posterior_matches_the_quadratic_truth() {
    // Noise-free rows whose mean is inside the degree-2 basis. A weak prior and a
    // declared noise of 1e-4 pin the posterior on that mechanism.
    let rows = sample(ROWS_N, 0, 1.0e-4, |x, treated| {
        let a = if treated { 1.0 } else { 0.0 };
        1.0 + 0.5 * x + 0.4 * x * x + a * (2.0 + 1.5 * x + 1.2 * x * x)
    });
    let source = source_data("s1", &rows);
    let fit = fit_learned_joint_transport(
        &proof(),
        &learned_model(),
        &[source],
        Some(&target_data()),
        &options(),
        &ctx(),
    )
    .unwrap_or_else(|err| panic!("learned joint fit refused: {err:?}"));
    let coefficient = |fit: &LearnedJointFit, name: &str| -> f64 {
        let index = fit
            .parameter_names
            .iter()
            .position(|candidate| candidate == name)
            .unwrap_or_else(|| panic!("missing {name} in {:?}", fit.parameter_names));
        fit.posterior_mean[index]
    };
    let x = target_covariate();
    let truth = x.iter().map(|z| 2.0 + 1.5 * z + 1.2 * z * z).sum::<f64>() / x.len() as f64;
    assert!(fit.target_effect_variance > 0.0 && fit.target_effect_variance < 1.0e-4);
    assert_eq!(fit.draws.n_draws, DRAWS);
    let names = [
        ("theta.treatment", 2.0),
        ("theta.treatment:x1", 1.5),
        ("theta.treatment:x1^2", 1.2),
        ("theta.x1", 0.5),
        ("theta.x1^2", 0.4),
        ("gamma.s1.intercept", 1.0),
    ];
    let mut got: Vec<f64> = names.iter().map(|(name, _)| coefficient(&fit, name)).collect();
    got.push(fit.target_effect_mean);
    got.push(fit.draws.n_draws as f64);
    let mut want: Vec<(f64, f64)> = names.iter().map(|(_, value)| (*value, 1e-5)).collect();
    want.push((truth, 1e-5));
    want.push((DRAWS as f64, 0.0));
    score_exact(
        "transport.learned_joint",
        "learned_joint_transport.1",
        "learned_joint_posterior_matches_the_quadratic_truth",
        "learned_joint_transport",
        "cov.learned_joint_transport.not_applicable.frequentist.none.l95.learned_joint_posterior_matches_the_quadratic_truth.v2_validation_not_applicable.hand_value",
        ROWS_N as u64,
        Some(DRAWS as u32),
        &got,
        &want,
    );
}
