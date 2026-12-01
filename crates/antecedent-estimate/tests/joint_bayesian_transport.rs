//! Joint Bayesian source-target transport against an independent exact oracle.
//!
//! The oracle below is written out in closed-form matrix algebra (Gauss-Jordan inverse of
//! the posterior precision) and never calls the code under test. Calibration is
//! `not_measured` in this wave; nothing here asserts coverage.
#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::needless_range_loop,
    reason = "small dense closed-form algebra with short symbol names"
)]

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointDraws,
    JointPriors, JointTransportFit, JointTransportModel,
    JointTransportOptions, JointTransportRefusal, PriorProvenance, SourceData, SourceDependence,
    SourceSharing, TargetData, TransportGraphClass, VaryingBlock, fit_joint_bayesian_transport,
};
use antecedent_identify::{
    PopulationFactor, TransportCertificate,
    TransportFormula, TransportIdentification,
};
use antecedent_test_support::dot;
use std::sync::Arc;

const DRAWS: usize = 60_000;
const FEATURE: u32 = 7;

// ---------------------------------------------------------------- fixtures

struct Raw {
    x: Vec<f64>,
    a: Vec<bool>,
    y: Vec<f64>,
    noise: f64,
}

fn raw(n: usize, offset: usize, intercept: f64, effect: f64, slope: f64, noise: f64) -> Raw {
    let mut r = Raw { x: vec![], a: vec![], y: vec![], noise };
    for i in 0..n {
        let k = (i + offset) as f64;
        let x = 1.5 * (0.37 * k).sin() + 0.2;
        let a = i % 2 == 0;
        let treat = if a { 1.0 } else { 0.0 };
        let y = intercept + 0.5 * x + treat * (effect + slope * x) + 0.3 * (1.3 * k).cos();
        r.x.push(x);
        r.a.push(a);
        r.y.push(y);
    }
    r
}

fn to_source(id: &str, r: &Raw, digest: &str, prefix: &str) -> SourceData {
    SourceData {
        id: id.into(),
        identity: DataIdentity {
            snapshot_digest: digest.into(),
            datum_ids: (0..r.y.len()).map(|i| format!("{prefix}-{i}")).collect(),
        },
        treatment: r.a.clone(),
        outcome: r.y.clone(),
        covariates: vec![r.x.clone()],
        noise_variance: r.noise,
    }
}

fn target_x() -> Vec<f64> {
    (0..40_i32).map(|j| 0.4 * (0.21 * f64::from(j)).cos() + 0.3).collect()
}

fn target() -> TargetData {
    TargetData {
        identity: DataIdentity {
            snapshot_digest: "target-snapshot".into(),
            datum_ids: (0..40).map(|j| format!("t-{j}")).collect(),
        },
        rows: 40,
        covariates: vec![target_x()],
    }
}

fn factor() -> PopulationFactor {
    PopulationFactor {
        population: Arc::from("source"),
        regime: None,
        variables: Arc::from([]),
        conditioned_on: Arc::from([]),
        interventions: Arc::from([]),
    }
}

fn certificate() -> TransportCertificate {
    TransportCertificate {
        rule: Arc::from("standardization"),
        selection_targets: Arc::from([]),
        premises: Arc::from([]),
    }
}

fn identified() -> TransportIdentification {
    TransportIdentification::Transportable {
        formula: TransportFormula::Standardize {
            over: Arc::from([VariableId::from_raw(FEATURE)]),
            source_response: factor(),
            target_law: factor(),
        },
        certificate: certificate(),
    }
}

fn model_with(
    varying: VaryingBlock,
    sharing: SourceSharing,
    theta_mean: f64,
    theta_var: f64,
) -> JointTransportModel {
    let (q, r) = match varying {
        VaryingBlock::Intercept => (3, 1),
        VaryingBlock::InterceptAndCovariates => (2, 2),
    };
    JointTransportModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        varying,
        sharing,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(
                q,
                theta_mean,
                theta_var,
                PriorProvenance::Declared,
            ),
            varying: GaussianPrior::isotropic(r, 0.0, 4.0, PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    }
}

fn options() -> JointTransportOptions {
    JointTransportOptions { draws: DRAWS, seed: 20_230_903 }
}

#[allow(
    clippy::result_large_err,
    reason = "the public refusal type is deliberately rich; tests exercise it unboxed"
)]
fn fit(
    model: &JointTransportModel,
    sources: &[SourceData],
    options: &JointTransportOptions,
) -> Result<JointTransportFit, JointTransportRefusal> {
    let ctx = ExecutionContext::for_tests(1);
    fit_joint_bayesian_transport(&identified(), model, sources, Some(&target()), options, &ctx)
}

// ---------------------------------------------------------------- independent oracle

fn invert(mut a: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut inv: Vec<Vec<f64>> =
        (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for col in 0..n {
        let mut pivot = col;
        for r in col..n {
            if a[r][col].abs() > a[pivot][col].abs() {
                pivot = r;
            }
        }
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let d = a[col][col];
        for j in 0..n {
            a[col][j] /= d;
            inv[col][j] /= d;
        }
        for r in 0..n {
            if r != col {
                let f = a[r][col];
                for j in 0..n {
                    a[r][j] -= f * a[col][j];
                    inv[r][j] -= f * inv[col][j];
                }
            }
        }
    }
    inv
}

struct Oracle {
    mean: Vec<f64>,
    cov: Vec<Vec<f64>>,
    dim: usize,
}

#[derive(Clone, Copy)]
struct Spec<'a> {
    vc: bool,
    shared: bool,
    theta_mean: f64,
    theta_var: f64,
    gamma_var: f64,
    raws: &'a [&'a Raw],
}

fn oracle(spec: Spec<'_>) -> Oracle {
    let q = if spec.vc { 2 } else { 3 };
    let r = if spec.vc { 2 } else { 1 };
    let blocks = if spec.shared { 1 } else { spec.raws.len() };
    let dim = q + blocks * r;
    let mut precision = vec![vec![0.0; dim]; dim];
    let mut rhs = vec![0.0; dim];
    for i in 0..dim {
        if i < q {
            precision[i][i] = 1.0 / spec.theta_var;
            rhs[i] = spec.theta_mean / spec.theta_var;
        } else {
            precision[i][i] = 1.0 / spec.gamma_var;
        }
    }
    for (s, rw) in spec.raws.iter().enumerate() {
        let off = q + if spec.shared { 0 } else { s } * r;
        for i in 0..rw.y.len() {
            let a = if rw.a[i] { 1.0 } else { 0.0 };
            let x = rw.x[i];
            let mut z = vec![0.0; dim];
            z[0] = a;
            z[1] = a * x;
            if !spec.vc {
                z[2] = x;
            }
            z[off] = 1.0;
            if spec.vc {
                z[off + 1] = x;
            }
            for j in 0..dim {
                rhs[j] += z[j] * rw.y[i] / rw.noise;
                for k in 0..dim {
                    precision[j][k] += z[j] * z[k] / rw.noise;
                }
            }
        }
    }
    let cov = invert(precision);
    let mean = (0..dim).map(|i| (0..dim).map(|j| cov[i][j] * rhs[j]).sum()).collect();
    Oracle { mean, cov, dim }
}

fn effect_vec(dim: usize, xbar: f64) -> Vec<f64> {
    let mut c = vec![0.0; dim];
    c[0] = 1.0;
    c[1] = xbar;
    c
}

fn xbar(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn quad(cov: &[Vec<f64>], a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        for j in 0..b.len() {
            s += a[i] * cov[i][j] * b[j];
        }
    }
    s
}

/// Effect vectors: each source then the target.
fn effect_vectors(o: &Oracle, raws: &[&Raw]) -> Vec<Vec<f64>> {
    let mut v: Vec<Vec<f64>> = raws.iter().map(|r| effect_vec(o.dim, xbar(&r.x))).collect();
    v.push(effect_vec(o.dim, xbar(&target_x())));
    v
}

// ---------------------------------------------------------------- comparison helpers

fn assert_engine_matches_oracle(f: &JointTransportFit, o: &Oracle, raws: &[&Raw]) {
    let d = o.dim;
    assert_eq!(f.posterior_mean.len(), d);
    for i in 0..d {
        assert!((f.posterior_mean[i] - o.mean[i]).abs() < 1e-9, "mean {i}");
        for j in 0..d {
            assert!(
                (f.posterior_covariance[i * d + j] - o.cov[i][j]).abs() < 1e-9,
                "covariance {i},{j}"
            );
        }
    }
    let vectors = effect_vectors(o, raws);
    let e = vectors.len();
    for i in 0..e {
        assert!((f.effect_means[i] - dot(&vectors[i], &o.mean)).abs() < 1e-9);
        for j in 0..e {
            let expected = quad(&o.cov, &vectors[i], &vectors[j]);
            assert!((f.effect_covariance[i * e + j] - expected).abs() < 1e-9, "effect cov {i},{j}");
        }
    }
    let t = vectors.last().unwrap();
    assert!((f.target_effect_mean - dot(t, &o.mean)).abs() < 1e-9);
    assert!((f.target_effect_variance - quad(&o.cov, t, t)).abs() < 1e-9);
}

fn sample_mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn sample_cov(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (sample_mean(a), sample_mean(b));
    a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>() / a.len() as f64
}

/// Sample moments of named coordinates against analytic ones, tolerances scaled to N.
fn assert_sample_moments(draws: &JointDraws, names: &[String], mean: &[f64], cov: &[Vec<f64>]) {
    let n = draws.n_draws as f64;
    let cols: Vec<Vec<f64>> =
        names.iter().map(|name| draws.coordinate(draws.column(name).unwrap())).collect();
    for i in 0..names.len() {
        let tol = 5.0 * (cov[i][i] / n).sqrt();
        assert!((sample_mean(&cols[i]) - mean[i]).abs() < tol, "sample mean {}", names[i]);
        for j in i..names.len() {
            let tol = 6.0 * ((cov[i][j] * cov[i][j] + cov[i][i] * cov[j][j]) / n).sqrt() + 1e-12;
            let got = sample_cov(&cols[i], &cols[j]);
            assert!((got - cov[i][j]).abs() < tol, "sample cov {},{}", names[i], names[j]);
        }
    }
}

fn check_draws_against_oracle(f: &JointTransportFit, o: &Oracle, raws: &[&Raw]) {
    assert_sample_moments(&f.draws, &f.parameter_names, &o.mean, &o.cov);
    let vectors = effect_vectors(o, raws);
    let means: Vec<f64> = vectors.iter().map(|c| dot(c, &o.mean)).collect();
    let cov: Vec<Vec<f64>> =
        vectors.iter().map(|a| vectors.iter().map(|b| quad(&o.cov, a, b)).collect()).collect();
    assert_sample_moments(&f.draws, &f.effect_names, &means, &cov);
}

fn spec<'a>(raws: &'a [&'a Raw], vc: bool, shared: bool, tm: f64, tv: f64) -> Spec<'a> {
    Spec { vc, shared, theta_mean: tm, theta_var: tv, gamma_var: 4.0, raws }
}

// ---------------------------------------------------------------- positive oracle

#[test]
fn joint_posterior_oracle_two_sources_independent_and_shared_blocks() {
    let r1 = raw(50, 0, 1.0, 2.0, 1.5, 0.09);
    let r2 = raw(45, 200, -0.5, 2.0, 1.5, 0.16);
    let sources = [to_source("s1", &r1, "snap-s1", "s1"), to_source("s2", &r2, "snap-s2", "s2")];
    let raws = [&r1, &r2];
    for shared in [false, true] {
        let sharing = if shared {
            SourceSharing::SharedVaryingBlock
        } else {
            SourceSharing::IndependentVaryingBlocks
        };
        let m = model_with(VaryingBlock::Intercept, sharing, 0.0, 4.0);
        let f = fit(&m, &sources, &options()).unwrap();
        let o = oracle(spec(&raws, false, shared, 0.0, 4.0));
        assert_engine_matches_oracle(&f, &o, &raws);
        check_draws_against_oracle(&f, &o, &raws);
        let expected = if shared { 3 + 1 } else { 3 + 2 };
        assert_eq!(f.parameter_names.len(), expected);
    }
}

#[test]
fn joint_posterior_oracle_varying_covariate_block_matches_closed_form() {
    let r1 = raw(60, 0, 1.0, 2.0, 1.5, 0.09);
    let r2 = raw(55, 300, 2.0, 2.0, 1.5, 0.09);
    let sources = [to_source("s1", &r1, "snap-s1", "s1"), to_source("s2", &r2, "snap-s2", "s2")];
    let raws = [&r1, &r2];
    let m = model_with(
        VaryingBlock::InterceptAndCovariates,
        SourceSharing::IndependentVaryingBlocks,
        0.0,
        4.0,
    );
    let f = fit(&m, &sources, &options()).unwrap();
    let o = oracle(spec(&raws, true, false, 0.0, 4.0));
    assert_engine_matches_oracle(&f, &o, &raws);
    check_draws_against_oracle(&f, &o, &raws);
}

#[test]
fn joint_posterior_oracle_prior_sensitivity_moves_toward_prior_by_analytic_amount() {
    let r1 = raw(30, 0, 1.0, 2.0, 1.5, 0.25);
    let sources = [to_source("s1", &r1, "snap-s1", "s1")];
    let raws = [&r1];
    let prior_mean = 5.0;
    let c = effect_vec(3, xbar(&target_x()));
    // The prior effect mean: every theta coordinate has prior mean `prior_mean`.
    let prior_effect = c[0] * prior_mean + c[1] * prior_mean;
    let mut effects = Vec::new();
    for theta_var in [100.0, 1.0, 0.01] {
        let m = model_with(
            VaryingBlock::Intercept,
            SourceSharing::IndependentVaryingBlocks,
            prior_mean,
            theta_var,
        );
        let f = fit(&m, &sources, &options()).unwrap();
        let o = oracle(spec(&raws, false, false, prior_mean, theta_var));
        assert_engine_matches_oracle(&f, &o, &raws);
        effects.push(f.target_effect_mean);
    }
    // A tighter prior pulls the target effect strictly closer to the prior's effect mean.
    let gaps: Vec<f64> = effects.iter().map(|e| (e - prior_effect).abs()).collect();
    assert!(gaps[0] > gaps[1] && gaps[1] > gaps[2], "gaps {gaps:?}");
    // And the weakest prior is near the data-only (flat prior) closed form.
    let flat = oracle(spec(&raws, false, false, 0.0, 1e12));
    let weak = oracle(spec(&raws, false, false, prior_mean, 100.0));
    let vectors = effect_vectors(&flat, &raws);
    let t = &vectors[1];
    let moved = dot(t, &weak.mean) - dot(t, &flat.mean);
    assert!((effects[0] - dot(t, &flat.mean) - moved).abs() < 1e-9);
}

// ---------------------------------------------------------------- negatives

// ---------------------------------------------------------------- conflicts and identification

