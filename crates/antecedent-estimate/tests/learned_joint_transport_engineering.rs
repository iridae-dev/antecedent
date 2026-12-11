//! Engineering tests of the surface `learned_joint_transport.rs` covers. `learned_joint_transport.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::needless_range_loop,
    reason = "small dense closed-form algebra with short symbol names"
)]

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_estimate::EstimationError;
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointDraws, JointPriors, JointTransportCalibration,
    JointTransportOptions, JointTransportRefusal, PriorProvenance, SourceData, SourceDependence,
    SourceSharing, TargetData, TransportGraphClass, VaryingBlock,
};
use antecedent_estimate::learned_joint_transport::{
    DETAIL_CANCELLED, DETAIL_FEATURE_MISMATCH, DETAIL_FIT_FAILED, DETAIL_IDENTIFICATION,
    DETAIL_INVALID_BASIS, DETAIL_INVALID_INPUT, DETAIL_INVALID_PRIOR, DETAIL_MISSING_LAW,
    DETAIL_MISSING_SOURCE, DETAIL_PRIOR_DATA_OVERLAP, DETAIL_PRIOR_DIMENSION,
    DETAIL_RANK_DEFICIENT, DETAIL_SOURCE_DEPENDENCE, DETAIL_TOO_MANY_DRAWS,
    DETAIL_TOO_MANY_PARAMETERS, DETAIL_UNSUPPORTED_GRAPH, DETAIL_WEAK_OVERLAP,
    LEARNED_JOINT_PROVIDER, LEARNED_JOINT_QUERY, LEARNED_JOINT_SAMPLER, LearnedJointFit,
    LearnedJointModel, fit_learned_joint_transport,
};
use antecedent_identify::{
    PopulationFactor, TransportCertificate, TransportFormula, TransportIdentification,
};
use antecedent_test_support::dot;
use std::sync::Arc;

const DRAWS: usize = 40_000;
const FEATURE: u32 = 7;

// ---------------------------------------------------------------- fixtures

struct Raw {
    x: Vec<f64>,
    a: Vec<bool>,
    y: Vec<f64>,
    noise: f64,
}

/// Quadratic truth `E[Y|a,x] = b0 + 0.5 x + 0.4 x^2 + a (effect + slope x + curve x^2)` with a
/// bounded deterministic perturbation of size `wiggle`.
fn raw(
    n: usize,
    offset: usize,
    b0: f64,
    effect: f64,
    (slope, curve): (f64, f64),
    (noise, wiggle): (f64, f64),
) -> Raw {
    let mut r = Raw { x: vec![], a: vec![], y: vec![], noise };
    for i in 0..n {
        let k = (i + offset) as f64;
        let x = 1.5 * (0.37 * k).sin() + 0.2;
        let a = i % 2 == 0;
        let t = if a { 1.0 } else { 0.0 };
        let y = b0
            + 0.5 * x
            + 0.4 * x * x
            + t * (effect + slope * x + curve * x * x)
            + wiggle * (1.3 * k).cos();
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

fn dims(degree: usize, varying: VaryingBlock) -> (usize, usize) {
    match varying {
        VaryingBlock::Intercept => (1 + 2 * degree, 1),
        VaryingBlock::InterceptAndCovariates => (1 + degree, 1 + degree),
    }
}

fn learned_model(
    degree: usize,
    varying: VaryingBlock,
    sharing: SourceSharing,
    theta_mean: f64,
    theta_var: f64,
) -> LearnedJointModel {
    let (q, r) = dims(degree, varying);
    LearnedJointModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        basis_degree: degree,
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

fn model() -> LearnedJointModel {
    learned_model(2, VaryingBlock::Intercept, SourceSharing::IndependentVaryingBlocks, 0.0, 4.0)
}

fn options() -> JointTransportOptions {
    JointTransportOptions { draws: DRAWS, seed: 20_231_104 }
}

fn small() -> JointTransportOptions {
    JointTransportOptions { draws: 50, seed: 1 }
}

#[allow(
    clippy::result_large_err,
    reason = "the public refusal type is deliberately rich; tests exercise it unboxed"
)]
fn fit(
    model: &LearnedJointModel,
    sources: &[SourceData],
    options: &JointTransportOptions,
) -> Result<LearnedJointFit, JointTransportRefusal> {
    let ctx = ExecutionContext::for_tests(1);
    fit_learned_joint_transport(&identified(), model, sources, Some(&target()), options, &ctx)
}

fn refusal_of(
    model: &LearnedJointModel,
    sources: &[SourceData],
    target: Option<&TargetData>,
) -> JointTransportRefusal {
    let ctx = ExecutionContext::for_tests(1);
    fit_learned_joint_transport(&identified(), model, sources, target, &small(), &ctx)
        .expect_err("fit must refuse")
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

/// Polynomial basis `x, x^2, .., x^degree`, written out by hand.
fn phi(x: f64, degree: usize) -> Vec<f64> {
    (1..=degree).map(|k| (0..k).fold(1.0, |acc, _| acc * x)).collect()
}

struct Oracle {
    mean: Vec<f64>,
    cov: Vec<Vec<f64>>,
    dim: usize,
}

#[derive(Clone)]
struct Spec<'a> {
    degree: usize,
    vc: bool,
    shared: bool,
    theta_mean: Vec<f64>,
    theta_cov: Vec<Vec<f64>>,
    gamma_var: f64,
    raws: &'a [&'a Raw],
}

fn iso(dim: usize, var: f64) -> Vec<Vec<f64>> {
    (0..dim).map(|i| (0..dim).map(|j| if i == j { var } else { 0.0 }).collect()).collect()
}

fn oracle(spec: &Spec<'_>) -> Oracle {
    let m = spec.degree;
    let (q, r) = if spec.vc { (1 + m, 1 + m) } else { (1 + 2 * m, 1) };
    let blocks = if spec.shared { 1 } else { spec.raws.len() };
    let dim = q + blocks * r;
    let mut precision = vec![vec![0.0; dim]; dim];
    let mut rhs = vec![0.0; dim];
    let theta_precision = invert(spec.theta_cov.clone());
    for i in 0..q {
        for j in 0..q {
            precision[i][j] = theta_precision[i][j];
            rhs[i] += theta_precision[i][j] * spec.theta_mean[j];
        }
    }
    for i in q..dim {
        precision[i][i] = 1.0 / spec.gamma_var;
    }
    for (s, rw) in spec.raws.iter().enumerate() {
        let off = q + if spec.shared { 0 } else { s } * r;
        for i in 0..rw.y.len() {
            let a = if rw.a[i] { 1.0 } else { 0.0 };
            let p = phi(rw.x[i], m);
            let mut z = vec![0.0; dim];
            z[0] = a;
            for k in 0..m {
                z[1 + k] = a * p[k];
                if !spec.vc {
                    z[1 + m + k] = p[k];
                }
            }
            z[off] = 1.0;
            if spec.vc {
                for k in 0..m {
                    z[off + 1 + k] = p[k];
                }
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

fn phibar(xs: &[f64], degree: usize) -> Vec<f64> {
    let mut total = vec![0.0; degree];
    for x in xs {
        for (k, v) in phi(*x, degree).iter().enumerate() {
            total[k] += v;
        }
    }
    total.iter().map(|t| t / xs.len() as f64).collect()
}

fn effect_vec(dim: usize, degree: usize, xs: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; dim];
    c[0] = 1.0;
    c[1..=degree].copy_from_slice(&phibar(xs, degree));
    c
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
fn effect_vectors(o: &Oracle, degree: usize, raws: &[&Raw]) -> Vec<Vec<f64>> {
    let mut v: Vec<Vec<f64>> = raws.iter().map(|r| effect_vec(o.dim, degree, &r.x)).collect();
    v.push(effect_vec(o.dim, degree, &target_x()));
    v
}

fn assert_matches_oracle(f: &LearnedJointFit, o: &Oracle, degree: usize, raws: &[&Raw]) {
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
    let vectors = effect_vectors(o, degree, raws);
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

fn assert_sample_moments(draws: &JointDraws, names: &[String], mean: &[f64], cov: &[Vec<f64>]) {
    // Derived tolerances, sampler numerics against the exact Gaussian oracle: the mean of `n`
    // independent draws has Monte-Carlo sd `sqrt(var / n)` (the exact posterior variance), and
    // the tolerance is `k = 5` of them. The sample covariance `(1/n) sum (x - mx)(y - my)` has
    // sd `sqrt((cov_ij^2 + var_i var_j) / n)` for jointly normal coordinates (and
    // `sd = var sqrt(2 / n)` on the diagonal, which the same formula gives), with `k = 6`.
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

fn check_draws_against_oracle(f: &LearnedJointFit, o: &Oracle, degree: usize, raws: &[&Raw]) {
    assert_sample_moments(&f.draws, &f.parameter_names, &o.mean, &o.cov);
    let vectors = effect_vectors(o, degree, raws);
    let means: Vec<f64> = vectors.iter().map(|c| dot(c, &o.mean)).collect();
    let cov: Vec<Vec<f64>> =
        vectors.iter().map(|a| vectors.iter().map(|b| quad(&o.cov, a, b)).collect()).collect();
    assert_sample_moments(&f.draws, &f.effect_names, &means, &cov);
}

fn iso_spec<'a>(degree: usize, raws: &'a [&'a Raw], vc: bool, shared: bool) -> Spec<'a> {
    let (q, _) = dims(
        degree,
        if vc { VaryingBlock::InterceptAndCovariates } else { VaryingBlock::Intercept },
    );
    Spec {
        degree,
        vc,
        shared,
        theta_mean: vec![0.0; q],
        theta_cov: iso(q, 4.0),
        gamma_var: 4.0,
        raws,
    }
}

fn wiggly(n: usize, offset: usize, b0: f64, noise: f64) -> Raw {
    raw(n, offset, b0, 2.0, (1.5, 1.2), (noise, 0.3))
}

// ---------------------------------------------------------------- positive oracle

#[test]
fn learned_joint_quadratic_basis_single_source_matches_closed_form() {
    let r1 = wiggly(60, 0, 1.0, 0.09);
    let sources = [to_source("s1", &r1, "snap-s1", "s1")];
    let f = fit(&model(), &sources, &options()).unwrap();
    let raws = [&r1];
    let o = oracle(&iso_spec(2, &raws, false, false));
    assert_matches_oracle(&f, &o, 2, &raws);
    check_draws_against_oracle(&f, &o, 2, &raws);
    // Aligned joint draws: the source-target effect covariance is nonzero (shared theta).
    let e = f.effect_names.len();
    let cross = f.effect_covariance[1];
    assert!(cross.abs() > 1e-6);
    let s = f.draws.coordinate(f.draws.column("effect.source.s1").unwrap());
    let t = f.draws.coordinate(f.draws.column("effect.target").unwrap());
    let tol = 6.0
        * ((cross * cross + f.effect_covariance[0] * f.effect_covariance[e * e - 1])
            / DRAWS as f64)
            .sqrt();
    assert!((sample_cov(&s, &t) - cross).abs() < tol);
    assert_eq!(f.draws.width(), f.parameter_names.len() + e);
    assert_eq!(
        f.parameter_names,
        [
            "theta.treatment",
            "theta.treatment:x7",
            "theta.treatment:x7^2",
            "theta.x7",
            "theta.x7^2",
            "gamma.s1.intercept",
        ]
    );
}

// ---------------------------------------------------------------- identification and guards

#[test]
fn learned_joint_prior_bank_and_likelihood_double_use_refuses() {
    let r1 = wiggly(30, 0, 1.0, 0.09);
    let sources = [to_source("s1", &r1, "snap-s1", "s1")];
    let mut m = model();
    m.priors.invariant.provenance = PriorProvenance::Bank {
        bank_id: "bank-1".into(),
        consumed: vec![DataIdentity { snapshot_digest: "snap-s1".into(), datum_ids: vec![] }],
    };
    let refusal = refusal_of(&m, &sources, Some(&target()));
    assert_eq!(refusal.code, "invalid_argument");
    assert_eq!(refusal.detail, DETAIL_PRIOR_DATA_OVERLAP);
    assert!(refusal.failure.overlapping_ids.contains(&"snap-s1".to_owned()));
    // One reused datum under a different snapshot digest is still double use.
    let mut m = model();
    m.priors.varying.provenance = PriorProvenance::Bank {
        bank_id: "bank-2".into(),
        consumed: vec![DataIdentity {
            snapshot_digest: "other-snapshot".into(),
            datum_ids: vec!["s1-3".into(), "elsewhere-1".into()],
        }],
    };
    let refusal = refusal_of(&m, &sources, Some(&target()));
    assert_eq!(refusal.detail, DETAIL_PRIOR_DATA_OVERLAP);
    assert_eq!(refusal.failure.overlapping_ids, vec!["s1-3".to_owned()]);
    // A bank built from disjoint data is accepted.
    let mut m = model();
    m.priors.invariant.provenance = PriorProvenance::Bank {
        bank_id: "bank-3".into(),
        consumed: vec![DataIdentity {
            snapshot_digest: "earlier-snapshot".into(),
            datum_ids: vec!["old-1".into()],
        }],
    };
    assert!(fit(&m, &sources, &small()).is_ok());
}

#[test]
fn learned_joint_weak_overlap_refuses_with_retained_diagnostics() {
    let r1 = wiggly(40, 0, 1.0, 0.09);
    let sources = [to_source("s1", &r1, "snap-s1", "s1")];
    let mut shifted = target();
    for (j, value) in shifted.covariates[0].iter_mut().enumerate() {
        if j % 2 == 0 {
            *value += 50.0;
        }
    }
    let refusal = refusal_of(&model(), &sources, Some(&shifted));
    assert_eq!(refusal.code, "transport_support_failure");
    assert_eq!(refusal.detail, DETAIL_WEAK_OVERLAP);
    assert!(refusal.failure.unsupported_mass.is_some_and(|mass| (mass - 0.5).abs() < 1e-12));
    assert!(refusal.failure.tolerance.is_some());
    assert!(EstimationError::from(refusal).to_string().contains(DETAIL_WEAK_OVERLAP));
    // A declared tolerance above the unsupported mass admits the same target.
    let mut lenient = model();
    lenient.max_unsupported_mass = 0.6;
    let ctx = ExecutionContext::for_tests(1);
    let ok = fit_learned_joint_transport(
        &identified(),
        &lenient,
        &sources,
        Some(&shifted),
        &small(),
        &ctx,
    )
    .unwrap();
    assert!((ok.diagnostics.overlap.unsupported_mass - 0.5).abs() < 1e-12);
}

/// Two source clusters (`x` near 0 and near 10), treatment independent of the cluster.
fn clustered_source() -> SourceData {
    let mut r1 = wiggly(40, 0, 1.0, 0.09);
    r1.x = (0..40_i32).map(|i| 10.0 * f64::from((i / 2) % 2) + 0.01 * f64::from(i)).collect();
    to_source("s1", &r1, "snap-s1", "s1")
}

/// Half of the target sits in the gap between the clusters, inside the source bounding box.
fn gap_target() -> TargetData {
    let x = (0..40).map(|j| if j % 2 == 0 { 5.0 } else { 0.085 }).collect();
    TargetData { covariates: vec![x], ..target() }
}

#[test]
fn learned_joint_weak_overlap_is_a_support_test_not_a_bounding_box_test() {
    let sources = [clustered_source()];
    let gap = gap_target();
    // Inside the source covariate box [0, 10.4], yet half of it has no source mass.
    let refusal = refusal_of(&model(), &sources, Some(&gap));
    assert_eq!(refusal.code, "transport_support_failure");
    assert_eq!(refusal.detail, DETAIL_WEAK_OVERLAP);
    assert!(refusal.failure.unsupported_mass.is_some_and(|mass| (mass - 0.5).abs() < 1e-12));
    let mut lenient = model();
    lenient.max_unsupported_mass = 0.6;
    let ctx = ExecutionContext::for_tests(1);
    let ok =
        fit_learned_joint_transport(&identified(), &lenient, &sources, Some(&gap), &small(), &ctx)
            .unwrap();
    assert!((ok.diagnostics.overlap.unsupported_mass - 0.5).abs() < 1e-12);
    // A target on the observed clusters is fully supported at zero tolerance.
    let on_support = TargetData { covariates: vec![vec![0.085; 40]], ..target() };
    let ok = fit_learned_joint_transport(
        &identified(),
        &model(),
        &sources,
        Some(&on_support),
        &small(),
        &ctx,
    )
    .unwrap();
    assert!(ok.diagnostics.overlap.unsupported_mass.abs() < 1e-12);
}

#[test]
fn learned_joint_weak_overlap_support_test_cancellation_is_not_a_verdict() {
    let sources = [clustered_source()];
    let ctx = ExecutionContext::for_tests(1);
    ctx.cancellation.cancel();
    let refusal = fit_learned_joint_transport(
        &identified(),
        &model(),
        &sources,
        Some(&gap_target()),
        &small(),
        &ctx,
    )
    .unwrap_err();
    assert_eq!(refusal.code, "transport_budget_cancel");
    assert_ne!(refusal.detail, DETAIL_WEAK_OVERLAP);
}

#[test]
fn learned_joint_rank_deficient_basis_refuses_with_failure_diagnostics() {
    // Every source covariate equals 0.5: x and x^2 are constant, so the basis columns are
    // collinear with the intercept and the treatment column.
    let mut r1 = wiggly(30, 0, 1.0, 0.09);
    r1.x = vec![0.5; 30];
    let sources = [to_source("s1", &r1, "snap-s1", "s1")];
    let flat_target = TargetData { covariates: vec![vec![0.5; 40]], ..target() };
    let refusal = refusal_of(&model(), &sources, Some(&flat_target));
    assert_eq!(refusal.code, "design_rank_deficient");
    assert_eq!(refusal.detail, DETAIL_RANK_DEFICIENT);
    assert_eq!(refusal.failure.stage, "fit");
    assert!(refusal.failure.min_pivot_ratio.is_some_and(|ratio| ratio <= 1e-10));
    assert!(refusal.failure.failing_column.is_some());
    assert!(EstimationError::from(refusal).to_string().contains(DETAIL_RANK_DEFICIENT));
    // Every unit treated: the treatment column is collinear with the intercept.
    let mut r2 = wiggly(30, 0, 1.0, 0.09);
    r2.a = vec![true; 30];
    let sources = [to_source("s1", &r2, "snap-s1", "s1")];
    assert_eq!(refusal_of(&model(), &sources, Some(&target())).detail, DETAIL_RANK_DEFICIENT);
    // A healthy design under the same model is accepted.
    let healthy = wiggly(30, 0, 1.0, 0.09);
    assert!(fit(&model(), &[to_source("s1", &healthy, "snap-s1", "s1")], &small()).is_ok());
}

#[test]
fn learned_joint_conflicting_sources_are_reported_not_silently_pooled() {
    let r1 = raw(60, 0, 1.0, 3.0, (0.0, 0.0), (0.04, 0.3));
    let r2 = raw(60, 500, 1.0, -3.0, (0.0, 0.0), (0.04, 0.3));
    let conflicting =
        [to_source("s1", &r1, "snap-s1", "s1"), to_source("s2", &r2, "snap-s2", "s2")];
    let f = fit(&model(), &conflicting, &JointTransportOptions { draws: 200, seed: 3 }).unwrap();
    let d = &f.diagnostics.disagreement;
    assert!(d.flagged);
    assert_eq!(d.per_source.len(), 2);
    assert_eq!(d.pairs.len(), 1);
    assert!(d.max_abs_z > 10.0, "z {}", d.max_abs_z);
    assert!(d.per_source[0].mean > 2.0 && d.per_source[1].mean < -2.0);
    // The pooled posterior is still reported (same closed form), next to the warning.
    let raws = [&r1, &r2];
    assert_matches_oracle(&f, &oracle(&iso_spec(2, &raws, false, false)), 2, &raws);
    // Consistent sources are not flagged.
    let r3 = raw(60, 900, 1.0, 3.0, (0.0, 0.0), (0.04, 0.3));
    let agreeing = [to_source("s1", &r1, "snap-s1", "s1"), to_source("s3", &r3, "snap-s3", "s3")];
    let g = fit(&model(), &agreeing, &JointTransportOptions { draws: 200, seed: 3 }).unwrap();
    assert!(!g.diagnostics.disagreement.flagged);
    assert!(g.diagnostics.disagreement.max_abs_z < 3.0);
    // A single source has no disagreement to report.
    let one = fit(&model(), &conflicting[..1], &small()).unwrap();
    assert!(one.diagnostics.disagreement.pairs.is_empty());
}

#[test]
fn learned_joint_draws_are_seeded_deterministic_and_bounded() {
    let r1 = wiggly(30, 0, 1.0, 0.09);
    let sources = [to_source("s1", &r1, "snap-s1", "s1")];
    let few = JointTransportOptions { draws: 500, seed: 9 };
    let a = fit(&model(), &sources, &few).unwrap();
    let b = fit(&model(), &sources, &few).unwrap();
    let c = fit(&model(), &sources, &JointTransportOptions { draws: 500, seed: 10 }).unwrap();
    assert_eq!(a, b);
    assert_ne!(a.draws.values, c.draws.values);
    assert!(a.draws.rng_id.contains("seed=9"));
    assert_eq!(a.posterior_mean, c.posterior_mean);
    assert!((a.diagnostics.effective_sample_size - 500.0).abs() < 1e-12);
    assert_eq!(a.diagnostics.draw_count, 500);
    assert_eq!(a.diagnostics.sampler, LEARNED_JOINT_SAMPLER);
    assert!(a.diagnostics.r_hat.is_none());
    assert_eq!(a.diagnostics.basis_rank, a.parameter_names.len());
    assert!(a.diagnostics.precision_condition.is_finite());
    assert_eq!(a.diagnostics.calibration, JointTransportCalibration::NotMeasured);
    let top = fit(&model(), &sources, &JointTransportOptions { draws: 100_000, seed: 1 }).unwrap();
    assert_eq!(top.draws.n_draws, 100_000);
    let zero = fit(&model(), &sources, &JointTransportOptions { draws: 0, seed: 1 }).unwrap_err();
    assert_eq!(zero.code, "invalid_argument");
    assert_eq!(zero.detail, DETAIL_INVALID_INPUT);
    // Draws are charged to the context's fit work limit: one operation under the quote
    // refuses, the exact quote admits and returns the draws of an unconstrained context.
    let five_hundred = JointTransportOptions { draws: 500, seed: 9 };
    let dim = a.parameter_names.len() as u64;
    let quote = 500 * dim * (dim + (sources.len() + 1) as u64);
    let refused_ctx = ExecutionContext::for_tests(1).with_fit_work_limit(quote - 1);
    let refusal = fit_learned_joint_transport(
        &identified(),
        &model(),
        &sources,
        Some(&target()),
        &five_hundred,
        &refused_ctx,
    )
    .unwrap_err();
    assert_eq!(refusal.code, "execution_resource_limit");
    assert_eq!(refusal.detail, DETAIL_TOO_MANY_DRAWS);
    let ctx = ExecutionContext::for_tests(1).with_fit_work_limit(quote);
    let admitted = fit_learned_joint_transport(
        &identified(),
        &model(),
        &sources,
        Some(&target()),
        &five_hundred,
        &ctx,
    )
    .unwrap();
    assert_eq!(admitted.draws, a.draws);
    let ctx = ExecutionContext::for_tests(1);
    ctx.cancellation.cancel();
    let refusal = fit_learned_joint_transport(
        &identified(),
        &model(),
        &sources,
        Some(&target()),
        &small(),
        &ctx,
    )
    .unwrap_err();
    assert_eq!(refusal.code, "transport_budget_cancel");
    assert_eq!(refusal.detail, DETAIL_CANCELLED);
}

#[test]
fn learned_joint_provider_record_and_effect_draws_name_the_learn_row() {
    let r1 = wiggly(30, 0, 1.0, 0.09);
    let r2 = wiggly(30, 100, 1.0, 0.09);
    let sources = [to_source("s1", &r1, "snap-s1", "s1"), to_source("s2", &r2, "snap-s2", "s2")];
    let f = fit(&model(), &sources, &small()).unwrap();
    assert_eq!(f.provider.provider, LEARNED_JOINT_PROVIDER);
    assert_eq!(f.provider.provider, "antecedent-learn");
    assert_eq!(f.provider.graph, "fixed_dag");
    assert_eq!(f.provider.query, LEARNED_JOINT_QUERY);
    assert_eq!(f.provider.basis_id, "polynomial_degree_2");
    assert_eq!(f.provider.basis_terms, ["x7", "x7^2"]);
    assert_eq!(f.provider.learn_model_id, "bayesian_basis.known_variance_gaussian");
    assert!(f.provider.learn_implementation.contains("conjugate_gaussian"));
    assert!(f.model_identity.starts_with("learned_joint_transport_v1|provider=antecedent-learn"));
    let (names, values) = f.effect_draws();
    assert_eq!(names, ["effect.source.s1", "effect.source.s2", "effect.target"]);
    assert_eq!(values.len(), 50 * 3);
}

#[test]
fn learned_joint_declaration_and_input_refusals_carry_typed_details() {
    let r1 = wiggly(30, 0, 1.0, 0.09);
    let sources = [to_source("s1", &r1, "snap-s1", "s1")];
    for graph in [TransportGraphClass::Admg, TransportGraphClass::GraphPosterior] {
        let mut m = model();
        m.graph = graph;
        let refusal = refusal_of(&m, &sources, Some(&target()));
        assert_eq!(refusal.code, "route_not_supported");
        assert_eq!(refusal.detail, DETAIL_UNSUPPORTED_GRAPH);
    }
    let mut m = model();
    m.features = vec![FEATURE + 1];
    assert_eq!(refusal_of(&m, &sources, Some(&target())).detail, DETAIL_FEATURE_MISMATCH);
    for degree in [0, 7] {
        let mut m = model();
        m.basis_degree = degree;
        assert_eq!(refusal_of(&m, &sources, Some(&target())).detail, DETAIL_INVALID_BASIS);
    }
    for dependence in [SourceDependence::OverlappingUnits, SourceDependence::Unknown] {
        let mut m = model();
        m.dependence = dependence;
        let refusal = refusal_of(&m, &sources, Some(&target()));
        assert_eq!(refusal.code, "sampling_dependence_unknown");
        assert_eq!(refusal.detail, DETAIL_SOURCE_DEPENDENCE);
    }
    let r2 = wiggly(30, 100, 1.0, 0.09);
    let both = [to_source("s1", &r1, "snap-s1", "dup"), to_source("s2", &r2, "snap-s2", "dup")];
    let refusal = refusal_of(&model(), &both, Some(&target()));
    assert_eq!(refusal.detail, DETAIL_SOURCE_DEPENDENCE);
    assert!(!refusal.failure.overlapping_ids.is_empty());
    // Priors of the wrong size, asymmetric or not positive definite.
    let mut m = model();
    m.priors.invariant = GaussianPrior::isotropic(2, 0.0, 1.0, PriorProvenance::Declared);
    let refusal = refusal_of(&m, &sources, Some(&target()));
    assert_eq!(refusal.code, "prior_dimension_mismatch");
    assert_eq!(refusal.detail, DETAIL_PRIOR_DIMENSION);
    let mut m = model();
    m.priors.invariant.covariance[0] = -1.0;
    assert_eq!(refusal_of(&m, &sources, Some(&target())).detail, DETAIL_INVALID_PRIOR);
    let mut m = model();
    let dim = m.priors.invariant.mean.len();
    m.priors.invariant.covariance[1] = 0.5;
    m.priors.invariant.covariance[dim] = 0.1;
    assert_eq!(refusal_of(&m, &sources, Some(&target())).detail, DETAIL_INVALID_PRIOR);
    // Missing law, empty target, missing source, malformed source.
    let refusal = refusal_of(&model(), &sources, None);
    assert_eq!(refusal.code, "joint_law_required");
    assert_eq!(refusal.detail, DETAIL_MISSING_LAW);
    let empty = TargetData { rows: 0, covariates: vec![vec![]], ..target() };
    assert_eq!(refusal_of(&model(), &sources, Some(&empty)).detail, DETAIL_MISSING_LAW);
    let refusal = refusal_of(&model(), &[], Some(&target()));
    assert_eq!(refusal.code, "transport_missing_evidence");
    assert_eq!(refusal.detail, DETAIL_MISSING_SOURCE);
    let mut bad = sources[0].clone();
    bad.noise_variance = 0.0;
    assert_eq!(refusal_of(&model(), &[bad], Some(&target())).detail, DETAIL_INVALID_INPUT);
    // Every detail is a plain namespaced literal.
    for detail in [
        DETAIL_CANCELLED,
        DETAIL_FEATURE_MISMATCH,
        DETAIL_FIT_FAILED,
        DETAIL_IDENTIFICATION,
        DETAIL_INVALID_BASIS,
        DETAIL_INVALID_INPUT,
        DETAIL_INVALID_PRIOR,
        DETAIL_MISSING_LAW,
        DETAIL_MISSING_SOURCE,
        DETAIL_PRIOR_DATA_OVERLAP,
        DETAIL_PRIOR_DIMENSION,
        DETAIL_RANK_DEFICIENT,
        DETAIL_SOURCE_DEPENDENCE,
        DETAIL_TOO_MANY_DRAWS,
        DETAIL_TOO_MANY_PARAMETERS,
        DETAIL_UNSUPPORTED_GRAPH,
        DETAIL_WEAK_OVERLAP,
    ] {
        assert!(detail.starts_with("learned_joint_transport."), "{detail}");
    }
}

#[test]
fn learned_joint_too_many_parameters_refuses() {
    let p = 130;
    let over: Vec<VariableId> = (0..p).map(VariableId::from_raw).collect();
    let id = TransportIdentification::Transportable {
        formula: TransportFormula::Standardize {
            over: Arc::from(over),
            source_response: factor(),
            target_law: factor(),
        },
        certificate: certificate(),
    };
    let n = 12;
    let wide_source = SourceData {
        id: "wide".into(),
        identity: DataIdentity { snapshot_digest: "w".into(), datum_ids: vec![] },
        treatment: (0..n).map(|i| i % 2 == 0).collect(),
        outcome: vec![0.0; n],
        covariates: vec![vec![0.0; n]; p as usize],
        noise_variance: 1.0,
    };
    let wide_target = TargetData {
        identity: DataIdentity { snapshot_digest: "wt".into(), datum_ids: vec![] },
        rows: 3,
        covariates: vec![vec![0.0; 3]; p as usize],
    };
    let mut m = model();
    m.features = (0..p).collect();
    // 261 parameters factor in about 18 million operations: a fit work limit of one million
    // refuses them.
    let ctx = ExecutionContext::for_tests(1).with_fit_work_limit(1_000_000);
    let refusal =
        fit_learned_joint_transport(&id, &m, &[wide_source], Some(&wide_target), &options(), &ctx)
            .unwrap_err();
    assert_eq!(refusal.code, "execution_resource_limit");
    assert_eq!(refusal.detail, DETAIL_TOO_MANY_PARAMETERS);
}
