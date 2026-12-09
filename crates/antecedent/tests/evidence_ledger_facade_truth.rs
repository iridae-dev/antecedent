//! Facade truth for the evidence ledger's syntheses: every value is published by an
//! `EvidenceLedgerSession` route and checked against the same independent oracle the
//! summary-synthesis kernel oracles use.
//!
//! * Inverse-variance pooling of y = (1, 3), v = (1, 4): estimate 7/5, variance 4/5, Q 4/5.
//! * REML on y = (0, 2, 6), v = (1, 2, 4): a brute-force maximisation of the restricted
//!   log-likelihood on a 1e-4 grid, and the bisected score root 6.1442331122877.
//! * Hierarchical borrowing with a three-point tau prior: Simpson integration of the marginal
//!   likelihood (40001 nodes), frozen in the kernel oracle.
//! * The dependence envelope against a 20001-point grid of full-matrix GLS solved by Gaussian
//!   elimination, independent of the library's closed form.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ops::Range;

use antecedent::analysis::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent::{
    BetweenStudy, BorrowingRequest, DependenceRangeRequest, EvidenceLedgerSession,
    PoolingDeclaration, PoolingRequest, StudyBuilder, StudyEstimate, StudySummary, SynthesisValue,
};
use antecedent_core::ExecutionContext;
use antecedent_stats::synthesis::{MeanPrior, TauPrior};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

/// A session with `k` studies on disjoint observation rows, so every pair is known and disjoint.
fn session_with_studies(k: u32) -> (EvidenceLedgerSession, Vec<SourceId>) {
    let mut session = StudyBuilder::evidence_ledger();
    let sources = (0..k)
        .map(|i| {
            let range: Range<u32> = i * 10..(i + 1) * 10;
            let rows: Vec<ObservationId> =
                range.map(|r| ObservationId::from_key("cohort", &r.to_le_bytes())).collect();
            session
                .add_source(
                    SourceDeclaration::new(format!("study_{i}"), SourceKind::ObservationSet)
                        .with_observations(rows),
                )
                .expect("disjoint study source")
        })
        .collect();
    (session, sources)
}

fn summaries(sources: &[SourceId], y: &[f64], v: &[f64]) -> Vec<StudySummary> {
    sources
        .iter()
        .zip(y.iter().zip(v))
        .map(|(&source, (&estimate, &variance))| StudySummary { source, estimate, variance })
        .collect()
}

/// Gaussian elimination with partial pivoting: solves `a x = b` (row-major `k x k`).
/// Deliberately unrelated to the library's Cholesky and closed-form paths.
fn solve_dense(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let mut m: Vec<Vec<f64>> = (0..k)
        .map(|i| {
            let mut row = a[i * k..(i + 1) * k].to_vec();
            row.push(b[i]);
            row
        })
        .collect();
    for col in 0..k {
        let pivot =
            (col..k).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs())).expect("pivot");
        m.swap(col, pivot);
        for row in (col + 1)..k {
            let factor = m[row][col] / m[col][col];
            for c in col..=k {
                let value = m[col][c];
                m[row][c] -= factor * value;
            }
        }
    }
    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let mut sum = m[i][k];
        for (j, &xj) in x.iter().enumerate().take(k).skip(i + 1) {
            sum -= m[i][j] * xj;
        }
        x[i] = sum / m[i][i];
    }
    x
}

/// Brute-force GLS for an equicorrelated covariance: `(estimate, variance)`.
fn brute_force_gls(y: &[f64], s: &[f64], rho: f64) -> (f64, f64) {
    let k = y.len();
    let mut cov = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            cov[i * k + j] = if i == j { s[i] * s[i] } else { rho * s[i] * s[j] };
        }
    }
    let x = solve_dense(&cov, &vec![1.0; k], k);
    let denominator: f64 = x.iter().sum();
    let estimate: f64 = x.iter().zip(y).map(|(w, v)| w * v).sum::<f64>() / denominator;
    (estimate, 1.0 / denominator)
}

/// Q = sum w (y - mu)^2 = 1 * 0.4^2 + (1/4) * 1.6^2 = 0.8 with one degree of freedom; the
/// pooled estimate is 7/5 and its variance 1/(1 + 1/4) = 4/5.
#[test]
fn pool_summaries_publishes_the_hand_inverse_variance_estimate_and_q() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.evidence_ledger_statistical_pooling"
    );
    let (mut session, sources) = session_with_studies(2);
    let outcome = session
        .pool_summaries(
            PoolingRequest {
                label: "two_studies".to_owned(),
                summaries: summaries(&sources, &[1.0, 3.0], &[1.0, 4.0]),
                replaces: None,
            },
            PoolingDeclaration::Independent,
            &ctx(),
        )
        .expect("independent disjoint studies pool");
    let SynthesisValue::FixedEffect(fit) = &outcome.value else {
        panic!("expected a fixed-effect value, got {:?}", outcome.value);
    };
    close(fit.estimate, 1.4, 1e-12, "estimate");
    close(fit.variance, 0.8, 1e-12, "variance");
    close(fit.heterogeneity_q, 0.8, 1e-12, "Q");
    assert_eq!(fit.degrees_of_freedom, 1);
    assert_eq!(outcome.value.claim_label(), "point_only");
}

/// REML on y = (0, 2, 6), v = (1, 2, 4) against a brute-force maximisation of the restricted
/// log-likelihood `-1/2 [sum log(v + t) + log W + sum w (y - mu)^2]` on a 1e-4 grid, and the
/// independently bisected score root.
#[test]
fn random_effects_reml_publishes_the_maximiser_of_a_likelihood_grid() {
    antecedent::evidence_unit!("capability", "propagation_chain.evidence_ledger_random_effects");
    let y = [0.0, 2.0, 6.0];
    let v = [1.0, 2.0, 4.0];
    let log_likelihood = |t: f64| {
        let w: Vec<f64> = v.iter().map(|a| 1.0 / (a + t)).collect();
        let total: f64 = w.iter().sum();
        let mu: f64 = w.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / total;
        -0.5 * (v.iter().map(|a| (a + t).ln()).sum::<f64>()
            + total.ln()
            + w.iter().zip(&y).map(|(a, b)| a * (b - mu) * (b - mu)).sum::<f64>())
    };
    let mut best = (0.0, f64::NEG_INFINITY);
    for step in 0..=300_000 {
        let t = f64::from(step) * 1e-4;
        let value = log_likelihood(t);
        if value > best.1 {
            best = (t, value);
        }
    }

    let (mut session, sources) = session_with_studies(3);
    let outcome = session
        .random_effects(
            PoolingRequest {
                label: "reml_three".to_owned(),
                summaries: summaries(&sources, &y, &v),
                replaces: None,
            },
            BetweenStudy::RestrictedMaximumLikelihood,
            &ctx(),
        )
        .expect("independent disjoint studies pool");
    let SynthesisValue::RandomEffects(fit) = &outcome.value else {
        panic!("expected a random-effects value, got {:?}", outcome.value);
    };
    close(fit.tau_squared, best.0, 2e-4, "REML tau^2 vs grid");
    close(fit.tau_squared, 6.144_233_112_287_695, 1e-9, "REML tau^2");
    close(fit.estimate, 2.316_509_187_449_771, 1e-9, "REML estimate");
    close(fit.variance, 2.767_495_902_004_193, 1e-9, "REML variance");
}

/// A three-point tau prior (0, 1, 3 with probabilities 0.2, 0.5, 0.3) on y = (0, 2, 6),
/// v = (1, 2, 4). The expected posterior over tau, mean, variance and first shrunken study mean
/// come from Simpson integration of the marginal likelihood over mu (flat prior, or N(1, 4)),
/// independent of the library's closed-form log marginal.
#[test]
fn hierarchical_borrowing_publishes_the_numerically_integrated_mixture() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.evidence_ledger_hierarchical_borrowing"
    );
    let y = [0.0, 2.0, 6.0];
    let v = [1.0, 2.0, 4.0];
    let prior = TauPrior { support: vec![0.0, 1.0, 3.0], probabilities: vec![0.2, 0.5, 0.3] };
    let cases = [
        (
            MeanPrior::Flat,
            [0.086_654_132_365_457_08, 0.452_320_524_159_984_25, 0.461_025_343_474_558_65],
            2.048_310_559_640_661,
            2.326_010_099_248_764,
            0.643_081_568_029_725_4,
        ),
        (
            MeanPrior::Normal { mean: 1.0, variance: 4.0 },
            [0.105_702_436_657_962_72, 0.505_806_923_033_306_8, 0.388_490_640_308_730_43],
            1.649_812_318_907_936,
            1.207_401_505_896_837_3,
            0.629_489_188_035_437_9,
        ),
    ];
    let (mut session, sources) = session_with_studies(3);
    for (index, (mean_prior, posterior, mean, variance, study_0)) in cases.into_iter().enumerate() {
        let outcome = session
            .hierarchical_borrowing(
                BorrowingRequest {
                    label: format!("borrowing_{index}"),
                    priors: Vec::new(),
                    likelihood: summaries(&sources, &y, &v),
                    mean_prior,
                    tau_prior: prior.clone(),
                    replaces: None,
                },
                &ctx(),
            )
            .expect("independent likelihood sources borrow");
        let SynthesisValue::Hierarchical(fit) = &outcome.value else {
            panic!("expected a hierarchical value, got {:?}", outcome.value);
        };
        for (a, b) in fit.tau_posterior.iter().zip(posterior) {
            close(*a, b, 1e-9, "tau posterior");
        }
        close(fit.mean, mean, 1e-9, "mean");
        close(fit.variance, variance, 1e-9, "variance");
        close(fit.study_means[0], study_0, 1e-9, "study 0 mean");
    }
}

/// The published envelope over a common correlation range against a 20001-point grid of
/// full-matrix GLS: the exact extremes are at least as extreme as any grid value and within the
/// grid's second-order resolution of the best one.
#[test]
fn dependence_range_publishes_the_extremes_of_a_brute_force_correlation_grid() {
    antecedent::evidence_unit!("capability", "propagation_chain.evidence_ledger_dependence_range");
    let cases: [(&[f64], &[f64], f64, f64); 4] = [
        (&[1.0, 3.0], &[1.0, 2.0], 0.2, 0.8),
        (&[0.5, -0.4, 1.7], &[0.6, 1.3, 2.2], -0.4, 0.7),
        (&[2.0, 1.0, 4.0, 0.0], &[1.0, 0.5, 1.5, 3.0], -0.3, 0.85),
        (&[2.0, 1.0, 4.0, 0.0], &[1.0, 0.5, 1.5, 3.0], 0.05, 0.95),
    ];
    let (mut session, sources) = session_with_studies(4);
    for (index, (y, s, lo, hi)) in cases.into_iter().enumerate() {
        let studies = sources
            .iter()
            .zip(y.iter().zip(s))
            .map(|(&source, (&estimate, &standard_error))| StudyEstimate {
                source,
                estimate,
                standard_error,
            })
            .collect();
        let outcome = session
            .dependence_range(
                DependenceRangeRequest {
                    label: format!("range_{index}"),
                    studies,
                    rho_lo: lo,
                    rho_hi: hi,
                    replaces: None,
                },
                &ctx(),
            )
            .expect("a positive-definite correlation range");
        assert_eq!(outcome.value.claim_label(), "assumption_range");
        let SynthesisValue::DependenceEnvelope(envelope) = &outcome.value else {
            panic!("expected a dependence envelope, got {:?}", outcome.value);
        };
        let mut grid_est = (f64::INFINITY, f64::NEG_INFINITY);
        let mut grid_var = (f64::INFINITY, f64::NEG_INFINITY);
        let n = 20_000;
        for step in 0..=n {
            let rho = lo + (hi - lo) * f64::from(step) / f64::from(n);
            let (e, v) = brute_force_gls(y, s, rho);
            grid_est = (grid_est.0.min(e), grid_est.1.max(e));
            grid_var = (grid_var.0.min(v), grid_var.1.max(v));
        }
        assert!(envelope.estimate_min <= grid_est.0 + 1e-12);
        assert!(envelope.estimate_max >= grid_est.1 - 1e-12);
        assert!(envelope.variance_min <= grid_var.0 + 1e-12);
        assert!(envelope.variance_max >= grid_var.1 - 1e-12);
        let slack = 1e-6;
        close(envelope.estimate_min, grid_est.0, slack, "estimate min vs grid");
        close(envelope.estimate_max, grid_est.1, slack, "estimate max vs grid");
        close(envelope.variance_min, grid_var.0, slack, "variance min vs grid");
        close(envelope.variance_max, grid_var.1, slack, "variance max vs grid");
        let (_, v) = brute_force_gls(y, s, envelope.rho_at_variance_max);
        close(v, envelope.variance_max, 1e-10, "variance at its argmax");
    }
}

/// The published pooled interval of two studies y = (1, 3), v = (1, 4): the inverse-variance
/// mean 7/5 with variance 4/5 and the Wald z interval `7/5 -+ 1.959964 sqrt(4/5)`; and of three
/// studies y = (0, 2, 6), v = (1, 2, 4) under DerSimonian-Laird the Hartung-Knapp t interval
/// built here from the definition: the random-effects mean, the Hartung-Knapp variance floored at
/// the model variance, and the Student t quantile 4.302652729911 at k - 1 = 2 degrees of freedom.
#[test]
fn pooled_interval_publishes_the_wald_z_and_hartung_knapp_t_closed_forms() {
    antecedent::evidence_unit!("capability", "propagation_chain.evidence_ledger_pooled_interval");
    let (mut session, sources) = session_with_studies(2);
    let fixed = session
        .pool_summaries(
            PoolingRequest {
                label: "two_studies".to_owned(),
                summaries: summaries(&sources, &[1.0, 3.0], &[1.0, 4.0]),
                replaces: None,
            },
            PoolingDeclaration::Independent,
            &ctx(),
        )
        .expect("independent disjoint studies pool");
    let interval = session
        .pooled_interval_in(fixed.result, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("the interval is reported");
    assert_eq!(interval.method, "wald_z");
    close(interval.level, 0.95, 1e-12, "level");
    close(interval.estimate, 1.4, 1e-12, "fixed estimate");
    let half = 1.959_963_984_540_054 * 0.8_f64.sqrt();
    close(interval.lower, 1.4 - half, 1e-9, "fixed lower");
    close(interval.upper, 1.4 + half, 1e-9, "fixed upper");

    let (y, v) = ([0.0, 2.0, 6.0], [1.0, 2.0, 4.0]);
    let k = 3.0_f64;
    let w: Vec<f64> = v.iter().map(|x| 1.0 / x).collect();
    let sw: f64 = w.iter().sum();
    let mu_w = w.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / sw;
    let q: f64 = w.iter().zip(&y).map(|(a, b)| a * (b - mu_w) * (b - mu_w)).sum();
    let sw2: f64 = w.iter().map(|a| a * a).sum();
    let tau2 = ((q - (k - 1.0)) / (sw - sw2 / sw)).max(0.0);
    let ws: Vec<f64> = v.iter().map(|x| 1.0 / (x + tau2)).collect();
    let sws: f64 = ws.iter().sum();
    let mu = ws.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / sws;
    let spread: f64 = ws.iter().zip(&y).map(|(a, b)| a * (b - mu) * (b - mu)).sum();
    let hk_variance = (spread / (k - 1.0)).max(1.0) / sws;
    let (mut session, sources) = session_with_studies(3);
    let random = session
        .random_effects(
            PoolingRequest {
                label: "three_studies".to_owned(),
                summaries: summaries(&sources, &y, &v),
                replaces: None,
            },
            BetweenStudy::DerSimonianLaird,
            &ctx(),
        )
        .expect("independent disjoint studies pool");
    let interval = session
        .pooled_interval_in(random.result, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("the interval is reported");
    assert_eq!(interval.method, "hksj_t");
    close(interval.estimate, mu, 1e-9, "random-effects estimate");
    let half = 4.302_652_729_911_275 * hk_variance.sqrt();
    close(interval.lower, mu - half, 1e-8, "random-effects lower");
    close(interval.upper, mu + half, 1e-8, "random-effects upper");
}
