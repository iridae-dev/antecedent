//! The compiled categorical posterior candidate, through its public entry point, against an
//! independent conjugate derivation.
//!
//! `antecedent::analysis::categorical_posterior_candidate::prepare` compiles a declared
//! normal-inverse-gamma model and `measured_interval` reports, for every level against the
//! reference, the posterior mean and the equal-tailed credible interval. The truth is the same
//! augmented-data derivation the kernel check pins: with the design `[1, level dummies]`, prior
//! precisions `Lambda_0 = diag(nuisance, level, ...)` and prior mean zero, the posterior mean is
//! `mu_n = Lambda_n^-1 X'y` with `Lambda_n = X'X + Lambda_0`, `a_n = a_0 + n / 2` and
//! `b_n = b_0 + (y'y - mu_n' Lambda_n mu_n) / 2`, and a contrast's marginal is Student-t with
//! `2 a_n` degrees of freedom, location `mu_n[j]` and scale `sqrt(b_n / a_n (Lambda_n^-1)_jj)`.
//! Its quantile is found here by bisection on the closed-form Student-t distribution function of
//! integer degrees of freedom, not by the product's quantile routine.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "small counts convert exactly")]

use antecedent::analysis::categorical_posterior_candidate::{
    CategoricalPosteriorCandidateRequest, CategoricalSamplingPremise, prepare,
};
use antecedent_core::categorical_candidate_contract::{
    CREDIBLE_LEVEL, LEVEL_PRECISION, NUISANCE_PRECISION, VARIANCE_SCALE, VARIANCE_SHAPE,
};
use antecedent_core::{ExecutionContext, sampling_design::SamplingDesign};
use antecedent_io::categorical_treatment_artifact::{
    CategoricalPosteriorDeclaration, CategoricalSpecWire, CategoricalTreatmentRequest,
    CovarianceKindWire, LevelScaleWire,
};

const UNIT: &str = "categorical_treatment.compiled_candidate";

/// Student-t distribution function of integer degrees of freedom `nu`, in closed form:
/// with `theta = atan(t / sqrt(nu))`, an even `nu` gives
/// `1/2 + sin(theta)/2 * sum_{k < nu/2} prod_{i <= k} (2i - 1)/(2i) cos^2(theta)`, and an odd
/// `nu` gives `1/2 + (theta + sin(theta) cos(theta) sum_{k < (nu-1)/2} prod_{i <= k}
/// (2i)/(2i + 1) cos^2(theta)) / pi`.
fn student_t_cdf(t: f64, nu: u32) -> f64 {
    let theta = (t / f64::from(nu).sqrt()).atan();
    let (s, c2) = (theta.sin(), theta.cos().powi(2));
    let (mut term, mut total) = (1.0, 1.0);
    if nu % 2 == 0 {
        for k in 1..nu / 2 {
            term *= f64::from(2 * k - 1) / f64::from(2 * k) * c2;
            total += term;
        }
        0.5 + 0.5 * s * total
    } else {
        for k in 1..(nu - 1) / 2 {
            term *= f64::from(2 * k) / f64::from(2 * k + 1) * c2;
            total += term;
        }
        let series = if nu == 1 { 0.0 } else { s * theta.cos() * total };
        0.5 + (theta + series) / std::f64::consts::PI
    }
}

/// The `p` quantile of the standard Student-t law, by bisection on [`student_t_cdf`].
fn student_t_quantile(p: f64, nu: u32) -> f64 {
    let (mut low, mut high) = (-1e3_f64, 1e3_f64);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if student_t_cdf(mid, nu) < p {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

/// Solve `a x = b` by Gaussian elimination with partial pivoting.
fn solve(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> =
        a.iter().zip(b).map(|(row, rhs)| row.iter().copied().chain([*rhs]).collect()).collect();
    for i in 0..n {
        let pivot = (i..n).max_by(|x, y| m[*x][i].abs().total_cmp(&m[*y][i].abs())).unwrap();
        m.swap(i, pivot);
        for r in 0..n {
            if r != i {
                let factor = m[r][i] / m[i][i];
                for c in i..=n {
                    m[r][c] -= factor * m[i][c];
                }
            }
        }
    }
    (0..n).map(|i| m[i][n] / m[i][i]).collect()
}

/// `(mean, lower, upper)` of every level against the reference, from the conjugate update.
fn conjugate_contrasts(levels: &[String], outcome: &[f64], declared: &[String]) -> Vec<[f64; 3]> {
    let k = declared.len();
    let design: Vec<Vec<f64>> = levels
        .iter()
        .map(|level| {
            std::iter::once(1.0)
                .chain(declared[1..].iter().map(|d| f64::from(u8::from(d == level))))
                .collect()
        })
        .collect();
    let mut precision = vec![vec![0.0; k]; k];
    for (i, row) in precision.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry = design.iter().map(|x| x[i] * x[j]).sum::<f64>();
        }
        row[i] += if i == 0 { NUISANCE_PRECISION } else { LEVEL_PRECISION };
    }
    let cross: Vec<f64> =
        (0..k).map(|i| design.iter().zip(outcome).map(|(x, y)| x[i] * y).sum()).collect();
    let mean = solve(&precision, &cross);
    let n = outcome.len() as f64;
    let shape = VARIANCE_SHAPE + 0.5 * n;
    let quadratic: f64 = (0..k)
        .flat_map(|i| (0..k).map(move |j| (i, j)))
        .map(|(i, j)| mean[i] * precision[i][j] * mean[j])
        .sum();
    let scale = VARIANCE_SCALE + 0.5 * (outcome.iter().map(|y| y * y).sum::<f64>() - quadratic);
    let nu_value = 2.0 * shape;
    assert!((nu_value - nu_value.round()).abs() < 1e-12, "integer degrees of freedom");
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "checked integer")]
    let nu = nu_value.round() as u32;
    let q = student_t_quantile(0.5 + 0.5 * CREDIBLE_LEVEL, nu);
    (1..k)
        .map(|j| {
            let unit: Vec<f64> = (0..k).map(|i| f64::from(u8::from(i == j))).collect();
            let inverse_jj = solve(&precision, &unit)[j];
            let spread = (scale / shape * inverse_jj).sqrt();
            [mean[j], mean[j] - q * spread, mean[j] + q * spread]
        })
        .collect()
}

#[test]
fn the_student_t_closed_form_matches_known_quantiles() {
    // Hand values: t_1 is Cauchy, t_2 has F(t) = 1/2 + t / (2 sqrt(t^2 + 2)).
    assert!((student_t_cdf(1.0, 1) - 0.75).abs() < 1e-15);
    let t = 1.3_f64;
    assert!((student_t_cdf(t, 2) - (0.5 + t / (2.0 * (t * t + 2.0).sqrt()))).abs() < 1e-15);
    // t_3 has F(2) = 1/2 + (atan(2 / sqrt 3) + 2 sqrt(3) / 7) / pi = 0.930337015720578.
    assert!((student_t_cdf(2.0, 3) - 0.930_337_015_720_578).abs() < 1e-12);
    // The 97.5% point at 13 degrees of freedom (scipy.stats.t: 2.1603686564610).
    assert!((student_t_quantile(0.975, 13) - 2.160_368_656_461_013).abs() < 1e-9);
}

#[test]
fn reported_contrast_intervals_equal_the_conjugate_student_t_quantiles_through_the_facade() {
    let declared: Vec<String> = ["a", "b", "c"].iter().map(|s| (*s).to_owned()).collect();
    // Three levels of 14, 12 and 16 rows interleaved; outcomes differ by level with spread.
    let mut levels = Vec::new();
    let mut outcome = Vec::new();
    let counts = [14_usize, 12, 16];
    let mut taken = [0_usize; 3];
    let mut row = 0_u32;
    while taken.iter().zip(&counts).any(|(t, c)| t < c) {
        for (index, (t, c)) in taken.iter_mut().zip(&counts).enumerate() {
            if *t < *c {
                levels.push(declared[index].clone());
                let base = [1.0, 2.5, 4.0][index];
                outcome.push(base + 0.3 * f64::from((row * 7) % 11) - 1.4);
                *t += 1;
                row += 1;
            }
        }
    }
    let rows = levels.len();
    let request = CategoricalPosteriorCandidateRequest {
        data: CategoricalTreatmentRequest {
            outcome: outcome.clone(),
            row_snapshot: "facade-truth".into(),
            adjustment: vec![],
            levels: levels.clone(),
            spec: CategoricalSpecWire {
                reference: declared[0].clone(),
                declared_levels: declared.clone(),
                scale: LevelScaleWire::Unordered,
                min_level_rows: 2,
                pairwise: vec![],
                monotonicity: None,
                covariance: CovarianceKindWire::ModelBased,
            },
        },
        posterior: CategoricalPosteriorDeclaration {
            level_precision: LEVEL_PRECISION,
            nuisance_precision: NUISANCE_PRECISION,
            variance_shape: VARIANCE_SHAPE,
            variance_scale: VARIANCE_SCALE,
            credible_level: CREDIBLE_LEVEL,
        },
        sampling: CategoricalSamplingPremise {
            design: SamplingDesign::IndependentSubjectTrajectories,
            subject_ids: (0..rows).map(|i| format!("subject-{i}")).collect(),
        },
    };
    let ctx = ExecutionContext::for_tests(7);
    let candidate = prepare(request, &ctx).unwrap();
    let support = candidate.plan_view().unit_support().expect("the route is bound to a unit");
    assert_eq!(support.unit(), UNIT);
    let measured = candidate.measured_interval(&ctx).unwrap();
    antecedent::evidence_unit!("capability", UNIT);
    let scalars = &measured.report().scalars;
    let expected = conjugate_contrasts(&levels, &outcome, &declared);
    assert_eq!(scalars.len(), expected.len());
    for (scalar, (want, level)) in scalars.iter().zip(expected.iter().zip(&declared[1..])) {
        assert_eq!(scalar.name, format!("{level}_minus_a"));
        assert!((scalar.level - CREDIBLE_LEVEL).abs() < 1e-15, "{}", scalar.name);
        assert!(
            (scalar.point - want[0]).abs() <= 1e-8,
            "{} mean {} vs {}",
            scalar.name,
            scalar.point,
            want[0]
        );
        assert!(
            (scalar.lower - want[1]).abs() <= 1e-8,
            "{} lower {} vs {}",
            scalar.name,
            scalar.lower,
            want[1]
        );
        assert!(
            (scalar.upper - want[2]).abs() <= 1e-8,
            "{} upper {} vs {}",
            scalar.name,
            scalar.upper,
            want[2]
        );
    }
}
