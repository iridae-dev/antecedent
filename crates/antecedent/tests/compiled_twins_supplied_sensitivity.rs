//! The compiled sensitivity ranges of supplied evidence against the direct kernel calls, and
//! against values computed here without the kernels.
//!
//! * `MatchedDesignSensitivity`: Rosenbaum bounds of matched pairs (`rosenbaum_range`), of a
//!   vector of matched designs (`rosenbaum_vector_range`) and of matched sets
//!   (`matched_sets_upper_p` on the grid, then `matched_sets_break_even`). The twins assert bit
//!   equality with the direct calls on the same inputs. The independent checks enumerate every
//!   sign vector of the pairs (the exact signed-rank law under `Gamma`, with average ranks
//!   computed here), so the bound at `Gamma = 1` is the exact permutation p-value, and every
//!   binary hidden covariate of a matched set (the worst-case expectation under `Gamma`).
//! * `SuppliedEstimateEValue`: E-values of a supplied ratio estimate (`evalue_range`), of a vector
//!   of estimates (`evalue_vector_range`, `component_evalue_range`) and of posterior draws
//!   (`evalue_posterior_range`, `component_evalue_posterior_range`). The independent checks are
//!   the closed form `RR + sqrt(RR (RR - 1))` of `VanderWeele` and Ding (2017) with the
//!   odds-ratio and hazard-ratio conversions, the bounding factor `s^2 / (2 s - 1)`, and the
//!   posterior median and retention probability counted here.
//!
//! * `SuppliedMsmParameterSensitivity`: the exposure parameters of a marginal structural model
//!   fitted to supplied outcomes, exposure columns and subject weights (`msm_parameter_fit`, then
//!   `component_ovb_range` under the marginal structural setting). The independent checks are
//!   the weighted least-squares slope, the heteroskedasticity-robust (HC1) error and the
//!   effective degrees of freedom `(sum w)^2 / sum w^2 - p` written out here for a weighted
//!   simple regression and for an orthogonal two-column design, with the partial R^2 `t^2 / (t^2
//!   + dof)` and the robustness value `(sqrt(f^4 + 4 f^2) - f^2) / 2`, `f = t / sqrt(dof)`, of
//!   Cinelli and Hazlett (2020).
//!
//! These ranges are assumption ranges of the supplied evidence; there is no calibration basis to
//! compare.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::manual_midpoint,
    reason = "the fixtures are small; the oracle enumerates at most a few dozen pairs and writes the mid-rank as the textbook does"
)]

use antecedent::analysis::supplied_sensitivity_programs::{
    MatchedDesign, MatchedSensitivityOutcome, OvbBenchmark, SuppliedEValueOutcome,
    SuppliedEstimate, SuppliedMediation, SuppliedMediationOutcome, SuppliedMsmParameters,
    SuppliedMsmParametersOutcome, SuppliedOvb, SuppliedOvbOutcome, SuppliedPosteriorPredictive,
    SuppliedPriorSensitivity, TerminalError, compile_matched_design_sensitivity,
    compile_supplied_estimate_evalue, compile_supplied_mediation_sensitivity,
    compile_supplied_msm_parameter_sensitivity, compile_supplied_omitted_variable_bias,
    compile_supplied_posterior_predictive_target, compile_supplied_prior_sensitivity_target,
};
use antecedent_core::ExecutionContext;
use antecedent_validate::target_native::{RefutationTarget, TargetFamily, TargetQuadrant};
use antecedent_validate::{
    ComponentModel, EffectInterval, EffectScale, LinearAdjustmentSummary, MatchedSet,
    MatchedSetScore, MediationComponent, MediationComponents, MediationPath, MediationPaths,
    MediationSensitivitySummary, component_ovb_range, msm_parameter_fit,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x5355_5050)
}

fn target(family: TargetFamily, quadrant: TargetQuadrant, labels: &[&str]) -> RefutationTarget {
    RefutationTarget::new(family, quadrant, labels.iter().copied(), [7_u8; 32]).unwrap()
}

fn scalar_target() -> RefutationTarget {
    target(TargetFamily::ScalarAverageEffect, TargetQuadrant::STATIC_FREQUENTIST, &["effect"])
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
}

// ------------------------------------------------------------------ matched designs

/// Pair differences with ties, a zero and both signs.
const PAIRS: [f64; 13] = [1.5, -0.5, 2.0, 2.0, 0.0, 3.1, -1.5, 0.7, 4.2, 2.6, -2.6, 0.9, 1.1];

/// The exact upper-bound p-value of the signed-rank statistic under `gamma`, by enumerating
/// every sign vector of the non-zero pairs with average ranks of `|d|` computed here.
fn enumerated_bound(differences: &[f64], gamma: f64) -> f64 {
    let nonzero: Vec<f64> = differences.iter().copied().filter(|d| *d != 0.0).collect();
    let n = nonzero.len();
    let ranks: Vec<f64> = nonzero
        .iter()
        .map(|d| {
            let below = nonzero.iter().filter(|e| e.abs() < d.abs()).count() as f64;
            let tied = nonzero
                .iter()
                .filter(|e| antecedent_test_support::bits_eq(e.abs(), d.abs()))
                .count() as f64;
            below + (tied + 1.0) / 2.0
        })
        .collect();
    let observed: f64 = nonzero.iter().zip(&ranks).filter(|(d, _)| **d > 0.0).map(|(_, r)| r).sum();
    let p = gamma / (1.0 + gamma);
    let mut total = 0.0;
    for mask in 0_u32..(1 << n) {
        let positives = mask.count_ones() as i32;
        let statistic: f64 = (0..n).filter(|i| mask & (1 << i) != 0).map(|i| ranks[i]).sum();
        if statistic >= observed {
            total += p.powi(positives) * (1.0 - p).powi(n as i32 - positives);
        }
    }
    total
}

fn sets() -> Vec<MatchedSet> {
    vec![
        MatchedSet { outcomes: vec![5.0, 1.0, 2.0], treated: 0 },
        MatchedSet { outcomes: vec![3.0, 4.0, 0.0, 1.5], treated: 1 },
        MatchedSet { outcomes: vec![2.0, 2.5], treated: 1 },
        MatchedSet { outcomes: vec![6.0, 0.5, 1.0], treated: 0 },
    ]
}

#[test]
fn the_gamma_one_bound_is_the_exact_signed_rank_permutation_p_value() {
    antecedent::evidence_unit!("capability", "design_based.matched_design_sensitivity");
    let gammas = vec![1.0, 1.5, 2.0, 3.0];
    let program = compile_matched_design_sensitivity(
        MatchedDesign::Pairs {
            target: scalar_target(),
            differences: PAIRS.to_vec(),
            gammas: gammas.clone(),
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    let MatchedSensitivityOutcome::Pairs { analysis, range } = program.execute(&ctx()).unwrap()
    else {
        panic!("a matched-pair outcome");
    };
    assert_eq!(analysis.pairs, 12);
    assert!(analysis.exact);
    for &(gamma, p) in &analysis.grid {
        let expected = enumerated_bound(&PAIRS, gamma);
        assert!(close(p, expected, 1e-12), "gamma {gamma}: {p} against {expected}");
    }
    // At Gamma = 1 the bound is the randomization p-value: the share of the 2^12 equally likely
    // sign vectors whose statistic reaches the observed one.
    let permutation = enumerated_bound(&PAIRS, 1.0);
    assert!(close(analysis.grid[0].1, permutation, 1e-12));
    assert!(close(range.tested[0].target, permutation, 1e-12));
    // The break-even Gamma is where the enumerated bound crosses alpha.
    let star = analysis.gamma_break_even.unwrap();
    assert!(enumerated_bound(&PAIRS, star) <= 0.05 + 1e-12);
    assert!(enumerated_bound(&PAIRS, star * 1.001) > 0.05);
    // All positive pairs: the bound is (Gamma / (1 + Gamma))^n.
    let program = compile_matched_design_sensitivity(
        MatchedDesign::Pairs {
            target: scalar_target(),
            differences: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            gammas: vec![1.0, 2.0],
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    let MatchedSensitivityOutcome::Pairs { analysis, .. } = program.execute(&ctx()).unwrap() else {
        panic!("a matched-pair outcome");
    };
    assert!(close(analysis.grid[0].1, 0.5_f64.powi(6), 1e-15));
    assert!(close(analysis.grid[1].1, (2.0_f64 / 3.0).powi(6), 1e-15));
}

#[test]
fn matched_sets_follow_the_randomization_moments_and_the_worst_hidden_covariate() {
    antecedent::evidence_unit!("capability", "design_based.matched_design_sensitivity");
    let program = compile_matched_design_sensitivity(
        MatchedDesign::Sets {
            sets: sets(),
            score: MatchedSetScore::Outcomes,
            gammas: vec![1.0, 2.5],
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    let MatchedSensitivityOutcome::Sets { grid, .. } = program.execute(&ctx()).unwrap() else {
        panic!("a matched-set outcome");
    };
    // The statistic is the treated units' outcomes: 5 + 4 + 2.5 + 6.
    antecedent_test_support::assert_bits_eq(grid[0].statistic, 17.5);
    // Gamma = 1: each set's treated unit is uniform, so the moments are the set means and the
    // population variances.
    let mut mean = 0.0;
    let mut variance = 0.0;
    for set in sets() {
        let n = set.outcomes.len() as f64;
        let m = set.outcomes.iter().sum::<f64>() / n;
        mean += m;
        variance += set.outcomes.iter().map(|y| (y - m) * (y - m)).sum::<f64>() / n;
    }
    assert!(close(grid[0].expectation, mean, 1e-12));
    assert!(close(grid[0].variance, variance, 1e-12));
    // Gamma = 2.5: the worst-case expectation of each set is the largest mean over every binary
    // hidden covariate u (not constant), the treated unit drawn with odds Gamma^u.
    let gamma = 2.5;
    let worst: f64 = sets()
        .iter()
        .map(|set| {
            let n = set.outcomes.len();
            (1_u32..(1 << n) - 1)
                .map(|mask| {
                    let w: Vec<f64> =
                        (0..n).map(|i| if mask & (1 << i) != 0 { gamma } else { 1.0 }).collect();
                    let total: f64 = w.iter().sum();
                    w.iter().zip(&set.outcomes).map(|(w, y)| w * y).sum::<f64>() / total
                })
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .sum();
    assert!(close(grid[1].expectation, worst, 1e-12));
}

// ------------------------------------------------------------------ supplied estimates

fn ratio(estimate: f64, lower: f64, upper: f64) -> EffectInterval {
    EffectInterval::Ratio { estimate, lower: Some(lower), upper: Some(upper) }
}

fn evalue_of(rr: f64) -> f64 {
    let rr = if rr >= 1.0 { rr } else { 1.0 / rr };
    rr + (rr * (rr - 1.0)).sqrt()
}

#[test]
fn ratio_evalues_are_the_closed_form_of_vanderweele_and_ding() {
    antecedent::evidence_unit!("capability", "propagation_chain.supplied_estimate_e_value");
    let run = |interval: EffectInterval, scale: EffectScale| {
        let program = compile_supplied_estimate_evalue(
            SuppliedEstimate::Scalar { target: scalar_target(), interval, scale },
            &ctx(),
        )
        .unwrap();
        let SuppliedEValueOutcome::Scalar { bounds, range } = program.execute(&ctx()).unwrap()
        else {
            panic!("a scalar outcome");
        };
        (bounds, range)
    };
    // A harmful risk ratio: E = RR + sqrt(RR (RR - 1)), the limit nearest the null is the lower.
    let (bounds, range) = run(ratio(3.9, 1.8, 8.7), EffectScale::RiskRatio);
    assert!(close(bounds.point, 3.9 + (3.9_f64 * 2.9).sqrt(), 1e-12));
    assert!(close(bounds.limit.unwrap(), 1.8 + (1.8_f64 * 0.8).sqrt(), 1e-12));
    assert!(close(range.break_even.unwrap(), bounds.point, 0.0));
    // At confounder strength s the worst-case adjusted risk ratio is RR / (s^2 / (2 s - 1)),
    // capped at the null.
    for point in range.tested.iter() {
        let s: f64 = point.parameter;
        let factor = s * s / (2.0 * s - 1.0);
        assert!(close(point.target, (3.9 / factor).max(1.0), 1e-12), "strength {s}");
        assert!(close(point.test.unwrap(), (1.8 / factor).max(1.0), 1e-12), "strength {s}");
    }
    // A protective risk ratio reads its reciprocal and its upper limit.
    let (bounds, _) = run(ratio(0.4, 0.2, 0.8), EffectScale::RiskRatio);
    assert!(close(bounds.point, evalue_of(1.0 / 0.4), 1e-12));
    assert!(close(bounds.limit.unwrap(), evalue_of(1.0 / 0.8), 1e-12));
    // An interval containing the null has limit E-value 1.
    let (bounds, _) = run(ratio(1.6, 0.9, 2.8), EffectScale::RiskRatio);
    assert_eq!(bounds.limit.map(f64::to_bits), Some(1.0_f64.to_bits()));
    // A common-outcome odds ratio converts by its square root.
    let (bounds, _) = run(ratio(4.0, 2.25, 9.0), EffectScale::OddsRatio { common_outcome: true });
    assert!(close(bounds.point, evalue_of(2.0), 1e-12));
    assert!(close(bounds.limit.unwrap(), evalue_of(1.5), 1e-12));
    // A common-outcome hazard ratio converts by (1 - 0.5^sqrt(HR)) / (1 - 0.5^sqrt(1 / HR)).
    let hr = 2.0_f64;
    let rr = (1.0 - 0.5_f64.powf(hr.sqrt())) / (1.0 - 0.5_f64.powf((1.0 / hr).sqrt()));
    let (bounds, _) = run(
        EffectInterval::Ratio { estimate: hr, lower: None, upper: None },
        EffectScale::HazardRatio { common_outcome: true },
    );
    assert!(close(bounds.risk_ratio, rr, 1e-12));
    assert!(close(bounds.point, evalue_of(rr), 1e-12));
    assert_eq!(bounds.limit, None);
}

#[test]
fn posterior_evalues_read_the_median_and_the_counted_retention() {
    antecedent::evidence_unit!("capability", "propagation_chain.supplied_estimate_e_value");
    // 2001 risk-ratio draws exp(-0.2005 + 0.001 i): the median is exp(0.7995) and 1800 draws
    // lie above the null.
    let draws: Vec<f64> = (0..=2000).map(|i| (-0.2005 + 0.001 * f64::from(i)).exp()).collect();
    let program = compile_supplied_estimate_evalue(
        SuppliedEstimate::Posterior {
            target: target(
                TargetFamily::ConditionalEffect,
                TargetQuadrant::STATIC_BAYESIAN,
                &["a"],
            ),
            draws: vec![draws.clone()],
            scale: EffectScale::RiskRatio,
            level: 0.9,
            model: None,
        },
        &ctx(),
    )
    .unwrap();
    let SuppliedEValueOutcome::Posterior { summary, range } = program.execute(&ctx()).unwrap()
    else {
        panic!("a posterior outcome");
    };
    let median = (-0.2005_f64 + 0.001 * 1000.0).exp();
    assert!(close(summary.median_risk_ratio[0], median, 1e-12));
    assert!(close(summary.bounds[0].point, evalue_of(median), 1e-12));
    assert!(close(range.break_even.unwrap(), evalue_of(median), 1e-12));
    // The 5% quantile of the equally spaced draws is draw 100.
    let lower = (-0.2005_f64 + 0.1).exp();
    assert!(close(summary.credible_interval[0].0, lower, 1e-9));
    // At strength 1 (no confounding) the retention is the share of draws above the null; at
    // strength s a draw is retained when it stays above the bounding factor s^2 / (2 s - 1).
    for &(strength, probability) in &summary.retention {
        let factor = strength * strength / (2.0 * strength - 1.0);
        let kept = draws.iter().filter(|rr| **rr / factor > 1.0).count();
        assert!(close(probability, kept as f64 / 2001.0, 1e-15), "strength {strength}");
    }
    assert!(close(summary.retention[0].1, 1800.0 / 2001.0, 1e-15));
}

// ------------------------------------------------------------------ supplied summaries

fn lin(estimate: f64, standard_error: f64, dof: f64) -> LinearAdjustmentSummary {
    LinearAdjustmentSummary::new(estimate, standard_error, dof).unwrap()
}

/// The robustness value of Cinelli and Hazlett: with `f = t / sqrt(dof)`, the equal partial R2 of
/// a confounder that explains the whole estimate away is `(sqrt(f^4 + 4 f^2) - f^2) / 2`; the
/// formula is even in `f`.
fn robustness_value(summary: &LinearAdjustmentSummary) -> f64 {
    let f = summary.estimate / summary.standard_error / summary.dof.sqrt();
    0.5 * ((f.powi(4) + 4.0 * f * f).sqrt() - f * f)
}

/// The worst-case bias `se sqrt(dof) sqrt(R2yz R2dz / (1 - R2dz))` of a confounder.
fn worst_bias(summary: &LinearAdjustmentSummary, r2dz: f64, r2yz: f64) -> f64 {
    summary.standard_error * summary.dof.sqrt() * (r2yz * r2dz / (1.0 - r2dz)).sqrt()
}

#[test]
fn supplied_summaries_reproduce_the_published_robustness_values_and_the_benchmark_closed_form() {
    antecedent::evidence_unit!("capability", "design_based.supplied_omitted_variable_bias");
    // Cinelli and Hazlett (2020) Darfur summary statistics.
    let given = lin(0.097_315_82, 0.023_256_54, 783.0);
    let benchmarks = vec![
        OvbBenchmark { covariate: "age".into(), r2_treatment: 0.05, r2_outcome: 0.1 },
        OvbBenchmark { covariate: "income".into(), r2_treatment: 0.12, r2_outcome: 0.02 },
    ];
    let program = compile_supplied_omitted_variable_bias(
        SuppliedOvb::Scalar {
            target: scalar_target(),
            summary: given,
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
            benchmarks: benchmarks.clone(),
            kd: 2.0,
            ky: None,
        },
        &ctx(),
    )
    .unwrap();
    let SuppliedOvbOutcome::Scalar { benchmarks: adjusted, range, .. } =
        program.execute(&ctx()).unwrap()
    else {
        panic!("a scalar outcome");
    };
    // The published robustness values, and the closed form behind the first.
    assert!((range.break_even.unwrap() - 0.1388).abs() < 5e-5);
    assert!((range.break_even_significance.unwrap() - 0.0763).abs() < 5e-5);
    assert!(close(range.break_even.unwrap(), robustness_value(&given), 1e-12));
    // An extreme confounder explaining 5% of the residual treatment variance reverses the
    // estimate; at 1% it does not. Every tested point is the estimate less the worst-case bias.
    let at = |strength: f64| {
        range.tested.iter().find(|p| (p.parameter - strength).abs() < 1e-12).unwrap().target
    };
    assert!(at(0.05) < 0.0);
    assert!(at(0.01) > 0.0);
    for point in range.tested.iter() {
        let adjusted_estimate = given.estimate - worst_bias(&given, point.parameter, 1.0);
        assert!(close(point.target, adjusted_estimate, 1e-9), "strength {}", point.parameter);
    }
    // Benchmarks: R2dz = kd r2d / (1 - r2d), and a confounder kd times as strong as the covariate
    // in the treatment and ky = kd times in the outcome moves the estimate by its worst-case bias.
    assert_eq!(adjusted.len(), benchmarks.len());
    for (adjustment, benchmark) in adjusted.iter().zip(&benchmarks) {
        let (kd, r2d) = (2.0, benchmark.r2_treatment);
        assert_eq!(adjustment.covariate, benchmark.covariate);
        assert!(close(adjustment.bound.r2dz, kd * r2d / (1.0 - r2d), 1e-12));
        let r2zx = kd * r2d * r2d / ((1.0 - kd * r2d) * (1.0 - r2d));
        let eta = (kd.sqrt() + r2zx.sqrt()) / (1.0 - r2zx).sqrt();
        let r2yz = (eta * eta * benchmark.r2_outcome / (1.0 - benchmark.r2_outcome)).min(1.0);
        assert!(close(adjustment.bound.r2yz, r2yz, 1e-12));
        let bias = worst_bias(&given, adjustment.bound.r2dz, adjustment.bound.r2yz);
        assert!(close(adjustment.adjusted_estimate, given.estimate - bias, 1e-12));
    }
}

#[test]
fn supplied_vectors_are_read_at_the_weakest_coordinate_by_the_closed_form_robustness_value() {
    antecedent::evidence_unit!("capability", "design_based.supplied_omitted_variable_bias");
    let vector = target(
        TargetFamily::ConditionalEffect,
        TargetQuadrant::STATIC_FREQUENTIST,
        &["young", "old"],
    );
    let summaries = vec![lin(0.8, 0.2, 120.0), lin(-0.5, 0.15, 90.0)];
    let program = compile_supplied_omitted_variable_bias(
        SuppliedOvb::Vector {
            target: vector,
            summaries: summaries.clone(),
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
            model: None,
        },
        &ctx(),
    )
    .unwrap();
    let SuppliedOvbOutcome::Vector { range, .. } = program.execute(&ctx()).unwrap() else {
        panic!("a vector outcome");
    };
    let weakest = summaries.iter().map(robustness_value).fold(f64::INFINITY, f64::min);
    assert!(close(range.break_even.unwrap(), weakest, 1e-12));
    // Each tested point is the smallest share of an estimate left across the coordinates.
    for point in range.tested.iter() {
        let share = summaries
            .iter()
            .map(|s| 1.0 - worst_bias(s, point.parameter, 1.0) / s.estimate.abs())
            .fold(f64::INFINITY, f64::min);
        assert!(close(point.target, share, 1e-9), "strength {}", point.parameter);
    }
}

// ------------------------------------------------------------------ supplied mediation

/// The average causal mediation effect of Imai, Keele and Yamamoto (2010, Theorem 2).
fn acme(beta: f64, sigma_total: f64, sigma_mediator: f64, rho_tilde: f64, rho: f64) -> f64 {
    beta * sigma_total / sigma_mediator
        * (rho_tilde - rho * ((1.0 - rho_tilde * rho_tilde) / (1.0 - rho * rho)).sqrt())
}

fn mediation_summary(beta: f64, rho: f64) -> MediationSensitivitySummary {
    MediationSensitivitySummary {
        beta_mediator: beta,
        sigma_total: 1.2,
        sigma_mediator: 0.9,
        rho_tilde: rho,
    }
}

#[test]
fn supplied_mediation_components_follow_the_imai_keele_yamamoto_closed_form() {
    antecedent::evidence_unit!("capability", "design_based.supplied_mediation_sensitivity");
    let vector =
        target(TargetFamily::Mediation, TargetQuadrant::STATIC_FREQUENTIST, &["near", "far"]);
    // (beta, rho_tilde, total effect) per coordinate.
    let rows = [(0.6, 0.1, 0.9), (0.4, -0.2, 0.7)];
    let coordinates: Vec<MediationComponents> = rows
        .iter()
        .map(|&(beta, rho, total)| {
            MediationComponents::new(mediation_summary(beta, rho), total).unwrap()
        })
        .collect();
    let effect = |component: MediationComponent, (beta, rho_tilde, total): (f64, f64, f64), rho| {
        let indirect = acme(beta, 1.2, 0.9, rho_tilde, rho);
        match component {
            MediationComponent::Indirect => indirect,
            MediationComponent::Direct => total - indirect,
        }
    };
    for component in [MediationComponent::Indirect, MediationComponent::Direct] {
        let program = compile_supplied_mediation_sensitivity(
            SuppliedMediation::Components {
                target: vector.clone(),
                coordinates: coordinates.clone(),
                component,
            },
            &ctx(),
        )
        .unwrap();
        let SuppliedMediationOutcome::Components { range, .. } = program.execute(&ctx()).unwrap()
        else {
            panic!("a components outcome");
        };
        // The tested value is the smallest share of the effect at rho = 0 left across coordinates.
        for point in range.tested.iter() {
            let share = rows
                .iter()
                .map(|&row| {
                    let base = effect(component, row, 0.0);
                    base.signum() * effect(component, row, point.parameter) / base.abs()
                })
                .fold(f64::INFINITY, f64::min);
            assert!(close(point.target, share, 1e-12), "rho {}", point.parameter);
        }
        // The break-even is the correlation of smallest magnitude at which a coordinate's
        // effect is zero: rho_tilde for the indirect effect; for the direct effect the rho at
        // which the indirect effect equals the total effect.
        let mut nearest = f64::INFINITY;
        for &row in &rows {
            let (beta, rho_tilde, total) = row;
            let root = match component {
                MediationComponent::Indirect => rho_tilde,
                MediationComponent::Direct => {
                    let scale = beta * 1.2 / 0.9;
                    let w = (rho_tilde - total / scale) / (1.0 - rho_tilde * rho_tilde).sqrt();
                    w / (1.0 + w * w).sqrt()
                }
            };
            assert!(effect(component, row, root).abs() < 1e-12, "{component:?} at {root}");
            if root.abs() < nearest.abs() {
                nearest = root;
            }
        }
        assert!(close(range.break_even.unwrap(), nearest, 1e-12), "{component:?}");
    }
}

#[test]
fn supplied_mediation_posteriors_of_constant_draws_are_the_closed_form() {
    antecedent::evidence_unit!("capability", "design_based.supplied_mediation_sensitivity");
    let posterior_target = RefutationTarget::new(
        TargetFamily::Mediation,
        TargetQuadrant::STATIC_BAYESIAN,
        ["near", "far"],
        [7_u8; 32],
    )
    .unwrap();
    // Every draw of a coordinate is the same summary, so each posterior quantile is that
    // summary's closed-form effect and the joint probability is zero or one.
    let rows = [(0.6, 0.1), (0.4, 0.2)];
    let constant = |value: f64| vec![value; 40];
    let beta_mediator: Vec<Vec<f64>> = rows.iter().map(|r| constant(r.0)).collect();
    let rho_tilde: Vec<Vec<f64>> = rows.iter().map(|r| constant(r.1)).collect();
    let sigma_total = vec![constant(1.2); 2];
    let sigma_mediator = vec![constant(0.9); 2];
    let total_effect = vec![constant(0.9); 2];
    let program = compile_supplied_mediation_sensitivity(
        SuppliedMediation::Posterior {
            target: posterior_target,
            beta_mediator,
            sigma_total,
            sigma_mediator,
            rho_tilde,
            total_effect,
            component: MediationComponent::Indirect,
            level: 0.9,
        },
        &ctx(),
    )
    .unwrap();
    let SuppliedMediationOutcome::Posterior { range } = program.execute(&ctx()).unwrap() else {
        panic!("a posterior outcome");
    };
    for point in range.tested.iter() {
        let shares: Vec<f64> = rows
            .iter()
            .map(|&(beta, rt)| {
                acme(beta, 1.2, 0.9, rt, point.parameter) / acme(beta, 1.2, 0.9, rt, 0.0)
            })
            .collect();
        let share = shares.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(close(point.target, share, 1e-9), "rho {}", point.parameter);
        let kept = if shares.iter().all(|s| *s > 0.0) { 1.0 } else { 0.0 };
        assert_eq!(point.test, Some(kept), "rho {}", point.parameter);
    }
    // The first coordinate's effect reaches zero at rho = rho_tilde = 0.1, the nearest.
    assert!((range.break_even.unwrap() - 0.1).abs() < 1e-9);
    assert!((range.break_even_significance.unwrap() - 0.1).abs() < 1e-9);
}

#[test]
fn supplied_mediation_paths_break_even_at_the_closed_form_robustness_values() {
    type PathPick = fn(&MediationPaths) -> LinearAdjustmentSummary;
    fn treatment_mediator(p: &MediationPaths) -> LinearAdjustmentSummary {
        p.treatment_mediator
    }
    fn mediator_outcome(p: &MediationPaths) -> LinearAdjustmentSummary {
        p.mediator_outcome
    }
    fn treatment_outcome(p: &MediationPaths) -> LinearAdjustmentSummary {
        p.treatment_outcome
    }
    let vector =
        target(TargetFamily::Mediation, TargetQuadrant::STATIC_FREQUENTIST, &["near", "far"]);
    let paths = vec![
        MediationPaths {
            treatment_mediator: lin(0.6, 0.12, 150.0),
            mediator_outcome: lin(0.5, 0.1, 150.0),
            treatment_outcome: lin(0.3, 0.11, 150.0),
        },
        MediationPaths {
            treatment_mediator: lin(0.45, 0.1, 140.0),
            mediator_outcome: lin(0.4, 0.09, 140.0),
            treatment_outcome: lin(0.25, 0.1, 140.0),
        },
    ];
    antecedent::evidence_unit!("capability", "design_based.supplied_mediation_sensitivity");
    let run = |path: MediationPath| {
        let program = compile_supplied_mediation_sensitivity(
            SuppliedMediation::Paths {
                target: vector.clone(),
                coordinates: paths.clone(),
                path,
                q: 1.0,
                alpha: 0.05,
                r2yz_extreme: 1.0,
            },
            &ctx(),
        )
        .unwrap();
        let SuppliedMediationOutcome::Paths { range, .. } = program.execute(&ctx()).unwrap() else {
            panic!("a paths outcome");
        };
        range
    };
    let select: [(MediationPath, PathPick); 3] = [
        (MediationPath::TreatmentMediator, treatment_mediator),
        (MediationPath::MediatorOutcome, mediator_outcome),
        (MediationPath::TreatmentOutcome, treatment_outcome),
    ];
    for (path, pick) in select {
        let range = run(path);
        let weakest =
            paths.iter().map(|p| robustness_value(&pick(p))).fold(f64::INFINITY, f64::min);
        assert!(close(range.break_even.unwrap(), weakest, 1e-12), "{path:?}");
        for point in range.tested.iter() {
            let share = paths
                .iter()
                .map(|p| {
                    let s = pick(p);
                    1.0 - worst_bias(&s, point.parameter, 1.0) / s.estimate
                })
                .fold(f64::INFINITY, f64::min);
            assert!(close(point.target, share, 1e-9), "{path:?} strength {}", point.parameter);
        }
    }
    // The product of the two paths of the indirect effect vanishes when either does, so at
    // q = 1 the break-even is the smaller of their robustness values at the weakest coordinate.
    let indirect = run(MediationPath::Indirect);
    let weakest = paths
        .iter()
        .flat_map(|p| {
            [robustness_value(&p.treatment_mediator), robustness_value(&p.mediator_outcome)]
        })
        .fold(f64::INFINITY, f64::min);
    assert!((indirect.break_even.unwrap() - weakest).abs() < 1e-9);
}

// ------------------------------------------------------------------ supplied target checks

#[test]
fn a_supplied_prior_shift_is_the_hand_computed_standardised_mean_shift() {
    antecedent::evidence_unit!("capability", "design_based.supplied_prior_sensitivity_target");
    let target = target(TargetFamily::WorldValued, TargetQuadrant::STATIC_BAYESIAN, &["a"]);
    // Baseline draws 0..4 have mean 2 and sample variance 10 / 4; the alternatives have means 3
    // and 5, so the largest shift is 3 / sqrt(2.5) baseline standard deviations.
    let baseline = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let alternatives: Vec<(std::sync::Arc<str>, Vec<f64>)> = vec![
        ("near".into(), vec![1.0, 2.0, 3.0, 4.0, 5.0]),
        ("far".into(), vec![3.0, 4.0, 5.0, 6.0, 7.0]),
    ];
    let shift = 3.0 / 2.5_f64.sqrt();
    for (tolerance, passes) in [(2.0, true), (1.0, false)] {
        let program = compile_supplied_prior_sensitivity_target(
            SuppliedPriorSensitivity::new(
                target.clone(),
                baseline.clone(),
                alternatives.clone(),
                tolerance,
            ),
            &ctx(),
        )
        .unwrap();
        let report = program.execute(&ctx()).unwrap();
        assert!(close(report.statistic.value, shift, 1e-8), "tolerance {tolerance}");
        assert_eq!(report.passed, passes, "tolerance {tolerance}");
        assert_eq!(report.replicates, 2);
        assert!(close(report.original[0], 2.0, 1e-12));
        assert!(close(report.refuted[0], 5.0, 1e-12));
        assert_eq!(report.failure.as_deref().is_some_and(|text| text.contains("`far`")), !passes);
    }
}

#[test]
fn a_supplied_predictive_tail_is_the_empirical_fraction_with_inclusive_ties() {
    antecedent::evidence_unit!("capability", "design_based.supplied_posterior_predictive_target");
    let target = target(TargetFamily::WorldValued, TargetQuadrant::STATIC_BAYESIAN, &["a"]);
    // Every draw is zero, so the residuals are the replicates: variance (1 + .25 + .25 + 1) / 3,
    // the observed discrepancy 1 / variance = 1.2, and the replicates at -1 and 1 are as far as
    // the observed one while those at -0.5 and 0.5 are not: a tail fraction of 2 / 4.
    let draws = vec![0.0; 4];
    let replicated = vec![-1.0, -0.5, 0.5, 1.0];
    for (alpha, passes) in [(0.5, true), (0.51, false)] {
        let program = compile_supplied_posterior_predictive_target(
            SuppliedPosteriorPredictive::new(
                target.clone(),
                vec![1.0],
                draws.clone(),
                replicated.clone(),
                alpha,
            ),
            &ctx(),
        )
        .unwrap();
        let report = program.execute(&ctx()).unwrap();
        assert_eq!(report.statistic.p_value, Some(0.5), "alpha {alpha}");
        assert!(close(report.statistic.value, 1.2, 1e-8), "alpha {alpha}");
        assert_eq!(report.passed, passes, "alpha {alpha}");
        assert_eq!(report.replicates, 4);
        assert!(close(report.original[0], 0.0, 1e-12));
        assert!(close(report.refuted[0], 1.0, 1e-12));
    }
}

// ------------------------------------------------------------------ supplied marginal structural model rows

/// The robustness value `RV_1` of a coefficient with `t` statistic `t` and `dof` residual degrees
/// of freedom: `(sqrt(f^4 + 4 f^2) - f^2) / 2` with `f = |t| / sqrt(dof)`.
fn robustness_value_of(t: f64, dof: f64) -> f64 {
    let f = (t / dof.sqrt()).abs();
    ((f.powi(4) + 4.0 * f * f).sqrt() - f * f) / 2.0
}

fn run_msm(rows: SuppliedMsmParameters) -> SuppliedMsmParametersOutcome {
    let program = compile_supplied_msm_parameter_sensitivity(rows, &ctx()).unwrap();
    program.execute(&ctx()).unwrap()
}

#[test]
fn a_weighted_simple_regression_has_the_closed_form_slope_robust_error_and_robustness_value() {
    antecedent::evidence_unit!("capability", "design_based.supplied_msm_parameter_sensitivity");
    let x: Vec<f64> = (0..12).map(|i| f64::from(i % 4)).collect();
    let y = vec![1.2, 1.9, 3.4, 3.8, 0.7, 2.6, 2.9, 4.4, 1.5, 2.2, 2.7, 4.9];
    // Weights 0.5, 1, 1.5, 2 repeated three times: sum 15, sum of squares 22.5, so the
    // effective sample size is 15^2 / 22.5 = 10 and the residual degrees of freedom are 10 - 2.
    let w: Vec<f64> = (0..12).map(|i| 0.5 + 0.5 * f64::from(i % 4)).collect();
    let n = 12.0;
    let total: f64 = w.iter().sum();
    let xbar = w.iter().zip(&x).map(|(w, x)| w * x).sum::<f64>() / total;
    let ybar = w.iter().zip(&y).map(|(w, y)| w * y).sum::<f64>() / total;
    let sxx: f64 = w.iter().zip(&x).map(|(w, x)| w * (x - xbar).powi(2)).sum();
    let sxy: f64 = (0..12).map(|i| w[i] * (x[i] - xbar) * (y[i] - ybar)).sum();
    let slope = sxy / sxx;
    let intercept = ybar - slope * xbar;
    // The slope row of (X' W X)^-1 x_i is (x_i - xbar_w) / Sxx_w, so the sandwich is
    // sum w_i^2 e_i^2 (x_i - xbar_w)^2 / Sxx_w^2, scaled by n / (n - p) (HC1).
    let meat: f64 = (0..12)
        .map(|i| {
            let residual = y[i] - intercept - slope * x[i];
            (w[i] * residual * (x[i] - xbar)).powi(2)
        })
        .sum();
    let standard_error = (meat / (sxx * sxx) * n / (n - 2.0)).sqrt();
    let dof = total * total / w.iter().map(|w| w * w).sum::<f64>() - 2.0;
    assert!(close(dof, 8.0, 1e-12));

    let rows = SuppliedMsmParameters::new(
        scalar_target(),
        y.clone(),
        vec![x.clone()],
        w.clone(),
        1.0,
        0.05,
        1.0,
    );
    let outcome = run_msm(rows);
    let [summary] = outcome.summaries.as_slice() else {
        panic!("one exposure parameter");
    };
    assert!(close(summary.estimate, slope, 1e-10));
    assert!(close(summary.standard_error, standard_error, 1e-10));
    assert!(close(summary.dof, dof, 1e-12));
    let t = slope / standard_error;
    assert!(close(summary.partial_r2_treatment(), t * t / (t * t + dof), 1e-10));
    let rv = robustness_value_of(t, dof);
    assert!(close(summary.robustness_value(1.0, None), rv, 1e-10));
    assert!(close(outcome.range.break_even.unwrap(), rv, 1e-9));

    // The kernels' own results, bit for bit.
    let direct = msm_parameter_fit(&y, std::slice::from_ref(&x), &w).unwrap();
    assert_eq!(outcome.summaries, direct);
    let range = component_ovb_range(
        scalar_target(),
        &direct,
        1.0,
        0.05,
        1.0,
        ComponentModel::MarginalStructural,
    )
    .unwrap();
    assert_eq!(outcome.range, range);
    // Another weighting scheme is another fit: the supplied weights are the model's.
    let squared: Vec<f64> = w.iter().map(|w| w * w).collect();
    let other = run_msm(SuppliedMsmParameters::new(
        scalar_target(),
        y,
        vec![x],
        squared,
        1.0,
        0.05,
        1.0,
    ));
    assert_ne!(other.summaries[0].estimate.to_bits(), summary.estimate.to_bits());
}

#[test]
fn orthogonal_exposure_columns_decouple_and_the_range_is_read_at_the_weakest_parameter() {
    antecedent::evidence_unit!("capability", "design_based.supplied_msm_parameter_sensitivity");
    // Two +-1 columns orthogonal to each other and to the intercept, unit weights: each slope is
    // sum(x_j y) / 8, the robust variance of slope j is sum(e^2) / 64 times 8 / 5 (HC1, p = 3),
    // and the residual degrees of freedom are 8 - 3.
    let x1 = vec![1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
    let x2 = vec![1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
    let y = vec![2.1, 2.9, 1.2, 1.8, 3.3, 4.1, 0.4, 1.3];
    let b1 = -0.1375;
    let b2 = 0.9625;
    let intercept = 17.1 / 8.0;
    let sum_squares: f64 = (0..8)
        .map(|i| (y[i] - intercept - b1 * x1[i] - b2 * x2[i]).powi(2))
        .sum();
    let standard_error = (sum_squares / 64.0 * 8.0 / 5.0).sqrt();
    let two_columns = target(
        TargetFamily::JointContrast,
        TargetQuadrant::STATIC_FREQUENTIST,
        &["period[0]", "period[1]"],
    );
    let outcome = run_msm(SuppliedMsmParameters::new(
        two_columns.clone(),
        y.clone(),
        vec![x1.clone(), x2.clone()],
        vec![1.0; 8],
        1.0,
        0.05,
        1.0,
    ));
    let [first, second] = outcome.summaries.as_slice() else {
        panic!("two exposure parameters");
    };
    assert!(close(first.estimate, b1, 1e-12));
    assert!(close(second.estimate, b2, 1e-12));
    for summary in [first, second] {
        assert!(close(summary.standard_error, standard_error, 1e-10));
        assert!(close(summary.dof, 5.0, 1e-12));
    }
    let rvs: Vec<f64> = [b1, b2]
        .iter()
        .map(|b| robustness_value_of(b / standard_error, 5.0))
        .collect();
    assert!(rvs[0] < rvs[1], "the near-zero parameter is the weakest");
    assert!(close(outcome.range.break_even.unwrap(), rvs[0], 1e-9));

    // The columns follow the target's label order: swapping them swaps the parameters.
    let swapped = run_msm(SuppliedMsmParameters::new(
        two_columns,
        y.clone(),
        vec![x2.clone(), x1.clone()],
        vec![1.0; 8],
        1.0,
        0.05,
        1.0,
    ));
    assert!(close(swapped.summaries[0].estimate, b2, 1e-12));
    assert!(close(swapped.summaries[1].estimate, b1, 1e-12));
    assert!(close(swapped.range.break_even.unwrap(), rvs[0], 1e-9));

    // The kernels refuse what they refuse: a negative weight is the direct fit's refusal.
    let mut weights = vec![1.0; 8];
    weights[3] = -1.0;
    let direct = msm_parameter_fit(&y, &[x1.clone(), x2.clone()], &weights).unwrap_err();
    let program = compile_supplied_msm_parameter_sensitivity(
        SuppliedMsmParameters::new(
            target(
                TargetFamily::JointContrast,
                TargetQuadrant::STATIC_FREQUENTIST,
                &["period[0]", "period[1]"],
            ),
            y,
            vec![x1, x2],
            weights,
            1.0,
            0.05,
            1.0,
        ),
        &ctx(),
    )
    .unwrap();
    let refusal = program.execute(&ctx()).unwrap_err();
    let TerminalError::Kernel(error) = refusal else {
        panic!("the kernel's own refusal, not the compiler's");
    };
    assert_eq!(error.to_string(), direct.to_string());
}
