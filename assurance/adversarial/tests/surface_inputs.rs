//! Entry points that take plain numbers, rows or bytes refuse what their documentation says they
//! refuse, and the input types that feed them refuse invalid values and keep the identity their
//! documentation promises under a reordering it calls immaterial.
//!
//! Every case states its rule from the documented `# Errors` of the entry it exercises
//! (mismatched lengths, empty input, non-finite values and probabilities outside their open
//! interval are refused with a typed error; a source that is not the canonical encoding is
//! refused) and checks it on constructed inputs; no expected value comes from an earlier output.
//! A valid control accompanies each refusal so a refusal is never read from an input that fails
//! for another reason, and each refusal names the rule it breaks by the text of its error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated)]

use antecedent::analysis::{
    self, predictive_assessment, sample_split_effect, sample_split_parent_set_effect,
};
use antecedent::estimate::longitudinal_regime::SubjectHistories;
use antecedent::estimate::policy_value::{
    BinaryIpwDesign, BinaryPolicyDesign, BinaryPolicyLimits, MultiActionIpwDesign,
    MultiActionLimits,
};
use antecedent::estimate::survival::{KnownCensoring, SurvivalEndpoint, SurvivalRows};
use antecedent::{decision_evidence, estimate, validate};
use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_io::adaptive_inference_result_artifact::AdaptiveInferenceResultArtifact;
use antecedent_io::choice_inference_result_artifact::ChoiceInferenceResultArtifact;
use antecedent_io::measured_inference::cohort_interval::{CohortIntervalArtifactWire, FitRowsWire};
use antecedent_io::measured_inference::count_fitted_interval::CountFittedIntervalArtifactWire;
use antecedent_io::measured_inference::split_effect::SplitEffectSource;
use antecedent_io::measured_inference::split_parent_set_effect::{
    ParentSetEffectSource, Transformation,
};
use antecedent_stats::result_law::{
    GaussianLaw, LawForm, MomentsLaw, NormalityBasis, Operation, ResultLaw, ResultLawError,
};
use antecedent_validate::attrition_bounds;
use antecedent_validate::msm_sensitivity::{MsmOutcomeLaw, MsmStratum, msm_ate_bounds_at};
use antecedent_validate::omitted_variable_bias::{self, LinearAdjustmentSummary};
use antecedent_validate::rosenbaum::{MatchedSet, MatchedSetScore, matched_sets_upper_p};

fn ctx() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

/// Whether `result` is a refusal whose error text names `needle`.
fn refused_with<T, E: std::fmt::Display>(result: Result<T, E>, needle: &str) -> bool {
    match result {
        Ok(_) => false,
        Err(error) => error.to_string().contains(needle),
    }
}

fn wave(n: usize, phase: f64) -> Vec<f64> {
    (0..n).map(|i| (i as f64 * phase).sin()).collect()
}

fn alternating(n: usize) -> Vec<bool> {
    (0..n).map(|i| i % 2 == 0).collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

#[test]
fn randomized_attrition_retains_assignment_denominators() {
    let assignment = [0, 0, 1, 1];
    let outcomes = [Some(0.0), None, Some(1.0), None];
    let bounds =
        attrition_bounds::randomized_attrition_bounds(&assignment, &outcomes, [0.0, 1.0], None)
            .unwrap();
    assert_eq!(bounds.arm_sizes, [2, 2]);
    assert_eq!(bounds.arm_observed, [1, 1]);
    assert_eq!(bounds.identified_set.lower.to_bits(), 0.0_f64.to_bits());
    assert_eq!(bounds.identified_set.upper.to_bits(), 1.0_f64.to_bits());
    assert!(refused_with(
        attrition_bounds::randomized_attrition_bounds(&assignment, &outcomes, [0.0, 0.75], None),
        "inside the declared support"
    ));
}

#[test]
fn ovb_contour_checks_partial_r_squared_grid() {
    let summary = LinearAdjustmentSummary::new(1.0, 0.25, 16.0).unwrap();
    let contour =
        omitted_variable_bias::ovb_contour(&summary, &[0.0, 0.25], &[0.0, 0.5], 0.05).unwrap();
    assert_eq!(contour.points.len(), 4);
    assert_eq!(contour.points[0].adjusted_estimate.to_bits(), summary.estimate.to_bits());
    assert_eq!(contour.points[1].r2yz.to_bits(), 0.5_f64.to_bits());
    assert_eq!(contour.points[2].r2dz.to_bits(), 0.25_f64.to_bits());
    assert!(omitted_variable_bias::ovb_contour(&summary, &[0.0, 1.0], &[0.0, 0.5], 0.05).is_err());
}

#[test]
fn result_law_sampling_requires_a_sampling_form() {
    let mut rng = CausalRng::from_seed(12);
    let gaussian = ResultLaw::Gaussian(
        GaussianLaw::new(vec![2.0], &[0.0], NormalityBasis::DeclaredModelLaw).unwrap(),
    );
    let draws = ResultLaw::sample(&gaussian, 4, &mut rng, &ctx()).unwrap();
    assert_eq!(
        draws.values().iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        vec![2.0_f64.to_bits(); 4]
    );
    let moments = ResultLaw::Moments(MomentsLaw::new(vec![2.0], &[0.0]).unwrap());
    assert!(matches!(
        ResultLaw::sample(&moments, 4, &mut rng, &ctx()),
        Err(ResultLawError::UndeclaredOperation {
            form: LawForm::Moments,
            operation: Operation::Sample
        })
    ));
}

#[test]
fn conformal_consumer_rejects_an_invalid_artifact() {
    let refusal = antecedent::analysis::conformal_interval::consume_conformal_interval_artifact(
        b"not an artifact",
        None,
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::conformal_interval::INVALID_ARTIFACT
    );
}

// -- randomized effect rows --------------------------------------------------------------------

/// Rows that are empty, misaligned, non-finite, without both arms or with an assignment
/// probability outside the open unit interval are refused by every randomized-effect kernel; the
/// well-formed rows of each are the control.
#[test]
fn randomized_effect_rows_that_cannot_be_analysed_are_refused() {
    // ANCOVA: aligned rows, a covariate, finite values, both arms observed.
    let n = 12;
    let outcome = wave(n, 0.7);
    let assignment = alternating(n);
    let covariate: Vec<f64> = (0..n).map(|i| ((i * 5) % 7) as f64).collect();
    let covariates = [covariate.as_slice()];
    assert!(estimate::ancova::fit_ancova(&outcome, &assignment, &covariates).is_ok());
    assert!(refused_with(
        estimate::ancova::fit_ancova(&outcome, &assignment, &[&covariate[..n - 1]]),
        "aligned rows"
    ));
    assert!(refused_with(
        estimate::ancova::fit_ancova(&outcome, &assignment, &[]),
        "at least one covariate"
    ));
    let mut not_finite = outcome.clone();
    not_finite[3] = f64::NAN;
    assert!(refused_with(
        estimate::ancova::fit_ancova(&not_finite, &assignment, &covariates),
        "must be finite"
    ));
    assert!(refused_with(
        estimate::ancova::fit_ancova(&outcome, &vec![true; n], &covariates),
        "treated and control"
    ));

    // The 2x2 factorial: equal non-zero lengths, finite outcomes, probabilities in (0, 1).
    let m = 8;
    let y = wave(m, 0.9);
    let a: Vec<bool> = (0..m).map(|i| i % 2 == 0).collect();
    let b: Vec<bool> = (0..m).map(|i| (i / 2) % 2 == 0).collect();
    let half = vec![0.5; m];
    assert!(
        estimate::factorial_bernoulli::estimate_factorial_2x2(&y, &a, &b, &half, &half).is_ok()
    );
    assert!(refused_with(
        estimate::factorial_bernoulli::estimate_factorial_2x2(&[], &[], &[], &[], &[]),
        "non-zero length"
    ));
    assert!(refused_with(
        estimate::factorial_bernoulli::estimate_factorial_2x2(&y, &a, &b, &half, &half[..m - 1]),
        "non-zero length"
    ));
    let mut y_bad = y.clone();
    y_bad[0] = f64::INFINITY;
    assert!(refused_with(
        estimate::factorial_bernoulli::estimate_factorial_2x2(&y_bad, &a, &b, &half, &half),
        "outcomes must be finite"
    ));
    for bad in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
        let mut p = half.clone();
        p[2] = bad;
        assert_eq!(
            estimate::factorial_bernoulli::estimate_factorial_2x2(&y, &a, &b, &p, &half).err(),
            Some("both factor assignment probabilities must be strictly between zero and one"),
            "factor A probability {bad}"
        );
        assert_eq!(
            estimate::factorial_bernoulli::estimate_factorial_2x2(&y, &a, &b, &half, &p).err(),
            Some("both factor assignment probabilities must be strictly between zero and one"),
            "factor B probability {bad}"
        );
    }

    // Stratified Neyman: each block needs two treated and two control units.
    let blocks = vec!["a", "a", "a", "a", "b", "b", "b", "b"];
    let t = [true, true, false, false, true, true, false, false];
    let y8 = wave(8, 1.3);
    assert!(
        estimate::randomized_neyman::stratified_neyman_effect(&y8, &t, blocks.as_slice()).is_ok()
    );
    let none: &[&str] = &[];
    assert!(refused_with(
        estimate::randomized_neyman::stratified_neyman_effect(&[], &[], none),
        "non-zero length"
    ));
    assert!(refused_with(
        estimate::randomized_neyman::stratified_neyman_effect(&y8, &t, &blocks[..7]),
        "non-zero length"
    ));
    let mut y8_bad = y8.clone();
    y8_bad[5] = f64::NAN;
    assert!(refused_with(
        estimate::randomized_neyman::stratified_neyman_effect(&y8_bad, &t, blocks.as_slice()),
        "outcomes must be finite"
    ));
    let one_treated = [true, false, false, false, true, true, false, false];
    assert!(refused_with(
        estimate::randomized_neyman::stratified_neyman_effect(&y8, &one_treated, blocks.as_slice()),
        "at least two treated and two control"
    ));

    // CUPED with a known propensity: compatible rows, a covariate with spread, propensity in (0, 1).
    let cov: Vec<f64> = (0..8).map(|i| ((i * 3) % 5) as f64).collect();
    let asg = alternating(8);
    assert!(estimate::randomized_scores::cuped_ht_effect(&y8, &cov, &asg, &[0.5]).is_ok());
    assert!(refused_with(
        estimate::randomized_scores::cuped_ht_effect(&y8[..1], &cov[..1], &asg[..1], &[0.5]),
        "compatible rows"
    ));
    assert!(refused_with(
        estimate::randomized_scores::cuped_ht_effect(&y8, &cov, &asg, &[0.5, 0.5]),
        "compatible rows"
    ));
    let mut cov_bad = cov.clone();
    cov_bad[1] = f64::NAN;
    assert!(refused_with(
        estimate::randomized_scores::cuped_ht_effect(&y8, &cov_bad, &asg, &[0.5]),
        "must be finite"
    ));
    assert!(refused_with(
        estimate::randomized_scores::cuped_ht_effect(&y8, &[2.0; 8], &asg, &[0.5]),
        "non-zero variance"
    ));
    for bad in [0.0, 1.0, f64::NAN] {
        assert_eq!(
            estimate::randomized_scores::cuped_ht_effect(&y8, &cov, &asg, &[bad]).err(),
            Some("assignment propensities must be strictly between zero and one"),
            "propensity {bad}"
        );
    }

    // The exact Bernoulli randomization test: one to twenty rows, propensity in (0, 1).
    let y6 = wave(6, 0.45);
    let asg6 = alternating(6);
    let exact = estimate::randomized_scores::bernoulli_exact_randomization_test(&y6, &asg6, &[0.5])
        .expect("six aligned rows");
    assert_eq!(exact.allocations, 64, "every allocation of six units is enumerated");
    assert!(exact.p_value > 0.0 && exact.p_value <= 1.0);
    assert!(refused_with(
        estimate::randomized_scores::bernoulli_exact_randomization_test(&[], &[], &[0.5]),
        "aligned rows and propensities"
    ));
    assert!(refused_with(
        estimate::randomized_scores::bernoulli_exact_randomization_test(
            &wave(21, 0.45),
            &alternating(21),
            &[0.5]
        ),
        "aligned rows and propensities"
    ));
    assert!(refused_with(
        estimate::randomized_scores::bernoulli_exact_randomization_test(&y6, &asg6[..5], &[0.5]),
        "aligned rows and propensities"
    ));
    for bad in [0.0, 1.0, f64::NAN] {
        assert!(
            refused_with(
                estimate::randomized_scores::bernoulli_exact_randomization_test(&y6, &asg6, &[bad]),
                "strictly between zero and one"
            ),
            "propensity {bad}"
        );
    }

    // The switchback ITT answers `None` for invalid rows, fewer than two sequences or an arm
    // observed nowhere; two sequences of alternating periods are the control.
    let ids: Vec<&str> = (0..8).map(|i| if i < 4 { "s0" } else { "s1" }).collect();
    let sy = wave(8, 0.6);
    let sa = alternating(8);
    let sp = vec![0.5; 8];
    assert!(estimate::switchback::switchback_itt(&sy, &sa, &sp, &ids).is_some());
    assert!(estimate::switchback::switchback_itt(&[], &[], &[], &[]).is_none(), "no rows");
    assert!(estimate::switchback::switchback_itt(&sy, &sa, &sp[..7], &ids).is_none());
    for bad in [0.0, 1.0, f64::NAN] {
        let mut p = sp.clone();
        p[3] = bad;
        assert!(
            estimate::switchback::switchback_itt(&sy, &sa, &p, &ids).is_none(),
            "probability {bad}"
        );
    }
    let mut sy_bad = sy.clone();
    sy_bad[2] = f64::INFINITY;
    assert!(estimate::switchback::switchback_itt(&sy_bad, &sa, &sp, &ids).is_none());
    let mut blank = ids.clone();
    blank[6] = "";
    assert!(estimate::switchback::switchback_itt(&sy, &sa, &sp, &blank).is_none());
    assert!(
        estimate::switchback::switchback_itt(&sy, &sa, &sp, &["s0"; 8]).is_none(),
        "one sequence"
    );
    assert_eq!(
        estimate::switchback::switchback_itt(&sy, &[true; 8], &sp, &ids),
        None,
        "no control period anywhere"
    );
}

// -- cluster totals, the quantile grid and the raw contrast -------------------------------------

/// Cluster totals and rows are refused when empty, misaligned, non-finite or without two clusters
/// in an arm; the centred adjustment follows its stated formula; the quantile grid and the raw
/// contrast refuse misaligned rows, non-finite outcomes and arms with too few rows.
#[test]
fn cluster_and_quantile_inputs_that_cannot_be_analysed_are_refused() {
    // Y_c - coefficient * (X_c - n_c * X_bar) with X_bar the mean over all rows.
    let outcome = [1.0, 2.0, 3.0];
    let pre = [2.0, 1.0, 3.0];
    let sizes = [1_usize, 2, 3];
    let adjusted = decision_evidence::centered_fixed_cuped_totals(&outcome, &pre, &sizes, 0.5)
        .expect("aligned finite totals");
    // X_bar = 6 / 6 = 1, so the centred covariate totals are 1, -1 and 0.
    for (got, want) in adjusted.iter().zip([0.5, 2.5, 3.0]) {
        assert!(close(*got, want), "{got} vs {want}");
    }
    let unchanged = decision_evidence::centered_fixed_cuped_totals(&outcome, &pre, &sizes, 0.0)
        .expect("a zero coefficient");
    assert_eq!(unchanged, outcome.to_vec(), "no coefficient, no adjustment");
    assert!(decision_evidence::centered_fixed_cuped_totals(&[], &[], &[], 0.5).is_none());
    assert!(
        decision_evidence::centered_fixed_cuped_totals(&outcome, &pre[..2], &sizes, 0.5).is_none()
    );
    assert_eq!(
        decision_evidence::centered_fixed_cuped_totals(&outcome, &pre, &[1, 0, 3], 0.5),
        None,
        "a cluster with no rows"
    );
    assert!(
        decision_evidence::centered_fixed_cuped_totals(&outcome, &pre, &sizes, f64::NAN).is_none()
    );
    assert!(
        decision_evidence::centered_fixed_cuped_totals(&[1.0, f64::NAN, 3.0], &pre, &sizes, 0.5)
            .is_none()
    );

    // Per-row arm means and their difference: the treated arm minus the control arm.
    let totals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let assigned = [true, true, true, false, false, false];
    let totals_row: &[f64] = &totals;
    let contrast = decision_evidence::complete_cluster_joint_contrast(&[totals_row], &assigned, 12)
        .expect("three clusters in each arm");
    // The arm means of the totals are 2 and 5, each scaled by clusters / rows = 1/2.
    assert!(close(contrast.effects[0], -1.5), "{}", contrast.effects[0]);
    let flipped_assignment = [false, false, false, true, true, true];
    let flipped =
        decision_evidence::complete_cluster_joint_contrast(&[totals_row], &flipped_assignment, 12)
            .expect("the arms swapped");
    assert!(close(flipped.effects[0], 1.5), "the contrast is treated minus control");
    assert!(decision_evidence::complete_cluster_joint_contrast(&[], &assigned, 12).is_none());
    assert!(
        decision_evidence::complete_cluster_joint_contrast(&[totals_row], &assigned, 0).is_none()
    );
    assert!(
        decision_evidence::complete_cluster_joint_contrast(
            &[totals_row],
            &[true, false, false, false, false, false],
            12
        )
        .is_none(),
        "one treated cluster"
    );
    // Two clusters in each arm are enough: the arm variances have one degree of freedom each.
    let two_each: &[f64] = &[1.0, 2.0, 4.0, 6.0];
    let smallest = decision_evidence::complete_cluster_joint_contrast(
        &[two_each],
        &[true, true, false, false],
        8,
    );
    assert_eq!(
        smallest.as_ref().map(|result| (result.treated_clusters, result.control_clusters)),
        Some((2, 2)),
        "two clusters in each arm are sufficient"
    );
    let smallest = smallest.expect("two clusters in each arm");
    // Arm means 1.5 and 5, scaled by clusters / rows = 1/2.
    assert!(close(smallest.effects[0], -1.75), "{}", smallest.effects[0]);
    assert!(
        decision_evidence::complete_cluster_joint_contrast(&[&totals[..5]], &assigned, 12)
            .is_none(),
        "totals of another length than the assignment"
    );
    let mut with_nan = totals;
    with_nan[4] = f64::NAN;
    let nan_row: &[f64] = &with_nan;
    assert!(
        decision_evidence::complete_cluster_joint_contrast(&[nan_row], &assigned, 12).is_none()
    );

    // The declared-grid quantile effect.
    let n = 40;
    let rows: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let treated = alternating(n);
    let grid = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0];
    assert!(
        analysis::published_randomized_quantile_on_grid(&rows, &treated, &grid, 0.5, &ctx())
            .is_ok()
    );
    assert!(
        analysis::published_randomized_quantile_on_grid(
            &rows,
            &treated[..n - 1],
            &grid,
            0.5,
            &ctx()
        )
        .is_err(),
        "outcome and treatment must align"
    );
    let mut rows_bad = rows.clone();
    rows_bad[7] = f64::NAN;
    assert!(
        analysis::published_randomized_quantile_on_grid(&rows_bad, &treated, &grid, 0.5, &ctx())
            .is_err(),
        "a non-finite outcome"
    );
    let few_treated: Vec<bool> = (0..n).map(|i| i < 5).collect();
    let error =
        analysis::published_randomized_quantile_on_grid(&rows, &few_treated, &grid, 0.5, &ctx())
            .err();
    let refusal = error.and_then(|error| match error {
        antecedent::CausalError::Estimate(error) => Some(error),
        _ => None,
    });
    assert_eq!(
        refusal,
        Some(antecedent_estimate::EstimationError::refused_detail(
            "positivity_violated",
            antecedent_core::reason_details::randomized_quantile_effect::ARM_TOO_SMALL,
            "the randomized quantile needs at least ten rows in each arm",
        )),
        "an arm with fewer than ten rows"
    );

    // The unadjusted contrast: complete rows, a 0/1 treatment, both arms populated.
    let y = [1.0, 2.0, 4.0, 3.0, 5.0, 6.0];
    let t = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    assert!(estimate::raw_contrast(&y, &t, &ctx()).is_ok());
    assert!(refused_with(
        estimate::raw_contrast(&[], &[], &ctx()),
        "non-empty and of equal length"
    ));
    assert!(refused_with(
        estimate::raw_contrast(&y, &t[..5], &ctx()),
        "non-empty and of equal length"
    ));
    assert!(refused_with(
        estimate::raw_contrast(&[1.0, f64::NAN, 4.0, 3.0, 5.0, 6.0], &t, &ctx()),
        "non-finite"
    ));
    assert!(refused_with(
        estimate::raw_contrast(&y, &[1.0, 0.0, 0.5, 0.0, 1.0, 0.0], &ctx()),
        "coded exactly 0 or 1"
    ));
    assert!(refused_with(
        estimate::raw_contrast(&y, &[1.0; 6], &ctx()),
        "a treatment arm has no rows"
    ));
}

// -- panels, matched sets and pooled draws ------------------------------------------------------

struct Panel {
    outcomes: Vec<f64>,
    subjects: Vec<String>,
    periods: Vec<i64>,
    cohorts: Vec<i64>,
}

/// Four subjects over periods 1..=3: two adopt in period 2, two are never treated.
fn staggered_panel() -> Panel {
    let mut panel = Panel { outcomes: vec![], subjects: vec![], periods: vec![], cohorts: vec![] };
    for subject in 0..4_i64 {
        for period in 1..=3_i64 {
            let adopted = subject < 2 && period >= 2;
            panel.outcomes.push(subject as f64 + period as f64 + if adopted { 1.0 } else { 0.0 });
            panel.subjects.push(format!("s{subject}"));
            panel.periods.push(period);
            panel.cohorts.push(if subject < 2 { 2 } else { 0 });
        }
    }
    panel
}

fn group_time(panel: &Panel) -> Result<usize, &'static str> {
    estimate::staggered_event_study::group_time_att(
        &panel.outcomes,
        panel.subjects.as_slice(),
        &panel.periods,
        &panel.cohorts,
        panel.subjects.as_slice(),
    )
    .map(|rows| rows.len())
}

/// A balanced panel with never-treated controls and an observed baseline is estimated; a panel
/// that is empty, unbalanced, without controls or baseline, with repeated observations or with a
/// cohort that changes within a subject is refused. Matched sets and pooled draws refuse empty,
/// unequal, non-binary or uninformative input, and pooling needs two draws.
#[test]
fn panel_matched_set_and_pooled_inputs_that_cannot_be_analysed_are_refused() {
    let panel = staggered_panel();
    assert!(group_time(&panel).is_ok_and(|rows| rows > 0), "the balanced panel is estimated");
    let empty: &[String] = &[];
    assert!(refused_with(
        estimate::staggered_event_study::group_time_att(&[], empty, &[], &[], empty),
        "equal non-zero length"
    ));

    let mut no_control = staggered_panel();
    no_control.cohorts.iter_mut().for_each(|c| *c = 2);
    assert!(refused_with(group_time(&no_control), "never-treated controls"));

    let mut period_zero = staggered_panel();
    period_zero.periods[0] = 0;
    assert!(refused_with(group_time(&period_zero), "positive integers"));

    let mut repeated = staggered_panel();
    repeated.periods[1] = repeated.periods[0];
    assert!(refused_with(group_time(&repeated), "exactly one observation per period"));

    let mut unbalanced = staggered_panel();
    unbalanced.outcomes.pop();
    unbalanced.subjects.pop();
    unbalanced.periods.pop();
    unbalanced.cohorts.pop();
    assert!(refused_with(group_time(&unbalanced), "balanced panel"));

    let mut no_baseline = staggered_panel();
    for row in 0..no_baseline.cohorts.len() {
        if no_baseline.cohorts[row] == 2 {
            no_baseline.cohorts[row] = 1;
        }
    }
    assert!(refused_with(group_time(&no_baseline), "pre-treatment baseline"));

    let mut drifting = staggered_panel();
    drifting.cohorts[1] = 3;
    assert!(refused_with(group_time(&drifting), "constant within each subject"));

    let mut not_finite = staggered_panel();
    not_finite.outcomes[4] = f64::NAN;
    assert!(refused_with(group_time(&not_finite), "must be finite"));

    // Matched case-control sets: stratum, case (1 = case) and exposed (1 = exposed) rows.
    let pair = |case_exposed: bool, control_exposed: bool| -> [(f64, f64); 2] {
        [(1.0, f64::from(u8::from(case_exposed))), (0.0, f64::from(u8::from(control_exposed)))]
    };
    let build = |pairs: &[(bool, bool)]| -> (Vec<String>, Vec<f64>, Vec<f64>) {
        let mut strata = vec![];
        let mut case = vec![];
        let mut exposed = vec![];
        for (k, (a, b)) in pairs.iter().enumerate() {
            for (y, x) in pair(*a, *b) {
                strata.push(format!("m{k}"));
                case.push(y);
                exposed.push(x);
            }
        }
        (strata, case, exposed)
    };
    let mixed: Vec<(bool, bool)> = [(true, false); 4]
        .into_iter()
        .chain([(false, true); 2])
        .chain([(true, true), (false, false)])
        .collect();
    let (strata, case, exposed) = build(&mixed);
    let estimated = estimate::conditional_odds_ratio(&strata, &case, &exposed, &ctx())
        .expect("discordant pairs of both directions");
    assert!(estimated.odds_ratio.is_finite() && estimated.odds_ratio > 0.0);
    // The listing order of the rows is immaterial: sets are grouped by their label.
    let (mut rs, mut rc, mut re) = (strata.clone(), case.clone(), exposed.clone());
    rs.reverse();
    rc.reverse();
    re.reverse();
    let reordered = estimate::conditional_odds_ratio(&rs, &rc, &re, &ctx()).expect("same sets");
    assert!(close(estimated.log_odds_ratio, reordered.log_odds_ratio));
    assert!(refused_with(
        estimate::conditional_odds_ratio(&[], &[], &[], &ctx()),
        "non-empty and of equal length"
    ));
    assert!(refused_with(
        estimate::conditional_odds_ratio(&strata, &case, &exposed[..15], &ctx()),
        "non-empty and of equal length"
    ));
    let mut fractional = exposed.clone();
    fractional[0] = 0.5;
    assert!(refused_with(
        estimate::conditional_odds_ratio(&strata, &case, &fractional, &ctx()),
        "exactly 0 or 1"
    ));
    let (cs, cc, ce) = build(&[(true, true), (false, false), (true, true)]);
    assert!(refused_with(
        estimate::conditional_odds_ratio(&cs, &cc, &ce, &ctx()),
        antecedent_core::reason_details::matched_case_control::NO_INFORMATIVE_SETS
    ));
    let (ds, dc, de) = build(&[(true, false), (true, false)]);
    assert!(refused_with(
        estimate::conditional_odds_ratio(&ds, &dc, &de, &ctx()),
        antecedent_core::reason_details::matched_case_control::ESTIMATE_NOT_FINITE
    ));

    // Rubin's rules need two or more draws of equal length and finite values.
    assert!(
        estimate::measurement::pool_measured_effect(&[1.0, 1.2, 0.9], &[0.04, 0.05, 0.03], None)
            .is_ok()
    );
    assert!(refused_with(
        estimate::measurement::pool_measured_effect(&[1.0], &[0.04], None),
        "at least two imputations"
    ));
    assert!(refused_with(
        estimate::measurement::pool_measured_effect(&[1.0, 1.2, 0.9], &[0.04, 0.05], None),
        "variances"
    ));
    assert!(
        estimate::measurement::pool_measured_effect(&[1.0, f64::NAN], &[0.04, 0.05], None).is_err()
    );
    assert!(
        estimate::measurement::pool_measured_effect(&[1.0, 1.2], &[0.04, f64::NAN], None).is_err()
    );
}

// -- uplift bins and the g-formula value --------------------------------------------------------

/// Score bins and period rewards are refused when empty, misaligned, out of range or when the
/// probabilities leave their declared bounds; the Horvitz–Thompson bin means and the summed
/// period rewards follow their definitions.
#[test]
fn uplift_bin_and_g_formula_inputs_that_cannot_be_analysed_are_refused() {
    // Horvitz-Thompson scores: y / p for a treated row, -y / (1 - p) for a control row.
    let y = [1.0, 3.0, 5.0, 2.0];
    let assignment = [true, false, true, false];
    let bins = [0_usize, 0, 1, 1];
    let uplift = estimate::policy_value::uplift_by_score_bin(&y, &assignment, &bins, &[0.5], 2)
        .expect("two rows in each bin");
    assert_eq!(uplift.len(), 2);
    assert!(close(uplift[0].effect, -2.0), "(2 - 6) / 2");
    assert!(close(uplift[1].effect, 3.0), "(10 - 4) / 2");
    assert_eq!(uplift[0].rows, 2);
    assert!(close(uplift[0].standard_error, 4.0));
    assert!(refused_with(
        estimate::policy_value::uplift_by_score_bin(&[], &[], &[], &[0.5], 2),
        "must align"
    ));
    assert!(refused_with(
        estimate::policy_value::uplift_by_score_bin(&y, &assignment, &bins, &[0.5], 0),
        "must align"
    ));
    assert!(refused_with(
        estimate::policy_value::uplift_by_score_bin(&y, &assignment[..3], &bins, &[0.5], 2),
        "must align"
    ));
    assert_eq!(
        estimate::policy_value::uplift_by_score_bin(&y, &assignment, &[0, 0, 2, 1], &[0.5], 2)
            .err(),
        Some("score bin index is outside bin_count"),
        "a score bin outside the declared range"
    );
    assert!(refused_with(
        estimate::policy_value::uplift_by_score_bin(&y, &assignment, &[0, 0, 0, 0], &[0.5], 2),
        "every score bin must contain evaluation rows"
    ));
    for bad in [0.0, 1.0, f64::NAN] {
        assert_eq!(
            estimate::policy_value::uplift_by_score_bin(&y, &assignment, &bins, &[bad], 2).err(),
            Some("outcomes must be finite and propensities in (0, 1)"),
            "propensity {bad}"
        );
    }
    assert!(refused_with(
        estimate::policy_value::uplift_by_score_bin(
            &[1.0, f64::NAN, 5.0, 2.0],
            &assignment,
            &bins,
            &[0.5],
            2
        ),
        "outcomes must be finite"
    ));

    // The g-formula value is the mean over subjects of the summed period rewards.
    let predictions = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let actions = [true; 6];
    let half = [0.5; 6];
    let one = [1.0; 6];
    let value = estimate::longitudinal_regime::evaluate_g_formula_value(
        &predictions,
        &actions,
        &half,
        &one,
        3,
        2,
        0.1,
    )
    .expect("three subjects over two periods");
    assert!(close(value.value, 7.0), "(3 + 7 + 11) / 3");
    let g = |predictions: &[f64], tp: &[f64], cp: &[f64], subjects: usize, floor: f64| {
        estimate::longitudinal_regime::evaluate_g_formula_value(
            predictions,
            &actions,
            tp,
            cp,
            subjects,
            2,
            floor,
        )
    };
    assert!(refused_with(g(&predictions[..5], &half, &one, 3, 0.1), "align by subject and period"));
    assert!(refused_with(g(&predictions, &half[..5], &one, 3, 0.1), "align by subject and period"));
    assert!(refused_with(g(&[], &half, &one, 0, 0.1), "align by subject and period"));
    for floor in [0.0, 0.6, -0.1, f64::NAN] {
        assert!(
            refused_with(g(&predictions, &half, &one, 3, floor), "minimum probability"),
            "floor {floor}"
        );
    }
    let mut low = half;
    low[2] = 0.05;
    assert!(refused_with(g(&predictions, &low, &one, 3, 0.1), "treatment positivity"));
    let mut thin = one;
    thin[4] = 0.05;
    assert!(refused_with(g(&predictions, &half, &thin, 3, 0.1), "censoring positivity"));
    let mut over = one;
    over[1] = 1.5;
    assert!(refused_with(g(&predictions, &half, &over, 3, 0.1), "censoring positivity"));
    let mut nan = predictions;
    nan[3] = f64::NAN;
    assert!(refused_with(g(&nan, &half, &one, 3, 0.1), "must be finite"));
}

// -- linear fits and sensitivity inputs ---------------------------------------------------------

fn noise(i: usize, step: usize, modulus: usize) -> f64 {
    ((i * step + 3) % modulus) as f64 / modulus as f64
}

struct Fit {
    treatment: Vec<f64>,
    mediator: Vec<f64>,
    outcome: Vec<f64>,
    covariates: Vec<Vec<f64>>,
}

fn fit_data(n: usize) -> Fit {
    let x1: Vec<f64> = (0..n).map(|i| noise(i, 37, 97)).collect();
    let x2: Vec<f64> = (0..n).map(|i| noise(i, 53, 89)).collect();
    let treatment: Vec<f64> = (0..n).map(|i| 0.5 * x1[i] + noise(i, 29, 83)).collect();
    let mediator: Vec<f64> =
        (0..n).map(|i| 0.7 * treatment[i] + 0.3 * x2[i] + 0.5 * noise(i, 17, 79)).collect();
    let outcome: Vec<f64> =
        (0..n).map(|i| 2.0 * treatment[i] + 0.5 * mediator[i] + x1[i] + noise(i, 41, 73)).collect();
    Fit { treatment, mediator, outcome, covariates: vec![x1, x2] }
}

/// The omitted-variable and mediation fits need aligned columns, more rows than parameters and
/// finite values; a weighted exposure fit needs an exposure column, finite non-negative weights
/// and enough weight; the benchmark bound needs partial R-squares in [0, 1) and positive
/// multipliers; the local-linearity check needs positive step, tolerance and slope floor.
#[test]
fn validate_fit_inputs_that_cannot_be_analysed_are_refused() {
    let fit = fit_data(40);
    let n = 40;
    let Fit { treatment, mediator, outcome, covariates } = &fit;

    assert!(validate::linear_adjustment_fit(outcome, treatment, covariates).is_ok());
    assert!(refused_with(
        validate::linear_adjustment_fit(outcome, &treatment[..n - 1], covariates),
        "same length"
    ));
    assert!(refused_with(
        validate::linear_adjustment_fit(
            &outcome[..4],
            &treatment[..4],
            &[covariates[0][..4].to_vec(), covariates[1][..4].to_vec()]
        ),
        "more rows than regression parameters"
    ));
    let mut with_nan = outcome.clone();
    with_nan[9] = f64::NAN;
    assert!(refused_with(
        validate::linear_adjustment_fit(&with_nan, treatment, covariates),
        "finite values"
    ));
    assert!(
        validate::linear_adjustment_fit(outcome, treatment, std::slice::from_ref(treatment))
            .is_err(),
        "a covariate equal to the treatment leaves a rank-deficient design"
    );

    assert!(validate::mediation_sensitivity_fit(treatment, mediator, outcome, covariates).is_ok());
    assert!(refused_with(
        validate::mediation_sensitivity_fit(treatment, &mediator[..n - 1], outcome, covariates),
        "same length"
    ));
    assert!(refused_with(
        validate::mediation_sensitivity_fit(
            &treatment[..4],
            &mediator[..4],
            &outcome[..4],
            &[covariates[0][..4].to_vec()]
        ),
        "more rows than regression parameters"
    ));
    assert!(refused_with(
        validate::mediation_sensitivity_fit(treatment, mediator, &with_nan, covariates),
        "finite values"
    ));

    assert!(validate::mediation_components_fit(treatment, mediator, outcome, covariates).is_ok());
    assert!(
        validate::mediation_components_fit(treatment, &mediator[..n - 1], outcome, covariates)
            .is_err()
    );
    assert!(
        validate::mediation_components_fit(treatment, mediator, &with_nan, covariates).is_err()
    );

    assert!(validate::mediation_paths_fit(treatment, mediator, outcome, covariates).is_ok());
    assert!(
        validate::mediation_paths_fit(treatment, &mediator[..n - 1], outcome, covariates).is_err()
    );
    assert!(validate::mediation_paths_fit(treatment, mediator, &with_nan, covariates).is_err());

    // A marginal structural model fit: one outcome, exposure columns and a weight per row.
    let exposures = [treatment.clone()];
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + noise(i, 19, 61)).collect();
    assert!(validate::msm_parameter_fit(outcome, &exposures, &weights).is_ok());
    assert!(refused_with(
        validate::msm_parameter_fit(outcome, &[], &weights),
        "at least one exposure column"
    ));
    assert!(refused_with(
        validate::msm_parameter_fit(outcome, &exposures, &weights[..n - 1]),
        "one weight per row"
    ));
    let mut negative = weights.clone();
    negative[5] = -0.5;
    assert!(refused_with(
        validate::msm_parameter_fit(outcome, &exposures, &negative),
        "non-negative weights"
    ));
    let mut weight_nan = weights.clone();
    weight_nan[5] = f64::NAN;
    assert!(refused_with(
        validate::msm_parameter_fit(outcome, &exposures, &weight_nan),
        "finite values"
    ));
    assert!(
        validate::msm_parameter_fit(outcome, &exposures, &vec![0.0; n]).is_err(),
        "no positive weight"
    );

    // Confounder bounds from partial R-squares and multipliers.
    assert!(validate::benchmark_bound(0.05, 0.1, 1.0, 1.0).is_ok());
    for (r2d, r2y, kd, ky) in [
        (-0.1, 0.1, 1.0, 1.0),
        (1.0, 0.1, 1.0, 1.0),
        (0.05, -0.1, 1.0, 1.0),
        (0.05, 1.0, 1.0, 1.0),
        (f64::NAN, 0.1, 1.0, 1.0),
        (0.05, 0.1, 0.0, 1.0),
        (0.05, 0.1, -1.0, 1.0),
        (0.05, 0.1, 1.0, 0.0),
        (0.05, 0.1, 1.0, f64::NAN),
    ] {
        assert_eq!(
            validate::benchmark_bound(r2d, r2y, kd, ky).err(),
            Some(antecedent_validate::ValidationError::NotApplicable {
                message: "benchmark partial R2 values must lie in [0, 1) and multipliers must be positive",
            }),
            "({r2d}, {r2y}, {kd}, {ky})"
        );
    }
    assert!(
        refused_with(validate::benchmark_bound(0.5, 0.1, 3.0, 1.0), "a smaller k_D"),
        "a multiplier that explains all residual treatment variance"
    );

    // Local linearity of a response: a linear response has no curvature.
    let linear =
        |x: f64| -> Result<f64, antecedent_validate::ValidationError> { Ok(2.0 * x + 1.0) };
    let points = [0.0, 1.0];
    let check = validate::target_native::local_linearity(linear, &points, 0.1, 1e-6, 1e-9)
        .expect("a positive step, tolerance and slope floor");
    assert!(check.nonlinearity.iter().all(|value| *value < 1e-6), "{:?}", check.nonlinearity);
    for (step, tolerance, floor) in [(0.0, 1e-6, 1e-9), (-0.1, 1e-6, 1e-9), (0.1, 0.0, 1e-9)] {
        assert!(
            validate::target_native::local_linearity(linear, &points, step, tolerance, floor)
                .is_err(),
            "step {step}, tolerance {tolerance}"
        );
    }
    for floor in [0.0, -1e-9, f64::NAN] {
        assert_eq!(
            validate::target_native::local_linearity(linear, &points, 0.1, 1e-6, floor).err(),
            Some(antecedent_validate::ValidationError::NotApplicable {
                message: "local linearity needs a positive slope floor",
            }),
            "floor {floor}"
        );
    }
    assert!(validate::target_native::local_linearity(linear, &[], 0.1, 1e-6, 1e-9).is_err());
    let broken = |_: f64| -> Result<f64, antecedent_validate::ValidationError> { Ok(f64::NAN) };
    assert!(
        validate::target_native::local_linearity(broken, &points, 0.1, 1e-6, 1e-9).is_err(),
        "a non-finite response"
    );
}

// -- predictive scores and drift ----------------------------------------------------------------

/// The scalar proper scores follow their stated definitions and change with the realized value:
/// the Brier score is `(p - 1{y})^2`, the Gaussian log score is `-ln N(y; mean, sd^2)`, the
/// Gaussian CRPS is `sd (z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi))` and the energy score is
/// `sum_i w_i |x_i - y| - 1/2 sum_ij w_i w_j |x_i - x_j|`; a law that is not a law (an sd that is
/// not positive and finite, a probability outside `[0, 1]`, weights that are not a probability
/// vector) and a non-finite realized value are refused.
#[test]
fn proper_scores_follow_their_definitions() {
    let ctx = ctx();
    let hit = predictive_assessment::proper_score_brier(0.3, true, &ctx).expect("a probability");
    let miss = predictive_assessment::proper_score_brier(0.3, false, &ctx).expect("a probability");
    assert!(close(hit, 0.49));
    assert!(close(miss, 0.09));

    let sd = 2.0;
    let at_mean = 1.5;
    let log_at_mean = predictive_assessment::proper_score_log_gaussian(at_mean, sd, at_mean, &ctx)
        .expect("a Gaussian law");
    let expected_log = f64::ln(sd) + 0.5 * f64::ln(2.0 * std::f64::consts::PI);
    assert!(close(log_at_mean, expected_log));
    let log_away = predictive_assessment::proper_score_log_gaussian(at_mean, sd, 4.5, &ctx)
        .expect("a Gaussian law");
    let expected_log_away = expected_log + 0.5 * (3.0_f64 / sd).powi(2);
    assert!(close(log_away, expected_log_away));

    // At z = 0 the CRPS is sd * (sqrt(2) - 1) / sqrt(pi).
    let crps_at_mean =
        predictive_assessment::proper_score_crps_gaussian(at_mean, sd, at_mean, &ctx)
            .expect("a Gaussian law");
    let expected_crps = sd * (2.0_f64.sqrt() - 1.0) / std::f64::consts::PI.sqrt();
    assert!(close(crps_at_mean, expected_crps));
    let crps_away = predictive_assessment::proper_score_crps_gaussian(at_mean, sd, 9.5, &ctx)
        .expect("a Gaussian law");
    assert!(crps_away > crps_at_mean);

    // Two equally weighted points 5 apart, scored at the first: 0.5 * 5 - 0.25 * 5 = 1.25.
    let atoms = [0.0, 0.0, 3.0, 4.0];
    let weights = [0.5, 0.5];
    let energy = predictive_assessment::proper_score_energy(&atoms, &weights, 2, &[0.0, 0.0], &ctx)
        .expect("two atoms in two dimensions");
    assert!(close(energy, 1.25));
    let single =
        predictive_assessment::proper_score_energy(&[3.0, 4.0], &[1.0], 2, &[0.0, 0.0], &ctx)
            .expect("one atom");
    assert!(close(single, 5.0));

    // What is not a law, or not a realized value, has no score: each is refused with the
    // invalid-law or invalid-observation detail, and the control above differs in that value only.
    let detail = |result: Result<
        f64,
        antecedent_validate::predictive_assessment::PredictiveAssessmentError,
    >| { result.err().map(|error| error.detail) };
    for sd in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let law = Some("predictive_assessment.invalid_law");
        assert_eq!(
            detail(predictive_assessment::proper_score_log_gaussian(at_mean, sd, at_mean, &ctx)),
            law
        );
        assert_eq!(
            detail(predictive_assessment::proper_score_crps_gaussian(at_mean, sd, at_mean, &ctx)),
            law
        );
    }
    assert_eq!(
        detail(predictive_assessment::proper_score_crps_gaussian(at_mean, sd, f64::NAN, &ctx)),
        Some("predictive_assessment.invalid_observations")
    );
    for probability in [-0.1, 1.1, f64::NAN] {
        assert_eq!(
            detail(predictive_assessment::proper_score_brier(probability, true, &ctx)),
            Some("predictive_assessment.invalid_law")
        );
    }
    for (label, weights) in [("summing to 0.9", [0.5, 0.4]), ("negative", [1.5, -0.5])] {
        assert_eq!(
            detail(predictive_assessment::proper_score_energy(
                &atoms,
                &weights,
                2,
                &[0.0, 0.0],
                &ctx
            )),
            Some("predictive_assessment.invalid_law"),
            "weights {label}"
        );
    }
    assert!(
        predictive_assessment::proper_score_energy(&atoms, &weights, 2, &[0.0], &ctx).is_err(),
        "an outcome of another dimension"
    );
}

/// A drift comparison needs observations in both windows, finite values inside [0, 1] and a bin
/// count of at least two.
#[test]
fn distribution_drift_inputs_that_cannot_be_compared_are_refused() {
    let ctx = ctx();
    let reference = [0.1, 0.5, 0.9];
    let comparison = [0.2, 0.6, 0.8];
    let check = |left: &[f64], right: &[f64], bins, expected: Option<&str>| {
        let result = predictive_assessment::distribution_drift_diagnostic(left, right, bins, &ctx);
        let error = result.err();
        assert_eq!(
            error.as_ref().map(|e| (e.code, e.detail, e.message.as_str())),
            expected.map(|message| (
                "invalid_argument",
                antecedent_validate::predictive_assessment::detail::DIAGNOSTIC_NOT_DEFINED,
                message
            )),
            "drift_domain left={left:?} right={right:?} bins={bins}"
        );
    };
    check(&reference, &comparison, 10, None);
    let empty = Some("a drift comparison needs observations in both windows");
    check(&[], &comparison, 10, empty);
    check(&reference, &[], 10, empty);
    check(&[0.0, 1.0], &[1.0, 0.0], 2, None);
    for bins in [0, 1] {
        check(
            &reference,
            &comparison,
            bins,
            Some(&format!("drift bins must be at least 2; got {bins}")),
        );
    }
    let invalid_pit = Some("PIT values must be finite and inside [0, 1]");
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        check(&[0.1, bad, 0.9], &comparison, 10, invalid_pit);
        check(&reference, &[bad, 0.6, 0.8], 10, invalid_pit);
    }
}

// -- retained sources ---------------------------------------------------------------------------

fn measured_refusal<T>(
    result: Result<T, antecedent_io_core::IoError>,
) -> Option<(&'static str, String)> {
    match result {
        Err(antecedent_io_core::IoError::Refused { code, message }) => Some((code, message)),
        _ => None,
    }
}

fn two_column_names() -> Vec<String> {
    vec!["t".to_owned(), "y".to_owned()]
}

fn two_columns() -> Vec<Vec<f64>> {
    vec![wave(20, 0.31), wave(20, 0.77)]
}

/// The same CBOR item with its map length written in the one-byte form: it decodes to the same
/// value but is not the shortest, canonical encoding.
fn with_padded_map_length(canonical: &[u8]) -> Vec<u8> {
    let head = canonical[0];
    assert_eq!(head >> 5, 5, "a CBOR map");
    let length = head & 0x1f;
    assert!(length < 24, "a short definite length");
    let mut padded = vec![(5 << 5) | 24, length];
    padded.extend_from_slice(&canonical[1..]);
    padded
}

/// A split-effect or parent-set source is replayed only from its canonical encoding of a source
/// with a treatment, an outcome and at least one more searched variable; bytes that are empty,
/// followed by other bytes or describe too few variables are refused.
#[test]
fn split_sources_that_are_not_canonical_or_complete_are_refused_by_measure() {
    let ctx = ctx();
    let split = SplitEffectSource::new(two_column_names(), two_columns(), 0, 1, 1, 1);
    let split_bytes = split.to_bytes().expect("a source encodes");
    assert_eq!(
        measured_refusal(sample_split_effect::measure_source(&split_bytes, &ctx)),
        Some((antecedent_core::reason_code!("invalid_argument"),
              "split_effect.source_invalid: a treatment, an outcome and at least one more searched variable are needed".to_owned())),
        "two variables leave nothing to search"
    );
    assert!(sample_split_effect::measure_source(&[], &ctx).is_err(), "no bytes");
    let valid_split = SplitEffectSource::new(
        vec!["t".into(), "y".into(), "x".into()],
        vec![wave(20, 0.31), wave(20, 0.77), wave(20, 0.51)],
        0,
        1,
        1,
        1,
    );
    let mut trailing = valid_split.to_bytes().expect("a three-column source encodes");
    trailing.push(0);
    let trailing_fault = match sample_split_effect::measure_source(&trailing, &ctx).err() {
        Some(antecedent_io_core::IoError::Cbor(error)) => Some(error.fault()),
        _ => None,
    };
    assert_eq!(
        trailing_fault,
        Some(antecedent_io_core::CborFault::TrailingBytes),
        "bytes after the canonical item"
    );

    let parent = ParentSetEffectSource::new(
        two_column_names(),
        two_columns(),
        0,
        1,
        1,
        1,
        Transformation::Linear,
        1,
        None,
    );
    let parent_bytes = parent.to_bytes().expect("a source encodes");
    assert!(
        refused_with(
            sample_split_parent_set_effect::measure_source(&parent_bytes, &ctx),
            "at least one more searched variable"
        ),
        "two variables leave nothing to search"
    );
    assert!(sample_split_parent_set_effect::measure_source(&[], &ctx).is_err(), "no bytes");
    let mut parent_trailing = parent_bytes;
    parent_trailing.push(0);
    assert!(refused_with(
        sample_split_parent_set_effect::measure_source(&parent_trailing, &ctx),
        "trailing"
    ));
}

/// A measured-interval source is replayed only from the canonical encoding of its own format
/// version; a cohort source of another version, a count-fitted source in a non-minimal encoding
/// and bytes that are no artifact of an adaptive or choice result are refused.
#[test]
fn measured_interval_sources_that_are_not_canonical_are_refused_by_measure() {
    let ctx = ctx();
    let wire = CohortIntervalArtifactWire {
        version: 2,
        export: Vec::new(),
        export_identity: String::new(),
        fit_rows: FitRowsWire {
            outcome: Vec::new(),
            treatment: Vec::new(),
            features: Vec::new(),
            feature_ids: Vec::new(),
        },
        source: Vec::new(),
        source_identity: String::new(),
        level: 0.95,
    };
    let bytes = antecedent_io_core::to_cbor(&wire).expect("a wire encodes");
    assert_eq!(
        measured_refusal(CohortIntervalArtifactWire::measure(&bytes, &ctx)),
        Some((antecedent_core::reason_code!("invalid_argument"),
              "measured_inference.artifact_mismatch: cohort interval source is not canonical version 1".to_owned())),
        "another format version"
    );
    assert!(CohortIntervalArtifactWire::measure(&[], &ctx).is_err(), "no bytes");

    let counts = CountFittedIntervalArtifactWire {
        version: 1,
        nodes: Vec::new(),
        rows: 0,
        target: "x".to_owned(),
        target_level: "a".to_owned(),
        evidence: Vec::new(),
        level_bits: 0.95_f64.to_bits(),
        prior_alpha_bits: 1.0_f64.to_bits(),
        draws: 100,
        seed: 1,
    };
    let canonical = antecedent_io_core::to_cbor(&counts).expect("a wire encodes");
    assert_eq!(
        measured_refusal(CountFittedIntervalArtifactWire::measure(&with_padded_map_length(
            &canonical
        ))),
        Some((
            antecedent_core::reason_code!("invalid_argument"),
            "measured_inference.artifact_mismatch: count-fitted source is not canonical".to_owned()
        )),
        "the same item in a longer encoding"
    );
    assert!(CountFittedIntervalArtifactWire::measure(&[]).is_err(), "no bytes");

    for bytes in [Vec::new(), vec![0_u8; 16], vec![0xff_u8; 3]] {
        let adaptive =
            measured_refusal(AdaptiveInferenceResultArtifact::measure_interval(&bytes, &ctx));
        let choice =
            measured_refusal(ChoiceInferenceResultArtifact::measure_interval(&bytes, &ctx));
        for (refusal, detail) in [
            (adaptive, "adaptive_inference.input_invalid"),
            (choice, "choice_inference.input_invalid"),
        ] {
            let observed = refusal
                .as_ref()
                .map(|(code, message)| (*code, message.split_once(':').map(|(prefix, _)| prefix)));
            assert_eq!(
                observed,
                Some((antecedent_core::reason_code!("invalid_argument"), Some(detail))),
                "{} invalid bytes: {refusal:?}",
                bytes.len()
            );
        }
    }
}

// -- input types --------------------------------------------------------------------------------

/// A binary policy design must have at least two aligned rows, scalar or row-aligned propensity
/// and costs, propensities strictly inside (0, 1) and non-negative costs; a declared treatment
/// capacity or budget of the policy or its reference is a limit the policy may not exceed, and a
/// multi-action capacity states one limit per action.
#[test]
fn policy_designs_and_limits_refuse_what_they_declare_impossible() {
    let n = 6;
    let outcome = wave(n, 0.8);
    let assignment = alternating(n);
    let actions = [true, true, true, false, false, false];
    let untreated = [false; 6];
    let mu0 = vec![0.1; n];
    let mu1 = vec![0.4; n];
    let design = BinaryPolicyDesign {
        assignment: &assignment,
        actions: &actions,
        propensity: &[0.5],
        reference: &untreated,
        costs: &[0.0],
        reference_costs: &[0.0],
    };
    let score = |d: &BinaryPolicyDesign<'_>| {
        estimate::policy_value::evaluate_policy_value_scores(&outcome, d, &mu0, &mu1)
    };
    assert!(score(&design).is_ok());
    let single = BinaryPolicyDesign {
        assignment: &assignment[..1],
        actions: &actions[..1],
        reference: &untreated[..1],
        ..design
    };
    assert!(refused_with(
        estimate::policy_value::evaluate_policy_value_scores(
            &outcome[..1],
            &single,
            &mu0[..1],
            &mu1[..1]
        ),
        "at least two rows"
    ));
    let short_reference = BinaryPolicyDesign { reference: &untreated[..5], ..design };
    assert!(refused_with(score(&short_reference), "at least two rows"));
    let ragged = BinaryPolicyDesign { propensity: &[0.5, 0.5, 0.5], ..design };
    assert!(refused_with(score(&ragged), "scalar or row-aligned"));
    for bad in [0.0, 1.0, f64::NAN] {
        let propensity = [bad];
        let invalid = BinaryPolicyDesign { propensity: &propensity, ..design };
        assert!(refused_with(score(&invalid), "are invalid"), "propensity {bad}");
    }
    let negative_cost = BinaryPolicyDesign { costs: &[-1.0], ..design };
    assert!(refused_with(score(&negative_cost), "are invalid"));

    // Binary limits: three of six rows are treated at a cost of one each.
    let ipw = BinaryIpwDesign {
        assignment: &assignment,
        actions: &actions,
        propensity: &[0.5],
        reference: None,
        costs: &[1.0],
        reference_costs: None,
        available: None,
    };
    let all_treated = [true; 6];
    let with_reference = BinaryIpwDesign { reference: Some(&all_treated), ..ipw };
    let binary = |design: &BinaryIpwDesign<'_>, limits: BinaryPolicyLimits| {
        estimate::policy_value::evaluate_binary_ipw_policy(&outcome, design, &limits)
    };
    assert!(binary(&ipw, BinaryPolicyLimits::default()).is_ok());
    assert!(
        binary(&ipw, BinaryPolicyLimits { capacity: Some(3), ..BinaryPolicyLimits::default() })
            .is_ok()
    );
    assert!(refused_with(
        binary(&ipw, BinaryPolicyLimits { capacity: Some(2), ..BinaryPolicyLimits::default() }),
        "treatment capacity"
    ));
    assert!(
        binary(&ipw, BinaryPolicyLimits { budget: Some(3.0), ..BinaryPolicyLimits::default() })
            .is_ok()
    );
    assert!(refused_with(
        binary(&ipw, BinaryPolicyLimits { budget: Some(2.0), ..BinaryPolicyLimits::default() }),
        "treatment budget"
    ));
    assert!(refused_with(
        binary(&ipw, BinaryPolicyLimits { budget: Some(-1.0), ..BinaryPolicyLimits::default() }),
        "non-negative"
    ));
    assert!(binary(&with_reference, BinaryPolicyLimits::default()).is_ok());
    assert!(refused_with(
        binary(
            &with_reference,
            BinaryPolicyLimits { reference_capacity: Some(2), ..BinaryPolicyLimits::default() }
        ),
        "reference policy exceeds the declared treatment capacity"
    ));
    assert!(refused_with(
        binary(
            &with_reference,
            BinaryPolicyLimits { reference_budget: Some(5.0), ..BinaryPolicyLimits::default() }
        ),
        "reference policy exceeds the declared treatment budget"
    ));

    // Multi-action limits: three actions, two rows each; the reference is the first action.
    let probabilities = vec![1.0 / 3.0; 18];
    let assigned = [0_usize, 1, 2, 0, 1, 2];
    let chosen = [0_usize, 1, 2, 0, 1, 2];
    let costs = [0.0, 1.0, 1.0];
    let multi = MultiActionIpwDesign {
        assigned: &assigned,
        actions: &chosen,
        probabilities: &probabilities,
        probability_rows: n,
        action_count: 3,
        reference: None,
        costs: Some(&costs),
        reference_costs: None,
        available: None,
    };
    let run = |limits: MultiActionLimits<'_>| {
        estimate::policy_value::evaluate_multi_action_ipw_policy(&outcome, &multi, &limits)
    };
    assert!(run(MultiActionLimits::default()).is_ok());
    let enough = [2_usize, 2, 2];
    let tight = [1_usize, 2, 2];
    let short = [2_usize, 2];
    let reference_room = [5_usize, 6, 6];
    assert!(
        run(MultiActionLimits { capacities: Some(&enough), ..MultiActionLimits::default() })
            .is_ok()
    );
    assert!(refused_with(
        run(MultiActionLimits { capacities: Some(&tight), ..MultiActionLimits::default() }),
        "exceeds an action capacity"
    ));
    assert!(refused_with(
        run(MultiActionLimits { capacities: Some(&short), ..MultiActionLimits::default() }),
        "one limit per action"
    ));
    assert!(refused_with(
        run(MultiActionLimits {
            reference_capacities: Some(&reference_room),
            ..MultiActionLimits::default()
        }),
        "exceeds an action capacity"
    ));
    assert!(refused_with(
        run(MultiActionLimits { budget: Some(3.0), ..MultiActionLimits::default() }),
        "exceeds the declared budget"
    ));
    assert!(refused_with(
        run(MultiActionLimits { budget: Some(-1.0), ..MultiActionLimits::default() }),
        "non-negative"
    ));
}

/// Subject histories state a positivity floor in (0, 0.5], and per-period probabilities that stay
/// within it; a censoring grid states an increasing time grid from zero through the horizon, a
/// floor in (0, 1] and one survival value per subject and time. A regime value is the
/// Horvitz-Thompson mean, so a subject whose history leaves the regime contributes zero.
#[test]
fn regime_histories_and_censoring_grids_refuse_what_they_declare_impossible() {
    let outcomes = [1.0, 2.0, 3.0, 4.0];
    let treatment = [true; 8];
    let half = [0.5; 8];
    let one = [1.0; 8];
    let observed = [true; 4];
    let actions = [true; 8];
    let histories = SubjectHistories {
        treatment: &treatment,
        treatment_probability: &half,
        outcome_observed: &observed,
        censoring_probability: &one,
        periods: 2,
        minimum_probability: 0.1,
    };
    let run = |h: &SubjectHistories<'_>| {
        estimate::longitudinal_regime::evaluate_regime_value(&outcomes, h, &actions)
    };
    // Every subject follows the regime: each carries weight 1 / 0.5^2 = 4.
    let summary = run(&histories).expect("every subject follows the regime");
    assert!(close(summary.value, 10.0), "4 * (1 + 2 + 3 + 4) / 4");
    // A subject who leaves the regime in the second period contributes zero.
    let mut left = treatment;
    left[1] = false;
    let diverging = SubjectHistories { treatment: &left, ..histories };
    assert!(close(run(&diverging).expect("three subjects follow").value, 9.0));
    for floor in [0.0, 0.6, -0.1, f64::NAN] {
        let bad = SubjectHistories { minimum_probability: floor, ..histories };
        assert!(refused_with(run(&bad), "minimum probability"), "floor {floor}");
    }
    let short = SubjectHistories { treatment_probability: &half[..7], ..histories };
    assert!(refused_with(run(&short), "align by subject and period"));
    let no_periods = SubjectHistories { periods: 0, ..histories };
    assert!(refused_with(run(&no_periods), "align by subject and period"));
    let few_observed = SubjectHistories { outcome_observed: &observed[..3], ..histories };
    assert!(refused_with(run(&few_observed), "align by subject and period"));
    let mut thin = half;
    thin[3] = 0.05;
    let below_floor = SubjectHistories { treatment_probability: &thin, ..histories };
    assert!(refused_with(run(&below_floor), "treatment positivity"));
    let mut low_censoring = one;
    low_censoring[6] = 0.05;
    let censored = SubjectHistories { censoring_probability: &low_censoring, ..histories };
    assert!(refused_with(run(&censored), "censoring positivity"));

    // Randomized survival with a known censoring grid on 0, 1, 2, 3.
    let n = 20;
    let duration: Vec<f64> = (0..n).map(|i| (i % 5 + 1) as f64).collect();
    let event_code: Vec<i64> = (0..n).map(|i| i64::from(i % 3 != 0)).collect();
    let treated = alternating(n);
    let rows = SurvivalRows {
        duration: &duration,
        event_code: &event_code,
        treated: &treated,
        delayed_entry: None,
    };
    let times = [0.0, 1.0, 2.0, 3.0];
    let survival = vec![1.0; n * times.len()];
    let grid = KnownCensoring { times: &times, survival: &survival, minimum_probability: 0.1 };
    let summarize = |rows: &SurvivalRows<'_>, grid: &KnownCensoring<'_>, tau: f64| {
        estimate::survival::randomized_survival_ipcw_summary(
            rows,
            grid,
            tau,
            SurvivalEndpoint::Survival,
        )
    };
    assert!(summarize(&rows, &grid, 3.0).is_ok());
    let late_start = [0.5, 1.0, 2.0, 3.0];
    let starts_late = KnownCensoring { times: &late_start, ..grid };
    assert!(refused_with(summarize(&rows, &starts_late, 3.0), "increase from zero through tau"));
    let flat = [0.0, 1.0, 1.0, 3.0];
    let not_increasing = KnownCensoring { times: &flat, ..grid };
    assert!(refused_with(summarize(&rows, &not_increasing, 3.0), "increase from zero through tau"));
    assert_eq!(
        summarize(&rows, &grid, 2.5).err(),
        Some("censoring times must increase from zero through tau"),
        "a horizon the grid does not end at"
    );
    let short_survival = KnownCensoring { survival: &survival[..survival.len() - 1], ..grid };
    assert!(refused_with(summarize(&rows, &short_survival, 3.0), "aligned nonzero rows"));
    for floor in [0.0, -0.1, 1.5, f64::NAN] {
        let bad = KnownCensoring { minimum_probability: floor, ..grid };
        assert!(
            refused_with(summarize(&rows, &bad, 3.0), "positivity floor must be finite"),
            "floor {floor}"
        );
    }
    assert!(refused_with(summarize(&rows, &grid, f64::NAN), "positivity floor must be finite"));
    let off_grid: Vec<f64> = duration.iter().map(|d| if *d == 1.0 { 1.5 } else { *d }).collect();
    let off_rows = SurvivalRows { duration: &off_grid, ..rows };
    assert!(refused_with(summarize(&off_rows, &grid, 3.0), "represented on the censoring grid"));
}

/// A unit network refuses a self-edge, a negative or non-finite weight, a repeated edge and a
/// unit outside the table; the order the edges are listed in is immaterial, because they are
/// stored sorted.
#[test]
fn network_data_refuses_invalid_edges_and_ignores_their_listing_order() {
    let units = || {
        let x = wave(4, 0.5);
        TabularData::from_f64_columns([("x", x.as_slice())]).expect("four rows")
    };
    let edges =
        vec![NetworkEdge::new(0, 1, 1.0), NetworkEdge::new(2, 1, 0.5), NetworkEdge::new(3, 2, 1.0)];
    let forward = NetworkData::try_new(units(), edges.clone()).expect("a valid network");
    let mut reversed_edges = edges.clone();
    reversed_edges.reverse();
    let reversed = NetworkData::try_new(units(), reversed_edges).expect("the same network");
    assert_eq!(forward.edges(), reversed.edges(), "stored sorted by source and target");
    for unit in 0..4 {
        assert_eq!(
            forward.incoming(unit).expect("a unit of the table"),
            reversed.incoming(unit).expect("a unit of the table")
        );
    }
    assert_eq!(forward.incoming(1).expect("unit 1").len(), 2);
    assert!(forward.incoming(4).is_err(), "a unit outside the table");

    let check = |extra: NetworkEdge| {
        let mut with_extra = edges.clone();
        with_extra.push(extra);
        NetworkData::try_new(units(), with_extra).map(|_| ())
    };
    use antecedent_data::DataError;
    assert_eq!(
        check(NetworkEdge::new(1, 1, 1.0)),
        Err(DataError::InvalidValue {
            what: "network edge",
            requirement: "must not be a self-edge"
        })
    );
    for weight in [-0.5, f64::NAN, f64::INFINITY] {
        assert_eq!(
            check(NetworkEdge::new(1, 3, weight)),
            Err(DataError::InvalidValue {
                what: "network weights",
                requirement: "must be finite and non-negative"
            }),
            "weight {weight}"
        );
    }
    assert_eq!(
        check(NetworkEdge::new(0, 1, 2.0)),
        Err(DataError::Duplicate { what: "network edge" })
    );
    for edge in [NetworkEdge::new(0, 4, 1.0), NetworkEdge::new(4, 0, 1.0)] {
        assert_eq!(
            check(edge),
            Err(DataError::OutOfRange { what: "network edge row index", index: 4, bound: 4 })
        );
    }
    assert_eq!(check(NetworkEdge::new(1, 3, 0.0)), Ok(()), "zero weight is non-negative");
}

fn matched_sets(shifted_first_set_by: f64) -> Vec<MatchedSet> {
    (0..5)
        .map(|k| {
            let shift = if k == 0 { shifted_first_set_by } else { 0.0 };
            MatchedSet {
                outcomes: vec![
                    1.0 + k as f64 + shift,
                    3.0 + 0.5 * k as f64 + shift,
                    2.0 - 0.3 * k as f64 + shift,
                ],
                treated: k % 3,
            }
        })
        .collect()
}

/// Matched sets need at least two finite outcomes each, a treated unit inside the set and a
/// sensitivity parameter of at least one, for either score; the aligned ranks subtract each
/// set's mean outcome, so a shift of one whole set leaves them unchanged and moves the outcomes.
#[test]
fn matched_set_scores_refuse_invalid_sets_and_aligned_ranks_ignore_a_set_shift() {
    let sets = matched_sets(0.0);
    for score in [MatchedSetScore::Outcomes, MatchedSetScore::AlignedRanks] {
        assert!(matched_sets_upper_p(&sets, score, 1.0).is_ok(), "{score:?}");
        for gamma in [0.5, f64::NAN, f64::INFINITY] {
            assert!(matched_sets_upper_p(&sets, score, gamma).is_err(), "{score:?} gamma {gamma}");
        }
        assert!(matched_sets_upper_p(&[], score, 1.0).is_err(), "{score:?} no sets");
        let mut single = sets.clone();
        single[2].outcomes = vec![1.0];
        single[2].treated = 0;
        assert!(matched_sets_upper_p(&single, score, 1.0).is_err(), "{score:?} one unit");
        let mut outside = sets.clone();
        outside[1].treated = 3;
        assert!(matched_sets_upper_p(&outside, score, 1.0).is_err(), "{score:?} treated index");
        let mut not_finite = sets.clone();
        not_finite[3].outcomes[1] = f64::NAN;
        assert!(matched_sets_upper_p(&not_finite, score, 1.0).is_err(), "{score:?} NaN outcome");
        let constant: Vec<MatchedSet> =
            (0..3).map(|_| MatchedSet { outcomes: vec![2.0, 2.0, 2.0], treated: 0 }).collect();
        assert_eq!(
            matched_sets_upper_p(&constant, score, 1.0).err(),
            Some(antecedent_validate::ValidationError::NotApplicable {
                message: "every matched set has constant scores; the test is undefined",
            }),
            "{score:?} sets with no spread"
        );
    }

    let shifted = matched_sets(10.0);
    let base = matched_sets_upper_p(&sets, MatchedSetScore::AlignedRanks, 1.5).expect("sets");
    let moved = matched_sets_upper_p(&shifted, MatchedSetScore::AlignedRanks, 1.5).expect("sets");
    assert!(close(base.p_value, moved.p_value), "aligned ranks ignore a shift of a whole set");
    assert!(close(base.statistic, moved.statistic));
    let raw = matched_sets_upper_p(&sets, MatchedSetScore::Outcomes, 1.5).expect("sets");
    let raw_moved = matched_sets_upper_p(&shifted, MatchedSetScore::Outcomes, 1.5).expect("sets");
    assert!(!close(raw.statistic, raw_moved.statistic), "the outcomes themselves move");
}

fn law(values: &[f64], probabilities: &[f64]) -> MsmOutcomeLaw {
    MsmOutcomeLaw { values: values.to_vec(), probabilities: probabilities.to_vec() }
}

fn stratum(mass: f64, propensity: f64) -> MsmStratum {
    MsmStratum {
        mass,
        propensity,
        treated: law(&[0.0, 1.0], &[0.4, 0.6]),
        control: law(&[0.0, 1.0], &[0.5, 0.5]),
    }
}

/// A stratum needs positive finite mass, a propensity strictly inside (0, 1) and outcome laws of
/// finite values with non-negative probabilities that sum to one, for masses that sum to one; a
/// law may list its values in any order, so reordering them keeps the bounds.
#[test]
fn msm_strata_refuse_invalid_laws_and_ignore_the_order_a_law_lists_its_values_in() {
    let detail = antecedent_core::reason_details::msm_sensitivity::POSITIVITY;
    let strata = vec![stratum(0.5, 0.5), stratum(0.5, 0.25)];
    let bounds = msm_ate_bounds_at(&strata, 2.0).expect("two valid strata");
    assert!(bounds.lower <= bounds.upper);

    let mut reordered = strata.clone();
    for s in &mut reordered {
        s.treated = law(&[1.0, 0.0], &[0.6, 0.4]);
        s.control = law(&[1.0, 0.0], &[0.5, 0.5]);
    }
    let same = msm_ate_bounds_at(&reordered, 2.0).expect("the same laws listed in another order");
    assert!(close(same.lower, bounds.lower) && close(same.upper, bounds.upper));

    for bad in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
        let error = msm_ate_bounds_at(&[stratum(0.5, 0.5), stratum(0.5, bad)], 2.0).err();
        assert_eq!(error.as_ref().map(|error| error.detail), Some(detail), "propensity {bad}");
    }
    let mass = antecedent_core::reason_details::msm_sensitivity::STRATUM_MASS;
    for (first, second) in [(0.5, 0.4), (0.0, 1.0), (-0.5, 1.5), (f64::NAN, 0.5)] {
        let error = msm_ate_bounds_at(&[stratum(first, 0.5), stratum(second, 0.5)], 2.0).err();
        assert_eq!(
            error.as_ref().map(|error| error.detail),
            Some(mass),
            "masses {first} and {second}"
        );
    }
    let outcome_law = antecedent_core::reason_details::msm_sensitivity::OUTCOME_LAW;
    let broken = [
        law(&[0.0, 1.0], &[0.4, 0.5]),
        law(&[0.0, 1.0], &[0.4]),
        law(&[], &[]),
        law(&[0.0, f64::NAN], &[0.5, 0.5]),
        law(&[0.0, 1.0], &[-0.5, 1.5]),
    ];
    for treated in broken {
        let mut with_broken = strata.clone();
        with_broken[1].treated = treated;
        let error = msm_ate_bounds_at(&with_broken, 2.0).err();
        assert_eq!(error.as_ref().map(|error| error.detail), Some(outcome_law));
    }
    assert!(msm_ate_bounds_at(&[], 2.0).is_err(), "no strata");
    let lambda = antecedent_core::reason_details::msm_sensitivity::LAMBDA_BELOW_ONE;
    for below in [0.5, f64::NAN, -1.0] {
        let error = msm_ate_bounds_at(&strata, below).expect_err("a perturbation below one");
        assert_eq!(error.detail, lambda, "lambda {below}");
    }
}
