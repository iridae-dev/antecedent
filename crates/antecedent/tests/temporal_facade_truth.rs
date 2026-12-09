//! Temporal posterior-mean publishers through the facade, against the hand truths their
//! lower-crate kernel checks use.
//!
//! The effect-constancy posterior is the hand normal update of the partition contrast the
//! facade's `EffectConstancy` reports (independent partitions: `Var(e1 - e2) = se1^2 + se2^2`).
//! The uncertain-initial-state posterior is the Dirichlet update of the target initial-state
//! law, marginalized over the enumerated two-step panel of `temporal_initial_state.rs`, whose
//! responses for the sequence (0, 0) are 0.33 at `s0 = 0` and 0.46 at `s0 = 1` by hand.
//!
//! `posterior_point` hands back plain numbers, so each test declares the one unit it asserts
//! about.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "enumerated binary SCM fixtures use bounded nonnegative counts and indices"
)]

use antecedent::analysis::TemporalInitialState;
use antecedent::analysis::effect_constancy::{
    DependenceWire, EffectConstancy, EffectConstancyRequestWire, EffectEstimandWire, FamilyWire,
    PartitionWire,
};
use antecedent::analysis::posterior_point;
use antecedent_core::ExecutionContext;
use antecedent_estimate::posterior_mean::{DirichletNamespace, PosteriorRequest, ScalarNamespace};
use antecedent_estimate::temporal_dependent_interval::{
    SequenceHistory, TemporalUnitPanel, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    InitialStateLaw, InitialStatePopulation, InitialStateSpec,
};
use antecedent_io::temporal_initial_state_artifact::TemporalPremisesWire;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

// -- temporal.effect_constancy_bayesian ---------------------------------------------------------

fn partition(label: &str, effect: f64, standard_error: f64) -> PartitionWire {
    PartitionWire {
        label: label.into(),
        coordinate: format!("period:{label}"),
        support: "supported".into(),
        estimand: EffectEstimandWire {
            estimand: "ate_difference".into(),
            units: "outcome_units".into(),
            regime: "treat_vs_control".into(),
            population: "all_observed_h2".into(),
        },
        effect,
        standard_error,
    }
}

#[test]
fn the_published_constancy_posterior_is_the_hand_normal_update_of_the_route_contrast() {
    for (e1, s1, e2, s2, scale) in [(1.0, 0.5, 2.0, 0.5, 1.0), (4.0, 0.5, 1.5, 0.3, 2.0)] {
        let constancy = EffectConstancy::evaluate_in(
            &EffectConstancyRequestWire {
                partitions: vec![partition("p1", e1, s1), partition("p2", e2, s2)],
                dependence: DependenceWire { kind: "independent".into(), covariance: vec![] },
                family: FamilyWire { kind: "all_pairs".into(), reference: None },
                alpha: 0.05,
            },
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("the constancy test runs");
        let contrast = &constancy.result().contrasts[0];
        assert!((contrast.difference.abs() - (e1 - e2).abs()).abs() < 1e-12);
        // Two partitions: Q = (e1 - e2)^2 / (se1^2 + se2^2).
        let variance = s1 * s1 + s2 * s2;
        assert!(
            (constancy.result().test.statistic - (e1 - e2) * (e1 - e2) / variance).abs() < 1e-9
        );
        let precision = 1.0 / variance;
        let prior = 1.0 / (scale * scale);
        let want = precision / (precision + prior) * contrast.difference;
        let got = posterior_point::known_variance(
            contrast.difference,
            variance,
            PosteriorRequest::IndependentNormal { scale },
            ScalarNamespace::Constancy,
            &ctx(),
        )
        .expect("the posterior mean is published");
        antecedent::evidence_unit!("capability", "temporal.effect_constancy_bayesian");
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        assert!(got.abs() < contrast.difference.abs() - 0.01, "the prior must shrink the contrast");
    }
}

// -- temporal.effect_constancy_test -------------------------------------------------------------------

/// `EffectConstancy::evaluate` on effects 1,2 with se .5: Q=2, df 1, p=erfc(1), pairwise z=sqrt2
/// (hand closed form); moved from the engineering file into the verification file
#[test]
fn the_published_constancy_test_is_cochrans_q_with_its_chi_square_tail() {
    antecedent::evidence_unit!("capability", "temporal.effect_constancy_test");
    // Effects 1 and 2, each with standard error 1/2: Q = (1 - 2)^2 / (1/4 + 1/4) = 2 on one
    // degree of freedom, and P(chi2_1 > 2) = erfc(1). The single pairwise contrast has
    // z = 1 / sqrt(1/2) = sqrt(2) and the same two-sided p-value.
    let constancy = EffectConstancy::evaluate_in(
        &EffectConstancyRequestWire {
            partitions: vec![partition("p1", 1.0, 0.5), partition("p2", 2.0, 0.5)],
            dependence: DependenceWire { kind: "independent".into(), covariance: vec![] },
            family: FamilyWire { kind: "all_pairs".into(), reference: None },
            alpha: 0.05,
        },
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("the constancy test runs");
    let erfc_one = 0.157_299_207_050_285_13;
    let test = &constancy.result().test;
    assert!((test.statistic - 2.0).abs() < 1e-12, "{}", test.statistic);
    assert_eq!(test.degrees_of_freedom, 1);
    assert!((test.p_value - erfc_one).abs() < 1e-9, "{}", test.p_value);
    let contrast = &constancy.result().contrasts[0];
    assert!((contrast.difference.abs() - 1.0).abs() < 1e-12);
    assert!((contrast.standard_error - 0.5_f64.sqrt()).abs() < 1e-12);
    assert!((contrast.z.abs() - 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((contrast.p_value - erfc_one).abs() < 1e-9, "{}", contrast.p_value);
}

// -- temporal.uncertain_initial_state_bayesian --------------------------------------------------

/// `P(l = 1 | s0, a1)` in tenths, indexed `[s0][a1]`.
const P_L1: [[u64; 2]; 2] = [[3, 7], [2, 8]];
/// Outcome mean in tenths, indexed `[s0][a1][l][a2]`.
const M10: [[[[i64; 2]; 2]; 2]; 2] =
    [[[[3, 4], [4, 6]], [[3, 5], [5, 7]]], [[[4, 3], [7, 6]], [[6, 3], [5, 7]]]];
const SEQUENCE: [u32; 2] = [0, 0];

/// Twenty units of the enumerated two-step SCM; unit means are shifted by +-0.2 alternately, so
/// the pooled cell means are the tabled ones.
fn panel() -> TemporalUnitPanel {
    let mut units = Vec::new();
    for unit in 0..20_usize {
        let shift: i64 = if unit % 2 == 0 { 2 } else { -2 };
        let mut histories = Vec::new();
        for s0 in 0..2_usize {
            for a1 in 0..2_usize {
                let n_one = 20 * P_L1[s0][a1];
                for l in 0..2_usize {
                    let n_l = if l == 1 { n_one } else { 200 - n_one };
                    for a2 in 0..2_usize {
                        let n_cell = n_l / 2;
                        let ones = n_cell / 10 * (M10[s0][a1][l][a2] + shift) as u64;
                        for k in 0..n_cell {
                            histories.push(SequenceHistory::two_step(
                                histories.len() as u64,
                                s0 as u32,
                                a1 as u32,
                                l as u32,
                                a2 as u32,
                                if k < ones { 1.0 } else { 0.0 },
                            ));
                        }
                    }
                }
            }
        }
        units.push(UnitHistories { unit_id: unit as u64, histories });
    }
    TemporalUnitPanel::new("initial-state-panel", Some(units)).expect("a panel")
}

/// The response of the sequence (0, 0) at `s0`, by hand from the tables.
fn hand_response(s0: usize) -> f64 {
    let p_one = P_L1[s0][0] as f64 / 10.0;
    let mean = |l: usize| M10[s0][0][l][0] as f64 / 10.0;
    (1.0 - p_one) * mean(0) + p_one * mean(1)
}

fn premises() -> TemporalPremisesWire {
    TemporalPremisesWire {
        initial_state_variable: "s0".into(),
        time_order: vec!["s0".into(), "a1".into(), "l".into(), "a2".into(), "y".into()],
        source_regime: "source".into(),
        target_regime: "target".into(),
        graph_id: "two-step".into(),
        proof_id: "two-step-proof".into(),
    }
}

#[test]
fn the_published_initial_state_posterior_gives_the_hand_marginalized_effect() {
    assert!((hand_response(0) - 0.33).abs() < 1e-12 && (hand_response(1) - 0.46).abs() < 1e-12);
    // Target weights (0.3, 0.7) with a Dirichlet concentration of 0.5 per state: the posterior
    // mean is (w + 0.5) / (1 + 2 * 0.5) = (0.4, 0.6).
    let mean = posterior_point::dirichlet_supported(
        &[0.3, 0.7],
        PosteriorRequest::IndependentNormal { scale: 0.5 },
        DirichletNamespace::InitialState,
        &ctx(),
    )
    .expect("the posterior mean is published");
    antecedent::evidence_unit!("capability", "temporal.uncertain_initial_state_bayesian");
    assert!((mean[0] - 0.4).abs() < 1e-12 && (mean[1] - 0.6).abs() < 1e-12, "{mean:?}");
    let updated = InitialStateLaw::new(
        InitialStatePopulation::Target,
        "target-state",
        vec![(0, mean[0]), (1, mean[1])],
    )
    .expect("a target law");
    let prepared = TemporalInitialState::prepare_in(
        premises(),
        SEQUENCE,
        InitialStateSpec::Law(updated),
        None,
        panel(),
        None,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("the marginalized effect");
    let hand = 0.4 * hand_response(0) + 0.6 * hand_response(1);
    assert!((hand - 0.408_f64).abs() < 1e-12);
    let got = prepared.marginalized().value;
    assert!((got - hand).abs() < 1e-12, "{got} vs {hand}");
    // The untouched law gives 0.3 * 0.33 + 0.7 * 0.46 = 0.421: the update moved the answer.
    assert!((got - 0.421).abs() > 0.01);
}

// -- temporal.temporal_uncertain_initial_state ---------------------------------------------------------

/// `TemporalInitialState::prepare` on the enumerated two-step panel: target law (.3,.7) gives
/// .3*.33+.7*.46=.421 by hand, fixed-state companion .46; moved from engineering file
#[test]
fn the_published_marginalized_effect_is_the_hand_target_sum_over_the_initial_state_law() {
    antecedent::evidence_unit!("capability", "temporal.temporal_uncertain_initial_state");
    // Target law (0.3, 0.7) over s0: 0.3 * 0.33 + 0.7 * 0.46 = 0.421, each response read by
    // hand from the enumerated tables.
    let law = InitialStateLaw::new(
        InitialStatePopulation::Target,
        "target-state",
        vec![(0, 0.3), (1, 0.7)],
    )
    .expect("a target law");
    let prepared = TemporalInitialState::prepare_in(
        premises(),
        SEQUENCE,
        InitialStateSpec::Law(law),
        Some(1),
        panel(),
        None,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("the marginalized effect");
    let hand = 0.3 * hand_response(0) + 0.7 * hand_response(1);
    assert!((hand - 0.421_f64).abs() < 1e-12);
    let got = prepared.marginalized().value;
    assert!((got - hand).abs() < 1e-12, "{got} vs {hand}");
    // The fixed-state companion at s0 = 1 is that state's response alone.
    let fixed = prepared.fixed().expect("a fixed-state companion").value;
    assert!((fixed - hand_response(1)).abs() < 1e-12, "{fixed}");
}

// -- temporal.new_period_refresh_bayesian -------------------------------------------------------

/// `posterior_point::normal_mean` (Refresh namespace) on outcomes 3,5,10 with N(0,2^2) prior: hand
/// (3/13)/(3/13+1/4)*6=2.88
#[test]
fn the_published_refresh_posterior_is_the_hand_normal_update_of_the_new_period_mean() {
    antecedent::evidence_unit!("capability", "temporal.new_period_refresh_bayesian");
    // New-period outcomes 3, 5, 10: mean 6, sum of squares about the mean 9 + 1 + 16 = 26, so
    // the sample variance is 13 and the mean's precision is 3 / 13. Against a zero-centred
    // normal prior of scale 2 (precision 1/4) the posterior mean is
    // (3/13) / (3/13 + 1/4) * 6 = (12/25) * 6 = 2.88.
    let got = posterior_point::normal_mean(
        &[3.0, 5.0, 10.0],
        PosteriorRequest::IndependentNormal { scale: 2.0 },
        ScalarNamespace::Refresh,
        &ctx(),
    )
    .expect("the refresh posterior mean is published");
    assert!((got - 2.88).abs() < 1e-12, "{got}");
}
