//! Engineering tests of the surface `compiled_twins_supplied_sensitivity.rs` covers. `compiled_twins_supplied_sensitivity.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::manual_midpoint,
    reason = "bits are compared exactly; the fixtures are small; the oracle enumerates at most a few dozen pairs and writes the mid-rank as the textbook does"
)]

use antecedent::analysis::supplied_sensitivity_programs::{
    MATCHED_REENTRY_DETAIL, MatchedDesign, MatchedSensitivityOutcome, SuppliedEValueOutcome,
    SuppliedEstimate, TerminalError, compile_matched_design_sensitivity,
    compile_supplied_estimate_evalue,
};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_validate::rosenbaum::DEFAULT_GAMMA_GRID;
use antecedent_validate::target_native::{RefutationTarget, TargetFamily, TargetQuadrant};
use antecedent_validate::{
    AssumptionRange, ComponentModel, EffectInterval, EffectScale, MatchedSet, MatchedSetScore,
    component_evalue_posterior_range, component_evalue_range, evalue_posterior_range, evalue_range,
    evalue_vector_range, matched_sets_break_even, matched_sets_upper_p, rosenbaum_range,
    rosenbaum_vector_range,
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

fn same_range(compiled: &AssumptionRange, direct: &AssumptionRange) {
    assert_eq!(compiled.target.identity(), direct.target.identity(), "target");
    assert_eq!(compiled.assumption, direct.assumption);
    assert_eq!(compiled.tested.len(), direct.tested.len());
    for (a, b) in compiled.tested.iter().zip(direct.tested.iter()) {
        assert_eq!(a.parameter.to_bits(), b.parameter.to_bits());
        assert_eq!(a.target.to_bits(), b.target.to_bits(), "target at {}", a.parameter);
        assert_eq!(a.test.map(f64::to_bits), b.test.map(f64::to_bits), "test at {}", a.parameter);
    }
    assert_eq!(compiled.break_even.map(f64::to_bits), direct.break_even.map(f64::to_bits));
    assert_eq!(
        compiled.break_even_significance.map(f64::to_bits),
        direct.break_even_significance.map(f64::to_bits)
    );
    assert_eq!(compiled.identity, direct.identity);
}

// ------------------------------------------------------------------ matched designs

/// Pair differences with ties, a zero and both signs.
const PAIRS: [f64; 13] = [1.5, -0.5, 2.0, 2.0, 0.0, 3.1, -1.5, 0.7, 4.2, 2.6, -2.6, 0.9, 1.1];

fn sets() -> Vec<MatchedSet> {
    vec![
        MatchedSet { outcomes: vec![5.0, 1.0, 2.0], treated: 0 },
        MatchedSet { outcomes: vec![3.0, 4.0, 0.0, 1.5], treated: 1 },
        MatchedSet { outcomes: vec![2.0, 2.5], treated: 1 },
        MatchedSet { outcomes: vec![6.0, 0.5, 1.0], treated: 0 },
    ]
}

#[test]
fn compiled_matched_designs_equal_the_direct_bounds() {
    let gammas = DEFAULT_GAMMA_GRID.to_vec();
    // Pairs.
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
    assert_eq!(program.lowered().route(), "MatchedDesignSensitivity");
    let MatchedSensitivityOutcome::Pairs { analysis, range } = program.execute(&ctx()).unwrap()
    else {
        panic!("a matched-pair outcome");
    };
    let (direct, direct_range) =
        rosenbaum_range(scalar_target(), &PAIRS, &gammas, 0.05, None).unwrap();
    assert_eq!(analysis, direct);
    assert_eq!(format!("{analysis:?}"), format!("{direct:?}"));
    same_range(&range, &direct_range);

    // A vector of designs.
    let vector = target(
        TargetFamily::ConditionalEffect,
        TargetQuadrant::STATIC_FREQUENTIST,
        &["young", "old"],
    );
    let columns = vec![PAIRS.to_vec(), vec![1.0, 2.0, 3.0, -0.25, 4.0, 5.0, 6.0, 0.5]];
    let program = compile_matched_design_sensitivity(
        MatchedDesign::PairVector {
            target: vector.clone(),
            differences: columns.clone(),
            gammas: gammas.clone(),
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    let MatchedSensitivityOutcome::PairVector { analyses, range } =
        program.execute(&ctx()).unwrap()
    else {
        panic!("a matched-pair vector outcome");
    };
    let (direct, direct_range) =
        rosenbaum_vector_range(vector, &columns, &gammas, 0.05, None).unwrap();
    assert_eq!(analyses, direct);
    same_range(&range, &direct_range);

    // Matched sets, both scores.
    for score in [MatchedSetScore::Outcomes, MatchedSetScore::AlignedRanks] {
        let program = compile_matched_design_sensitivity(
            MatchedDesign::Sets { sets: sets(), score, gammas: gammas.clone(), alpha: 0.1 },
            &ctx(),
        )
        .unwrap();
        let MatchedSensitivityOutcome::Sets { grid, gamma_break_even } =
            program.execute(&ctx()).unwrap()
        else {
            panic!("a matched-set outcome");
        };
        let direct: Vec<_> =
            gammas.iter().map(|&g| matched_sets_upper_p(&sets(), score, g).unwrap()).collect();
        assert_eq!(grid.len(), direct.len());
        for (a, b) in grid.iter().zip(&direct) {
            assert_eq!(a.p_value.to_bits(), b.p_value.to_bits());
            assert_eq!(a.expectation.to_bits(), b.expectation.to_bits());
            assert_eq!(a.variance.to_bits(), b.variance.to_bits());
            assert_eq!(a.statistic.to_bits(), b.statistic.to_bits());
        }
        assert_eq!(
            gamma_break_even.map(f64::to_bits),
            matched_sets_break_even(&sets(), score, 0.1).unwrap().map(f64::to_bits)
        );
    }
}

#[test]
fn a_kernel_refusal_is_the_same_refusal_on_both_paths() {
    let zeros = vec![0.0, 0.0, 0.0];
    let program = compile_matched_design_sensitivity(
        MatchedDesign::Pairs {
            target: scalar_target(),
            differences: zeros.clone(),
            gammas: vec![1.0],
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses all-zero differences");
    };
    let direct = rosenbaum_range(scalar_target(), &zeros, &[1.0], 0.05, None).unwrap_err();
    assert_eq!(compiled.to_string(), direct.to_string());

    let program = compile_matched_design_sensitivity(
        MatchedDesign::Sets {
            sets: sets(),
            score: MatchedSetScore::Outcomes,
            gammas: vec![0.5],
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses Gamma below one");
    };
    let direct = matched_sets_upper_p(&sets(), MatchedSetScore::Outcomes, 0.5).unwrap_err();
    assert_eq!(compiled.to_string(), direct.to_string());

    // Inside another program's lowered dispatch the compiler refuses with the family's detail.
    let scoped = ctx().enter_lowered_dispatch(SemanticDigest::from_bytes([3_u8; 32]));
    let refusal = compile_matched_design_sensitivity(
        MatchedDesign::Pairs {
            target: scalar_target(),
            differences: PAIRS.to_vec(),
            gammas: vec![1.0],
            alpha: 0.05,
        },
        &scoped,
    )
    .unwrap_err();
    let text = refusal.to_string();
    assert!(text.contains("public_builder_reentry"), "{text}");
    assert!(text.contains(MATCHED_REENTRY_DETAIL), "{text}");
}

#[test]
fn the_matched_program_identity_is_the_declared_design() {
    let compile = |differences: Vec<f64>, gammas: Vec<f64>, alpha: f64| {
        compile_matched_design_sensitivity(
            MatchedDesign::Pairs { target: scalar_target(), differences, gammas, alpha },
            &ctx(),
        )
        .unwrap()
        .identity()
    };
    let base = compile(PAIRS.to_vec(), vec![1.0, 2.0], 0.05);
    assert_eq!(base, compile(PAIRS.to_vec(), vec![1.0, 2.0], 0.05));
    let mut changed = PAIRS.to_vec();
    changed[3] = 2.000_000_1;
    assert_ne!(base, compile(changed, vec![1.0, 2.0], 0.05));
    assert_ne!(base, compile(PAIRS.to_vec(), vec![1.0, 2.5], 0.05));
    assert_ne!(base, compile(PAIRS.to_vec(), vec![1.0, 2.0], 0.1));
    let other_target = compile_matched_design_sensitivity(
        MatchedDesign::Pairs {
            target: target(
                TargetFamily::ScalarAverageEffect,
                TargetQuadrant::STATIC_BAYESIAN,
                &["effect"],
            ),
            differences: PAIRS.to_vec(),
            gammas: vec![1.0, 2.0],
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    assert_ne!(base, other_target.identity());
    let a = compile_matched_design_sensitivity(
        MatchedDesign::Sets {
            sets: sets(),
            score: MatchedSetScore::Outcomes,
            gammas: vec![1.0],
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    let b = compile_matched_design_sensitivity(
        MatchedDesign::Sets {
            sets: sets(),
            score: MatchedSetScore::AlignedRanks,
            gammas: vec![1.0],
            alpha: 0.05,
        },
        &ctx(),
    )
    .unwrap();
    assert_ne!(a.identity(), b.identity());
    assert_eq!(a.lowered().route(), "MatchedDesignSensitivity");
}

// ------------------------------------------------------------------ supplied estimates

fn ratio(estimate: f64, lower: f64, upper: f64) -> EffectInterval {
    EffectInterval::Ratio { estimate, lower: Some(lower), upper: Some(upper) }
}

#[test]
fn compiled_supplied_estimates_equal_the_direct_evalues() {
    for (interval, scale) in [
        (ratio(3.9, 1.8, 8.7), EffectScale::RiskRatio),
        (ratio(0.4, 0.2, 0.8), EffectScale::OddsRatio { common_outcome: true }),
        (ratio(2.0, 0.9, 4.0), EffectScale::HazardRatio { common_outcome: false }),
        (
            EffectInterval::Standardized { estimate: 0.4, standard_error: Some(0.1) },
            EffectScale::StandardizedMeanDifference,
        ),
    ] {
        let program = compile_supplied_estimate_evalue(
            SuppliedEstimate::Scalar { target: scalar_target(), interval, scale },
            &ctx(),
        )
        .unwrap();
        assert_eq!(program.lowered().route(), "SuppliedEstimateEValue");
        let SuppliedEValueOutcome::Scalar { bounds, range } = program.execute(&ctx()).unwrap()
        else {
            panic!("a scalar outcome");
        };
        let (direct, direct_range) = evalue_range(scalar_target(), interval, scale).unwrap();
        assert_eq!(format!("{bounds:?}"), format!("{direct:?}"));
        same_range(&range, &direct_range);
    }

    let vector = target(
        TargetFamily::ConditionalEffect,
        TargetQuadrant::STATIC_FREQUENTIST,
        &["young", "old"],
    );
    let coordinates = vec![ratio(3.9, 1.8, 8.7), ratio(2.0, 1.2, 3.3)];
    for model in [None, Some(ComponentModel::Mediation), Some(ComponentModel::MarginalStructural)] {
        let program = compile_supplied_estimate_evalue(
            SuppliedEstimate::Vector {
                target: vector.clone(),
                coordinates: coordinates.clone(),
                scale: EffectScale::RiskRatio,
                model,
            },
            &ctx(),
        )
        .unwrap();
        let SuppliedEValueOutcome::Vector { bounds, range } = program.execute(&ctx()).unwrap()
        else {
            panic!("a vector outcome");
        };
        let (direct, direct_range) = match model {
            Some(model) => {
                component_evalue_range(vector.clone(), &coordinates, EffectScale::RiskRatio, model)
            }
            None => evalue_vector_range(vector.clone(), &coordinates, EffectScale::RiskRatio),
        }
        .unwrap();
        assert_eq!(format!("{bounds:?}"), format!("{direct:?}"));
        same_range(&range, &direct_range);
    }

    let posterior_target =
        target(TargetFamily::ConditionalEffect, TargetQuadrant::STATIC_BAYESIAN, &["a", "b"]);
    let draws: Vec<Vec<f64>> = vec![
        (0..400).map(|i| (0.3 + 0.002 * f64::from(i)).exp()).collect(),
        (0..400).map(|i| (1.1 - 0.004 * f64::from(i)).exp()).collect(),
    ];
    for model in [None, Some(ComponentModel::MarginalStructural)] {
        let program = compile_supplied_estimate_evalue(
            SuppliedEstimate::Posterior {
                target: posterior_target.clone(),
                draws: draws.clone(),
                scale: EffectScale::OddsRatio { common_outcome: false },
                level: 0.9,
                model,
            },
            &ctx(),
        )
        .unwrap();
        let SuppliedEValueOutcome::Posterior { summary, range } = program.execute(&ctx()).unwrap()
        else {
            panic!("a posterior outcome");
        };
        let scale = EffectScale::OddsRatio { common_outcome: false };
        let (direct, direct_range) = match model {
            Some(model) => component_evalue_posterior_range(
                posterior_target.clone(),
                &draws,
                scale,
                0.9,
                model,
            ),
            None => evalue_posterior_range(posterior_target.clone(), &draws, scale, 0.9),
        }
        .unwrap();
        assert_eq!(format!("{summary:?}"), format!("{direct:?}"));
        same_range(&range, &direct_range);
    }
}

#[test]
fn a_supplied_estimate_refusal_is_the_kernels() {
    let interval = ratio(-1.0, -2.0, 0.5);
    let program = compile_supplied_estimate_evalue(
        SuppliedEstimate::Scalar {
            target: scalar_target(),
            interval,
            scale: EffectScale::RiskRatio,
        },
        &ctx(),
    )
    .unwrap();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses a non-positive ratio");
    };
    let direct = evalue_range(scalar_target(), interval, EffectScale::RiskRatio).unwrap_err();
    assert_eq!(compiled.to_string(), direct.to_string());
    // Two coordinates against a one-label target.
    let program = compile_supplied_estimate_evalue(
        SuppliedEstimate::Vector {
            target: scalar_target(),
            coordinates: vec![ratio(2.0, 1.5, 3.0), ratio(3.0, 2.0, 4.0)],
            scale: EffectScale::RiskRatio,
            model: None,
        },
        &ctx(),
    )
    .unwrap();
    assert!(matches!(program.execute(&ctx()), Err(TerminalError::Kernel(_))));
    // Inside another program's lowered dispatch the compiler refuses.
    let scoped = ctx().enter_lowered_dispatch(SemanticDigest::from_bytes([5_u8; 32]));
    let refusal = compile_supplied_estimate_evalue(
        SuppliedEstimate::Scalar {
            target: scalar_target(),
            interval: ratio(2.0, 1.5, 3.0),
            scale: EffectScale::RiskRatio,
        },
        &scoped,
    )
    .unwrap_err();
    assert!(refusal.to_string().contains("public_builder_reentry"));
}

#[test]
fn the_estimate_program_identity_is_the_declared_estimate() {
    let compile = |interval: EffectInterval, scale: EffectScale| {
        compile_supplied_estimate_evalue(
            SuppliedEstimate::Scalar { target: scalar_target(), interval, scale },
            &ctx(),
        )
        .unwrap()
    };
    let base = compile(ratio(2.0, 1.5, 3.0), EffectScale::RiskRatio);
    assert_eq!(base.lowered().route(), "SuppliedEstimateEValue");
    assert_eq!(base.identity(), compile(ratio(2.0, 1.5, 3.0), EffectScale::RiskRatio).identity());
    assert_ne!(base.identity(), compile(ratio(2.0, 1.5, 3.1), EffectScale::RiskRatio).identity());
    assert_ne!(
        base.identity(),
        compile(ratio(2.0, 1.5, 3.0), EffectScale::OddsRatio { common_outcome: false }).identity()
    );
    assert_ne!(
        base.identity(),
        compile(
            EffectInterval::Ratio { estimate: 2.0, lower: Some(1.5), upper: None },
            EffectScale::RiskRatio
        )
        .identity()
    );
    let vector = |model: Option<ComponentModel>| {
        compile_supplied_estimate_evalue(
            SuppliedEstimate::Vector {
                target: target(
                    TargetFamily::ConditionalEffect,
                    TargetQuadrant::STATIC_FREQUENTIST,
                    &["a", "b"],
                ),
                coordinates: vec![ratio(2.0, 1.5, 3.0), ratio(3.0, 2.0, 4.0)],
                scale: EffectScale::RiskRatio,
                model,
            },
            &ctx(),
        )
        .unwrap()
        .identity()
    };
    assert_ne!(vector(None), vector(Some(ComponentModel::Mediation)));
    assert_ne!(
        vector(Some(ComponentModel::Mediation)),
        vector(Some(ComponentModel::MarginalStructural))
    );
}
