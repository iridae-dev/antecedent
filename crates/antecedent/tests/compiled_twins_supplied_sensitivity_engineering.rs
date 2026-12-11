//! Engineering tests of the surface `compiled_twins_supplied_sensitivity.rs` covers. `compiled_twins_supplied_sensitivity.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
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
    MATCHED_REENTRY_DETAIL, MatchedDesign, MatchedSensitivityOutcome, OvbBenchmark,
    SuppliedEValueOutcome, SuppliedEstimate, SuppliedMediation, SuppliedMediationOutcome,
    SuppliedMsmParameters, SuppliedOvb, SuppliedOvbOutcome, SuppliedPosteriorPredictive,
    SuppliedPriorSensitivity, TerminalError, compile_matched_design_sensitivity,
    compile_supplied_estimate_evalue, compile_supplied_mediation_sensitivity,
    compile_supplied_msm_parameter_sensitivity, compile_supplied_omitted_variable_bias,
    compile_supplied_posterior_predictive_target, compile_supplied_prior_sensitivity_target,
};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_validate::rosenbaum::DEFAULT_GAMMA_GRID;
use antecedent_validate::target_native::{
    PosteriorPredictiveTarget, PriorSensitivityTarget, posterior_predictive_target_check,
    prior_sensitivity_target_check,
};
use antecedent_validate::target_native::{RefutationTarget, TargetFamily, TargetQuadrant};
use antecedent_validate::{
    AssumptionRange, ComponentModel, EffectInterval, EffectScale, LinearAdjustmentSummary,
    MatchedSet, MatchedSetScore, MediationComponent, MediationComponents, MediationPath,
    MediationPaths, MediationPosterior, MediationSensitivitySummary, OvbPosterior, benchmark_bound,
    component_evalue_posterior_range, component_evalue_range, component_ovb_posterior_range,
    component_ovb_range, evalue_posterior_range, evalue_range, evalue_vector_range,
    matched_sets_break_even, matched_sets_upper_p, mediation_path_ovb_range,
    mediation_posterior_range, mediation_vector_range, msm_parameter_fit, ovb_posterior_range,
    ovb_range, ovb_vector_range, rosenbaum_range, rosenbaum_vector_range,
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
    assert_eq!(compiled, direct);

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
    assert_eq!(compiled, direct);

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
    assert_eq!(refusal.reason_code(), Some("public_builder_reentry"), "{refusal}");
    assert_eq!(refusal.detail(), Some(MATCHED_REENTRY_DETAIL), "{refusal}");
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
    assert_eq!(compiled, direct);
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
    assert_eq!(refusal.reason_code(), Some("public_builder_reentry"), "{refusal}");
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

// ------------------------------------------------------------------ supplied summaries

fn summary(estimate: f64, standard_error: f64, dof: f64) -> LinearAdjustmentSummary {
    LinearAdjustmentSummary { estimate, standard_error, dof }
}

fn ovb_scalar(
    summary: LinearAdjustmentSummary,
    benchmarks: Vec<OvbBenchmark>,
    ky: Option<f64>,
) -> SuppliedOvb {
    SuppliedOvb::Scalar {
        target: scalar_target(),
        summary,
        q: 1.0,
        alpha: 0.05,
        r2yz_extreme: 0.5,
        benchmarks,
        kd: 2.0,
        ky,
    }
}

#[test]
fn compiled_supplied_summaries_equal_the_direct_omitted_variable_bias_ranges() {
    let given = summary(0.8, 0.2, 120.0);
    let benchmarks = vec![
        OvbBenchmark { covariate: "age".into(), r2_treatment: 0.05, r2_outcome: 0.1 },
        OvbBenchmark { covariate: "income".into(), r2_treatment: 0.12, r2_outcome: 0.02 },
    ];
    for ky in [None, Some(3.0)] {
        let program = compile_supplied_omitted_variable_bias(
            ovb_scalar(given, benchmarks.clone(), ky),
            &ctx(),
        )
        .unwrap();
        assert_eq!(program.lowered().route(), "SuppliedOmittedVariableBias");
        let SuppliedOvbOutcome::Scalar { summary: validated, benchmarks: adjusted, range } =
            program.execute(&ctx()).unwrap()
        else {
            panic!("a scalar outcome");
        };
        assert_eq!(validated, given);
        let direct_range = ovb_range(scalar_target(), &given, 1.0, 0.05, 0.5).unwrap();
        same_range(&range, &direct_range);
        assert_eq!(adjusted.len(), benchmarks.len());
        for (adjustment, benchmark) in adjusted.iter().zip(&benchmarks) {
            let bound = benchmark_bound(
                benchmark.r2_treatment,
                benchmark.r2_outcome,
                2.0,
                ky.unwrap_or(2.0),
            )
            .unwrap();
            assert_eq!(adjustment.covariate, benchmark.covariate);
            assert_eq!(adjustment.bound, bound);
            assert_eq!(
                adjustment.adjusted_estimate.to_bits(),
                given.adjusted_estimate(bound.r2dz, bound.r2yz).to_bits()
            );
            assert_eq!(
                adjustment.adjusted_standard_error.to_bits(),
                given.adjusted_standard_error(bound.r2dz, bound.r2yz).to_bits()
            );
        }
    }

    let vector = target(
        TargetFamily::ConditionalEffect,
        TargetQuadrant::STATIC_FREQUENTIST,
        &["young", "old"],
    );
    let summaries = vec![summary(0.8, 0.2, 120.0), summary(-0.5, 0.15, 90.0)];
    for model in [None, Some(ComponentModel::Mediation), Some(ComponentModel::MarginalStructural)] {
        let program = compile_supplied_omitted_variable_bias(
            SuppliedOvb::Vector {
                target: vector.clone(),
                summaries: summaries.clone(),
                q: 0.75,
                alpha: 0.1,
                r2yz_extreme: 1.0,
                model,
            },
            &ctx(),
        )
        .unwrap();
        let SuppliedOvbOutcome::Vector { summaries: validated, range } =
            program.execute(&ctx()).unwrap()
        else {
            panic!("a vector outcome");
        };
        assert_eq!(validated, summaries);
        let direct = match model {
            Some(model) => component_ovb_range(vector.clone(), &summaries, 0.75, 0.1, 1.0, model),
            None => ovb_vector_range(vector.clone(), &summaries, 0.75, 0.1, 1.0),
        }
        .unwrap();
        same_range(&range, &direct);
    }

    let posterior_target =
        target(TargetFamily::ConditionalEffect, TargetQuadrant::STATIC_BAYESIAN, &["a", "b"]);
    let coefficients: Vec<Vec<f64>> = vec![
        (0..400).map(|i| 0.8 + 0.001 * f64::from(i)).collect(),
        (0..400).map(|i| 0.5 + 0.0005 * f64::from(i)).collect(),
    ];
    let bias_scale: Vec<Vec<f64>> =
        vec![(0..400).map(|_| 1.4).collect(), (0..400).map(|_| 0.9).collect()];
    for model in [None, Some(ComponentModel::MarginalStructural)] {
        let program = compile_supplied_omitted_variable_bias(
            SuppliedOvb::Posterior {
                target: posterior_target.clone(),
                coefficients: coefficients.clone(),
                bias_scale: bias_scale.clone(),
                level: 0.9,
                r2yz_extreme: 0.5,
                model,
            },
            &ctx(),
        )
        .unwrap();
        let SuppliedOvbOutcome::Posterior { range } = program.execute(&ctx()).unwrap() else {
            panic!("a posterior outcome");
        };
        let posterior = OvbPosterior { coefficients: &coefficients, bias_scale: &bias_scale };
        let direct = match model {
            Some(model) => {
                component_ovb_posterior_range(posterior_target.clone(), &posterior, 0.9, 0.5, model)
            }
            None => ovb_posterior_range(posterior_target.clone(), &posterior, 0.9, 0.5),
        }
        .unwrap();
        same_range(&range, &direct);
    }
}

#[test]
fn a_supplied_summary_refusal_is_the_kernels() {
    for bad in [summary(0.8, 0.0, 120.0), summary(0.8, -0.2, 120.0), summary(0.8, 0.2, 1.0)] {
        let program =
            compile_supplied_omitted_variable_bias(ovb_scalar(bad, Vec::new(), None), &ctx())
                .unwrap();
        let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
            panic!("the kernel refuses an unusable summary");
        };
        let direct =
            LinearAdjustmentSummary::new(bad.estimate, bad.standard_error, bad.dof).unwrap_err();
        assert_eq!(compiled, direct);
    }
    // A benchmark partial R2 of one.
    let program = compile_supplied_omitted_variable_bias(
        ovb_scalar(
            summary(0.8, 0.2, 120.0),
            vec![OvbBenchmark { covariate: "x".into(), r2_treatment: 1.0, r2_outcome: 0.1 }],
            None,
        ),
        &ctx(),
    )
    .unwrap();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses a benchmark partial R2 of one");
    };
    assert_eq!(compiled, benchmark_bound(1.0, 0.1, 2.0, 2.0).unwrap_err());
    // Two summaries against a one-label target.
    let program = compile_supplied_omitted_variable_bias(
        SuppliedOvb::Vector {
            target: scalar_target(),
            summaries: vec![summary(0.8, 0.2, 120.0), summary(0.5, 0.2, 120.0)],
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
            model: None,
        },
        &ctx(),
    )
    .unwrap();
    assert!(matches!(program.execute(&ctx()), Err(TerminalError::Kernel(_))));
    // Inside another program's lowered dispatch the compiler refuses.
    let scoped = ctx().enter_lowered_dispatch(SemanticDigest::from_bytes([5_u8; 32]));
    let refusal = compile_supplied_omitted_variable_bias(
        ovb_scalar(summary(0.8, 0.2, 120.0), Vec::new(), None),
        &scoped,
    )
    .unwrap_err();
    assert_eq!(refusal.reason_code(), Some("public_builder_reentry"), "{refusal}");
}

#[test]
fn the_summary_program_identity_is_the_declared_summary() {
    let identity = |summary: LinearAdjustmentSummary, benchmarks: Vec<OvbBenchmark>| {
        compile_supplied_omitted_variable_bias(ovb_scalar(summary, benchmarks, None), &ctx())
            .unwrap()
            .identity()
    };
    let benchmark =
        |r2_treatment: f64| OvbBenchmark { covariate: "x".into(), r2_treatment, r2_outcome: 0.1 };
    let base = identity(summary(0.8, 0.2, 120.0), vec![benchmark(0.05)]);
    assert_eq!(base, identity(summary(0.8, 0.2, 120.0), vec![benchmark(0.05)]));
    assert_ne!(base, identity(summary(0.81, 0.2, 120.0), vec![benchmark(0.05)]));
    assert_ne!(base, identity(summary(0.8, 0.21, 120.0), vec![benchmark(0.05)]));
    assert_ne!(base, identity(summary(0.8, 0.2, 121.0), vec![benchmark(0.05)]));
    assert_ne!(base, identity(summary(0.8, 0.2, 120.0), vec![benchmark(0.06)]));
    assert_ne!(base, identity(summary(0.8, 0.2, 120.0), Vec::new()));
}

fn mediation_summary(beta: f64, rho: f64) -> MediationSensitivitySummary {
    MediationSensitivitySummary {
        beta_mediator: beta,
        sigma_total: 1.2,
        sigma_mediator: 0.9,
        rho_tilde: rho,
    }
}

fn mediation_vector_target() -> RefutationTarget {
    target(TargetFamily::Mediation, TargetQuadrant::STATIC_FREQUENTIST, &["near", "far"])
}

#[test]
fn compiled_supplied_mediation_equals_the_direct_mediation_ranges() {
    let target = mediation_vector_target();
    let coordinates = vec![
        MediationComponents::new(mediation_summary(0.6, 0.1), 0.9).unwrap(),
        MediationComponents::new(mediation_summary(0.4, -0.2), 0.7).unwrap(),
    ];
    for component in [MediationComponent::Indirect, MediationComponent::Direct] {
        let program = compile_supplied_mediation_sensitivity(
            SuppliedMediation::Components {
                target: target.clone(),
                coordinates: coordinates.clone(),
                component,
            },
            &ctx(),
        )
        .unwrap();
        assert_eq!(program.lowered().route(), "SuppliedMediationSensitivity");
        let SuppliedMediationOutcome::Components { coordinates: validated, range } =
            program.execute(&ctx()).unwrap()
        else {
            panic!("a components outcome");
        };
        assert_eq!(validated, coordinates);
        let direct = mediation_vector_range(target.clone(), &coordinates, component).unwrap();
        same_range(&range, &direct);
    }

    let posterior_target = RefutationTarget::new(
        TargetFamily::Mediation,
        TargetQuadrant::STATIC_BAYESIAN,
        ["near", "far"],
        [7_u8; 32],
    )
    .unwrap();
    let column = |base: f64, step: f64| -> Vec<f64> {
        (0..300).map(|i| base + step * f64::from(i)).collect()
    };
    let beta_mediator = vec![column(0.55, 0.0005), column(0.35, 0.0004)];
    let sigma_total = vec![column(1.1, 0.0002), column(1.2, 0.0002)];
    let sigma_mediator = vec![column(0.85, 0.0002), column(0.9, 0.0002)];
    let rho_tilde = vec![column(0.0, 0.0003), column(-0.1, 0.0003)];
    let total_effect = vec![column(0.85, 0.0004), column(0.65, 0.0004)];
    for component in [MediationComponent::Indirect, MediationComponent::Direct] {
        let program = compile_supplied_mediation_sensitivity(
            SuppliedMediation::Posterior {
                target: posterior_target.clone(),
                beta_mediator: beta_mediator.clone(),
                sigma_total: sigma_total.clone(),
                sigma_mediator: sigma_mediator.clone(),
                rho_tilde: rho_tilde.clone(),
                total_effect: total_effect.clone(),
                component,
                level: 0.9,
            },
            &ctx(),
        )
        .unwrap();
        let SuppliedMediationOutcome::Posterior { range } = program.execute(&ctx()).unwrap() else {
            panic!("a posterior outcome");
        };
        let posterior = MediationPosterior {
            beta_mediator: &beta_mediator,
            sigma_total: &sigma_total,
            sigma_mediator: &sigma_mediator,
            rho_tilde: &rho_tilde,
            total_effect: &total_effect,
        };
        let direct =
            mediation_posterior_range(posterior_target.clone(), &posterior, component, 0.9)
                .unwrap();
        same_range(&range, &direct);
    }

    let paths = vec![
        MediationPaths {
            treatment_mediator: summary(0.6, 0.12, 150.0),
            mediator_outcome: summary(0.5, 0.1, 150.0),
            treatment_outcome: summary(0.3, 0.11, 150.0),
        },
        MediationPaths {
            treatment_mediator: summary(0.45, 0.1, 140.0),
            mediator_outcome: summary(0.4, 0.09, 140.0),
            treatment_outcome: summary(0.25, 0.1, 140.0),
        },
    ];
    for path in [
        MediationPath::TreatmentMediator,
        MediationPath::MediatorOutcome,
        MediationPath::TreatmentOutcome,
        MediationPath::Indirect,
    ] {
        let program = compile_supplied_mediation_sensitivity(
            SuppliedMediation::Paths {
                target: target.clone(),
                coordinates: paths.clone(),
                path,
                q: 1.0,
                alpha: 0.05,
                r2yz_extreme: 1.0,
            },
            &ctx(),
        )
        .unwrap();
        let SuppliedMediationOutcome::Paths { coordinates: validated, range } =
            program.execute(&ctx()).unwrap()
        else {
            panic!("a paths outcome");
        };
        assert_eq!(validated, paths);
        let direct =
            mediation_path_ovb_range(target.clone(), &paths, path, 1.0, 0.05, 1.0).unwrap();
        same_range(&range, &direct);
    }
}

#[test]
fn a_supplied_mediation_refusal_is_the_kernels() {
    let target = mediation_vector_target();
    // A residual correlation of one.
    let bad = MediationComponents { mediation: mediation_summary(0.6, 1.0), total_effect: 0.9 };
    let good = MediationComponents::new(mediation_summary(0.4, 0.0), 0.7).unwrap();
    let program = compile_supplied_mediation_sensitivity(
        SuppliedMediation::Components {
            target: target.clone(),
            coordinates: vec![bad, good],
            component: MediationComponent::Indirect,
        },
        &ctx(),
    )
    .unwrap();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses a residual correlation of one");
    };
    assert_eq!(compiled, MediationComponents::new(mediation_summary(0.6, 1.0), 0.9).unwrap_err());
    // One coordinate against a two-label target.
    let program = compile_supplied_mediation_sensitivity(
        SuppliedMediation::Components {
            target: target.clone(),
            coordinates: vec![good],
            component: MediationComponent::Indirect,
        },
        &ctx(),
    )
    .unwrap();
    let direct =
        mediation_vector_range(target.clone(), &[good], MediationComponent::Indirect).unwrap_err();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses a coordinate count other than the target's");
    };
    assert_eq!(compiled, direct);
    // A non-positive standard error in a path.
    let paths = vec![
        MediationPaths {
            treatment_mediator: summary(0.6, 0.0, 150.0),
            mediator_outcome: summary(0.5, 0.1, 150.0),
            treatment_outcome: summary(0.3, 0.11, 150.0),
        };
        2
    ];
    let program = compile_supplied_mediation_sensitivity(
        SuppliedMediation::Paths {
            target: target.clone(),
            coordinates: paths,
            path: MediationPath::Indirect,
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
        },
        &ctx(),
    )
    .unwrap();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses a non-positive standard error");
    };
    assert_eq!(compiled, LinearAdjustmentSummary::new(0.6, 0.0, 150.0).unwrap_err());
    // Inside another program's lowered dispatch the compiler refuses.
    let scoped = ctx().enter_lowered_dispatch(SemanticDigest::from_bytes([5_u8; 32]));
    let refusal = compile_supplied_mediation_sensitivity(
        SuppliedMediation::Components {
            target,
            coordinates: vec![good, good],
            component: MediationComponent::Indirect,
        },
        &scoped,
    )
    .unwrap_err();
    assert_eq!(refusal.reason_code(), Some("public_builder_reentry"), "{refusal}");
}

#[test]
fn the_mediation_program_identity_is_the_declared_summaries() {
    let target = mediation_vector_target();
    let identity = |beta: f64, component: MediationComponent| {
        let coordinates = vec![
            MediationComponents::new(mediation_summary(beta, 0.1), 0.9).unwrap(),
            MediationComponents::new(mediation_summary(0.4, -0.2), 0.7).unwrap(),
        ];
        compile_supplied_mediation_sensitivity(
            SuppliedMediation::Components { target: target.clone(), coordinates, component },
            &ctx(),
        )
        .unwrap()
        .identity()
    };
    let base = identity(0.6, MediationComponent::Indirect);
    assert_eq!(base, identity(0.6, MediationComponent::Indirect));
    assert_ne!(base, identity(0.61, MediationComponent::Indirect));
    assert_ne!(base, identity(0.6, MediationComponent::Direct));
}

fn draw_matrix(base: &[f64], count: usize, step: f64) -> Vec<f64> {
    (0..count)
        .flat_map(|i| {
            base.iter().enumerate().map(move |(j, b)| {
                b + step * f64::from(i as u32) + 0.01 * f64::from(((i * 7 + j * 3) % 11) as u32)
            })
        })
        .collect()
}

fn world_target(bayesian: bool) -> RefutationTarget {
    let quadrant =
        if bayesian { TargetQuadrant::STATIC_BAYESIAN } else { TargetQuadrant::STATIC_FREQUENTIST };
    target(TargetFamily::WorldValued, quadrant, &["a", "b"])
}

#[test]
fn compiled_supplied_target_checks_equal_the_direct_reports() {
    let target = world_target(true);
    let baseline = draw_matrix(&[0.0, 1.0], 200, 0.001);
    let alternatives: Vec<(std::sync::Arc<str>, Vec<f64>)> = vec![
        ("wide".into(), draw_matrix(&[0.1, 1.2], 150, 0.002)),
        ("narrow".into(), draw_matrix(&[-0.05, 0.9], 180, 0.0005)),
    ];
    let program = compile_supplied_prior_sensitivity_target(
        SuppliedPriorSensitivity::new(target.clone(), baseline.clone(), alternatives.clone(), 0.5),
        &ctx(),
    )
    .unwrap();
    assert_eq!(program.lowered().route(), "SuppliedPriorSensitivityTarget");
    let compiled = program.execute(&ctx()).unwrap();
    let direct = prior_sensitivity_target_check(&PriorSensitivityTarget {
        target: &target,
        baseline: &baseline,
        alternatives: &alternatives,
        tolerance: 0.5,
    })
    .unwrap();
    assert_eq!(compiled, direct);

    let draws = draw_matrix(&[0.0, 1.0], 200, 0.001);
    let replicated = draw_matrix(&[0.02, 1.01], 200, 0.001);
    let observed = vec![0.1, 1.05];
    let program = compile_supplied_posterior_predictive_target(
        SuppliedPosteriorPredictive::new(
            target.clone(),
            observed.clone(),
            draws.clone(),
            replicated.clone(),
            0.05,
        ),
        &ctx(),
    )
    .unwrap();
    assert_eq!(program.lowered().route(), "SuppliedPosteriorPredictiveTarget");
    let compiled = program.execute(&ctx()).unwrap();
    let direct = posterior_predictive_target_check(&PosteriorPredictiveTarget {
        target: &target,
        observed: &observed,
        draws: &draws,
        replicated: &replicated,
        alpha: 0.05,
    })
    .unwrap();
    assert_eq!(compiled, direct);
}

#[test]
fn a_supplied_target_check_refusal_is_the_kernels() {
    let target = world_target(true);
    let baseline = draw_matrix(&[0.0, 1.0], 200, 0.001);
    // No alternative prior.
    let program = compile_supplied_prior_sensitivity_target(
        SuppliedPriorSensitivity::new(target.clone(), baseline.clone(), Vec::new(), 0.5),
        &ctx(),
    )
    .unwrap();
    let direct = prior_sensitivity_target_check(&PriorSensitivityTarget {
        target: &target,
        baseline: &baseline,
        alternatives: &[],
        tolerance: 0.5,
    })
    .unwrap_err();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses a check without an alternative prior");
    };
    assert_eq!(compiled, direct);
    // An alpha outside (0, 1).
    let draws = draw_matrix(&[0.0, 1.0], 50, 0.001);
    let program = compile_supplied_posterior_predictive_target(
        SuppliedPosteriorPredictive::new(
            target.clone(),
            vec![0.0, 1.0],
            draws.clone(),
            draws.clone(),
            1.5,
        ),
        &ctx(),
    )
    .unwrap();
    let direct = posterior_predictive_target_check(&PosteriorPredictiveTarget {
        target: &target,
        observed: &[0.0, 1.0],
        draws: &draws,
        replicated: &draws,
        alpha: 1.5,
    })
    .unwrap_err();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("the kernel refuses an alpha outside (0, 1)");
    };
    assert_eq!(compiled, direct);
    // Inside another program's lowered dispatch the compiler refuses.
    let scoped = ctx().enter_lowered_dispatch(SemanticDigest::from_bytes([5_u8; 32]));
    let refusal = compile_supplied_prior_sensitivity_target(
        SuppliedPriorSensitivity::new(target.clone(), baseline, Vec::new(), 0.5),
        &scoped,
    )
    .unwrap_err();
    assert_eq!(refusal.reason_code(), Some("public_builder_reentry"), "{refusal}");
    let refusal = compile_supplied_posterior_predictive_target(
        SuppliedPosteriorPredictive::new(target, vec![0.0, 1.0], draws.clone(), draws, 0.05),
        &scoped,
    )
    .unwrap_err();
    assert_eq!(refusal.reason_code(), Some("public_builder_reentry"), "{refusal}");
}

#[test]
fn the_target_check_program_identities_are_the_declared_draws() {
    let target = world_target(true);
    let baseline = draw_matrix(&[0.0, 1.0], 100, 0.001);
    let alternative = |label: &str, shift: f64| -> Vec<(std::sync::Arc<str>, Vec<f64>)> {
        vec![(label.into(), draw_matrix(&[shift, 1.0], 100, 0.001))]
    };
    let prior = |label: &str, shift: f64, tolerance: f64| {
        compile_supplied_prior_sensitivity_target(
            SuppliedPriorSensitivity::new(
                target.clone(),
                baseline.clone(),
                alternative(label, shift),
                tolerance,
            ),
            &ctx(),
        )
        .unwrap()
        .identity()
    };
    let base = prior("wide", 0.1, 0.5);
    assert_eq!(base, prior("wide", 0.1, 0.5));
    assert_ne!(base, prior("tight", 0.1, 0.5));
    assert_ne!(base, prior("wide", 0.2, 0.5));
    assert_ne!(base, prior("wide", 0.1, 0.6));

    let predictive = |observed: f64, alpha: f64| {
        compile_supplied_posterior_predictive_target(
            SuppliedPosteriorPredictive::new(
                target.clone(),
                vec![observed, 1.0],
                baseline.clone(),
                baseline.clone(),
                alpha,
            ),
            &ctx(),
        )
        .unwrap()
        .identity()
    };
    let base = predictive(0.1, 0.05);
    assert_eq!(base, predictive(0.1, 0.05));
    assert_ne!(base, predictive(0.2, 0.05));
    assert_ne!(base, predictive(0.1, 0.1));
}

// ------------------------------------------------------------------ supplied marginal structural model rows

fn msm_target() -> RefutationTarget {
    target(
        TargetFamily::JointContrast,
        TargetQuadrant::STATIC_FREQUENTIST,
        &["period[0]", "period[1]"],
    )
}

/// Two exposure columns of a 40-subject cohort and non-uniform subject weights.
fn msm_rows_data() -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let dose: Vec<f64> = (0..40).map(|i| f64::from(i % 5)).collect();
    let trend: Vec<f64> = (0..40).map(|i| (0.37 * f64::from(i)).sin()).collect();
    let outcome: Vec<f64> = (0..40)
        .map(|i| 1.0 + 0.5 * dose[i] + 0.05 * trend[i] + 0.8 * (1.3 * f64::from(i as u32)).sin())
        .collect();
    let weights: Vec<f64> = (0..40).map(|i| 0.5 + f64::from(i % 3) * 0.5).collect();
    (outcome, vec![dose, trend], weights)
}

#[test]
fn the_supplied_msm_program_equals_the_direct_fit_and_range() {
    let (outcome, exposures, weights) = msm_rows_data();
    for (q, alpha, r2yz_extreme) in [(1.0, 0.05, 1.0), (0.75, 0.1, 0.5)] {
        let program = compile_supplied_msm_parameter_sensitivity(
            SuppliedMsmParameters::new(
                msm_target(),
                outcome.clone(),
                exposures.clone(),
                weights.clone(),
                q,
                alpha,
                r2yz_extreme,
            ),
            &ctx(),
        )
        .unwrap();
        assert_eq!(program.lowered().route(), "SuppliedMsmParameterSensitivity");
        let compiled = program.execute(&ctx()).unwrap();
        let direct = msm_parameter_fit(&outcome, &exposures, &weights).unwrap();
        assert_eq!(compiled.summaries, direct);
        let range = component_ovb_range(
            msm_target(),
            &direct,
            q,
            alpha,
            r2yz_extreme,
            ComponentModel::MarginalStructural,
        )
        .unwrap();
        same_range(&compiled.range, &range);
        assert!(
            compiled.measurement().unit().is_some_and(
                |unit| unit.ends_with("design_based.supplied_msm_parameter_sensitivity")
            )
        );
    }
}

#[test]
fn a_supplied_msm_refusal_is_the_kernels() {
    let (outcome, exposures, weights) = msm_rows_data();
    let run = |outcome: &[f64], exposures: &[Vec<f64>], weights: &[f64], q: f64| {
        compile_supplied_msm_parameter_sensitivity(
            SuppliedMsmParameters::new(
                msm_target(),
                outcome.to_vec(),
                exposures.to_vec(),
                weights.to_vec(),
                q,
                0.05,
                1.0,
            ),
            &ctx(),
        )
        .unwrap()
        .execute(&ctx())
    };
    // A negative weight and a misaligned weight vector are the fit's refusals.
    let mut negative = weights.clone();
    negative[2] = -1.0;
    let Err(TerminalError::Kernel(compiled)) = run(&outcome, &exposures, &negative, 1.0) else {
        panic!("the fit refuses a negative weight");
    };
    assert_eq!(compiled, msm_parameter_fit(&outcome, &exposures, &negative).unwrap_err());
    let short = &weights[..39];
    let Err(TerminalError::Kernel(compiled)) = run(&outcome, &exposures, short, 1.0) else {
        panic!("the fit refuses one weight fewer than rows");
    };
    assert_eq!(compiled, msm_parameter_fit(&outcome, &exposures, short).unwrap_err());
    // A strength outside the range's domain is the range kernel's refusal.
    let fit = msm_parameter_fit(&outcome, &exposures, &weights).unwrap();
    let Err(TerminalError::Kernel(compiled)) = run(&outcome, &exposures, &weights, -1.0) else {
        panic!("the range refuses q not positive");
    };
    let direct = component_ovb_range(
        msm_target(),
        &fit,
        -1.0,
        0.05,
        1.0,
        ComponentModel::MarginalStructural,
    )
    .unwrap_err();
    assert_eq!(compiled, direct);
    // One column against a two-label target.
    let Err(TerminalError::Kernel(compiled)) = run(&outcome, &exposures[..1], &weights, 1.0) else {
        panic!("the range refuses a parameter count other than the target's");
    };
    let one = msm_parameter_fit(&outcome, &exposures[..1], &weights).unwrap();
    let direct =
        component_ovb_range(msm_target(), &one, 1.0, 0.05, 1.0, ComponentModel::MarginalStructural)
            .unwrap_err();
    assert_eq!(compiled, direct);
    // Inside another program's lowered dispatch the compiler refuses.
    let scoped = ctx().enter_lowered_dispatch(SemanticDigest::from_bytes([5_u8; 32]));
    let refusal = compile_supplied_msm_parameter_sensitivity(
        SuppliedMsmParameters::new(msm_target(), outcome, exposures, weights, 1.0, 0.05, 1.0),
        &scoped,
    )
    .unwrap_err();
    assert_eq!(refusal.reason_code(), Some("public_builder_reentry"), "{refusal}");
}

#[test]
fn the_supplied_msm_program_identity_is_the_declared_rows() {
    let (outcome, exposures, weights) = msm_rows_data();
    let identity = |weights: &[f64], exposures: &[Vec<f64>], q: f64| {
        compile_supplied_msm_parameter_sensitivity(
            SuppliedMsmParameters::new(
                msm_target(),
                outcome.clone(),
                exposures.to_vec(),
                weights.to_vec(),
                q,
                0.05,
                1.0,
            ),
            &ctx(),
        )
        .unwrap()
        .identity()
    };
    let base = identity(&weights, &exposures, 1.0);
    assert_eq!(base, identity(&weights, &exposures, 1.0));
    assert_ne!(base, identity(&weights, &exposures, 0.9));
    let mut other = weights.clone();
    other[0] += 0.25;
    assert_ne!(base, identity(&other, &exposures, 1.0));
    let swapped = vec![exposures[1].clone(), exposures[0].clone()];
    assert_ne!(base, identity(&weights, &swapped, 1.0));
}
