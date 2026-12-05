//! Known-truth checks of the whole-chain bootstrap unions around an assumption
//! envelope. The generic union is checked against the basic-bootstrap endpoint
//! formula evaluated by hand on replicates whose endpoints are known; the
//! compiler-resampled unions (independent units, complete clusters, moving
//! blocks) are checked against the sampling standard error of a mean of known
//! variance, which the resampling must reproduce within bootstrap noise.
//!
#![allow(
    deprecated,
    reason = "These fixtures retain behavioral coverage of the public compatibility entry points."
)]
#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "the type-7 quantile index is the floor of a nonnegative position within the sample, and a replay reproduces the union exactly"
)]
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::propagation_chain::PropagationChain;
use antecedent::analysis::sampling_assumption_union::{
    ClusterSamplingAssumptionUnionRequest, IidSamplingAssumptionUnionRequest,
    MovingBlockSamplingAssumptionUnionRequest, SamplingAssumptionUnionRequest,
    SuppliedSamplingAssumptionUnionRequest, compile_cluster_sampling_assumption_union,
    compile_iid_sampling_assumption_union, compile_moving_block_sampling_assumption_union,
    compile_sampling_assumption_union, consume_sampling_assumption_union,
};
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind, TableConstruction,
};
use antecedent_core::{DeclaredSamplingDesign, ExecutionContext};
use antecedent_io::propagation_chain_record::{
    ChainOpWire, ChainSourceWire, ChainStageWire, PropagationChainRecordWire,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;

fn envelope_chain(values: &[f64]) -> PropagationChainRecordWire {
    PropagationChain::draft(
        TableConstruction::JointDraws,
        ChainReading::AssumptionEnvelope,
        "answer",
        vec![
            ChainSourceWire::draws("estimate", LawMeaning::Sampling, "joint-table", values),
            ChainSourceWire::interval("bias", 0.0, 1.0),
        ],
        vec![ChainStageWire::new(
            "answer",
            StageKind::DerivedQuantity,
            &["estimate", "bias"],
            ChainOpWire::binary("sum"),
        )],
    )
    .with_output_quantity(ScientificQuantityWire {
        version: 1,
        variable_id: "study.estimate_plus_bias".into(),
        variable_name: "Estimate plus bias".into(),
        role: "outcome".into(),
        units: "points".into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 1,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    })
}

/// Type-7 quantile of a sorted slice, written here from its definition.
fn type7(sorted: &[f64], probability: f64) -> f64 {
    let h = (sorted.len() as f64 - 1.0) * probability;
    let low = h.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    sorted[low] + (h - low as f64) * (sorted[high] - sorted[low])
}

fn ids(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|row| format!("{prefix}-{row}")).collect()
}

#[test]
fn the_union_is_the_basic_bootstrap_endpoint_formula_over_the_replicate_endpoints() {
    antecedent::evidence_unit!("capability", "propagation_chain.sampling_assumption_union");
    // Replicate i shifts the sampling draws {1, 2, 3} by s_i = (i - 50) / 100, so its
    // envelope endpoint means are 2 + s_i and 3 + s_i; the original's are 2 and 3.
    let shifts: Vec<f64> = (0..100).map(|i| (f64::from(i) - 50.0) / 100.0).collect();
    let level = 0.95;
    let ctx = ExecutionContext::for_tests(11);
    let request = SuppliedSamplingAssumptionUnionRequest {
        original: envelope_chain(&[1.0, 2.0, 3.0]),
        bootstrap: shifts
            .iter()
            .map(|shift| envelope_chain(&[1.0 + shift, 2.0 + shift, 3.0 + shift]))
            .collect(),
        replicate_ids: ids("resample", 100),
        resampling_design: DeclaredSamplingDesign::IndependentSubjectTrajectories,
        level,
    };
    let plan = compile_sampling_assumption_union(request, &ctx).expect("compiles");
    let result = plan.execute(&ctx).expect("executes");
    assert!((result.original_lower - 2.0).abs() < 1e-12);
    assert!((result.original_upper - 3.0).abs() < 1e-12);
    // Basic bootstrap: lower = 2 * lower_hat - Q_{1 - a/2}(lower*), upper = 2 * upper_hat - Q_{a/2}(upper*).
    let tail = (1.0 - level) / 2.0;
    let lows: Vec<f64> = shifts.iter().map(|shift| 2.0 + shift).collect();
    let highs: Vec<f64> = shifts.iter().map(|shift| 3.0 + shift).collect();
    let expected_lower = 4.0 - type7(&lows, 1.0 - tail);
    let expected_upper = 6.0 - type7(&highs, tail);
    assert!((result.union_lower - expected_lower).abs() < 1e-9, "{}", result.union_lower);
    assert!((result.union_upper - expected_upper).abs() < 1e-9, "{}", result.union_upper);
    // The hand evaluation of the same formula at these shifts.
    assert!((expected_lower - 1.534_75).abs() < 1e-9);
    assert!((expected_upper - 3.475_25).abs() < 1e-9);
    assert_eq!(result.calibration, "not_measured");
    assert_eq!(result.chain_identities.len(), 101);
    let artifact = plan.export(&result, &ctx).expect("exports");
    let replay = consume_sampling_assumption_union(&artifact, plan.lowered().identity(), &ctx)
        .expect("replays");
    assert_eq!((replay.union_lower - result.union_lower).abs(), 0.0);
}

fn bernoulli_half(n: usize, group: usize) -> Vec<f64> {
    // 0/1 values in runs of `group` rows: mean 1/2, variance 1/4.
    (0..n).map(|row| f64::from(u8::try_from((row / group) % 2).expect("bit"))).collect()
}

/// Independent-unit resampling of 400 values of mean 1/2 and variance 1/4 gives interval
/// half-widths between 0.02 and 0.09 around the analytic 1.96 times 0.025, with original endpoints
/// 0.5 and 1.5 exact. This source assertion is unearned and the interval remains `not_measured`.
#[test]
fn iid_resampling_reproduces_the_standard_error_of_a_mean() {
    antecedent::evidence_unit!("capability", "propagation_chain.iid_sampling_assumption_union");
    // n = 400 values of mean 1/2 and variance 1/4: se = 0.025, half-width 1.96 se = 0.049.
    let ctx = ExecutionContext::for_tests(31);
    let request = IidSamplingAssumptionUnionRequest {
        original: envelope_chain(&bernoulli_half(400, 1)),
        unit_ids: ids("unit", 400),
        bootstrap_replicates: 200,
        level: 0.95,
    };
    let result = compile_iid_sampling_assumption_union(request, &ctx)
        .expect("compiles")
        .execute(&ctx)
        .expect("executes");
    assert!((result.original_lower - 0.5).abs() < 1e-12);
    assert!((result.original_upper - 1.5).abs() < 1e-12);
    let lower_gap = result.original_lower - result.union_lower;
    let upper_gap = result.union_upper - result.original_upper;
    for gap in [lower_gap, upper_gap] {
        assert!((0.02..0.09).contains(&gap), "half-width {gap} is not near 0.049");
    }
    assert_eq!(result.calibration, "not_measured");
}

/// Complete-cluster resampling of 200 two-row clusters constant at 0 or 1 gives half-widths between
/// 0.03 and 0.12 around the analytic 1.96 times 0.5 over the square root of 200 (0.069). This
/// source assertion is unearned and the interval remains `not_measured`.
#[test]
fn cluster_resampling_widens_the_interval_for_dependent_row_pairs() {
    antecedent::evidence_unit!("capability", "propagation_chain.cluster_sampling_assumption_union");
    // 200 complete two-row clusters, each constant at 0 or 1: the mean has 200 effective
    // units, so se = 0.5 / sqrt(200) = 0.0354 and the half-width is about 0.069.
    let ctx = ExecutionContext::for_tests(37);
    let request = ClusterSamplingAssumptionUnionRequest {
        original: envelope_chain(&bernoulli_half(400, 2)),
        unit_ids: ids("unit", 400),
        cluster_ids: (0..400).map(|row| format!("cluster-{}", row / 2)).collect(),
        bootstrap_replicates: 200,
        level: 0.95,
    };
    let result = compile_cluster_sampling_assumption_union(request, &ctx)
        .expect("compiles")
        .execute(&ctx)
        .expect("executes");
    assert!((result.original_lower - 0.5).abs() < 1e-12);
    let lower_gap = result.original_lower - result.union_lower;
    let upper_gap = result.union_upper - result.original_upper;
    for gap in [lower_gap, upper_gap] {
        assert!((0.03..0.12).contains(&gap), "half-width {gap} is not near 0.069");
    }
}

/// Moving blocks of the run length of a slow 0/1 square wave of 400 rows give half-widths between
/// 0.09 and 0.40 around the analytic value near 0.18, against 0.049 for independent units of the
/// same marginal. This source assertion is unearned and the interval remains `not_measured`.
#[test]
fn moving_blocks_carry_the_serial_dependence_that_independent_units_would_miss() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.moving_block_sampling_assumption_union"
    );
    // A slow square wave (runs of 40) has far larger sampling error than 400 independent
    // units of the same marginal (half-width 0.049); blocks of the run length recover it
    // (about 0.18 for ten effectively independent blocks).
    let ctx = ExecutionContext::for_tests(41);
    let request = MovingBlockSamplingAssumptionUnionRequest {
        original: envelope_chain(&bernoulli_half(400, 40)),
        unit_ids: ids("time", 400),
        block_length: 40,
        bootstrap_replicates: 200,
        level: 0.95,
    };
    let result = compile_moving_block_sampling_assumption_union(request, &ctx)
        .expect("compiles")
        .execute(&ctx)
        .expect("executes");
    let lower_gap = result.original_lower - result.union_lower;
    let upper_gap = result.union_upper - result.original_upper;
    for gap in [lower_gap, upper_gap] {
        assert!((0.09..0.40).contains(&gap), "half-width {gap} did not carry the dependence");
    }
}

#[test]
fn malformed_schedules_are_refused() {
    let ctx = ExecutionContext::for_tests(43);
    let short = IidSamplingAssumptionUnionRequest {
        original: envelope_chain(&bernoulli_half(400, 1)),
        unit_ids: ids("unit", 400),
        bootstrap_replicates: 99,
        level: 0.95,
    };
    assert!(compile_iid_sampling_assumption_union(short, &ctx).is_err());
    let one_short = SuppliedSamplingAssumptionUnionRequest {
        original: envelope_chain(&[1.0, 2.0, 3.0]),
        bootstrap: (0..99).map(|_| envelope_chain(&[1.0, 2.0, 3.0])).collect(),
        replicate_ids: ids("resample", 99),
        resampling_design: DeclaredSamplingDesign::IndependentSubjectTrajectories,
        level: 0.95,
    };
    assert!(compile_sampling_assumption_union(one_short, &ctx).is_err());
}

fn shifted_replicates()
-> (Vec<antecedent_io::propagation_chain_record::PropagationChainRecordWire>, f64) {
    let shifts: Vec<f64> = (0..100).map(|i| (f64::from(i) - 50.0) / 100.0).collect();
    let chains = shifts
        .iter()
        .map(|shift| envelope_chain(&[1.0 + shift, 2.0 + shift, 3.0 + shift]))
        .collect();
    (chains, 0.95)
}

/// The deprecated free-text request still compiles, executes and replays with the same endpoints
/// as the typed request. It declares no design, so it publishes no calibration basis.
#[test]
#[allow(deprecated)]
fn the_free_text_design_still_runs_but_publishes_no_calibration_basis() {
    let ctx = ExecutionContext::for_tests(11);
    let (chains, level) = shifted_replicates();
    let legacy = compile_sampling_assumption_union(
        SamplingAssumptionUnionRequest {
            original: envelope_chain(&[1.0, 2.0, 3.0]),
            bootstrap: chains.clone(),
            replicate_ids: ids("resample", 100),
            resampling_design_identity: "hand-built-shift-schedule".into(),
            level,
        },
        &ctx,
    )
    .expect("the free-text request compiles");
    let typed = compile_sampling_assumption_union(
        SuppliedSamplingAssumptionUnionRequest {
            original: envelope_chain(&[1.0, 2.0, 3.0]),
            bootstrap: chains,
            replicate_ids: ids("resample", 100),
            resampling_design: DeclaredSamplingDesign::IndependentSubjectTrajectories,
            level,
        },
        &ctx,
    )
    .expect("the typed request compiles");
    let (old, new) = (legacy.execute(&ctx).unwrap(), typed.execute(&ctx).unwrap());
    assert_eq!(old.union_lower.to_bits(), new.union_lower.to_bits());
    assert_eq!(old.union_upper.to_bits(), new.union_upper.to_bits());
    assert!(legacy.calibration_candidate(&ctx).is_err());
}

/// Every typed design publishes the basis of the executed route, naming the design.
#[test]
fn the_typed_union_publishes_its_calibration_basis() {
    let ctx = ExecutionContext::for_tests(11);
    let (chains, level) = shifted_replicates();
    for design in DeclaredSamplingDesign::ALL {
        let plan = compile_sampling_assumption_union(
            SuppliedSamplingAssumptionUnionRequest {
                original: envelope_chain(&[1.0, 2.0, 3.0]),
                bootstrap: chains.clone(),
                replicate_ids: ids("resample", 100),
                resampling_design: design,
                level,
            },
            &ctx,
        )
        .expect("compiles");
        let candidate = plan.calibration_candidate(&ctx).expect("candidate");
        let basis = candidate.basis;
        assert_eq!(basis.interval_method.as_ref(), "bonferroni_basic_supplied_bootstrap");
        assert_eq!(
            basis.dependence.to_string(),
            format!("supplied_{}_joint_resampling", design.as_str())
        );
        assert_eq!(basis.row_count, 3);
        assert_eq!(basis.replicates_ok, Some(100));
        assert!((basis.level - level).abs() < 1e-15);
        let executed = plan.execute(&ctx).unwrap();
        assert_eq!(candidate.result.union_lower.to_bits(), executed.union_lower.to_bits());
        assert_eq!(candidate.result.union_upper.to_bits(), executed.union_upper.to_bits());
    }
}
