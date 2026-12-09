//! Engineering tests of the surface `generic_aipw_precision.rs` covers. `generic_aipw_precision.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::cast_precision_loss, reason = "bounded diagnostic dimensions")]
#[path = "../../antecedent-estimate/tests/common/candidate_calibration.rs"]
mod candidate;
#[path = "common/measurement.rs"]
mod measurement;
use antecedent::analysis::recalc_cell::{
    ScoreQuantity, ScoreResumeRequest, ScoreResumeSession, execute_resumed_retarget_in,
    freeze_crossfit_scores_in,
};
use antecedent::analysis::recalc_receipt::{
    LawValue, RecalcRequest, RecalcSession, TargetWeights, UtilitySpec, execute_with_receipt,
};
use antecedent_core::recalc::RetargetSupport;
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_estimate::{AipwAte, ScoreTable};
use antecedent_io::frozen_scores_artifact::FrozenScoreTable;
use antecedent_stats::fit_counts::count_least_squares_solves;

fn request(n: usize, seed: u64) -> RecalcRequest {
    let mut generator = candidate::Generator::new(seed);
    let (mut t, mut y, mut z) = (vec![], vec![], vec![]);
    for _ in 0..n {
        let zv = 2. * generator.binary(0.5) as f64 - 1.;
        let tv = generator.binary(0.5) as f64;
        t.push(tv);
        z.push(zv);
        y.push(1. + 0.3 * zv + tv * (2. + 0.5 * zv));
    }
    RecalcRequest {
        columns: vec![("t".into(), t), ("y".into(), y), ("z".into(), z)].into(),
        edges: vec![(2, 0), (2, 1), (0, 1)],
        treatment: 0,
        outcome: 1,
        estimator: AipwAte::new().with_bootstrap_replicates(0),
        target: None,
        utility: UtilitySpec { benefit_per_unit: 1., cost: 0. },
    }
}
fn weights(r: &RecalcRequest) -> TargetWeights {
    TargetWeights {
        weights: r.columns[2].1.iter().map(|z| if *z > 0. { 3. } else { 1. }).collect(),
        depends_on: vec![VariableId::from_raw(2)],
    }
}
struct Sample {
    laws: [LawValue; 2],
    fold_fit_sets: u64,
    kernel_solves: u64,
}
fn portable(session: &RecalcSession, r: &RecalcRequest, n: usize, law: LawValue) -> Option<()> {
    let artifact = freeze_crossfit_scores_in(
        session,
        n as u64,
        RetargetSupport::Supported,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .ok()?;
    let bytes = artifact.to_bytes("generic-aipw-known-target-se").ok()?;
    let checked = FrozenScoreTable::from_bytes(&bytes, Some(artifact.identity())).ok()?;
    let row_ids = ScoreTable::from_frozen(&checked).ok()?.row_index.to_vec();
    let mut fresh = ScoreResumeSession::resume_from_scores(&checked).ok()?;
    let resume = ScoreResumeRequest {
        n_variables: 3,
        edges: r.edges.clone(),
        target: r.target.clone(),
        target_row_ids: Some(row_ids.iter().map(|id| id.get()).collect()),
        utility: r.utility,
        quantity: ScoreQuantity::AverageEffect,
        changed_inputs: vec![],
    };
    let (result, solves) = count_least_squares_solves(|| {
        execute_resumed_retarget_in(
            &mut fresh,
            &resume,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
    });
    let out = result.map_err(|error| eprintln!("generic portable: {error}")).ok()?;
    if solves != 0
        || out.receipt.totals().fold_fits != 0
        || out.receipt.totals().model_fits != 0
        || (out.law.ate - law.ate).abs() > 1e-10
        || (out.law.std_error - law.std_error).abs() > 1e-10
    {
        return None;
    }
    Some(())
}
fn fit(n: usize, seed: u64) -> Option<Sample> {
    let mut r = request(n, seed);
    let ctx = ExecutionContext::for_tests(seed);
    let mut session = RecalcSession::new();
    let (result, kernel_solves) =
        count_least_squares_solves(|| execute_with_receipt(&mut session, &r, &ctx));
    let first = result.map_err(|error| eprintln!("generic first fit: {error}")).ok()?;
    // Ten fold fit sets are five propensity fits plus five two-arm outcome
    // sets. Raw kernel LS solves also include iterative propensity IRLS steps;
    // their independently observed count is reported, never equated to models.
    if first.receipt.totals().fold_fits != 10 || kernel_solves < 10 {
        return None;
    }
    let table = session.score_table()?;
    if table.n_folds != 5
        || table.n_rows != n
        || table.fold_ids.iter().any(|f| *f >= 5)
        || table.adjustment_set.as_ref() != [VariableId::from_raw(2)]
    {
        return None;
    }
    let (unchanged, unchanged_solves) =
        count_least_squares_solves(|| execute_with_receipt(&mut session, &r, &ctx));
    if unchanged_solves != 0 || unchanged.ok()?.receipt.totals().total() != 0 {
        return None;
    }
    r.target = Some(weights(&r));
    let (result, retarget_solves) =
        count_least_squares_solves(|| execute_with_receipt(&mut session, &r, &ctx));
    let weighted = result.map_err(|error| eprintln!("generic weighted: {error}")).ok()?;
    if retarget_solves != 0
        || weighted.receipt.totals().fold_fits != 0
        || weighted.receipt.totals().score_computations != 0
    {
        return None;
    }
    portable(&session, &r, n, weighted.law).or_else(|| {
        eprintln!("generic portable stage failed");
        None
    })?;
    Some(Sample {
        laws: [first.law, weighted.law],
        fold_fit_sets: first.receipt.totals().fold_fits,
        kernel_solves,
    })
}
fn independent_laws(z: &[f64]) -> [LawValue; 2] {
    [false, true].map(|weighted| {
        let w: Vec<_> = z.iter().map(|v| if weighted && *v > 0. { 3. } else { 1. }).collect();
        let total = w.iter().sum::<f64>();
        let mean = z.iter().zip(&w).map(|(z, w)| (2. + 0.5 * z) * w).sum::<f64>() / total;
        let variance = z.len() as f64 / (z.len() - 1) as f64
            * z.iter()
                .zip(&w)
                .map(|(z, w)| (w / total * (2. + 0.5 * z - mean)).powi(2))
                .sum::<f64>();
        LawValue { ate: mean, std_error: variance.sqrt() }
    })
}

#[test]
fn generic_aipw_known_weight_exact_scores_and_frozen_consumer_plumbing() {
    // One engineering frame, no repeated statistical measurement.
    let (n, seed) = (1200, 97);
    let sample =
        fit(n, seed).expect("original five-fold fit and independent frozen retarget must execute");
    let r = request(n, seed);
    let expected = independent_laws(&r.columns[2].1);
    for (actual, oracle) in sample.laws.iter().zip(expected) {
        assert!((actual.ate - oracle.ate).abs() < 1e-9);
        assert!((actual.std_error - oracle.std_error).abs() < 1e-9);
    }
    assert_eq!(sample.fold_fit_sets, 10);
    assert!(sample.kernel_solves >= 10);
}
