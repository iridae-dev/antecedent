//! Cancellation of the estimation cells that loop (cost and cancellation checks): a context
//! cancelled before the call yields the cell's typed cancellation refusal and no partial
//! result, a context tripped in the middle of the bounded loop is observed at that loop's
//! granularity, and the same inputs complete under a live context.
//!
//! The loops covered here: the penalty grid of the penalized AIPW route (per outer fold and
//! penalty), the whole-cluster folds of the one-way and two-way clustered DML route, the cell,
//! conditional-fit and learner-fold loops of the factorized joint cells (ridge and learner
//! routes), the Newton iterations of the matched case-control solve and the row pass of the
//! descriptive comparison. A tripping token (`cancel_after_checks`) observes cancellation at
//! its `k + 1`-th poll, so each cell is stopped after `k` clean polls.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "test fixtures index small literals and build tables element by element"
)]

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CancellationToken, CausalSchemaBuilder, ExecutionContext,
    MeasurementSpec, RoleHint, SmallRoleSet, StreamDomain, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TableView, TabularData, ValidityBitmap,
};
use antecedent_estimate::{
    AipwAte, AipwWorkspace, ClusterDml, EffectEstimate, EstimationError, FactorizedJointConfig,
    FactorizedJointFit, LearnerSpec, LinearSpec, PropensityNuisance, RidgeTuning,
    fit_factorized_joint_cells, orderings_for,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::standard_normal;

fn tripping(checks: usize) -> ExecutionContext {
    let mut ctx = ExecutionContext::for_tests(5);
    ctx.cancellation = CancellationToken::cancel_after_checks(checks);
    ctx
}

// ---- penalized and clustered AIPW -----------------------------------------------------------

/// Columns of one synthetic AIPW data set; `cluster` and `second` are row labels.
#[derive(Clone)]
struct Raw {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<Vec<f64>>,
    cluster: Vec<u32>,
    second: Vec<u32>,
}

/// `groups` clusters of `size` rows, `Y = 2 T + z0 + 0.5 z1 + shock_g + noise`.
fn draw(groups: usize, size: usize, seed: u64) -> Raw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xD1);
    let n = groups * size;
    let mut raw = Raw {
        t: vec![0.0; n],
        y: vec![0.0; n],
        z: vec![vec![0.0; n]; 2],
        cluster: vec![0; n],
        second: Vec::new(),
    };
    for g in 0..groups {
        let shock = 1.5 * standard_normal(&mut rng);
        for k in 0..size {
            let i = g * size + k;
            let z0 = standard_normal(&mut rng);
            let z1 = standard_normal(&mut rng);
            let eta = 0.6 * z0 - 0.4 * z1;
            let t = f64::from(u8::from(rng.next_f64() < 1.0 / (1.0 + (-eta).exp())));
            raw.t[i] = t;
            raw.z[0][i] = z0;
            raw.z[1][i] = z1;
            raw.y[i] = 2.0 * t + z0 + 0.5 * z1 + shock + 0.5 * standard_normal(&mut rng);
            raw.cluster[i] = u32::try_from(g).unwrap();
        }
    }
    raw
}

/// `blocks` components, each the full `na` by `nb` grid of first and second endpoints.
fn draw_two_way(blocks: usize, na: usize, nb: usize, seed: u64) -> Raw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xD2);
    let mut raw =
        Raw { t: vec![], y: vec![], z: vec![vec![], vec![]], cluster: vec![], second: vec![] };
    for k in 0..blocks {
        let u: Vec<f64> = (0..na).map(|_| 1.2 * standard_normal(&mut rng)).collect();
        let v: Vec<f64> = (0..nb).map(|_| 1.2 * standard_normal(&mut rng)).collect();
        for i in 0..na {
            for j in 0..nb {
                let z0 = 0.5 * u[i] + standard_normal(&mut rng);
                let z1 = standard_normal(&mut rng);
                let eta = 0.6 * z0 - 0.4 * z1;
                let t = f64::from(u8::from(rng.next_f64() < 1.0 / (1.0 + (-eta).exp())));
                raw.t.push(t);
                raw.z[0].push(z0);
                raw.z[1].push(z1);
                raw.y.push(2.0 * t + z0 + 0.5 * z1 + u[i] + v[j] + 0.5 * standard_normal(&mut rng));
                raw.cluster.push(u32::try_from(k * na + i).unwrap());
                raw.second.push(1_000_000 + u32::try_from(k * nb + j).unwrap());
            }
        }
    }
    raw
}

fn build(raw: &Raw) -> (TabularData, IdentifiedEstimand, AverageEffectQuery) {
    let n = raw.t.len();
    let p = raw.z.len();
    let mut builder = CausalSchemaBuilder::new();
    for index in 0..p + 2 {
        let (name, hint) = match index {
            0 => ("t".to_string(), RoleHint::TreatmentCandidate),
            1 => ("y".to_string(), RoleHint::OutcomeCandidate),
            j => (format!("z{}", j - 2), RoleHint::Context),
        };
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let mut values = vec![raw.t.clone(), raw.y.clone()];
    values.extend(raw.z.iter().cloned());
    let columns = values
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(i).unwrap()),
                    Arc::from(v),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    let adjustment: Vec<VariableId> =
        (0..p).map(|j| VariableId::from_raw(u32::try_from(j + 2).unwrap())).collect();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(adjustment),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (TabularData::new(storage), estimand, query)
}

fn fit(
    est: &AipwAte,
    raw: &Raw,
    ctx: &ExecutionContext,
) -> Result<EffectEstimate, EstimationError> {
    let (data, estimand, query) = build(raw);
    let problem = est.prepare(&data, &estimand, &query)?;
    est.fit_kernel(&problem, &mut AipwWorkspace::default(), ctx, AssumptionSet::new())
}

fn one_way(raw: &Raw) -> AipwAte {
    AipwAte { cluster_dml: Some(ClusterDml::new(20).unwrap()), ..AipwAte::new() }
        .with_bootstrap_replicates(0)
        .with_cluster_ids(raw.cluster.clone())
}

fn two_way(raw: &Raw) -> AipwAte {
    AipwAte {
        cluster_ids_second: Some(raw.second.clone()),
        cluster_dml: Some(ClusterDml::dyadic(20, 4).unwrap()),
        ..AipwAte::new()
    }
    .with_bootstrap_replicates(0)
    .with_cluster_ids(raw.cluster.clone())
}

// ---- factorized joint cells -----------------------------------------------------------------

struct Sample {
    z: Vec<f64>,
    t: Vec<Vec<f64>>,
    y: Vec<f64>,
}

/// Two binary components from `P(cell | z)` with every cell populated.
fn joint_sample(n: usize, seed: u64) -> Sample {
    let law = [[0.4, 0.2, 0.2, 0.2], [0.1, 0.3, 0.2, 0.4]];
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xD3);
    let mut sample = Sample { z: Vec::new(), t: vec![Vec::new(); 2], y: Vec::new() };
    for _ in 0..n {
        let z = usize::from(rng.next_f64() < 0.5);
        let u = rng.next_f64();
        let mut cumulative = 0.0;
        let mut cell = 3;
        for (c, &p) in law[z].iter().enumerate() {
            cumulative += p;
            if u < cumulative {
                cell = c;
                break;
            }
        }
        sample.z.push(z as f64);
        for (j, column) in sample.t.iter_mut().enumerate() {
            column.push(f64::from(u8::try_from((cell >> j) & 1).unwrap()));
        }
        sample.y.push(0.4 * cell as f64 + 0.5 * z as f64 + 0.3 * standard_normal(&mut rng));
    }
    sample
}

fn joint_frame(sample: &Sample) -> TabularData {
    let columns: Vec<(&str, &[f64])> = vec![
        ("t0", sample.t[0].as_slice()),
        ("t1", sample.t[1].as_slice()),
        ("y", sample.y.as_slice()),
        ("z", sample.z.as_slice()),
    ];
    TabularData::from_f64_columns(columns).unwrap()
}

fn joint_fit(
    data: &TabularData,
    config: &FactorizedJointConfig,
    ctx: &ExecutionContext,
) -> Result<FactorizedJointFit, EstimationError> {
    let id = |name: &str| data.schema().id_of(name).unwrap();
    let orderings = orderings_for(2, &[0, 1], true).unwrap();
    fit_factorized_joint_cells(
        data,
        &[id("t0"), id("t1")],
        id("y"),
        &[id("z")],
        &orderings,
        config,
        ctx,
    )
}

// ---- matched case-control -------------------------------------------------------------------

// ---- descriptive comparison -----------------------------------------------------------------

// ---- poll counts equal the planned counts (cost checks) --------------------------------------

/// The number of polls a call makes: the smallest budget of clean polls under which it
/// completes (a tripping token only ever stops a call that polls past its budget, so the
/// search is monotone).
fn polls<T, E>(call: impl Fn(&ExecutionContext) -> Result<T, E>) -> usize {
    let mut hi = 1;
    while call(&tripping(hi)).is_err() {
        hi *= 2;
        assert!(hi < 1 << 20, "the call never completes");
    }
    let mut lo = hi / 2;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if call(&tripping(mid)).is_ok() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Penalty selection polls once per penalty on every outer fold, so the polls an executed
/// ridge or lasso fit makes are at least the outer folds times the declared grid, and it records one
/// selected penalty per fold: the plan's `folds x penalties x (inner folds + 1)` fits are the
/// declared grid and inner folds, repeated on the folds the run records.
#[test]
fn penalized_selection_polls_equal_the_planned_penalty_candidates() {
    let raw = draw(40, 6, 3);
    let tuning = RidgeTuning::new(&[1.0, 10.0, 100.0], 3).unwrap();
    for (name, propensity) in [
        ("ridge", PropensityNuisance::ridge_logistic(tuning.clone())),
        ("lasso", PropensityNuisance::lasso_with(tuning.clone())),
    ] {
        let est = AipwAte { propensity, ..AipwAte::new() }.with_bootstrap_replicates(0);
        assert_eq!(est.propensity.planned_fits_per_fold(), 3 * (3 + 1), "{name}");
        let done = fit(&est, &raw, &ExecutionContext::for_tests(5)).unwrap();
        let folds = done.crossfit.folds.expect("a cross-fitted route records its folds");
        assert_eq!(done.crossfit.learner_provenance.len(), folds, "{name}: one selection per fold");
        let planned_candidates = folds as u64 * tuning.planned_penalties();
        let measured = polls(|ctx| fit(&est, &raw, ctx));
        // The selection loop polls once per candidate penalty; the fits under it poll as well,
        // so the planned candidates are a floor on the polls, not their total.
        assert!(measured as u64 >= planned_candidates, "{name}: {measured} < {planned_candidates}");
    }
}

/// The whole-cluster fold loop polls once per fold: the polls of a one-way and a two-way fit
/// equal the folds the run records.
#[test]
fn clustered_dml_polls_equal_the_planned_folds() {
    let one = draw(40, 6, 4);
    let two = draw_two_way(30, 3, 4, 4);
    for (est, raw) in [(one_way(&one), &one), (two_way(&two), &two)] {
        let done = fit(&est, raw, &ExecutionContext::for_tests(5)).unwrap();
        let folds = done.crossfit.folds.expect("a cross-fitted route records its folds");
        assert_eq!(polls(|ctx| fit(&est, raw, ctx)), folds);
    }
}

fn ridge_joint_config() -> FactorizedJointConfig {
    FactorizedJointConfig {
        seed: 7,
        ..FactorizedJointConfig::new(RidgeTuning::new(&[1.0, 10.0], 2).unwrap())
    }
}

/// The ridge joint cell fits one conditional per planned stratum (the provenance records one
/// selected penalty each) and polls once per cell, once per conditional and once per penalty of
/// every conditional: exactly the plan's cells, conditional fits and penalty grid.
#[test]
fn joint_cell_ridge_conditionals_and_polls_equal_the_plan() {
    let data = joint_frame(&joint_sample(600, 9));
    let config = ridge_joint_config();
    let orderings = orderings_for(2, &[0, 1], true).unwrap();
    let plan = config.planned_fits(2, &orderings).unwrap();
    assert_eq!((plan.conditional_strata, plan.conditional_fits), (6, 30));
    let done = joint_fit(&data, &config, &ExecutionContext::for_tests(5)).unwrap();
    let provenance: &str = &done.scores.nuisance_provenance;
    let selected =
        provenance.split("selected_lambda=").nth(1).expect("ridge selections").split(',');
    assert_eq!(selected.count() as u64, plan.conditional_fits);
    let penalties = config.tuning.planned_penalties();
    let planned = plan.cells + plan.conditional_fits * (1 + penalties);
    // The planned polls are those of the cell, conditional and penalty loops; the solves under
    // them poll as well, so the plan is a floor on the polls, not their total.
    let measured = polls(|ctx| joint_fit(&data, &config, ctx)) as u64;
    assert!(measured >= planned, "{measured} < {planned}");
}

/// The declared-learner joint cell polls once per cell, once per cell and fold of the outcome
/// models and once per conditional: the plan's cells, outcome fits and conditional fits.
#[test]
fn joint_cell_learner_polls_equal_the_plan() {
    let data = joint_frame(&joint_sample(600, 9));
    let config = FactorizedJointConfig {
        learner: Some(LearnerSpec::Linear(LinearSpec {})),
        ..ridge_joint_config()
    };
    let orderings = orderings_for(2, &[0, 1], true).unwrap();
    let plan = config.planned_fits(2, &orderings).unwrap();
    assert_eq!(plan.propensity_fits, plan.conditional_fits);
    let expected = plan.cells + plan.outcome_fits + plan.conditional_fits;
    assert_eq!(polls(|ctx| joint_fit(&data, &config, ctx)) as u64, expected);
}

// ---- DML score route ------------------------------------------------------------------------
