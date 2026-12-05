//! Whole-procedure validation of experimental recovery on entire held-out
//! intervention regimes.
//!
//! Every case runs the full procedure: simulate clamp experiments from a known
//! cyclic linear truth with non-zero disturbances and large intercepts, fit the
//! recovery, draw its uncertainty law, retain the law with an intervention that
//! no training regime ran, and compile every draw into the certified equilibrium.
//! The prediction is scored against the truth solved independently and against a
//! fresh sample of the held-out regime that the fit never saw. Holding out rows
//! of a known regime would not exercise this; the held-out regimes here clamp
//! sets of units (including joint clamps) that no training experiment clamped.
//!
//! The ordinary tests check recovery and the shape of the reported uncertainty
//! on fixed seeds. The `#[ignore]`d designs score the repeated-sampling coverage
//! of the reported interval for the held-out interventional mean; they are run
//! by the calibration measurement and nothing here records a coverage number.
//! Inadequate designs (uncovered or rank-deficient constraints) and failed
//! replicates are scored as withheld mass, never as a filled-in answer.
#![allow(clippy::cast_precision_loss, reason = "bounded row and draw counts")]

#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;

use antecedent_core::{
    CausalRng, DeclaredSamplingDesign, ExecutionContext, ResamplingRule, Value, VariableId,
};
use antecedent_estimate::experimental_fit::{
    BootstrapSpec, ExperimentRows, ExperimentalFitOptions, RecoveredEstimate,
    asymptotic_normal_recovery, bootstrap_experimental_recovery, fit_experimental_recovery,
};
use antecedent_estimate::recovery::{
    CertifiedInterventionEvaluation, RecoveryPlanParts, RetainedRecoveryPlan,
    consume_retained_recovery_plan,
};
use antecedent_identify::experiment_moments::{RegimeSample, UnitColumn};
use antecedent_identify::experiment_regime::{
    DependencePremise, ExperimentRegime, PopulationId, RegimeContract, RegimeIntervention,
    SourceIdentity, UnitMask,
};
use antecedent_identify::experimental_recovery::{
    DirectCoefficient, RecoveredCoefficientUncertainty,
};
use antecedent_kernels::standard_normal;
use measurement::{
    CoverageTally, Z95, grid_n, grid_seed, map_replicates, n_sim, normal_interval,
    quantile_interval,
};

const EVIDENCE: &str = "held-out-regime-evidence";
const SOURCE: &str = "clamp-experiment-recovery";

fn node_at(index: usize) -> VariableId {
    VariableId::from_raw(u32::try_from(index).expect("small node index"))
}

/// `x = K x + c + ε`, `K[into * n + from]`, independent disturbances with sd `sd`.
struct Truth {
    k: Vec<f64>,
    c: Vec<f64>,
    sd: Vec<f64>,
}

impl Truth {
    fn n(&self) -> usize {
        self.c.len()
    }

    fn effect(&self, into: usize, from: usize) -> f64 {
        self.k[into * self.n() + from]
    }
}

/// Cycles 0 <-> 1 and 1 <-> 2, plus a negative edge 0 -> 2, with large intercepts.
fn cyclic_truth() -> Truth {
    let mut k = vec![0.0; 9];
    k[1] = 0.3; // 1 -> 0
    k[3] = 0.4; // 0 -> 1
    k[5] = 0.2; // 2 -> 1
    k[6] = -0.3; // 0 -> 2
    k[7] = 0.5; // 1 -> 2
    Truth { k, c: vec![5.0, -3.0, 10.0], sd: vec![1.0, 0.7, 1.2] }
}

/// A null regime and one single-unit clamp per node.
const SINGLE: &[&[usize]] = &[&[], &[0], &[1], &[2]];

/// Overlapping multi-unit clamps: some constraint blocks are overdetermined.
const MULTIPLE: &[&[usize]] = &[&[0, 1], &[1, 2], &[0, 2], &[0]];

const CLAMP_SD: f64 = 1.5;

fn clamp_mean(unit: usize) -> f64 {
    2.0 + 3.0 * unit as f64
}

/// Values the held-out intervention sets, distinct from every training clamp law.
const PROBE_VALUES: [f64; 3] = [4.0, -2.0, 7.0];

fn solve_dense(mut matrix: Vec<f64>, mut rhs: Vec<f64>, n: usize) -> Vec<f64> {
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|a, b| matrix[a * n + col].abs().total_cmp(&matrix[b * n + col].abs()))
            .expect("non-empty pivot range");
        for c in 0..n {
            matrix.swap(col * n + c, pivot * n + c);
        }
        rhs.swap(col, pivot);
        for row in (col + 1)..n {
            let factor = matrix[row * n + col] / matrix[col * n + col];
            for c in col..n {
                matrix[row * n + c] -= factor * matrix[col * n + c];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = ((row + 1)..n).map(|c| matrix[row * n + c] * x[c]).sum();
        x[row] = (rhs[row] - tail) / matrix[row * n + row];
    }
    x
}

/// Equilibrium of `truth` with `clamped` held at `values` and every disturbance at its mean.
fn truth_equilibrium(truth: &Truth, clamp: &[(usize, f64)]) -> Vec<f64> {
    let n = truth.n();
    let free: Vec<usize> = (0..n).filter(|unit| clamp.iter().all(|(c, _)| c != unit)).collect();
    let f = free.len();
    let mut x = vec![0.0; n];
    for &(unit, value) in clamp {
        x[unit] = value;
    }
    let mut matrix = vec![0.0; f * f];
    let mut rhs = vec![0.0; f];
    for (p, &row) in free.iter().enumerate() {
        rhs[p] = truth.c[row] + clamp.iter().map(|&(u, v)| truth.effect(row, u) * v).sum::<f64>();
        for (q, &col) in free.iter().enumerate() {
            matrix[p * f + q] = if p == q { 1.0 } else { 0.0 } - truth.effect(row, col);
        }
    }
    if f > 0 {
        let solved = solve_dense(matrix, rhs, f);
        for (p, &row) in free.iter().enumerate() {
            x[row] = solved[p];
        }
    }
    x
}

/// Columns of `rows` draws of the regime that clamps `clamped`.
fn simulate(truth: &Truth, clamped: &[usize], rows: usize, rng: &mut CausalRng) -> Vec<Vec<f64>> {
    let n = truth.n();
    let free: Vec<usize> = (0..n).filter(|unit| !clamped.contains(unit)).collect();
    let f = free.len();
    let mut columns = vec![Vec::with_capacity(rows); n];
    let mut x = vec![0.0; n];
    for _ in 0..rows {
        for &unit in clamped {
            x[unit] = clamp_mean(unit) + CLAMP_SD * standard_normal(rng);
        }
        let mut matrix = vec![0.0; f * f];
        let mut rhs = vec![0.0; f];
        for (p, &row) in free.iter().enumerate() {
            let pushed: f64 = clamped.iter().map(|&unit| truth.effect(row, unit) * x[unit]).sum();
            rhs[p] = truth.c[row] + truth.sd[row] * standard_normal(rng) + pushed;
            for (q, &col) in free.iter().enumerate() {
                matrix[p * f + q] = if p == q { 1.0 } else { 0.0 } - truth.effect(row, col);
            }
        }
        if f > 0 {
            let solved = solve_dense(matrix, rhs, f);
            for (p, &row) in free.iter().enumerate() {
                x[row] = solved[p];
            }
        }
        for (column, value) in columns.iter_mut().zip(&x) {
            column.push(*value);
        }
    }
    columns
}

fn contract(n: usize, designs: &[&[usize]]) -> RegimeContract {
    RegimeContract {
        regimes: designs
            .iter()
            .enumerate()
            .map(|(index, clamped)| ExperimentRegime {
                targets: clamped
                    .iter()
                    .map(|&unit| RegimeIntervention { unit: node_at(unit), value: Value::Int64(0) })
                    .collect(),
                units: (0..n).map(node_at).collect(),
                population: PopulationId::from_raw(1),
                premise: DependencePremise::Independence,
                source: SourceIdentity::from_raw(u64::try_from(index).expect("index") + 1),
            })
            .collect(),
        mask: UnitMask::default(),
    }
}

/// Experiment rows that own their columns.
struct Dataset {
    contract: RegimeContract,
    data: Vec<Vec<Vec<f64>>>,
}

impl Dataset {
    fn simulate(truth: &Truth, designs: &[&[usize]], rows: usize, seed: u64) -> Self {
        let mut rng = CausalRng::from_seed(seed);
        let data = designs.iter().map(|clamped| simulate(truth, clamped, rows, &mut rng)).collect();
        Self { contract: contract(truth.n(), designs), data }
    }

    fn with_rows<R>(&self, body: impl FnOnce(&ExperimentRows<'_>) -> R) -> R {
        let columns: Vec<Vec<UnitColumn<'_>>> = self
            .data
            .iter()
            .map(|regime| {
                regime
                    .iter()
                    .enumerate()
                    .map(|(unit, values)| UnitColumn {
                        unit: node_at(unit),
                        values: values.as_slice(),
                    })
                    .collect()
            })
            .collect();
        let samples: Vec<RegimeSample<'_>> = columns
            .iter()
            .zip(&self.contract.regimes)
            .map(|(regime, declared)| RegimeSample {
                columns: regime.as_slice(),
                source: declared.source,
            })
            .collect();
        body(&ExperimentRows { contract: &self.contract, samples: &samples })
    }

    fn bootstrap(&self, replicates: usize, batch: usize, seed: u64) -> Option<RecoveredEstimate> {
        let spec = BootstrapSpec {
            design: DeclaredSamplingDesign::IndependentSubjectTrajectories,
            rule: ResamplingRule::RowSubjectIid,
            replicates,
            seed,
            sampling_units: None,
            block_length: None,
            batch,
        };
        self.with_rows(|rows| {
            bootstrap_experimental_recovery(
                rows,
                &ExperimentalFitOptions::default(),
                &spec,
                &ExecutionContext::for_tests(0),
            )
            .ok()
        })
    }
}

/// Retain `law` with a hard clamp that no training regime ran.
fn plan_for(
    law: &RecoveredCoefficientUncertainty,
    clamp: &[(usize, f64)],
    outcome: usize,
) -> RetainedRecoveryPlan {
    RetainedRecoveryPlan::try_new(RecoveryPlanParts {
        uncertainty: law.clone(),
        clamp_nodes: clamp.iter().map(|&(unit, _)| unit).collect(),
        clamp_values: clamp.iter().map(|&(_, value)| value).collect(),
        outcome,
        source_id: SOURCE.to_owned(),
        certifying_evidence: vec![EVIDENCE.to_owned()],
    })
    .expect("the clamp and outcome are coordinates of the law")
}

fn evaluate(
    law: &RecoveredCoefficientUncertainty,
    clamp: &[(usize, f64)],
    outcome: usize,
) -> CertifiedInterventionEvaluation {
    consume_retained_recovery_plan(&plan_for(law, clamp, outcome))
}

fn clamp_at(units: &[usize], value_of: impl Fn(usize) -> f64) -> Vec<(usize, f64)> {
    units.iter().map(|&unit| (unit, value_of(unit))).collect()
}

// -- Calibration designs ------------------------------------------------------------------------
//
// Each replicate simulates fresh clamp experiments, runs the whole recovery, draws the
// uncertainty law, compiles every draw under a joint intervention no training regime ran,
// and reports the equal-tailed interval of the per-draw interventional mean. A replicate
// that withholds any mass reports no interval and counts as a miss. Nothing is measured
// at implementation time.

#[derive(Clone, Copy)]
enum Law {
    AsymptoticNormal,
    Bootstrap,
}

const ASYMPTOTIC_DRAWS: usize = 500;
const BOOTSTRAP_REPLICATES: usize = 200;
const REPORTED_LEVEL: f64 = 0.95;

fn held_out_interval(
    law: Law,
    rows: usize,
    seed: u64,
    clamp: &[(usize, f64)],
    outcome: usize,
) -> Option<(f64, f64)> {
    held_out_interval_trained_on(SINGLE, law, rows, seed, clamp, outcome)
}

fn held_out_interval_trained_on(
    designs: &[&[usize]],
    law: Law,
    rows: usize,
    seed: u64,
    clamp: &[(usize, f64)],
    outcome: usize,
) -> Option<(f64, f64)> {
    let data = Dataset::simulate(&cyclic_truth(), designs, rows, seed);
    let fit =
        data.with_rows(|r| fit_experimental_recovery(r, &ExperimentalFitOptions::default()).ok())?;
    let estimate = match law {
        Law::AsymptoticNormal => {
            asymptotic_normal_recovery(&fit, ASYMPTOTIC_DRAWS, seed ^ 0x5eed).ok()?
        }
        Law::Bootstrap => data.bootstrap(BOOTSTRAP_REPLICATES, 16, seed ^ 0x5eed)?,
    };
    let evaluation = evaluate(estimate.law(), clamp, outcome);
    if evaluation.withheld_mass() > 1e-12 {
        return None;
    }
    let means: Vec<f64> = evaluation
        .draws()
        .iter()
        .filter_map(|draw| draw.outcome_moments(outcome))
        .map(|moments| moments.mean)
        .collect();
    quantile_interval(&means, REPORTED_LEVEL)
}

fn held_out_coverage(name: &str, law: Law, seed_base: u64, clamped: &[usize], outcome: usize) {
    let rows = grid_n(400);
    let clamp = clamp_at(clamped, |unit| PROBE_VALUES[unit]);
    let truth = truth_equilibrium(&cyclic_truth(), &clamp)[outcome];
    let mut tally = CoverageTally::new(name, REPORTED_LEVEL);
    let intervals = map_replicates(n_sim(), |replicate| {
        held_out_interval(law, rows, grid_seed(seed_base + replicate), &clamp, outcome)
    });
    for interval in intervals {
        tally.record(interval, truth);
    }
    tally.assert();
}

#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn held_out_joint_regime_mean_covers_with_asymptotic_normal_draws_l95() {
    held_out_coverage(
        "recovery_held_out_joint_asymptotic_normal",
        Law::AsymptoticNormal,
        0x71_0000,
        &[0, 1],
        2,
    );
}

#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn held_out_joint_regime_mean_covers_with_the_whole_procedure_bootstrap_l95() {
    held_out_coverage("recovery_held_out_joint_bootstrap", Law::Bootstrap, 0x72_0000, &[0, 2], 1);
}

#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn held_out_joint_regime_mean_of_a_cycle_member_covers_l95() {
    // Clamping nodes 1 and 2 leaves node 0 free, so the outcome is the one unit that
    // the two-way feedback with node 1 feeds back into.
    held_out_coverage(
        "recovery_held_out_joint_feedback_member",
        Law::AsymptoticNormal,
        0x73_0000,
        &[1, 2],
        0,
    );
}

/// Coverage of the held-out interventional mean when the training regimes are the overlapping
/// joint clamps `{0,1}`, `{1,2}`, `{0,2}` and `{0}` (some constraint blocks overdetermined) and
/// the held-out regimes are single clamps no training regime ran.
///
/// Design: the same cyclic linear truth and equal-tailed 95% interval of the per-draw
/// interventional mean as the single-clamp designs above, at `grid_n(400)` rows per regime and
/// asymptotic-normal draws; the truth is the equilibrium solved independently. A replicate that
/// withholds mass reports no interval and counts as a miss. Each `(clamp, outcome)` pair is its
/// own tally at the nominal level `0.95`.
#[doc = "antecedent-measurement-group 2576 grid"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn held_out_single_clamp_mean_covers_with_overlapping_joint_training_l95() {
    let rows = grid_n(400);
    for (index, (clamped, outcome)) in
        [(&[1_usize][..], 0_usize), (&[1][..], 2), (&[2][..], 0), (&[2][..], 1)].into_iter().enumerate()
    {
        assert!(!MULTIPLE.contains(&clamped), "{clamped:?} is a training regime");
        let clamp = clamp_at(clamped, |unit| PROBE_VALUES[unit]);
        let truth = truth_equilibrium(&cyclic_truth(), &clamp)[outcome];
        let mut tally = CoverageTally::new(
            format!("recovery_held_out_overlapping_training_clamp{clamped:?}_outcome{outcome}"),
            REPORTED_LEVEL,
        );
        let seed_base = 0x74_0000 + 0x1000 * u64::try_from(index).expect("small index");
        let intervals = map_replicates(n_sim(), |replicate| {
            held_out_interval_trained_on(
                MULTIPLE,
                Law::AsymptoticNormal,
                rows,
                grid_seed(seed_base + replicate),
                &clamp,
                outcome,
            )
        });
        for interval in intervals {
            tally.record(interval, truth);
        }
        tally.assert();
    }
}

/// Coverage of the Wald interval of a recovered direct effect whose equation the design covers.
///
/// Design: regimes `{}`, `{0}`, `{1}` (node 2 is never clamped), so only the equation into node 2
/// is resolved (the equations into 0 and 1 lack pair coverage and stay unresolved). The covered
/// coefficients `2 <- 0` and `2 <- 1` are scored with their reported standard errors, interval
/// `estimate +- 1.96 se`, nominal level `0.95`, against the structural values `-0.3` and `0.5`.
#[doc = "antecedent-measurement-group 2577 grid"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn the_covered_equation_of_an_uncovered_design_has_wald_intervals_that_cover_l95() {
    let rows = grid_n(1_000);
    let designs: &[&[usize]] = &[&[], &[0], &[1]];
    let truth = cyclic_truth();
    for (index, from) in [0_usize, 1].into_iter().enumerate() {
        let coefficient = DirectCoefficient { into: node_at(2), from: node_at(from) };
        let mut tally = CoverageTally::new(
            format!("recovery_uncovered_design_covered_equation_from{from}"),
            REPORTED_LEVEL,
        );
        let seed_base = 0x75_0000 + 0x1000 * u64::try_from(index).expect("small index");
        let intervals = map_replicates(n_sim(), |replicate| {
            let data = Dataset::simulate(
                &cyclic_truth(),
                designs,
                rows,
                grid_seed(seed_base + replicate),
            );
            let fit = data.with_rows(|r| {
                fit_experimental_recovery(r, &ExperimentalFitOptions::default()).ok()
            })?;
            normal_interval(fit.coefficient(coefficient)?, fit.standard_error(coefficient), Z95)
        });
        for interval in intervals {
            tally.record(interval, truth.effect(2, from));
        }
        tally.assert();
    }
}
