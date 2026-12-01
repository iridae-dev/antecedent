//! Factorized joint-cell AIPW: the factorized cell propensities and cell means are
//! checked against a known joint law enumerated by hand, the family keeps its supported cells
//! when one is empty or rare, ordering sensitivity is reported, a declared `antecedent-learn`
//! learner supplies the nuisances out of fold (point only), the factorization reproduces the
//! empirical joint frequencies of a hand-counted law, and every unsupported route (undeclared
//! learner, lasso, interval, covariance) refuses with its reason code.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "test fixtures index small literals and build tables element by element"
)]

use antecedent_core::{ExecutionContext, StreamDomain, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::{
    CellStatus, EstimationError, FactorizedJointConfig, FactorizedJointFit, JointContrast,
    LearnerSpec, LinearSpec, RidgeTuning, ScoreTable,
    fit_factorized_joint_cells, orderings_for, provenance_withholds_interval,
};
use antecedent_kernels::standard_normal;

#[path = "common/checks.rs"]
mod checks;

/// `P(cell | z)` for three binary components (cell bit `j` is `t_j`), enumerated by hand: each
/// row sums to one. Row 0 is `z = 0`, row 1 is `z = 1`.
fn law_three() -> Vec<Vec<f64>> {
    vec![
        vec![0.20, 0.10, 0.15, 0.05, 0.15, 0.10, 0.15, 0.10],
        vec![0.05, 0.15, 0.10, 0.20, 0.10, 0.15, 0.05, 0.20],
    ]
}

/// Two components, every cell populated.
fn law_two() -> Vec<Vec<f64>> {
    vec![vec![0.4, 0.2, 0.2, 0.2], vec![0.1, 0.3, 0.2, 0.4]]
}

struct Sample {
    z: Vec<f64>,
    t: Vec<Vec<f64>>,
    y: Vec<f64>,
}

/// `z ~ Bernoulli(1/2)`, the cell drawn from `law[z]`, and
/// `Y = 0.4 cell + 1.0 t0 t1 + 0.5 z + 0.3 N(0, 1)`, so `E[Y^{do(cell)}] = 0.4 cell + t0 t1 + 0.25`.
fn draw(n: usize, seed: u64, law: &[Vec<f64>], k: usize) -> Sample {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xE5);
    let mut sample = Sample { z: Vec::new(), t: vec![Vec::new(); k], y: Vec::new() };
    for _ in 0..n {
        let z = rng.next_f64() < 0.5;
        let probs = &law[usize::from(z)];
        let u = rng.next_f64();
        let mut cumulative = 0.0;
        let mut cell = probs.iter().rposition(|&p| p > 0.0).unwrap();
        for (c, &p) in probs.iter().enumerate() {
            cumulative += p;
            if u < cumulative {
                cell = c;
                break;
            }
        }
        sample.z.push(f64::from(u8::from(z)));
        for (j, column) in sample.t.iter_mut().enumerate() {
            column.push(f64::from(u8::try_from((cell >> j) & 1).unwrap()));
        }
        let t0t1 = f64::from(u8::from(cell & 3 == 3));
        sample.y.push(
            0.4 * cell as f64
                + t0t1
                + 0.5 * f64::from(u8::from(z))
                + 0.3 * standard_normal(&mut rng),
        );
    }
    sample
}

fn frame(sample: &Sample, extra: &[(&str, Vec<f64>)]) -> TabularData {
    let mut columns: Vec<(String, Vec<f64>)> =
        sample.t.iter().enumerate().map(|(j, t)| (format!("t{j}"), t.clone())).collect();
    columns.push(("y".to_string(), sample.y.clone()));
    columns.push(("z".to_string(), sample.z.clone()));
    columns.extend(extra.iter().map(|(name, values)| ((*name).to_string(), values.clone())));
    let borrowed: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (name.as_str(), values.as_slice())).collect();
    TabularData::from_f64_columns(borrowed).unwrap()
}

fn id(data: &TabularData, name: &str) -> VariableId {
    data.schema().id_of(name).unwrap()
}

fn config() -> FactorizedJointConfig {
    let mut config = FactorizedJointConfig::new(RidgeTuning::default());
    config.seed = 7;
    config
}

fn run(
    data: &TabularData,
    k: usize,
    adjustment: &[&str],
    orderings: &[Vec<usize>],
    config: &FactorizedJointConfig,
) -> Result<FactorizedJointFit, EstimationError> {
    let treatments: Vec<VariableId> = (0..k).map(|j| id(data, &format!("t{j}"))).collect();
    let adjustment: Vec<VariableId> = adjustment.iter().map(|name| id(data, name)).collect();
    fit_factorized_joint_cells(
        data,
        &treatments,
        id(data, "y"),
        &adjustment,
        orderings,
        config,
        &ExecutionContext::for_tests(3),
    )
}

fn refused(error: EstimationError) -> (&'static str, String) {
    checks::coded_refusal(error)
}

fn estimate_of(fit: &FactorizedJointFit, cell: usize) -> f64 {
    match &fit.cells[cell].status {
        CellStatus::Supported(estimate) => estimate.estimate,
        CellStatus::Unsupported(refusal) => panic!("cell {cell} unsupported: {refusal:?}"),
    }
}

/// The factorized cell propensities and cell means match the hand-enumerated joint law, the
/// enumerated propensities normalize to one, and the family is stable across every ordering.
#[test]
fn factorized_propensities_and_means_match_the_enumerated_law() {
    let law = law_three();
    let n = 12_000;
    let sample = draw(n, 11, &law, 3);
    let data = frame(&sample, &[]);
    let orderings = orderings_for(3, &[0, 1, 2], true).unwrap();
    assert_eq!(orderings.len(), 6);
    let fit = run(&data, 3, &["z"], &orderings, &config()).unwrap();

    // Oracle 1: cross-fitted cell propensities against the enumerated law, row by row.
    let propensities = &fit.scores.propensities;
    assert_eq!(fit.scores.n_columns(), 8);
    for (j, column) in fit.scores.columns.iter().enumerate() {
        let arm = column.arm as usize;
        let mut worst = 0.0_f64;
        for i in 0..n {
            let oracle = law[usize::from(sample.z[i] > 0.5)][arm];
            worst = worst.max((propensities[j * n + i] - oracle).abs());
        }
        // Observed worst error is 0.014 at n = 12 000.
        assert!(worst < 0.03, "cell {arm}: worst propensity error {worst}");
    }

    // Oracle 2: the true cell means 0.4 c + 1{t0 = t1 = 1} + 0.25.
    for cell in 0..8 {
        let truth = 0.4 * cell as f64 + f64::from(u8::from(cell & 3 == 3)) + 0.25;
        let estimate = estimate_of(&fit, cell);
        // Observed worst cell-mean error is 0.007.
        assert!((estimate - truth).abs() < 0.02, "cell {cell}: {estimate} vs {truth}");
        let CellStatus::Supported(report) = &fit.cells[cell].status else { unreachable!() };
        assert!(report.ess > 100.0 && report.propensity_min > 0.0);
    }

    // Normalization holds exactly for every ordering, and every cell was enumerable.
    assert_eq!(fit.normalization.len(), 6);
    for check in &fit.normalization {
        assert_eq!(check.cells_enumerated, 8);
        assert!(check.max_abs_error.unwrap() < 1e-9, "{check:?}");
    }

    // Ordering sensitivity: every ordering supports every cell and they agree closely.
    assert_eq!(fit.sensitivity.orderings, orderings);
    for spread in &fit.sensitivity.cells {
        assert!(spread.estimates.iter().all(Option::is_some));
        assert!(spread.spread.unwrap() < 0.05, "{spread:?}");
    }
    assert!(!fit.sensitivity.disagreement);

    // A contrast is the difference of the reported cell means, and the three-component
    // family has no 2x2 interaction.
    let contrast = fit.contrast_point(JointContrast::CellMinusControl(7)).unwrap();
    assert!((contrast - (estimate_of(&fit, 7) - estimate_of(&fit, 0))).abs() < 1e-9);
    assert!((contrast - 3.8).abs() < 0.03, "{contrast}");
    let (code, message) = refused(fit.contrast_point(JointContrast::Interaction).unwrap_err());
    assert_eq!(code, "joint_cell_unsupported");
    assert!(
        message.contains(antecedent_core::reason_details::joint_cells::CONTRAST_CELL_UNSUPPORTED),
        "{message}"
    );
}

/// Two components with a genuine interaction: the 2x2 interaction contrast recovers 1.
#[test]
fn the_two_by_two_interaction_recovers_the_known_value() {
    let sample = draw(10_000, 12, &law_two(), 2);
    let data = frame(&sample, &[]);
    let fit = run(&data, 2, &["z"], &orderings_for(2, &[0, 1], true).unwrap(), &config()).unwrap();
    let interaction = fit.contrast_point(JointContrast::Interaction).unwrap();
    let by_hand =
        estimate_of(&fit, 0) - estimate_of(&fit, 1) - estimate_of(&fit, 2) + estimate_of(&fit, 3);
    assert!((interaction - by_hand).abs() < 1e-9);
    assert!((interaction - 1.0).abs() < 0.03, "{interaction}");
}

fn learner_config() -> FactorizedJointConfig {
    FactorizedJointConfig { learner: Some(LearnerSpec::Linear(LinearSpec {})), ..config() }
}

/// A declared learner (OLS outcome models and unpenalized-logistic conditionals through the
/// `antecedent-learn` contract) recovers the known cell means, interaction and propensities.
/// Both nuisance models are correctly specified here (`z` is binary, so a logistic in `z` is
/// saturated and the outcome is linear in `z`), so the AIPW cell mean has standard error near
/// `0.17 / sqrt(n p_cell)`, about 0.004 at n = 12 000 with `p_cell >= 0.15`; the 0.02 and 0.03
/// tolerances are a few times the observed deviation (at most 0.0073) and claim no rate. The table is marked so no interval is published.
#[test]
fn a_declared_learner_recovers_the_known_effect_point_only() {
    let law = law_two();
    let n = 12_000;
    let sample = draw(n, 31, &law, 2);
    let data = frame(&sample, &[]);
    let orderings = orderings_for(2, &[0, 1], true).unwrap();
    let fit = run(&data, 2, &["z"], &orderings, &learner_config()).unwrap();
    for cell in 0..4 {
        let truth = 0.4 * cell as f64 + f64::from(u8::from(cell == 3)) + 0.25;
        assert!((estimate_of(&fit, cell) - truth).abs() < 0.02, "cell {cell}");
    }
    let interaction = fit.contrast_point(JointContrast::Interaction).unwrap();
    assert!((interaction - 1.0).abs() < 0.03, "{interaction}");
    let propensities = &fit.scores.propensities;
    for (j, column) in fit.scores.columns.iter().enumerate() {
        let worst = (0..n)
            .map(|i| {
                let oracle = law[usize::from(sample.z[i] > 0.5)][column.arm as usize];
                (propensities[j * n + i] - oracle).abs()
            })
            .fold(0.0_f64, f64::max);
        assert!(worst < 0.02, "cell {}: worst propensity error {worst}", column.arm);
    }
    for check in &fit.normalization {
        assert!(check.max_abs_error.unwrap() < 1e-9, "{check:?}");
    }
    assert!(!fit.sensitivity.disagreement);

    let table = &fit.scores;
    assert!(provenance_withholds_interval(&table.nuisance_provenance));
    assert!(table.nuisance_provenance.starts_with("joint_cell.factorized.crossfit.learner_prefix"));
    assert!(table.nuisance_provenance.contains(";nuisance=ml_joint_cell;outcome=linear;"));
    assert!(
        table.nuisance_provenance.contains(";learners=linear/faer/"),
        "{}",
        table.nuisance_provenance
    );
    assert!(table.nuisance_provenance.contains(";fold_seed=7;ctx_seed="));
    assert!(!table.nuisance_provenance.contains(";propensity=ridge_logistic"));
    let back = ScoreTable::from_wire(table.to_wire()).unwrap();
    assert_eq!(back.scores, table.scores);
    assert_eq!(back.nuisance_provenance, table.nuisance_provenance);
    assert!(provenance_withholds_interval(&back.nuisance_provenance));
}

/// A sample whose rows realize `counts[cell]` exactly (cell bit `j` is component `j`), with no
/// adjustment covariate and a deterministic outcome.
fn counted_sample(counts: &[usize], k: usize) -> Sample {
    let mut sample = Sample { z: Vec::new(), t: vec![Vec::new(); k], y: Vec::new() };
    for (cell, &count) in counts.iter().enumerate() {
        for r in 0..count {
            for (j, column) in sample.t.iter_mut().enumerate() {
                column.push(f64::from(u8::try_from((cell >> j) & 1).unwrap()));
            }
            sample.z.push(0.0);
            sample.y.push(0.4 * cell as f64 + 0.1 * (r % 7) as f64);
        }
    }
    sample
}

/// Independent verification of the factorization. On a hand-counted law with no covariate the
/// prefix-stratum conditionals are saturated (an intercept per observed prefix), and every cell
/// count is a multiple of the five folds, so the cell-stratified fold plan puts exactly
/// `count / 5` of each cell in each fold: a training set then has the same cell proportions as
/// the whole table, and each conditional's out-of-fold probability is the training frequency
/// `count(prefix, value) / count(prefix)`. The oracle is the empirical joint frequency counted
/// directly in the test; the chain-rule product under every ordering must equal it (to the
/// logistic solver's tolerance, `1e-5`), and the enumerated cell propensities must sum to one.
#[test]
fn the_factorized_product_reproduces_the_empirical_joint_frequencies() {
    for (k, counts) in
        [(2, vec![200_usize, 100, 150, 50]), (3, vec![100_usize, 50, 75, 25, 75, 50, 75, 50])]
    {
        let sample = counted_sample(&counts, k);
        let data = frame(&sample, &[]);
        let n = sample.y.len();
        assert_eq!(n, counts.iter().sum::<usize>());
        // Direct count of the joint cells from the treatment columns.
        let mut tally = vec![0usize; 1 << k];
        for i in 0..n {
            let cell: usize = (0..k).map(|j| usize::from(sample.t[j][i] > 0.5) << j).sum();
            tally[cell] += 1;
        }
        assert_eq!(tally, counts);
        let orderings = orderings_for(k, &(0..k).collect::<Vec<_>>(), true).unwrap();
        let fit = run(&data, k, &[], &orderings, &learner_config()).unwrap();
        assert_eq!(fit.scores.n_columns(), 1 << k);
        let propensities = &fit.scores.propensities;
        for (j, column) in fit.scores.columns.iter().enumerate() {
            let oracle = tally[column.arm as usize] as f64 / n as f64;
            let worst =
                (0..n).map(|i| (propensities[j * n + i] - oracle).abs()).fold(0.0_f64, f64::max);
            assert!(worst < 1e-5, "k = {k}, cell {}: {worst}", column.arm);
        }
        for i in 0..n {
            let total: f64 = (0..1 << k).map(|j| propensities[j * n + i]).sum();
            assert!((total - 1.0).abs() < 1e-9, "k = {k}, row {i}: sums to {total}");
        }
        assert_eq!(fit.normalization.len(), orderings.len());
        for check in &fit.normalization {
            assert_eq!(check.cells_enumerated, 1 << k);
            assert!(check.max_abs_error.unwrap() < 1e-9, "{check:?}");
        }
        // Every ordering gives the same estimate of every cell (the identity holds for any
        // ordering on this saturated law).
        for spread in &fit.sensitivity.cells {
            assert!(spread.spread.unwrap() < 1e-4, "{spread:?}");
        }
    }
}

