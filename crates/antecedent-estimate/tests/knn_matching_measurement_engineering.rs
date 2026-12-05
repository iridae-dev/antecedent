//! Engineering tests of the surface `knn_matching_measurement.rs` covers. `knn_matching_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "bounded measurement dimensions")]

#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalRng, ExecutionContext, TargetPopulation, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::{KnnDistanceMatching, PropensityEstimationWorkspace};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::{sigmoid, standard_normal};
use measurement::{Z95, grid_seed};
use std::sync::Arc;

const EFFECT: f64 = 0.5;
const COVARIATES: usize = 8;
const NEIGHBORS: usize = 3;
/// Seeds of the two stated sizes' populations; replicate `r` draws from `SEED + r`.
const SEED: u64 = 3_151_358;

fn draw(rows: usize, seed: u64) -> (TabularData, IdentifiedEstimand) {
    let mut rng = CausalRng::from_seed(grid_seed(seed));
    let mut columns: Vec<Vec<f64>> = (0..COVARIATES).map(|_| Vec::with_capacity(rows)).collect();
    let (mut treatment, mut outcome) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for _ in 0..rows {
        let mut sum = 0.0;
        for column in &mut columns {
            let z = standard_normal(&mut rng);
            column.push(z);
            sum += z;
        }
        let treated = f64::from(rng.next_f64() < sigmoid(-0.8 + 0.3 * sum));
        treatment.push(treated);
        outcome.push(EFFECT * treated + 0.4 * sum + standard_normal(&mut rng));
    }
    let names: Vec<String> = (0..COVARIATES).map(|k| format!("z{k}")).collect();
    let mut table: Vec<(&str, &[f64])> =
        vec![("t", treatment.as_slice()), ("y", outcome.as_slice())];
    table.extend(
        names.iter().zip(&columns).map(|(name, column)| (name.as_str(), column.as_slice())),
    );
    let data = TabularData::from_f64_columns(table).expect("equal-length columns");
    let adjustment: Vec<VariableId> =
        (2..2 + u32::try_from(COVARIATES).unwrap()).map(VariableId::from_raw).collect();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(adjustment),
        ExprId::from_raw(0),
    );
    (data, estimand)
}

/// ATT and its analytic standard error from the three-neighbour estimator, `None` on a refusal.
fn replicate(rows: usize, seed: u64) -> Option<(f64, f64)> {
    let (data, estimand) = draw(rows, seed);
    let mut knn = KnnDistanceMatching::new(NEIGHBORS).ok()?;
    knn.matching = knn.matching.with_population_variance(true);
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
        .with_target_population(TargetPopulation::Treated);
    let prepared = knn.prepare(&data, &estimand, &query).ok()?;
    let effect = knn
        .fit(
            &prepared,
            &mut PropensityEstimationWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()?;
    Some((effect.ate, effect.se_analytic()))
}

fn interval((ate, se): (f64, f64)) -> Option<(f64, f64)> {
    (ate.is_finite() && se.is_finite() && se > 0.0).then_some((ate - Z95 * se, ate + Z95 * se))
}

/// The interval of a replicate is finite and ordered. Coverage, centring and the standard-error
/// calibration of this estimator are measured by `knn_matching_measurement.rs`
/// (`knn_matching_interval_ci_coverage`, which also reports bias, empirical sd and rms se).
#[test]
fn knn_matching_replicates_are_finite_and_ordered() {
    for r in 0..24 {
        let fit = replicate(2_000, SEED + r).expect("a fit");
        let (lo, hi) = interval(fit).expect("a finite interval");
        assert!(lo < hi && hi - lo < 1.0, "[{lo}, {hi}]");
    }
}
