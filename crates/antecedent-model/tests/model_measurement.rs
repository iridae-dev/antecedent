//! Repeated-sampling measurement of the interventional sampler and the additive-tree fit.
//!
//! Each design draws independent replicates of a seeded sample and scores a statistic of the
//! sample as a Wald interval `statistic ± z0.975 * se` against its closed-form value, at the
//! nominal level 0.95. The standard error of every statistic is derived from the model's own
//! variances (stated beside each test), never read off an output. Replicates are independent;
//! several statistics of one replicate are scored in separate tallies. The row-for-row
//! identities of the sampler live in `intervention_programs_engineering.rs` and
//! `mechanism_selection_engineering.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "bounded row and replicate counts")]
#![allow(
    clippy::float_cmp,
    reason = "a clipped draw equals its bound exactly, so equality is exact"
)]

#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;

use std::sync::Arc;

use antecedent_core::{CausalRng, ExecutionContext, Intervention, ValueExpr, VariableId};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, ConditionEvidence, MechanismSlot,
    MechanismWorkspace, ValueBatch, sample_conditional_interventional_reported,
    sample_interventional, sample_observational,
};
use measurement::{
    CoverageTally, REPORTED_LEVEL, Z95, map_replicates, n_sim, normal_interval, validation_seed,
};

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn model(n: u32, edges: &[(u32, u32)], slots: Vec<MechanismSlot>) -> CompiledCausalModel {
    let mut graph = Dag::with_variables(n);
    for &(from, to) in edges {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    CompiledCausalModel::compile(graph)
        .unwrap()
        .with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) })
}

fn gaussian(intercept: f64, coeffs: &[f64], sigma: f64) -> MechanismSlot {
    MechanismSlot::LinearGaussian { intercept, coeffs: Arc::from(coeffs.to_vec()), sigma }
}

/// price(0) -> demand(1) -> revenue(2), price -> revenue; the second revenue parent is
/// whichever the compiled gather lists second, so coefficients are aligned by lookup.
fn pricing_chain() -> CompiledCausalModel {
    let edges = [(0, 1), (0, 2), (1, 2)];
    let probe = model(3, &edges, vec![MechanismSlot::Vacant; 3]);
    let parents = probe.gather_for(DenseNodeId::from_raw(2)).unwrap().parents.clone();
    // revenue = 3 + 0.5 * price + 2 * demand + noise
    let by_parent = |dense: &DenseNodeId| if dense.as_usize() == 0 { 0.5 } else { 2.0 };
    let coeffs = [by_parent(&parents[0]), by_parent(&parents[1])];
    let slots =
        vec![gaussian(11.0, &[], 2.0), gaussian(50.0, &[-0.8], 1.0), gaussian(3.0, &coeffs, 0.5)];
    model(3, &edges, slots)
}

fn column(batch: &ValueBatch, node: usize) -> Vec<f64> {
    batch.column(node).unwrap().to_vec()
}

fn draw(
    model: &CompiledCausalModel,
    interventions: &[Intervention],
    n: usize,
    seed: u64,
) -> ValueBatch {
    let mut rng = CausalRng::from_seed(seed);
    let mut ws = MechanismWorkspace::default();
    sample_interventional(
        model,
        interventions,
        n,
        &mut rng,
        &mut ws,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

fn observe(model: &CompiledCausalModel, n: usize, seed: u64) -> ValueBatch {
    let mut rng = CausalRng::from_seed(seed);
    let mut ws = MechanismWorkspace::default();
    sample_observational(model, n, &mut rng, &mut ws, &ExecutionContext::for_tests(1)).unwrap()
}

/// Standard normal distribution function (Abramowitz and Stegun 7.1.26, |error| < 1.5e-7).
fn normal_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * (x.abs() / std::f64::consts::SQRT_2));
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = 1.0 - poly * (-(x * x) / 2.0).exp();
    0.5 * (1.0 + erf.copysign(x))
}

fn libm_erf(x: f64) -> f64 {
    2.0 * normal_cdf(x * std::f64::consts::SQRT_2) - 1.0
}

fn normal_pdf(x: f64) -> f64 {
    (-(x * x) / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Mean and variance of `f(Z)` for `Z ~ N(0, 1)` by composite Simpson quadrature on `[-9, 9]`
/// (the neglected tail mass is below 1e-18; the kink of a clamp costs O(h^2) with h = 5e-4).
fn normal_moments(f: impl Fn(f64) -> f64) -> (f64, f64) {
    const STEPS: usize = 36_000;
    let h = 18.0 / STEPS as f64;
    let (mut first, mut second) = (0.0, 0.0);
    for i in 0..=STEPS {
        let z = -9.0 + h * i as f64;
        let weight = if i == 0 || i == STEPS {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let value = f(z);
        first += weight * value * normal_pdf(z);
        second += weight * value * value * normal_pdf(z);
    }
    let (mean, mean_square) = (first * h / 3.0, second * h / 3.0);
    (mean, mean_square - mean * mean)
}

fn mean_of(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn variance_of(v: &[f64]) -> f64 {
    let m = mean_of(v);
    v.iter().map(|p| (p - m).powi(2)).sum::<f64>() / v.len() as f64
}

fn corr_of(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean_of(a), mean_of(b));
    let cov: f64 = a.iter().zip(b).map(|(p, q)| (p - ma) * (q - mb)).sum();
    let va: f64 = a.iter().map(|p| (p - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|q| (q - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

/// One tally per statistic, each scored by the Wald interval `est ± z0.975 se` at level 0.95.
fn score(names: &[&str], truths: &[f64], ses: &[f64], replicates: &[Vec<f64>]) {
    for (index, name) in names.iter().enumerate() {
        let mut tally = CoverageTally::new(*name, REPORTED_LEVEL);
        for statistics in replicates {
            tally.record(normal_interval(statistics[index], Some(ses[index]), Z95), truths[index]);
        }
        tally.assert();
    }
}

/// z -> x = 0.7 z + 0.5 e -> y = 1 - 2 x + 0.3 e', one draw of `n = 20 000` rows per program.
///
/// Gaussian closed forms and standard errors:
/// - the assignment `x := 1` gives `y ~ N(-1, 0.3^2)`: mean se `0.3 / sqrt(n)`, variance
///   `0.09` with se `0.09 sqrt(2 / n)`, and `corr(z, y) = 0` with se `1 / sqrt(n)`;
/// - the transform `x := x + 1` keeps `x = 0.7 z + 0.5 e + 1`, so `corr(z, x) = rho =
///   0.7 / sqrt(0.74)` with se `(1 - rho^2) / sqrt(n)`, and `Var(y) = 4 * 0.74 + 0.09 = 3.05`
///   with se `3.05 sqrt(2 / n)`.
///
/// Each statistic is scored by its Wald interval over independent replicates at level 0.95.
#[doc = "antecedent-measurement-group 2614 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn a_transform_keeps_the_noise_and_incoming_edges_while_an_assignment_replaces_them_in_moments() {
    let n = 20_000;
    let nf = n as f64;
    let rho = 0.7 / (0.49_f64 + 0.25).sqrt();
    let replicates = map_replicates(n_sim(), |rep| {
        let seed = validation_seed(0x4d_0100_0000 + rep);
        let slots =
            vec![gaussian(0.0, &[], 1.0), gaussian(0.0, &[0.7], 0.5), gaussian(1.0, &[-2.0], 0.3)];
        let model = model(3, &[(0, 1), (1, 2)], slots);
        let z0 = column(&observe(&model, n, seed), 0);
        let shifted = draw(
            &model,
            &[Intervention::transform(
                var(1),
                ValueExpr::generated().add(ValueExpr::constant(1.0)),
            )],
            n,
            seed,
        );
        let assigned =
            draw(&model, &[Intervention::assign(var(1), ValueExpr::constant(1.0))], n, seed);
        let (xt, yt) = (column(&shifted, 1), column(&shifted, 2));
        let ya = column(&assigned, 2);
        vec![mean_of(&ya), corr_of(&z0, &xt), corr_of(&z0, &ya), variance_of(&ya), variance_of(&yt)]
    });
    score(
        &[
            "model_program_mean_y_under_assignment",
            "model_program_corr_z_x_under_transform",
            "model_program_corr_z_y_under_assignment",
            "model_program_var_y_under_assignment",
            "model_program_var_y_under_transform",
        ],
        &[-1.0, rho, 0.0, 0.09, 3.05],
        &[
            0.3 / nf.sqrt(),
            (1.0 - rho * rho) / nf.sqrt(),
            1.0 / nf.sqrt(),
            0.09 * (2.0 / nf).sqrt(),
            3.05 * (2.0 / nf).sqrt(),
        ],
        &replicates,
    );
}

/// `x ~ N(0, 1)` clipped to `[-1, 1]` over `n = 40 000` rows: the clipped share is binomial with
/// `p = 2 (1 - Phi(1))`, se `sqrt(p (1 - p) / n)`, scored by its Wald interval at level 0.95.
#[doc = "antecedent-measurement-group 2615 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn the_clipped_mass_is_the_gaussian_tail_probability() {
    let n = 40_000;
    let p = 2.0 * (1.0 - normal_cdf(1.0));
    let se = (p * (1.0 - p) / n as f64).sqrt();
    let replicates = map_replicates(n_sim(), |rep| {
        let slots = vec![gaussian(0.0, &[], 1.0), gaussian(0.0, &[], 1.0)];
        let model = model(2, &[], slots);
        let clipped = draw(
            &model,
            &[Intervention::transform(
                var(1),
                ValueExpr::generated().clip(ValueExpr::constant(-1.0), ValueExpr::constant(1.0)),
            )],
            n,
            validation_seed(0x4d_0200_0000 + rep),
        );
        let xc = column(&clipped, 1);
        vec![xc.iter().filter(|v| v.abs() == 1.0).count() as f64 / n as f64]
    });
    score(&["model_program_clipped_mass"], &[p], &[se], &replicates);
}

/// Price floor `max(10, 0.85 P)` with `P ~ N(11, 2^2)` over `n = 20 000` rows. With `F` the
/// floored price, `E F = c + (mu - c) Phi(d) + sigma phi(d)` for `0.85 P ~ N(mu, sigma^2)`,
/// `d = (mu - c) / sigma`. Demand is `50 - 0.8 F + e` and revenue `3 + 0.5 F + 2 demand + e'`,
/// that is `103 - 1.1 F + 2 e + e'`. Standard errors use the exact `Var F` (Simpson quadrature
/// of `F(11 + 2 z)` over the standard normal): price `sqrt(Var F / n)`, demand
/// `sqrt((0.64 Var F + 1) / n)`, revenue `sqrt((1.21 Var F + 4.25) / n)`. The effect against the
/// unintervened run shares its noise, so it is exactly `-0.8 (F - P)` per row with se
/// `0.8 sqrt(Var (F - P) / n)`, the variance again by quadrature. Each statistic is scored by
/// its Wald interval at level 0.95.
#[doc = "antecedent-measurement-group 2616 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn downstream_means_under_a_price_floor_match_the_closed_form_expectation() {
    let n = 20_000;
    let nf = n as f64;
    let (mu, sigma, c) = (0.85 * 11.0, 0.85 * 2.0, 10.0);
    let d = (mu - c) / sigma;
    let floored_price = c + (mu - c) * normal_cdf(d) + sigma * normal_pdf(d);
    let demand = 50.0 - 0.8 * floored_price;
    let revenue = 3.0 + 0.5 * floored_price + 2.0 * demand;
    let (_, var_floor) = normal_moments(|z| 10.0_f64.max(0.85 * (11.0 + 2.0 * z)));
    let (_, var_shift) =
        normal_moments(|z| 10.0_f64.max(0.85 * (11.0 + 2.0 * z)) - (11.0 + 2.0 * z));
    let floor =
        ValueExpr::constant(10.0).max(ValueExpr::constant(0.85).mul(ValueExpr::generated()));
    let replicates = map_replicates(n_sim(), |rep| {
        let model = pricing_chain();
        let seed = validation_seed(0x4d_0300_0000 + rep);
        let base = observe(&model, n, seed);
        let after = draw(&model, &[Intervention::transform(var(0), floor.clone())], n, seed);
        let mean = |batch: &ValueBatch, node: usize| mean_of(&column(batch, node));
        vec![mean(&after, 0), mean(&after, 1), mean(&after, 2), mean(&after, 1) - mean(&base, 1)]
    });
    score(
        &[
            "model_program_floor_price_mean",
            "model_program_floor_demand_mean",
            "model_program_floor_revenue_mean",
            "model_program_floor_demand_effect",
        ],
        &[floored_price, demand, revenue, 0.8 * (11.0 - floored_price)],
        &[
            (var_floor / nf).sqrt(),
            ((0.64 * var_floor + 1.0) / nf).sqrt(),
            ((1.21 * var_floor + 4.25) / nf).sqrt(),
            0.8 * (var_shift / nf).sqrt(),
        ],
        &replicates,
    );
}

/// `x ~ N(0.5, 1)`, the program `2 x + 1` gives `N(2, 4)` over `n = 20 000` rows: mean se
/// `2 / sqrt(n)`, variance se `4 sqrt(2 / n)`; the flag `x > 1.5` has rate `Phi(0.25)` with
/// binomial se. Each statistic is scored by its Wald interval at level 0.95.
#[doc = "antecedent-measurement-group 2617 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn affine_and_comparison_programs_have_their_gaussian_closed_forms() {
    let n = 20_000;
    let nf = n as f64;
    let p = normal_cdf(0.25);
    let replicates = map_replicates(n_sim(), |rep| {
        let slots = vec![gaussian(0.5, &[], 1.0), MechanismSlot::Constant { value: 0.0 }];
        let model = model(2, &[], slots);
        let affine =
            ValueExpr::constant(2.0).mul(ValueExpr::generated()).add(ValueExpr::constant(1.0));
        let flag = ValueExpr::var(var(0)).gt(ValueExpr::constant(1.5)).indicator();
        let batch = draw(
            &model,
            &[Intervention::transform(var(0), affine), Intervention::assign(var(1), flag)],
            n,
            validation_seed(0x4d_0400_0000 + rep),
        );
        let x = column(&batch, 0);
        vec![mean_of(&x), variance_of(&x), mean_of(&column(&batch, 1))]
    });
    score(
        &[
            "model_program_affine_mean",
            "model_program_affine_variance",
            "model_program_comparison_flag_rate",
        ],
        &[2.0, 4.0, p],
        &[2.0 / nf.sqrt(), 4.0 * (2.0 / nf).sqrt(), (p * (1.0 - p) / nf).sqrt()],
        &replicates,
    );
}

/// z ~ N(0, 1), x = 0.8 z + 0.5 e, y = x + 0.5 e'; condition on `y = 0.5` and apply the
/// transform `x := x + 1`. The retained rows carry `x - 1 - 0.8 z = e`, with posterior
/// `e | y ~ N(m, s^2)`, `m = -0.5 * 0.25 / 1.14`, `s^2 = 0.25 - 0.25^2 / 1.14` (the sum
/// `0.8 z + e + eta` has variance 1.14), so `E |e|` is the folded-normal mean. The rows are a
/// likelihood-weighting resample of `rows = 2 000`: the standard error is
/// `sd(|e|) sqrt(1 / ESS + 1 / rows)` with the effective sample size the pass reports (the rows
/// themselves if it rejected) and `Var |e| = m^2 + s^2 - (E |e|)^2`. Scored by its Wald
/// interval at level 0.95.
#[doc = "antecedent-measurement-group 2618 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn the_conditional_sampler_residual_follows_the_conditional_posterior() {
    let mean_e = -0.5 * 0.25 / 1.14;
    let var_e = 0.25_f64 - 0.0625 / 1.14;
    let sd_e = var_e.sqrt();
    let ratio = mean_e / sd_e;
    let phi = |t: f64| 0.5 * (1.0 + libm_erf(t / std::f64::consts::SQRT_2));
    let folded = sd_e * (2.0 / std::f64::consts::PI).sqrt() * (-(ratio * ratio) / 2.0).exp()
        + mean_e * (1.0 - 2.0 * phi(-ratio));
    let sd_abs = (mean_e * mean_e + var_e - folded * folded).sqrt();
    let rows = 2_000;
    let mut tally = CoverageTally::new("model_conditional_sampler_residual", REPORTED_LEVEL);
    let replicates = map_replicates(n_sim(), |rep| {
        let slots =
            vec![gaussian(0.0, &[], 1.0), gaussian(0.0, &[0.8], 0.5), gaussian(0.0, &[1.0], 0.5)];
        let model = model(3, &[(0, 1), (1, 2)], slots);
        let ctx = ExecutionContext::for_tests(9);
        let mut ws = MechanismWorkspace::default();
        let mut rng = CausalRng::from_seed(validation_seed(0x4d_0500_0000 + rep));
        let evidence_nodes = [DenseNodeId::from_raw(2)];
        let evidence_values = [0.5];
        let evidence = ConditionEvidence { nodes: &evidence_nodes, values: &evidence_values };
        let bump =
            Intervention::transform(var(1), ValueExpr::generated().add(ValueExpr::constant(1.0)));
        let (batch, report) = sample_conditional_interventional_reported(
            &model,
            std::slice::from_ref(&bump),
            &evidence,
            rows,
            &mut rng,
            &mut ws,
            &ctx,
        )
        .unwrap();
        let z = column(&batch, 0);
        let x = column(&batch, 1);
        let unexplained: f64 = x.iter().zip(&z).map(|(x, z)| x - 1.0 - 0.8 * z).map(f64::abs).sum();
        let ess = report.effective_sample_size.unwrap_or(rows as f64);
        (unexplained / rows as f64, sd_abs * (1.0 / ess + 1.0 / rows as f64).sqrt())
    });
    for (estimate, se) in replicates {
        tally.record(normal_interval(estimate, Some(se), Z95), folded);
    }
    tally.assert();
}

/// Additive-tree fit on a step truth.
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
mod additive_tree {
    use super::{
        CausalRng, CoverageTally, DenseNodeId, MechanismSlot, MechanismWorkspace, REPORTED_LEVEL,
        Z95, map_replicates, n_sim, normal_interval, validation_seed,
    };
    use antecedent_data::TabularData;
    use antecedent_graph::Dag;
    use antecedent_kernels::standard_normal;
    use antecedent_model::{
        CompiledCausalModel, MechanismFamily, MechanismRegistry, ParentBatch, SelectionOptions,
        SelectionPolicy, evaluate_column, sample_noise_column,
    };
    use std::sync::Arc;

    const N: usize = 1500;
    const SIGMA: f64 = 0.3;
    const DRAWS: usize = 4000;
    const CHILD: u32 = 1;

    /// `x ~ U(-1, 1)`, `y = 2 * 1{x > 0.3} + e`, `e ~ N(0, 0.3^2)`, with one parent edge.
    fn step_data(seed: u64) -> (TabularData, Dag) {
        let mut rng = CausalRng::from_seed(seed);
        let x: Vec<f64> = (0..N).map(|_| -1.0 + 2.0 * rng.next_f64()).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|x| 2.0 * f64::from(u8::from(*x > 0.3)) + SIGMA * standard_normal(&mut rng))
            .collect();
        let data =
            TabularData::from_f64_columns(vec![("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
        let mut graph = Dag::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        (data, graph)
    }

    /// Linear against the tree families, for both outcome types.
    fn trees_against_linear() -> MechanismRegistry {
        MechanismRegistry {
            continuous: Arc::from([
                MechanismFamily::LinearGaussian,
                MechanismFamily::TreeBoostedAdditive,
                MechanismFamily::TreeForestAdditive,
                MechanismFamily::Constant,
            ]),
            discrete: Arc::from([
                MechanismFamily::Discrete,
                MechanismFamily::TreeBoostedCategorical,
                MechanismFamily::TreeForestCategorical,
                MechanismFamily::Constant,
            ]),
        }
    }

    /// Repeated-sampling recovery of the additive-tree fit on a step truth.
    ///
    /// Design: the data above at `n = 1500` over independent draws. Claim 1: the fitted noise
    /// scale is the generating 0.3 up to the sampling error of a standard deviation,
    /// `se = sigma / sqrt(2 n)`. Claim 2: sampling `m = 4000` outcomes at a fixed parent value
    /// recovers the step level. The level's se is `sigma / sqrt(rows on that side of the step)`
    /// combined with the draw error `sigma / sqrt(m)`: x = 0.8 has 35% of the rows, x = -0.5
    /// has 65%. Each of the three statistics is scored by its Wald interval at level 0.95; a
    /// replicate whose selection does not pick the additive-tree family is skipped.
    pub(super) fn additive_tree_fit_recovers_the_step_truth_over_repeated_samples() {
        let sigma_se = SIGMA / (2.0 * N as f64).sqrt();
        let level_se = |side_share: f64| {
            (SIGMA * SIGMA / (side_share * N as f64) + SIGMA * SIGMA / DRAWS as f64).sqrt()
        };
        let replicates = map_replicates(n_sim(), |rep| {
            let (data, graph) = step_data(validation_seed(0x7ee0_0000 + rep));
            let compiled = CompiledCausalModel::compile(graph).unwrap();
            let (store, _) = trees_against_linear()
                .assign_and_fit_with_kernel(
                    &compiled,
                    &data,
                    SelectionPolicy::BestScore,
                    &SelectionOptions::default(),
                )
                .unwrap();
            let slot = store.get(DenseNodeId::from_raw(CHILD));
            let MechanismSlot::TreeAdditive { sigma, .. } = slot else { return None };
            let mut levels = [0.0; 2];
            for (level, at) in levels.iter_mut().zip([0.8, -0.5]) {
                let parents = vec![at; DRAWS];
                let mut eps = vec![0.0; DRAWS];
                sample_noise_column(
                    slot,
                    DRAWS,
                    &mut CausalRng::from_seed(validation_seed(0x5eed_0000 + rep)),
                    &mut eps,
                )
                .unwrap();
                let mut draws = vec![0.0; DRAWS];
                evaluate_column(
                    slot,
                    ParentBatch { n_rows: DRAWS, n_parents: 1, values: &parents },
                    &eps,
                    &mut draws,
                    &mut MechanismWorkspace::default(),
                )
                .unwrap();
                *level = draws.iter().sum::<f64>() / DRAWS as f64;
            }
            Some((*sigma, levels))
        });
        let mut sigma_tally = CoverageTally::new("model_additive_tree_noise_scale", REPORTED_LEVEL);
        let mut high_tally =
            CoverageTally::new("model_additive_tree_step_level_high", REPORTED_LEVEL);
        let mut low_tally =
            CoverageTally::new("model_additive_tree_step_level_low", REPORTED_LEVEL);
        for replicate in replicates {
            let Some((sigma, [high, low])) = replicate else {
                sigma_tally.skip();
                high_tally.skip();
                low_tally.skip();
                continue;
            };
            sigma_tally.record(normal_interval(sigma, Some(sigma_se), Z95), SIGMA);
            high_tally.record(normal_interval(high, Some(level_se(0.35)), Z95), 2.0);
            low_tally.record(normal_interval(low, Some(level_se(0.65)), Z95), 0.0);
        }
        sigma_tally.assert();
        high_tally.assert();
        low_tally.assert();
    }
}

#[doc = "antecedent-measurement-group 2619 once"]
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn additive_tree_fit_recovers_the_step_truth_over_repeated_samples() {
    additive_tree::additive_tree_fit_recovers_the_step_truth_over_repeated_samples();
}
