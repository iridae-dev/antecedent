//! Facade truth for the randomized survival graphless rows: every published interval, band and
//! posterior summary is read from a `Study` result, on the fixtures and against the independent
//! truths of `antecedent-estimate/tests/graphless_survival_bootstrap_known_truth.rs` and
//! `antecedent-estimate/tests/survival_posterior_reference.rs`, with each fixture scaled to the
//! row's arm-size floor where the kernel fixture sat below it.
//!
//! * Scalar bootstrap intervals. Every fixture has one or two event times, so a bootstrap
//!   replicate is a function of the multinomial counts redrawn in each arm (arms resampled
//!   separately, subjects with replacement). The exact law of each published difference is
//!   enumerated here from binomial, trinomial or four-category multinomial probabilities, and
//!   each endpoint must sit at the exact 2.5% or 97.5% quantile within six Monte-Carlo
//!   standard deviations of the empirical distribution function at the draw count.
//! * Delayed-entry bands. The supremum-band radius is recomputed by hand: the arm curves of
//!   each redrawn count vector, resampled by the same arm-stratified `SplitMix` stream the route
//!   draws from (the route seeds its band with the master seed `^ 0x5A7A_BA4D`).
//! * Two-arm bands. The common radius is the exact 95% quantile of the supremum law.
//! * Piecewise-exponential posterior. Gamma updates, closed-form posterior means of horizon
//!   survival and restricted mean, and the exact standard deviations of both differences.
//!
//! The result of each route names its row, or, where the scalar row of the same run decides the
//! result, the band's row is declared and its published status asserted. A scalar row stamps the
//! result supported; a band or posterior row that decides the result names its unit while the
//! result's matrix status stays off the support matrix (the band carries its own status).
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "exact enumeration over small integer counts"
)]

use std::sync::Arc;

use antecedent::support::CellStatus;
use antecedent::{BayesianConfig, DesignPosteriorModel, InferenceMode, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, KnownCensoringSurvival, ObservationAssumption,
    SurvivalFunctional, SurvivalQuery, VariableId,
};
use antecedent_data::TabularData;

const TAU: f64 = 3.0;
const DRAWS: u32 = 40_000;
/// The delayed-entry pointwise incidence row is the standalone procedure below the band's 399.
const INCIDENCE_DRAWS: u32 = 398;

const SCALAR: &str = "survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals";
const SCALAR_IPCW: &str = "survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals";
const DELAYED_SCALAR: &str = "survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals";
const DELAYED_SCALAR_IPCW: &str = "survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals";
const DELAYED_INCIDENCE: &str = "survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval";
const DELAYED_INCIDENCE_IPCW: &str = "survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval";
const DELAYED_SURVIVAL_BAND: &str = "survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_survival_difference_band";
const DELAYED_INCIDENCE_BAND: &str = "survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_cumulative_incidence_difference_band";
const DELAYED_SURVIVAL_BAND_IPCW: &str = "survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_supremum_band:simultaneous_95_survival_difference_band";
const DELAYED_INCIDENCE_BAND_IPCW: &str = "survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_supremum_band:simultaneous_95_cumulative_incidence_difference_band";
const SURVIVAL_BAND: &str = "survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_survival_difference_band";
const INCIDENCE_BAND: &str = "survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_cumulative_incidence_difference_band";
const CONDITIONAL_BAND: &str = "survival:binary_entry_and_censoring_strata_two_arm_individual_randomized:arm_stratified_subject_bootstrap_stratified_censoring_refit:simultaneous_95_standardized_survival_difference_band";
const POSTERIOR: &str = "survival:two_arm_individual_randomized:piecewise_exponential_gamma_posterior:rmst_and_horizon_survival_pointwise_95_posterior_quantiles";

// ------------------------------------------------------------------------------ the route

/// Subject rows in arm order (every control subject, then every treated subject).
#[derive(Default)]
struct Rows {
    duration: Vec<f64>,
    event: Vec<f64>,
    treatment: Vec<f64>,
    entry: Option<Vec<f64>>,
    /// Fixed known censoring: the grid and, per grid time, every subject's `G(t-)`.
    known: Option<(Vec<f64>, Vec<Vec<f64>>)>,
}

impl Rows {
    fn push(&mut self, arm: usize, duration: f64, event: i64, entry: f64, censoring: &[f64]) {
        self.duration.push(duration);
        self.event.push(event as f64);
        self.treatment.push(arm as f64);
        if let Some(column) = &mut self.entry {
            column.push(entry);
        }
        if let Some((_, columns)) = &mut self.known {
            for (column, &g) in columns.iter_mut().zip(censoring) {
                column.push(g);
            }
        }
    }
}

fn query(rows: &Rows, functional: SurvivalFunctional) -> (TabularData, SurvivalQuery) {
    let mut columns: Vec<(String, &[f64])> = vec![
        ("duration".into(), rows.duration.as_slice()),
        ("event".into(), rows.event.as_slice()),
        ("treatment".into(), rows.treatment.as_slice()),
    ];
    let mut next = 3_u32;
    let delayed_entry = rows.entry.as_ref().map(|entry| {
        columns.push(("entry".into(), entry.as_slice()));
        next += 1;
        VariableId::from_raw(3)
    });
    let known_censoring = rows.known.as_ref().map(|(times, probabilities)| {
        let ids: Vec<VariableId> = probabilities
            .iter()
            .enumerate()
            .map(|(j, column)| {
                columns.push((format!("g{j}"), column.as_slice()));
                next += 1;
                VariableId::from_raw(next - 1)
            })
            .collect();
        KnownCensoringSurvival {
            times: Arc::from(times.as_slice()),
            columns: Arc::from(ids),
            minimum_probability: 0.05,
        }
    });
    let data = TabularData::from_f64_columns(
        columns.iter().map(|(name, column)| (name.as_str(), *column)),
    )
    .unwrap();
    let query = SurvivalQuery {
        duration: VariableId::from_raw(0),
        event: VariableId::from_raw(1),
        treatment: VariableId::from_raw(2),
        tau: TAU,
        delayed_entry,
        stratified_censoring: None,
        known_censoring,
        observation_assumption: ObservationAssumption::IndependentGiven(Arc::from([])),
        functional,
    };
    (data, query)
}

/// The frequentist survival route with `draws` arm-stratified subject-bootstrap draws.
fn bootstrap(rows: &Rows, functional: SurvivalFunctional, draws: u32, seed: u64) -> StudyResult {
    let (data, query) = query(rows, functional);
    let ctx = ExecutionContext::for_tests(seed);
    Study::tabular(data.clone())
        .query(CausalQuery::Survival(query))
        .bootstrap_replicates(draws)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap()
}

fn assert_unit(result: &StudyResult, id: &str) {
    assert_eq!(result.support_status(), Some(CellStatus::Supported), "{id}");
    assert_eq!(result.unit().map(antecedent::support::UnitRef::record_id).as_deref(), Some(id));
}

/// A result decided by a band or posterior row names that row's unit, while the result's own
/// matrix status stays off the support matrix: the band states its status on the band, and the
/// posterior row states it through its graphless-support diagnostic.
fn assert_row_unit(result: &StudyResult, id: &str) {
    assert_eq!(result.support_status(), None, "{id}: the result stays off the support matrix");
    assert_eq!(result.unit().map(antecedent::support::UnitRef::record_id).as_deref(), Some(id));
}

// --------------------------------------------------------------------------- exact laws

/// `Binomial(n, q)` probabilities for `k = 0..=n`.
fn binomial(n: usize, q: f64) -> Vec<f64> {
    let mut pmf = vec![0.0; n + 1];
    pmf[0] = (1.0 - q).powi(i32::try_from(n).expect("trial count fits i32"));
    for k in 0..n {
        pmf[k + 1] = pmf[k] * (n - k) as f64 / (k + 1) as f64 * q / (1.0 - q);
    }
    assert!((pmf.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    pmf
}

/// `ln(n!)` for `n = 0..=max`.
fn ln_factorials(max: usize) -> Vec<f64> {
    let mut table = vec![0.0; max + 1];
    for k in 1..=max {
        table[k] = table[k - 1] + (k as f64).ln();
    }
    table
}

/// One arm's exact law as `(value, probability)` atoms.
type Atoms = Vec<(f64, f64)>;

fn binomial_atoms(n: usize, q: f64, value: impl Fn(usize) -> f64) -> Atoms {
    binomial(n, q).into_iter().enumerate().map(|(k, p)| (value(k), p)).collect()
}

/// Trinomial counts `(K, E, L)` of `n` subjects drawn from `q = [event, early, late]`.
fn trinomial_atoms(n: usize, q: [f64; 3], value: impl Fn(usize, usize) -> f64) -> Atoms {
    let lf = ln_factorials(n);
    let mut atoms = Vec::new();
    for k in 0..=n {
        for e in 0..=(n - k) {
            let l = n - k - e;
            let log_p = lf[n] - lf[k] - lf[e] - lf[l]
                + k as f64 * q[0].ln()
                + e as f64 * q[1].ln()
                + l as f64 * q[2].ln();
            atoms.push((value(k, e), log_p.exp()));
        }
    }
    atoms
}

/// Exact law of `scale * (T - C)` for independent arm laws, read through its distribution
/// function (the arms are too large to list every joint atom).
struct DifferenceLaw {
    control: Atoms,
    treated_values: Vec<f64>,
    treated_cumulative: Vec<f64>,
    scale: f64,
    mass: f64,
}

impl DifferenceLaw {
    fn new(control: Atoms, mut treated: Atoms, scale: f64) -> Self {
        treated.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cumulative = 0.0;
        let treated_cumulative: Vec<f64> = treated
            .iter()
            .map(|&(_, p)| {
                cumulative += p;
                cumulative
            })
            .collect();
        let mass = control.iter().map(|&(_, p)| p).sum::<f64>() * cumulative;
        Self {
            control,
            treated_values: treated.into_iter().map(|(x, _)| x).collect(),
            treated_cumulative,
            scale,
            mass,
        }
    }

    /// `P(X <= x)`, or `P(X < x)` when `strict`.
    fn cdf(&self, x: f64, strict: bool) -> f64 {
        let treated = |t: f64| {
            let index = if strict {
                self.treated_values.partition_point(|&v| v < t)
            } else {
                self.treated_values.partition_point(|&v| v <= t)
            };
            if index == 0 { 0.0 } else { self.treated_cumulative[index - 1] }
        };
        self.control.iter().map(|&(c, p)| p * treated(c + x / self.scale)).sum::<f64>() / self.mass
    }

    /// The observed endpoint lies between the exact `p - delta` and `p + delta` quantiles, with
    /// `delta` six standard deviations of the empirical distribution function at `draws`.
    fn assert_quantile(&self, observed: f64, p: f64, draws: u32, what: &str) {
        let delta = 6.0 * (p * (1.0 - p) / f64::from(draws)).sqrt();
        let at_or_below = self.cdf(observed + 1e-9, false);
        let below = self.cdf(observed - 1e-9, true);
        assert!(
            at_or_below >= p - delta - 1e-12 && below <= p + delta + 1e-12,
            "{what}: {observed} has exact F = {at_or_below}, F- = {below}, outside p = {p} +- {delta}"
        );
    }
}

/// A finite law listed atom by atom, with its generalized inverse.
struct ListedLaw {
    support: Vec<(f64, f64)>,
}

impl ListedLaw {
    fn new(mut atoms: Atoms) -> Self {
        atoms.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cumulative = 0.0;
        let support = atoms
            .into_iter()
            .map(|(x, p)| {
                cumulative += p;
                (x, cumulative)
            })
            .collect();
        Self { support }
    }

    fn quantile(&self, p: f64) -> f64 {
        let p = p.clamp(0.0, 1.0);
        self.support
            .iter()
            .find(|&&(_, cumulative)| cumulative >= p - 1e-15)
            .map_or(self.support.last().unwrap().0, |&(x, _)| x)
    }
}

// ---------------------------------------------------- two-arm scalar intervals (rows 1 and 2)

/// `n[a]` subjects in arm `a`, the first `events[a]` with the event at time 1 and the rest
/// censored at the horizon; with `known`, event subjects carry `G = 0.5` and the others `0.8`
/// on the grid `0, 1, tau`.
fn single_event_rows(n: [usize; 2], events: [usize; 2], known: bool) -> Rows {
    let mut rows = Rows {
        known: known.then(|| (vec![0.0, 1.0, TAU], vec![Vec::new(); 3])),
        ..Rows::default()
    };
    for arm in 0..2 {
        for i in 0..n[arm] {
            let event = i < events[arm];
            let g = if event { 0.5 } else { 0.8 };
            rows.push(arm, if event { 1.0 } else { TAU }, i64::from(event), 0.0, &[1.0, g, g]);
        }
    }
    rows
}

fn single_event_survival(weighted: bool, n: usize, k: usize) -> f64 {
    if weighted {
        let event_total = 2.0 * k as f64;
        1.0 - event_total / (event_total + 1.25 * (n - k) as f64)
    } else {
        1.0 - k as f64 / n as f64
    }
}

fn two_arm_scalar(weighted: bool, n: [usize; 2], events: [usize; 2], seed: u64, unit: &str) {
    let rows = single_event_rows(n, events, weighted);
    let result = bootstrap(&rows, SurvivalFunctional::SurvivalAndRmst, DRAWS, seed);
    assert_unit(&result, unit);
    let curve = result.survival().unwrap();
    assert_eq!(curve.assignment_counts, n);
    let survival = |n: usize, k: usize| single_event_survival(weighted, n, k);
    // Point values by hand: S(tau) = S(1) and RMST = 1 + 2 S(1).
    let (s0, s1) = (survival(n[0], events[0]), survival(n[1], events[1]));
    assert!((curve.control.last().unwrap() - s0).abs() < 1e-12);
    assert!((curve.treated.last().unwrap() - s1).abs() < 1e-12);
    assert!((curve.rmst_control.unwrap() - (1.0 + 2.0 * s0)).abs() < 1e-12);
    assert!((curve.rmst_treated.unwrap() - (1.0 + 2.0 * s1)).abs() < 1e-12);
    assert!(f64::from(curve.bootstrap_replicates_ok.unwrap()) >= 0.99 * f64::from(DRAWS));

    let q = [events[0] as f64 / n[0] as f64, events[1] as f64 / n[1] as f64];
    let control = binomial_atoms(n[0], q[0], |k| survival(n[0], k));
    let treated = binomial_atoms(n[1], q[1], |k| survival(n[1], k));
    let survival_law = DifferenceLaw::new(control.clone(), treated.clone(), 1.0);
    let rmst_law = DifferenceLaw::new(control, treated, 2.0);
    let at_tau = curve.difference_at_tau_interval.unwrap();
    let rmst = curve.rmst_difference_interval.unwrap();
    survival_law.assert_quantile(at_tau[0], 0.025, DRAWS, "survival lower");
    survival_law.assert_quantile(at_tau[1], 0.975, DRAWS, "survival upper");
    rmst_law.assert_quantile(rmst[0], 0.025, DRAWS, "RMST lower");
    rmst_law.assert_quantile(rmst[1], 0.975, DRAWS, "RMST upper");
    assert!(at_tau[0] < s1 - s0 && s1 - s0 < at_tau[1]);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_two_arm_scalar_intervals_are_the_exact_bootstrap_quantiles`)
#[test]
fn facade_two_arm_scalar_intervals_are_the_exact_bootstrap_quantiles() {
    antecedent::evidence_unit!("graphless", SCALAR);
    two_arm_scalar(false, [120, 120], [36, 24], 20_261_103, SCALAR);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_fixed_known_censoring_scalar_intervals_are_the_exact_weighted_bootstrap_quantiles`)
#[test]
fn facade_fixed_known_censoring_scalar_intervals_are_the_exact_weighted_bootstrap_quantiles() {
    antecedent::evidence_unit!("graphless", SCALAR_IPCW);
    // The kernel's 0.3 / 0.2 event fractions at the row's 160 subjects per arm.
    two_arm_scalar(true, [160, 160], [48, 32], 20_261_113, SCALAR_IPCW);
}

// ------------------------------------------------------- delayed-entry scalar intervals

/// Delayed entry that binds: events and early-censored subjects enter at zero, late-censored
/// subjects enter at 2 (after the event time 1) and are censored at the horizon, so the
/// Kaplan-Meier step is `K / (K + E)`; with fixed known censoring (`G = 0.5` for events, `0.8`
/// otherwise) the weighted step is `2K / (2K + 1.25E)`.
fn late_entry(weighted: bool, composition: [[usize; 3]; 2], seed: u64, unit: &str) {
    let mut rows = Rows {
        entry: Some(Vec::new()),
        known: weighted.then(|| (vec![0.0, 1.0, TAU], vec![Vec::new(); 3])),
        ..Rows::default()
    };
    for (arm, &[events, early, late]) in composition.iter().enumerate() {
        for i in 0..events + early + late {
            let kind = usize::from(i >= events) + usize::from(i >= events + early);
            let g = if kind == 0 { 0.5 } else { 0.8 };
            rows.push(
                arm,
                if kind == 0 { 1.0 } else { TAU },
                i64::from(kind == 0),
                if kind == 2 { 2.0 } else { 0.0 },
                &[1.0, g, g],
            );
        }
    }
    let survival = |k: usize, e: usize| -> f64 {
        if k == 0 {
            1.0
        } else if weighted {
            1.0 - 2.0 * k as f64 / (2.0 * k as f64 + 1.25 * e as f64)
        } else {
            1.0 - k as f64 / (k + e) as f64
        }
    };
    let result = bootstrap(&rows, SurvivalFunctional::SurvivalAndRmst, DRAWS, seed);
    assert_unit(&result, unit);
    let curve = result.survival().unwrap();
    let (s0, s1) = (
        survival(composition[0][0], composition[0][1]),
        survival(composition[1][0], composition[1][1]),
    );
    assert!((curve.control.last().unwrap() - s0).abs() < 1e-12);
    assert!((curve.treated.last().unwrap() - s1).abs() < 1e-12);
    assert!((curve.rmst_control.unwrap() - (1.0 + 2.0 * s0)).abs() < 1e-12);
    assert!((curve.rmst_treated.unwrap() - (1.0 + 2.0 * s1)).abs() < 1e-12);
    // Left truncation binds: the untruncated risk set would give a different curve.
    let n0: usize = composition[0].iter().sum();
    assert!((s0 - (1.0 - composition[0][0] as f64 / n0 as f64)).abs() > 0.05);
    assert!(f64::from(curve.bootstrap_replicates_ok.unwrap()) >= 0.99 * f64::from(DRAWS));

    let arm = |a: usize| {
        let n: usize = composition[a].iter().sum();
        trinomial_atoms(n, composition[a].map(|c| c as f64 / n as f64), survival)
    };
    let survival_law = DifferenceLaw::new(arm(0), arm(1), 1.0);
    let rmst_law = DifferenceLaw::new(arm(0), arm(1), 2.0);
    let at_tau = curve.difference_at_tau_interval.unwrap();
    let rmst = curve.rmst_difference_interval.unwrap();
    survival_law.assert_quantile(at_tau[0], 0.025, DRAWS, "survival lower");
    survival_law.assert_quantile(at_tau[1], 0.975, DRAWS, "survival upper");
    rmst_law.assert_quantile(rmst[0], 0.025, DRAWS, "RMST lower");
    rmst_law.assert_quantile(rmst[1], 0.975, DRAWS, "RMST upper");
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_delayed_entry_scalar_intervals_are_the_exact_bootstrap_quantiles`)
#[test]
fn facade_delayed_entry_scalar_intervals_are_the_exact_bootstrap_quantiles() {
    antecedent::evidence_unit!("graphless", DELAYED_SCALAR);
    // The kernel's 12/16/12 and 8/20/12 compositions of 40, scaled to 160 per arm.
    late_entry(false, [[48, 64, 48], [32, 80, 48]], 20_261_105, DELAYED_SCALAR);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_delayed_entry_fixed_known_scalar_intervals_are_the_exact_weighted_bootstrap_quantiles`)
#[test]
fn facade_delayed_entry_fixed_known_scalar_intervals_are_the_exact_weighted_bootstrap_quantiles() {
    antecedent::evidence_unit!("graphless", DELAYED_SCALAR_IPCW);
    // The same compositions scaled to the row's 200 per arm.
    late_entry(true, [[60, 80, 60], [40, 100, 60]], 20_261_115, DELAYED_SCALAR_IPCW);
}

// ---------------------------------------------------- delayed-entry incidence interval

/// Kinds per arm: early target failures at 1, early competing failures at 1, early survivors
/// censored at the horizon, and a cohort entering at 1 that fails from the target cause at 2.
fn incidence_rows(observed: [[usize; 4]; 2], weighted: bool) -> Rows {
    let mut rows = Rows {
        entry: Some(Vec::new()),
        known: weighted.then(|| (vec![0.0, 1.0, 2.0, TAU], vec![Vec::new(); 4])),
        ..Rows::default()
    };
    for (arm, counts) in observed.into_iter().enumerate() {
        for (kind, count) in counts.into_iter().enumerate() {
            let (exit, cause, left, g) =
                [(1.0, 1, 0.0, 0.5), (1.0, 2, 0.0, 0.8), (TAU, 0, 0.0, 1.0), (2.0, 1, 1.0, 0.5)]
                    [kind];
            for _ in 0..count {
                rows.push(arm, exit, cause, left, &[1.0, g, g, g]);
            }
        }
    }
    rows
}

/// Target-cause incidence at the horizon from weighted kind counts.
fn incidence(counts: [usize; 4], weighted: bool) -> f64 {
    let weights = if weighted { [2.0, 1.25, 1.0, 2.0] } else { [1.0; 4] };
    let [d1, c1, remain, d2] = std::array::from_fn(|i| weights[i] * counts[i] as f64);
    (d1 + remain * d2 / (remain + d2)) / (d1 + c1 + remain)
}

/// Four-category arm law, restricted to draws with an early survivor (follow-up to the
/// horizon). The other support condition, both causes observed across the trial, fails with
/// probability below 1e-30 at these counts; it is bounded and dropped.
fn incidence_atoms(observed: [usize; 4], weighted: bool) -> Atoms {
    let n: usize = observed.iter().sum();
    let lf = ln_factorials(n);
    let probabilities = observed.map(|count| count as f64 / n as f64);
    let (mut atoms, mut no_target, mut no_competing) = (Vec::new(), 0.0, 0.0);
    for early_target in 0..=n {
        for early_competing in 0..=n - early_target {
            for early_survivor in 1..=n - early_target - early_competing {
                let late_target = n - early_target - early_competing - early_survivor;
                let drawn = [early_target, early_competing, early_survivor, late_target];
                let log_p = lf[n]
                    + drawn
                        .iter()
                        .zip(probabilities)
                        .map(|(&count, prob)| count as f64 * prob.ln() - lf[count])
                        .sum::<f64>();
                let p = log_p.exp();
                if early_target + late_target == 0 {
                    no_target += p;
                }
                if early_competing == 0 {
                    no_competing += p;
                }
                atoms.push((incidence(drawn, weighted), p));
            }
        }
    }
    assert!(no_target < 1e-15 && no_competing < 1e-15);
    atoms
}

fn delayed_incidence(weighted: bool, observed: [[usize; 4]; 2], seed: u64, unit: &str) {
    let rows = incidence_rows(observed, weighted);
    let result = bootstrap(
        &rows,
        SurvivalFunctional::CumulativeIncidence { target_cause: 1 },
        INCIDENCE_DRAWS,
        seed,
    );
    assert_unit(&result, unit);
    let curve = result.survival().unwrap();
    assert!(curve.rmst_difference_interval.is_none() && curve.difference_band.is_none());
    assert!((curve.control.last().unwrap() - incidence(observed[0], weighted)).abs() < 1e-12);
    assert!((curve.treated.last().unwrap() - incidence(observed[1], weighted)).abs() < 1e-12);
    // Losing a draw needs an arm without an early survivor: probability below 1e-30.
    assert_eq!(curve.bootstrap_replicates_ok, Some(INCIDENCE_DRAWS));
    let law = DifferenceLaw::new(
        incidence_atoms(observed[0], weighted),
        incidence_atoms(observed[1], weighted),
        1.0,
    );
    // The row admits fewer than 399 draws, so the window is the Monte-Carlo error at 398.
    let interval = curve.difference_at_tau_interval.unwrap();
    law.assert_quantile(interval[0], 0.025, INCIDENCE_DRAWS, "delayed incidence lower");
    law.assert_quantile(interval[1], 0.975, INCIDENCE_DRAWS, "delayed incidence upper");
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_delayed_entry_incidence_interval_is_the_exact_bootstrap_quantile`)
#[test]
fn facade_delayed_entry_incidence_interval_is_the_exact_bootstrap_quantile() {
    antecedent::evidence_unit!("graphless", DELAYED_INCIDENCE);
    // The kernel's 4/3/5/2 and 2/4/5/3 kinds, times twelve: 168 per arm.
    delayed_incidence(false, [[48, 36, 60, 24], [24, 48, 60, 36]], 20_261_126, DELAYED_INCIDENCE);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_delayed_entry_fixed_known_incidence_interval_is_the_exact_bootstrap_quantile`)
#[test]
fn facade_delayed_entry_fixed_known_incidence_interval_is_the_exact_bootstrap_quantile() {
    antecedent::evidence_unit!("graphless", DELAYED_INCIDENCE_IPCW);
    // The same kinds times fifteen: 210 per arm, above the weighted row's 200.
    delayed_incidence(
        true,
        [[60, 45, 75, 30], [30, 60, 75, 45]],
        20_261_127,
        DELAYED_INCIDENCE_IPCW,
    );
}

// ------------------------------------------------------------- delayed-entry bands

/// The band seed the survival route derives from the study's master seed.
const BAND_SEED_MIX: u64 = 0x5A7A_BA4D;

fn delayed_entry_band(fixed_known: bool, incidence: bool, unit: &str, decides_result: bool) {
    const N: usize = 200;
    const BOOTSTRAP: u32 = 4_000;
    const CTX_SEED: u64 = 911;
    let counts = [[50, 30, 90, 30], [30, 30, 100, 40]];
    let grid = [0.0, 1.0, 2.0, TAU];
    let mut rows = Rows {
        entry: Some(Vec::new()),
        known: fixed_known.then(|| (grid.to_vec(), vec![Vec::new(); 4])),
        ..Rows::default()
    };
    for (arm, group) in counts.into_iter().enumerate() {
        for (kind, count) in group.into_iter().enumerate() {
            let (exit, cause, left, g) = [
                (1.0, 1, 0.0, 0.5),
                (1.0, if incidence { 2 } else { 1 }, 0.0, 0.8),
                (TAU, 0, 0.0, 0.8),
                (2.0, 1, 1.0, 0.5),
            ][kind];
            for _ in 0..count {
                rows.push(arm, exit, cause, left, &[1.0, g, g, g]);
            }
        }
    }
    let functional = if incidence {
        SurvivalFunctional::CumulativeIncidence { target_cause: 1 }
    } else {
        SurvivalFunctional::SurvivalAndRmst
    };
    let result = bootstrap(&rows, functional, BOOTSTRAP, CTX_SEED);
    let band = result.survival().unwrap().difference_band.clone().expect("a delayed-entry band");
    assert_eq!(band.support_status, Some(CellStatus::Supported));
    if decides_result {
        assert_row_unit(&result, unit);
    }

    // Late entrants miss the first risk set but change the target-cause jump at time 2.
    let arm_curve = |counts: [usize; 4]| {
        let weights = if fixed_known { [2.0, 1.25, 1.25, 2.0] } else { [1.0; 4] };
        let [target, competing, surviving, late] =
            std::array::from_fn(|i| weights[i] * counts[i] as f64);
        let early_risk = target + competing + surviving;
        let first_survival = surviving / early_risk;
        let late_hazard = late / (surviving + late);
        if incidence {
            let first = target / early_risk;
            let second = first + first_survival * late_hazard;
            [0.0, first, second, second]
        } else {
            let second = first_survival * (1.0 - late_hazard);
            [1.0, first_survival, second, second]
        }
    };
    let difference = |counts: [[usize; 4]; 2]| {
        let [control, active] = counts.map(arm_curve);
        std::array::from_fn::<_, 4, _>(|index| active[index] - control[index])
    };
    let point = difference(counts);
    let mut stream = (CTX_SEED ^ BAND_SEED_MIX) ^ 0x7D0C_0B41_5752_5A3D;
    let mut radii: Vec<_> = (0..BOOTSTRAP)
        .map(|_| {
            let drawn = counts.map(|arm| {
                let mut multiplicities = [0; 4];
                let cuts = [arm[0], arm[0] + arm[1], arm[0] + arm[1] + arm[2]];
                for _ in 0..N {
                    let item = antecedent_core::splitmix64(&mut stream) as usize % N;
                    multiplicities[cuts.partition_point(|&cut| cut <= item)] += 1;
                }
                assert!(multiplicities.iter().all(|&count| count > 0));
                multiplicities
            });
            difference(drawn)
                .iter()
                .zip(point)
                .map(|(&sample, original)| (sample - original).abs())
                .fold(0.0_f64, f64::max)
        })
        .collect();
    radii.sort_by(f64::total_cmp);
    let radius = radii[(((BOOTSTRAP + 1) * 95).div_ceil(100) - 1) as usize];
    assert_eq!(band.replicates_ok, BOOTSTRAP);
    assert_eq!(band.minimum_horizon_risk_set, Some(90));
    assert_eq!(&*band.times, &grid[..]);
    for (index, &center) in point.iter().enumerate() {
        assert!((band.difference[index] - center).abs() < 1e-12);
        assert!((band.lower[index] - (center - radius).max(-1.0)).abs() < 1e-12);
        assert!((band.upper[index] - (center + radius).min(1.0)).abs() < 1e-12);
    }
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_delayed_entry_survival_band_matches_the_hand_resampled_reference`)
#[test]
fn facade_delayed_entry_survival_band_matches_the_hand_resampled_reference() {
    antecedent::evidence_unit!("graphless", DELAYED_SURVIVAL_BAND);
    delayed_entry_band(false, false, DELAYED_SURVIVAL_BAND, false);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_delayed_entry_incidence_band_matches_the_hand_resampled_reference`)
#[test]
fn facade_delayed_entry_incidence_band_matches_the_hand_resampled_reference() {
    antecedent::evidence_unit!("graphless", DELAYED_INCIDENCE_BAND);
    delayed_entry_band(false, true, DELAYED_INCIDENCE_BAND, true);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_delayed_entry_fixed_known_survival_band_matches_the_hand_resampled_reference`)
#[test]
fn facade_delayed_entry_fixed_known_survival_band_matches_the_hand_resampled_reference() {
    antecedent::evidence_unit!("graphless", DELAYED_SURVIVAL_BAND_IPCW);
    delayed_entry_band(true, false, DELAYED_SURVIVAL_BAND_IPCW, false);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_delayed_entry_fixed_known_incidence_band_matches_the_hand_resampled_reference`)
#[test]
fn facade_delayed_entry_fixed_known_incidence_band_matches_the_hand_resampled_reference() {
    antecedent::evidence_unit!("graphless", DELAYED_INCIDENCE_BAND_IPCW);
    delayed_entry_band(true, true, DELAYED_INCIDENCE_BAND_IPCW, true);
}

// ------------------------------------------------------------------ two-arm bands

fn band_radius(incidence: bool, event: &[i64], seed: u64, sign: f64, point: f64, unit: &str) {
    let (n, q) = ([100, 100], [0.3, 0.2]);
    let draws = DRAWS / 2;
    let mut rows = Rows::default();
    for arm in 0..2 {
        for i in 0..n[arm] {
            let code = event[arm * n[0] + i];
            rows.push(arm, if code > 0 { 1.0 } else { TAU }, code, 0.0, &[]);
        }
    }
    let functional = if incidence {
        SurvivalFunctional::CumulativeIncidence { target_cause: 1 }
    } else {
        SurvivalFunctional::SurvivalAndRmst
    };
    let result = bootstrap(&rows, functional, draws, seed);
    // 100 subjects per arm: below the scalar row's 120, so the band's row decides the result.
    assert_row_unit(&result, unit);
    let band = result.survival().unwrap().difference_band.clone().expect("a two-arm band");
    assert_eq!(band.support_status, Some(CellStatus::Supported));
    assert_eq!(&*band.times, &[0.0, 1.0, TAU][..]);
    // Curve difference by hand: zero at time zero, then the horizon value.
    assert!(band.difference[0].abs() < 1e-12);
    assert!((band.difference[1] - point).abs() < 1e-12);
    assert!((band.difference[2] - point).abs() < 1e-12);
    // Common radius at every grid time (no clipping at these values), including time zero.
    let radius = band.upper[1] - band.difference[1];
    assert!(radius > 0.0);
    for j in 0..3 {
        assert!((band.upper[j] - band.difference[j] - radius).abs() < 1e-12);
        assert!((band.difference[j] - band.lower[j] - radius).abs() < 1e-12);
    }
    // Exact law of the supremum |D* - D| over the grid: only the horizon value moves.
    let (p0, p1) = (binomial(n[0], q[0]), binomial(n[1], q[1]));
    let mut atoms = Vec::new();
    for (k0, a) in p0.iter().enumerate() {
        for (k1, b) in p1.iter().enumerate() {
            let value = (sign * (k1 as f64 / n[1] as f64 - k0 as f64 / n[0] as f64) - point).abs();
            atoms.push((value, a * b));
        }
    }
    let law = ListedLaw::new(atoms);
    let delta = 6.0 * (0.95 * 0.05 / f64::from(draws)).sqrt();
    let (lo, hi) = (law.quantile(0.95 - delta), law.quantile(0.95 + delta));
    assert!(radius >= lo - 1e-9 && radius <= hi + 1e-9, "radius {radius} outside [{lo}, {hi}]");
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_survival_difference_band_radius_is_the_exact_supremum_quantile`)
#[test]
fn facade_survival_difference_band_radius_is_the_exact_supremum_quantile() {
    antecedent::evidence_unit!("graphless", SURVIVAL_BAND);
    // 100 per arm; 30 and 20 events at time 1. Survival difference K0 / n - K1 / n = 0.1.
    let mut event = vec![0_i64; 200];
    event[..30].fill(1);
    event[100..120].fill(1);
    band_radius(false, &event, 20_261_104, -1.0, 0.1, SURVIVAL_BAND);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_competing_incidence_band_radius_is_the_exact_supremum_quantile`)
#[test]
fn facade_competing_incidence_band_radius_is_the_exact_supremum_quantile() {
    antecedent::evidence_unit!("graphless", INCIDENCE_BAND);
    // Cause one: 30 control and 20 treated events; cause two: 10 in each. The cause-one
    // incidence difference at the horizon is K1 / n - K0 / n = -0.1.
    let mut event = vec![0_i64; 200];
    event[..30].fill(1);
    event[30..40].fill(2);
    event[100..120].fill(1);
    event[120..130].fill(2);
    band_radius(true, &event, 20_261_106, 1.0, -0.1, INCIDENCE_BAND);
}

// ------------------------------------------------------- piecewise-exponential posterior

const CUTS: [f64; 3] = [1.0, 2.0, 3.0];
const PRIOR: (f64, f64) = (1.0, 1.0);
const POSTERIOR_DRAWS: usize = 200_000;

/// `E exp(-lambda x)` for `lambda ~ Gamma(shape, rate)`.
fn laplace(shape: f64, rate: f64, x: f64) -> f64 {
    (rate / (rate + x)).powf(shape)
}

/// One arm's gamma posterior per interval: `(shape, rate)`, with its events and exposure.
fn arm_posterior(duration: &[f64], event: &[bool]) -> Vec<(f64, f64, f64, f64)> {
    let mut lower = 0.0;
    CUTS.iter()
        .map(|&upper| {
            let events =
                duration.iter().zip(event).filter(|&(&d, &e)| e && d > lower && d <= upper).count()
                    as f64;
            let exposure: f64 = duration.iter().map(|&d| (d.min(upper) - lower).max(0.0)).sum();
            lower = upper;
            (PRIOR.0 + events, PRIOR.1 + exposure, events, exposure)
        })
        .collect()
}

/// Exposure of `[0, t]` inside each declared interval.
fn exposures(t: f64) -> [f64; 3] {
    let mut lower = 0.0;
    CUTS.map(|upper| {
        let inside = (t.min(upper) - lower).max(0.0);
        lower = upper;
        inside
    })
}

/// Exact posterior mean and variance of horizon survival and of the restricted mean.
fn arm_moments(posterior: &[(f64, f64, f64, f64)]) -> [f64; 4] {
    let lengths = exposures(TAU);
    let joint = |x: [f64; 3]| {
        posterior.iter().zip(x).map(|(&(a, b, _, _), x)| laplace(a, b, x)).product::<f64>()
    };
    let survival = joint(lengths);
    let survival_square = joint(lengths.map(|l| 2.0 * l));
    // E R = sum over intervals of the survival to its start times the exact integral of
    // (b / (b + s))^a over the interval.
    let mut rmst = 0.0;
    let mut before = 1.0;
    for (&(a, b, _, _), &l) in posterior.iter().zip(&lengths) {
        let integral = if (a - 1.0).abs() < 1e-12 {
            b * ((b + l) / b).ln()
        } else {
            b / (a - 1.0) * (1.0 - (b / (b + l)).powf(a - 1.0))
        };
        rmst += before * integral;
        before *= laplace(a, b, l);
    }
    // E R^2 = double integral of E S(t) S(u): smooth on every pair of intervals, so the
    // midpoint rule on a grid aligned with the cuts is second-order accurate.
    let per_interval = 600;
    let h = 1.0 / f64::from(per_interval);
    let points: Vec<[f64; 3]> =
        (0..3 * per_interval).map(|i| exposures((f64::from(i) + 0.5) * h)).collect();
    let mut rmst_square = 0.0;
    for t in &points {
        for u in &points {
            rmst_square += joint(std::array::from_fn(|k| t[k] + u[k]));
        }
    }
    rmst_square *= h * h;
    [survival, survival_square - survival * survival, rmst, rmst_square - rmst * rmst]
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs().max(1e-12), "{what}: {got} vs {want}");
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`facade_piecewise_survival_posterior_matches_the_exact_gamma_mixture_moments`)
#[test]
fn facade_piecewise_survival_posterior_matches_the_exact_gamma_mixture_moments() {
    antecedent::evidence_unit!("graphless", POSTERIOR);
    // 100 subjects per arm on durations away from the cuts; control fails in 4 of 5 subjects,
    // treated in 1 of 2; the rest are censored before the horizon.
    let mut rows = Rows::default();
    let mut arms: [(Vec<f64>, Vec<bool>); 2] = Default::default();
    for (arm, (durations, events)) in arms.iter_mut().enumerate() {
        for i in 0..100_usize {
            let duration = 0.015 + 0.0297 * ((i * 37 + 11 * arm) % 100) as f64;
            let event = if arm == 0 { i % 5 != 0 } else { i % 2 == 0 };
            rows.push(arm, duration, i64::from(event), 0.0, &[]);
            durations.push(duration);
            events.push(event);
        }
    }
    let (data, query) = query(&rows, SurvivalFunctional::SurvivalAndRmst);
    let model = DesignPosteriorModel::PiecewiseHazard {
        cuts: Arc::from(CUTS.as_slice()),
        prior_shape: PRIOR.0,
        prior_rate: PRIOR.1,
    };
    let config = BayesianConfig::conjugate().n_draws(POSTERIOR_DRAWS).design_model(model);
    let ctx = ExecutionContext::for_tests(19);
    let result = Study::tabular(data.clone())
        .query(CausalQuery::Survival(query))
        .inference(InferenceMode::Bayesian(config))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    assert_row_unit(&result, POSTERIOR);
    let row = result.posterior_row().expect("the posterior row");

    let control = arm_posterior(&arms[0].0, &arms[0].1);
    let treated = arm_posterior(&arms[1].0, &arms[1].1);
    for (label, arm) in [("control", &control), ("treated", &treated)] {
        for (k, &(shape, rate, events, exposure)) in arm.iter().enumerate() {
            let vector = |name: &str| row.vectors[&format!("{label}_{name}")][k];
            assert_eq!(vector("events").to_bits(), events.to_bits(), "{label} events {k}");
            close(vector("exposure"), exposure, 1e-12, &format!("{label} exposure {k}"));
            close(vector("shape"), shape, 1e-12, &format!("{label} shape {k}"));
            close(vector("rate"), rate, 1e-12, &format!("{label} rate {k}"));
        }
    }
    let [s0, var_s0, r0, var_r0] = arm_moments(&control);
    let [s1, var_s1, r1, var_r1] = arm_moments(&treated);
    close(row.extras["control_survival_mean"], s0, 1e-9, "control survival");
    close(row.extras["treated_survival_mean"], s1, 1e-9, "treated survival");
    close(row.mean[0], s1 - s0, 1e-9, "survival difference");
    close(row.mean[1], r1 - r0, 1e-8, "RMST difference");
    // The draws behind the intervals: their spread matches the exact posterior spread.
    let covariance = row.covariance.as_ref().expect("draw covariance");
    let survival_sd = (var_s0 + var_s1).sqrt();
    let rmst_sd = (var_r0 + var_r1).sqrt();
    assert!((covariance[0].sqrt() / survival_sd - 1.0).abs() < 0.015, "survival sd");
    assert!((covariance[3].sqrt() / rmst_sd - 1.0).abs() < 0.015, "RMST sd");
    for coordinate in 0..2 {
        assert!(row.lower[coordinate] < row.mean[coordinate]);
        assert!(row.mean[coordinate] < row.upper[coordinate]);
    }
}

// ------------------------------------------------------- standardized conditional-survival band

#[path = "common/conditional_survival_fixture.rs"]
mod conditional_survival_fixture;

/// The standardized band over the exact pre-entry law (delayed entry and conditional censoring
/// both binding): the stratified reverse-product-limit refit recovers the closed-form
/// standardized arm survival at every knot, so the published difference band is centred on the
/// closed-form difference, brackets it and carries the draw count the row requires.
#[test]
fn facade_standardized_conditional_survival_band_is_centred_on_the_closed_form_difference() {
    use conditional_survival_fixture as fixture;
    antecedent::evidence_unit!("graphless", CONDITIONAL_BAND);
    let rows = fixture::exact(true, true);
    let data = fixture::table(&rows);
    let ctx = ExecutionContext::for_tests(9_732);
    let result = Study::tabular(data.clone())
        .query(CausalQuery::Survival(fixture::query(true)))
        .bootstrap_replicates(fixture::DRAWS)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    let curve = result.survival().unwrap();
    for (position, &time) in curve.times.iter().enumerate() {
        assert!((curve.control[position] - fixture::truth(0, time)).abs() < 1e-12);
        assert!((curve.treated[position] - fixture::truth(1, time)).abs() < 1e-12);
    }
    let band = curve.difference_band.as_ref().expect("a standardized band");
    assert_eq!(band.support_status, Some(CellStatus::Supported));
    assert_eq!(band.replicates_ok, fixture::DRAWS);
    for (index, &time) in band.times.iter().enumerate() {
        let truth = fixture::truth(1, time) - fixture::truth(0, time);
        assert!((band.difference[index] - truth).abs() < 1e-12, "difference at {time}");
        assert!(band.lower[index] <= truth + 1e-12 && truth <= band.upper[index] + 1e-12);
    }
    assert_eq!(
        result.unit().map(antecedent::support::UnitRef::record_id).as_deref(),
        Some(CONDITIONAL_BAND)
    );
}
