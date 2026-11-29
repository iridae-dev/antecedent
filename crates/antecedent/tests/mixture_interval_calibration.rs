//! Coverage of supported temporal / mixture intervals.
//!
//! Every coverage test scores the interval the result actually reports over
//! `n_sim()` datasets (default 400) with a two-sided `level ± 3·MCSE` band
//! ([`CoverageTally`]). Multi-atom tests run on the heterogeneous fixtures in
//! `common::fixtures`, whose identified atoms disagree, so between-atom
//! covariance and weighting are exercised.
//!
//! Calibration targets:
//!
//! * Frequentist frozen-weight mixtures publish an interval for the reported
//!   aggregate, `Σ_g w_g θ_g / Σ_g w_g` over identified atoms (`θ_g` is the
//!   probability limit of atom `g`'s estimator, see `common::fixtures`).
//! * Bayesian class-prior / DBN mixtures publish the draw-level BMA posterior
//!   `P(τ | identified)`: a distribution over graph-specific effects, not an
//!   interval for the weighted mean (whose coverage is ~100% by construction
//!   once atoms separate). Its credible interval is scored against `θ_G` with
//!   `G` drawn from the identified-renormalized weights each replicate, which
//!   is the frequency with which the interval contains the effect of the
//!   structure it averages over. Coverage of the weighted mean is printed as
//!   an `info` line for the record.
//!
//! Ignored tests run via `scripts/measure_calibration.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::discovery::{GraphPosterior, SamplingSummary};
use antecedent::validate::PredictiveCheckKind;
use antecedent::{
    BayesianConfig, CausalPosterior, ClassPrior, InferenceMode, RefuteSuite, StructuralWeightBasis,
    Study, StudyResult,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention, Lag,
    MediationContrast, MediationQuery, ResponseFunctional, ResponseQuery, ResponseUncertainty,
    ResponseValue, TemporalEffectQuery, TemporalPolicy, TemporalResponseSpec, Value, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_graph::{TemporalDag, ensure_lagged};
use antecedent_identify::IdentificationStatus;
use common::calibration::{
    CoverageTally, GRID_POINTS, REPORTED_LEVEL, RecordKey, Z90, Z95, gated, gaussian, grid_n,
    map_replicates, n_sim, normal_interval, quantile_interval, smoke, unit_uniform,
};
use common::calibration_bind::{bind, bind_all};
use common::fixtures::{
    self, B1, B2, DBN_IDENTIFIED_MASS, DBN_UNIDENTIFIED_MASS, DBN_WEIGHTS, PAG_UNIDENTIFIED_MASS,
    circle_pag, confounded_cpdag, confounded_series, heterogeneous_dbn, mediation_cpdag_two,
    mediation_series, pag_series, two_lag_dag, two_lag_series,
};
use common::reported::response_posterior_pairs;

const LEVEL: f64 = 0.9;
const N: usize = 160;
/// Outer circular-block replicates per fit. A bootstrap SE from `B` replicates
/// has relative SD ≈ `1/sqrt(2(B-1))`; at 199 that costs < 0.5 pp of coverage.
const BOOT: u32 = 199;
const DRAWS: usize = 1000;
/// Effect in the single-lag `noisy_xy` DGP.
const XY_TRUTH: f64 = 0.8;
/// DGPs shared with other suites, as record provenance.
const CONFOUNDED_SERIES: &str = "crates/antecedent/tests/common/fixtures.rs::confounded_series";
const PAG_SERIES: &str = "crates/antecedent/tests/common/fixtures.rs::pag_series";
const TWO_LAG_SERIES: &str = "crates/antecedent/tests/common/fixtures.rs::two_lag_series";
const MEDIATION_SERIES: &str = "crates/antecedent/tests/common/fixtures.rs::mediation_series";

// ---------------------------------------------------------------------------
// Data, queries, graphs
// ---------------------------------------------------------------------------

fn noisy_xy(n: usize, seed: u64) -> TimeSeriesData {
    let mut gauss = gaussian(seed);
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = 0.4 * gauss();
        y[t] = XY_TRUTH * x[t - 1] + 0.35 * gauss();
    }
    TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

fn pulse_query() -> TemporalEffectQuery {
    TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1)
}

fn single_sustained() -> TemporalEffectQuery {
    TemporalEffectQuery::sustained(VariableId::from_raw(0), VariableId::from_raw(1), -1, 1.0)
        .with_policy(TemporalPolicy::sustained(-1, -1))
        .with_horizon_steps(1)
}

fn multi_sustained() -> TemporalEffectQuery {
    TemporalEffectQuery::sustained(VariableId::from_raw(0), VariableId::from_raw(1), -2, 1.0)
        .with_policy(TemporalPolicy::sustained(-2, -1))
        .with_horizon_steps(1)
}

fn mediated_query() -> CausalQuery {
    CausalQuery::Mediation(
        MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            MediationContrast::Mediated,
        )
        .with_horizons(vec![1])
        .unwrap(),
    )
}

fn xy_dag() -> TemporalDag {
    let mut g = TemporalDag::empty();
    let x1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(x1, y0).unwrap();
    g
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(8.0))
}

// ---------------------------------------------------------------------------
// Runners
// ---------------------------------------------------------------------------

/// Run a study and keep it beside its result, so a coverage tally can bind
/// the execution to the construction the runtime reported.
fn run_study(study: Study, ctx_seed: u64) -> (Study, StudyResult) {
    let result = study.run(&ExecutionContext::for_tests(ctx_seed)).unwrap();
    (study, result)
}

fn run_dbn_study(
    data: TimeSeriesData,
    query: TemporalEffectQuery,
    gp: GraphPosterior,
    inference: InferenceMode,
    boot: u32,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph_posterior(gp)
        .temporal_query(query)
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(boot)
        .build()
        .unwrap();
    run_study(study, ctx_seed)
}

fn run_dbn(
    data: TimeSeriesData,
    query: TemporalEffectQuery,
    gp: GraphPosterior,
    inference: InferenceMode,
    boot: u32,
    ctx_seed: u64,
) -> StudyResult {
    run_dbn_study(data, query, gp, inference, boot, ctx_seed).1
}

fn run_freq_dbn_study(
    data: TimeSeriesData,
    query: TemporalEffectQuery,
    gp: GraphPosterior,
    boot: u32,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    run_dbn_study(data, query, gp, InferenceMode::Frequentist, boot, ctx_seed)
}

fn run_freq_dbn(
    data: TimeSeriesData,
    query: TemporalEffectQuery,
    gp: GraphPosterior,
    boot: u32,
    ctx_seed: u64,
) -> StudyResult {
    run_dbn(data, query, gp, InferenceMode::Frequentist, boot, ctx_seed)
}

fn run_freq_class_study(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: CausalQuery,
    boot: u32,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph(graph.into())
        .query(query)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(boot)
        .build()
        .unwrap();
    run_study(study, ctx_seed)
}

fn run_freq_class(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: CausalQuery,
    boot: u32,
    ctx_seed: u64,
) -> StudyResult {
    run_freq_class_study(data, graph, query, boot, ctx_seed).1
}

fn run_bayes_study(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: CausalQuery,
    prior: Option<ClassPrior>,
    suite: RefuteSuite,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let mut builder = Study::series(data).graph(graph.into()).query(query).inference(bayes());
    if let Some(prior) = prior {
        builder = builder.class_prior(prior);
    }
    let study = builder.refute(suite).bootstrap_replicates(0).build().unwrap();
    run_study(study, ctx_seed)
}

fn run_bayes(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: CausalQuery,
    prior: Option<ClassPrior>,
    suite: RefuteSuite,
    ctx_seed: u64,
) -> StudyResult {
    run_bayes_study(data, graph, query, prior, suite, ctx_seed).1
}

// ---------------------------------------------------------------------------
// Reported intervals
// ---------------------------------------------------------------------------

/// The Frequentist interval a temporal mixture reports: `ate ± z·se_bootstrap`
/// (the shared circular-block SE), at the gated level or the reported 0.95.
fn freq_interval_at(result: &StudyResult, level: f64) -> Option<(f64, f64)> {
    let z = if (level - LEVEL).abs() < 1e-12 { Z90 } else { Z95 };
    normal_interval(
        result.estimate().as_effect().unwrap().ate,
        result.estimate().as_effect().unwrap().se_bootstrap(),
        z,
    )
}

fn posterior_interval_at(post: Option<&CausalPosterior>, level: f64) -> Option<(f64, f64)> {
    let post = post?;
    let col = post.effect_column()?;
    let draws = post.draws.column(col).ok()?;
    quantile_interval(draws, level)
}

fn posterior_interval(post: Option<&CausalPosterior>) -> Option<(f64, f64)> {
    posterior_interval_at(post, LEVEL)
}

/// Draw a structural atom index from normalized `weights` for replicate `key`.
fn pick_atom(weights: &[f64], key: u64) -> usize {
    let total: f64 = weights.iter().sum();
    let mut u = unit_uniform(key) * total;
    for (i, w) in weights.iter().enumerate() {
        if u < *w {
            return i;
        }
        u -= w;
    }
    weights.len() - 1
}

fn weighted_mean(weights: &[f64], truths: &[f64]) -> f64 {
    weights.iter().zip(truths).map(|(w, t)| w * t).sum::<f64>() / weights.iter().sum::<f64>()
}

/// Score a BMA posterior interval against `θ_G`, `G ~ weights`; also tally the
/// weighted mean for the record. The gated `θ_G` tally backs a coverage record
/// (with the runtime's reported 0.95 interval scored on the same replicates
/// and the same drawn `G`).
struct BmaTally {
    name: String,
    structural: CoverageTally,
    structural_reported: CoverageTally,
    // Info only (not gated): the weighted mean is not the BMA posterior's target.
    mean: CoverageTally,
    weights: Vec<f64>,
    truths: Vec<f64>,
    key: u64,
}

impl BmaTally {
    fn new(
        test: &'static str,
        dgp: &'static str,
        name: &str,
        weights: &[f64],
        truths: &[f64],
        key: u64,
    ) -> Self {
        assert_eq!(weights.len(), truths.len());
        let record = RecordKey { test, dgp, interval: "posterior_quantile" };
        Self {
            name: name.to_owned(),
            structural: CoverageTally::for_record(record, LEVEL),
            structural_reported: CoverageTally::for_record(record, REPORTED_LEVEL).unasserted(),
            mean: CoverageTally::new(format!("{name} [Σwθ, info]"), LEVEL),
            weights: weights.to_vec(),
            truths: truths.to_vec(),
            key,
        }
    }

    fn record(&mut self, s: u32, study: &Study, result: &StudyResult) {
        let g = pick_atom(&self.weights, self.key.wrapping_mul(1_000_003) + u64::from(s));
        let post = result.posterior.as_ref();
        let interval = posterior_interval(post);
        bind_all(&mut [&mut self.structural, &mut self.structural_reported], study, result);
        self.structural.record(interval, self.truths[g]);
        self.structural_reported
            .record(posterior_interval_at(post, REPORTED_LEVEL), self.truths[g]);
        self.mean.record(interval, weighted_mean(&self.weights, &self.truths));
    }

    fn assert(&self) {
        eprintln!(
            "info {}: coverage of the weighted mean {:.4} = {:.3} (not asserted; see module docs)",
            self.name,
            weighted_mean(&self.weights, &self.truths),
            self.mean.rate()
        );
        // Never gated, but still recorded every replicate: persist its state so a
        // recheck extension of this test (see CoverageTally::persist) has a prior
        // tally to seed from, exactly as the gated tallies below get from assert/emit.
        self.mean.persist();
        self.structural.assert();
        self.structural_reported.emit();
    }
}

/// Frequentist coverage tally that also records the Monte-Carlo SD of the
/// point estimate against the mean reported SE, so a failing gate says
/// whether the interval is mis-centred (bias) or mis-scaled (SE).
///
/// The scored interval is the point with its shared circular-block SE (the
/// primary `circular_block_se` interval). A class-aware result reports an
/// Imbens–Manski `identified_set` interval beside the point; that one is not
/// scored. The runtime's reported 0.95 interval is scored on the same
/// replicates.
struct FreqTally {
    name: String,
    tally: CoverageTally,
    reported: CoverageTally,
    estimates: Vec<f64>,
    ses: Vec<f64>,
    truth: f64,
}

impl FreqTally {
    fn new(test: &'static str, dgp: &'static str, name: &str, truth: f64) -> Self {
        let key = RecordKey { test, dgp, interval: "circular_block_se" };
        Self {
            name: name.to_owned(),
            tally: CoverageTally::for_record(key, LEVEL),
            reported: CoverageTally::for_record(key, REPORTED_LEVEL).unasserted(),
            estimates: Vec::new(),
            ses: Vec::new(),
            truth,
        }
    }

    fn record(&mut self, study: &Study, result: &StudyResult) {
        bind_all(&mut [&mut self.tally, &mut self.reported], study, result);
        self.tally.record(freq_interval_at(result, LEVEL), self.truth);
        self.reported.record(freq_interval_at(result, REPORTED_LEVEL), self.truth);
        if result.estimate().as_effect().unwrap().ate.is_finite() {
            self.estimates.push(result.estimate().as_effect().unwrap().ate);
        }
        if let Some(se) =
            result.estimate().as_effect().unwrap().se_bootstrap().filter(|se| se.is_finite())
        {
            self.ses.push(se);
        }
    }

    fn report(&self) {
        let n = self.estimates.len().max(2) as f64;
        let mean = self.estimates.iter().sum::<f64>() / n;
        let mc_sd =
            (self.estimates.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let mean_se = self.ses.iter().sum::<f64>() / self.ses.len().max(1) as f64;
        eprintln!(
            "info {}: bias={:+.4} mc_sd={mc_sd:.4} mean_se={mean_se:.4} se/sd={:.3} \
             bias/sd={:+.3}",
            self.name,
            mean - self.truth,
            mean_se / mc_sd,
            (mean - self.truth) / mc_sd
        );
    }

    fn assert(&self) {
        self.report();
        self.tally.assert();
        self.reported.emit();
    }

    /// Named boundary cell: assert the band around its measured coverage at each
    /// grid point (index 1 is the base point).
    fn assert_boundary(&self, measured: [f64; GRID_POINTS]) {
        self.report();
        self.tally.assert_boundary_at(measured.map(Some));
        self.reported.emit();
    }
}

fn diagnostic_field(result: &StudyResult, code: &str, key: &str) -> Option<f64> {
    let diag = result.diagnostics.iter().find(|d| d.code.as_ref() == code)?;
    let prefix = format!("{key}=");
    diag.message
        .split(|c: char| c == ';' || c == ',' || c.is_whitespace())
        .find_map(|part| part.strip_prefix(prefix.as_str()))
        .and_then(|value| value.parse::<f64>().ok())
}

// ---------------------------------------------------------------------------
// Frequentist DBN posterior (shared circular block)
// ---------------------------------------------------------------------------

fn frequentist_dbn_tally(
    test: &'static str,
    name: &str,
    query: &TemporalEffectQuery,
    truth: f64,
    rho: f64,
    n: usize,
    seed_base: u64,
) -> FreqTally {
    let mut tally = FreqTally::new(test, CONFOUNDED_SERIES, name, truth);
    let runs = map_replicates(n_sim(), |s| {
        let data = confounded_series(grid_n(n), B2, rho, seed_base + s);
        run_freq_dbn_study(data, query.clone(), heterogeneous_dbn(), BOOT, s)
    });
    for (study, result) in &runs {
        tally.record(study, result);
    }
    tally
}

fn frequentist_dbn_case(
    test: &'static str,
    name: &str,
    query: &TemporalEffectQuery,
    truth: f64,
    rho: f64,
    n: usize,
    seed_base: u64,
) {
    frequentist_dbn_tally(test, name, query, truth, rho, n, seed_base).assert();
}

/// The gate rule of `common::calibration` on fixed counts: the two-sided band,
/// the recheck request below it, and the one-sided precision floor from 1000
/// replicates.
#[test]
fn calibration_rule_band_recheck_and_precision_floor() {
    use common::calibration::{
        PRECISION_N_SIM, RECHECK_N_SIM, coverage_band, needs_recheck, precision_floor,
    };
    let (lo, hi) = coverage_band(400, 0.9);
    assert!((lo - 0.855).abs() < 1e-3 && (hi - 0.945).abs() < 1e-3);
    assert!(precision_floor(400, 0.9).is_none());
    assert!(needs_recheck(400, 0.9, 0.875) && !needs_recheck(400, 0.9, 0.885));
    assert!(needs_recheck(400, 0.95, 0.925) && !needs_recheck(400, 0.95, 0.935));
    let floor = precision_floor(RECHECK_N_SIM, 0.9).unwrap();
    assert!((floor - 0.8866).abs() < 1e-3, "{floor}");
    assert!((precision_floor(RECHECK_N_SIM, 0.95).unwrap() - 0.9403).abs() < 1e-3);
    assert!(precision_floor(PRECISION_N_SIM, 0.9).is_some());
    assert!(!needs_recheck(RECHECK_N_SIM, 0.9, 0.8));
    // The floor is inside the two-sided band at the recheck count.
    let (lo, _) = coverage_band(RECHECK_N_SIM, 0.9);
    assert!(floor > lo);
    // A tally at the recheck count that sits 2 points low fails the floor.
    let mut tally = CoverageTally::new("rule", 0.9);
    for i in 0..RECHECK_N_SIM {
        tally.record(Some((0.0, 1.0)), if i % 50 < 44 { 0.5 } else { 2.0 });
    }
    assert!((tally.rate() - 0.88).abs() < 1e-9);
    assert!(gated(|| std::panic::catch_unwind(|| tally.assert())).is_err());
}

#[doc = "antecedent-calibration-group 240 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_pulse_shared_block_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_pulse_shared_block_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_dbn_pulse_shared_block_nominal_90_coverage() {
    let truth = fixtures::dbn_mixture_truth(fixtures::dbn_pulse_atom_truths(0.0));
    frequentist_dbn_case(
        "frequentist_dbn_pulse_shared_block_nominal_90_coverage",
        "frequentist DBN Pulse",
        &pulse_query(),
        truth,
        0.0,
        N,
        9_000,
    );
}

#[doc = "antecedent-calibration-group 241 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_sustained_shared_block_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_sustained_shared_block_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_dbn_sustained_shared_block_nominal_90_coverage() {
    let truth = fixtures::dbn_mixture_truth(fixtures::dbn_pulse_atom_truths(0.0));
    frequentist_dbn_case(
        "frequentist_dbn_sustained_shared_block_nominal_90_coverage",
        "frequentist DBN single-step Sustained",
        &single_sustained(),
        truth,
        0.0,
        N,
        10_000,
    );
}

#[doc = "antecedent-calibration-group 242 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_multistep_sustained_shared_block_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_multistep_sustained_shared_block_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_dbn_multistep_sustained_shared_block_nominal_90_coverage() {
    let truth = fixtures::dbn_mixture_truth(fixtures::dbn_multistep_atom_truths(0.0));
    frequentist_dbn_case(
        "frequentist_dbn_multistep_sustained_shared_block_nominal_90_coverage",
        "frequentist DBN multi-step Sustained",
        &multi_sustained(),
        truth,
        0.0,
        N,
        11_000,
    );
}

/// Single-atom baseline: the same shared-block path with one contributing atom.
#[doc = "antecedent-calibration-group 243 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_pulse_single_atom_baseline_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_pulse_single_atom_baseline_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_dbn_pulse_single_atom_baseline_nominal_90_coverage() {
    let mut tally = FreqTally::new(
        "frequentist_dbn_pulse_single_atom_baseline_nominal_90_coverage",
        CONFOUNDED_SERIES,
        "frequentist DBN Pulse single-atom baseline",
        B1,
    );
    let runs = map_replicates(n_sim(), |s| {
        let data = confounded_series(grid_n(N), B2, 0.0, 12_000 + s);
        run_freq_dbn_study(data, pulse_query(), fixtures::dbn_atom_a_only(), BOOT, s)
    });
    for (study, result) in &runs {
        tally.record(study, result);
    }
    tally.assert();
}

// Serially dependent errors (AR(1) in the exogenous confounder and the
// outcome innovation). The shared circular block is the dependence-honest
// interval these cells support, so these assert nominal coverage.

macro_rules! frequentist_dbn_ar1 {
    ($name:ident, $label:literal, $query:expr, $truths:path, $rho:expr, $n:expr, $seed:expr) => {
        #[test]
        #[ignore = "calibration: run via scripts/measure_calibration.sh"]
        fn $name() {
            let truth = fixtures::dbn_mixture_truth($truths($rho));
            frequentist_dbn_case(stringify!($name), $label, &$query, truth, $rho, $n, $seed);
        }
    };
}

#[doc = "antecedent-calibration-group 244 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_pulse_ar1_rho05_n160_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_pulse_ar1_rho05_n160_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
frequentist_dbn_ar1!(
    frequentist_dbn_pulse_ar1_rho05_n160_nominal_90_coverage,
    "frequentist DBN Pulse AR(1) rho=0.5 n=160",
    pulse_query(),
    fixtures::dbn_pulse_atom_truths,
    0.5,
    160,
    30_000
);
/// Boundary cell, not a nominal one: 0.879 at 2000 replicates (floor 0.887).
/// The reported SE is right (SE/SD 1.07) and the errors are normal; the
/// mixture is mis-centred by about a quarter of its SD (bias/SD −0.24) because
/// the non-causal atom (`unadjusted_pulse_plim`) is scored against its
/// probability limit while its finite-sample estimate, a regression on a
/// persistent treatment with a persistent omitted confounder, sits below that
/// limit at n = 400 (an `O(1/n_eff)` ratio-estimator bias, as in an AR(1)
/// coefficient). The interval is for the frozen-weight aggregate of the atoms'
/// limits; that target, not the SE, is what the cell misses. The runtime warns
/// on most replicates (the mixture short-series threshold is set by this
/// bias). The assertion is the band around the measured coverage.
#[doc = "antecedent-calibration-group 245 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_pulse_ar1_rho09_n400_boundary_within_band.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_pulse_ar1_rho09_n400_boundary_within_band.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_dbn_pulse_ar1_rho09_n400_boundary_within_band() {
    let truth = fixtures::dbn_mixture_truth(fixtures::dbn_pulse_atom_truths(0.9));
    frequentist_dbn_tally(
        "frequentist_dbn_pulse_ar1_rho09_n400_boundary_within_band",
        "frequentist DBN Pulse AR(1) rho=0.9 n=400 (boundary)",
        &pulse_query(),
        truth,
        0.9,
        400,
        31_000,
    )
    .assert_boundary([0.863, 0.879, 0.913]);
}
#[doc = "antecedent-calibration-group 246 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_pulse_ar1_rho05_n60_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_pulse_ar1_rho05_n60_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
frequentist_dbn_ar1!(
    frequentist_dbn_pulse_ar1_rho05_n60_nominal_90_coverage,
    "frequentist DBN Pulse AR(1) rho=0.5 n=60",
    pulse_query(),
    fixtures::dbn_pulse_atom_truths,
    0.5,
    60,
    32_000
);
#[doc = "antecedent-calibration-group 247 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_multistep_ar1_rho05_n160_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_multistep_ar1_rho05_n160_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
frequentist_dbn_ar1!(
    frequentist_dbn_multistep_ar1_rho05_n160_nominal_90_coverage,
    "frequentist DBN multi-step Sustained AR(1) rho=0.5 n=160",
    multi_sustained(),
    fixtures::dbn_multistep_atom_truths,
    0.5,
    160,
    33_000
);
#[doc = "antecedent-calibration-group 248 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_multistep_ar1_rho09_n400_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_multistep_ar1_rho09_n400_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
frequentist_dbn_ar1!(
    frequentist_dbn_multistep_ar1_rho09_n400_nominal_90_coverage,
    "frequentist DBN multi-step Sustained AR(1) rho=0.9 n=400",
    multi_sustained(),
    fixtures::dbn_multistep_atom_truths,
    0.9,
    400,
    34_000
);
#[doc = "antecedent-calibration-group 249 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l90.frequentist_dbn_multistep_ar1_rho05_n60_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Frequentist/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_dbn_multistep_ar1_rho05_n60_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
frequentist_dbn_ar1!(
    frequentist_dbn_multistep_ar1_rho05_n60_nominal_90_coverage,
    "frequentist DBN multi-step Sustained AR(1) rho=0.5 n=60",
    multi_sustained(),
    fixtures::dbn_multistep_atom_truths,
    0.5,
    60,
    35_000
);

// ---------------------------------------------------------------------------
// Frequentist temporal class envelopes (shared circular block)
// ---------------------------------------------------------------------------

fn frequentist_cpdag_case(
    test: &'static str,
    name: &str,
    query: &TemporalEffectQuery,
    rho: f64,
    n: usize,
    seed: u64,
) {
    frequentist_cpdag_tally(test, name, query, rho, n, seed).assert();
}

fn frequentist_cpdag_tally(
    test: &'static str,
    name: &str,
    query: &TemporalEffectQuery,
    rho: f64,
    n: usize,
    seed: u64,
) -> FreqTally {
    let truth = fixtures::cpdag_completion_truths(rho).iter().sum::<f64>() / 2.0;
    let mut tally = FreqTally::new(test, CONFOUNDED_SERIES, name, truth);
    let runs = map_replicates(n_sim(), |s| {
        let data = confounded_series(grid_n(n), 0.0, rho, seed + s);
        run_freq_class_study(
            data,
            confounded_cpdag(),
            CausalQuery::TemporalEffect(query.clone()),
            BOOT,
            s,
        )
    });
    for (study, result) in &runs {
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "estimate.temporal_class.frequentist.shared_block"),
            "class envelope must publish shared-block SE"
        );
        tally.record(study, result);
    }
    tally
}

#[doc = "antecedent-calibration-group 250 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.circular_block_se.l90.frequentist_temporal_cpdag_pulse_envelope_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.circular_block_se.l95.frequentist_temporal_cpdag_pulse_envelope_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_cpdag_pulse_envelope_nominal_90_coverage() {
    frequentist_cpdag_case(
        "frequentist_temporal_cpdag_pulse_envelope_nominal_90_coverage",
        "frequentist TemporalCpdag Pulse",
        &pulse_query(),
        0.0,
        N,
        13_000,
    );
}

#[doc = "antecedent-calibration-group 251 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalCpdag/accepted/Frequentist/none sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.frequentist.circular_block_se.l90.frequentist_temporal_cpdag_sustained_envelope_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalCpdag/accepted/Frequentist/none sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.frequentist.circular_block_se.l95.frequentist_temporal_cpdag_sustained_envelope_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_cpdag_sustained_envelope_nominal_90_coverage() {
    frequentist_cpdag_case(
        "frequentist_temporal_cpdag_sustained_envelope_nominal_90_coverage",
        "frequentist TemporalCpdag Sustained",
        &single_sustained(),
        0.0,
        N,
        14_000,
    );
}

#[doc = "antecedent-calibration-group 252 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.circular_block_se.l90.frequentist_temporal_cpdag_pulse_ar1_rho05_n160_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.circular_block_se.l95.frequentist_temporal_cpdag_pulse_ar1_rho05_n160_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_cpdag_pulse_ar1_rho05_n160_nominal_90_coverage() {
    frequentist_cpdag_case(
        "frequentist_temporal_cpdag_pulse_ar1_rho05_n160_nominal_90_coverage",
        "frequentist TemporalCpdag Pulse AR(1) rho=0.5 n=160",
        &pulse_query(),
        0.5,
        160,
        36_000,
    );
}

/// Boundary cell, not a nominal one. The two-completion `TemporalCpdag` Pulse
/// at ρ = 0.9, n = 400 measures `CPDAG_RHO09_MEASURED[1]` over 2000 replicates on
/// this seed stream (0.890 and 0.905 on two other streams,
/// `docs/short-series-thresholds.md`), at or below the gate's precision
/// floor: the non-causal completion omits a persistent confounder, and its
/// finite-sample estimate sits about 0.2 of the mixture's SD below the
/// probability limit the frozen-weight aggregate is scored against (bias/SD
/// −0.20 here; the reported SE itself is right, SE/SD 1.09). The runtime warns
/// on about three quarters of its replicates. The assertion is the band around
/// the measured coverage: it guards against a regression below (or a silent
/// change above) that level; a pass does not show nominal coverage.
const CPDAG_RHO09_MEASURED: [f64; GRID_POINTS] = [0.875, 0.885, 0.910];

#[doc = "antecedent-calibration-group 253 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.circular_block_se.l90.frequentist_temporal_cpdag_pulse_ar1_rho09_n400_boundary_within_band.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.circular_block_se.l95.frequentist_temporal_cpdag_pulse_ar1_rho09_n400_boundary_within_band.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_cpdag_pulse_ar1_rho09_n400_boundary_within_band() {
    frequentist_cpdag_tally(
        "frequentist_temporal_cpdag_pulse_ar1_rho09_n400_boundary_within_band",
        "frequentist TemporalCpdag Pulse AR(1) rho=0.9 n=400 (boundary)",
        &pulse_query(),
        0.9,
        400,
        37_000,
    )
    .assert_boundary(CPDAG_RHO09_MEASURED);
}

#[doc = "antecedent-calibration-group 254 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.circular_block_se.l90.frequentist_temporal_cpdag_pulse_ar1_rho05_n60_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.circular_block_se.l95.frequentist_temporal_cpdag_pulse_ar1_rho05_n60_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_cpdag_pulse_ar1_rho05_n60_nominal_90_coverage() {
    frequentist_cpdag_case(
        "frequentist_temporal_cpdag_pulse_ar1_rho05_n60_nominal_90_coverage",
        "frequentist TemporalCpdag Pulse AR(1) rho=0.5 n=60",
        &pulse_query(),
        0.5,
        60,
        38_000,
    );
}

/// `circle_pag` has two completions: `t -> z` is not adjustment amenable
/// (unidentified, mass 1/2), `t <-> z` identifies via MAG adjustment on
/// `z[t-1]`. The reported aggregate is that single identified atom.
#[doc = "antecedent-calibration-group 255 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalPag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_pag.frequentist.circular_block_se.l90.frequentist_temporal_pag_pulse_envelope_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalPag/accepted/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_pag.frequentist.circular_block_se.l95.frequentist_temporal_pag_pulse_envelope_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_pag_pulse_envelope_nominal_90_coverage() {
    let truth = pag_identified_truth();
    let mut tally = FreqTally::new(
        "frequentist_temporal_pag_pulse_envelope_nominal_90_coverage",
        PAG_SERIES,
        "frequentist TemporalPag Pulse",
        truth,
    );
    let runs = map_replicates(n_sim(), |s| {
        run_freq_class_study(
            pag_series(grid_n(N), 15_000 + s),
            circle_pag(),
            CausalQuery::TemporalEffect(pulse_query()),
            BOOT,
            s,
        )
    });
    for (study, result) in &runs {
        let structural = result.structural_response.as_ref().expect("class mixture");
        assert_eq!(structural.unidentified_mass, PAG_UNIDENTIFIED_MASS);
        tally.record(study, result);
    }
    tally.assert();
}

// ---------------------------------------------------------------------------
// Bayesian TemporalDag (staged path)
// ---------------------------------------------------------------------------

/// Single-step Pulse through `Study::series(..).build().run`, so the
/// staged prior / dispatch path is what gets calibrated.
#[doc = "antecedent-calibration-group 256 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/accepted/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_pulse_staged_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/accepted/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_pulse_staged_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_dag_pulse_staged_nominal_90_coverage() {
    let key = RecordKey {
        test: "bayesian_temporal_dag_pulse_staged_nominal_90_coverage",
        dgp: "noisy_xy",
        interval: "posterior_quantile",
    };
    let mut tally = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let runs = map_replicates(n_sim(), |s| {
        run_bayes_study(
            noisy_xy(grid_n(N), 16_000 + s),
            xy_dag(),
            CausalQuery::TemporalEffect(pulse_query()),
            None,
            RefuteSuite::None,
            s,
        )
    });
    for (study, result) in &runs {
        bind_all(&mut [&mut tally, &mut reported], study, result);
        tally.record(posterior_interval(result.posterior.as_ref()), XY_TRUTH);
        reported.record(posterior_interval_at(result.posterior.as_ref(), REPORTED_LEVEL), XY_TRUTH);
    }
    tally.assert();
    reported.emit();
}

/// Both intervened lags carry distinct nonzero effects, so the composed
/// truth `B1 + B2` tests propagation through every intervened time.
#[doc = "antecedent-calibration-group 257 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/accepted/Bayesian/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_multistep_sustained_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/accepted/Bayesian/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_multistep_sustained_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_dag_multistep_sustained_nominal_90_coverage() {
    let key = RecordKey {
        test: "bayesian_temporal_dag_multistep_sustained_nominal_90_coverage",
        dgp: TWO_LAG_SERIES,
        interval: "posterior_quantile",
    };
    let mut tally = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let runs = map_replicates(n_sim(), |s| {
        run_bayes_study(
            two_lag_series(grid_n(N), 17_000 + s),
            two_lag_dag(),
            CausalQuery::TemporalEffect(multi_sustained()),
            None,
            RefuteSuite::None,
            s,
        )
    });
    for (study, result) in &runs {
        bind_all(&mut [&mut tally, &mut reported], study, result);
        tally.record(posterior_interval(result.posterior.as_ref()), B1 + B2);
        reported.record(posterior_interval_at(result.posterior.as_ref(), REPORTED_LEVEL), B1 + B2);
    }
    tally.assert();
    reported.emit();
}

fn single_atom_two_lag_dbn_posterior() -> GraphPosterior {
    GraphPosterior::from_atoms(
        2,
        vec![1.0],
        vec![0_u64],
        vec![0.0; 4],
        vec![0.0; 4],
        SamplingSummary {
            ess: 1.0,
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("gp_temporal_sustained"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(2, vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    .unwrap()
    .with_lag_masks(vec![34_u64])
    .unwrap()
    .with_algorithm("known_truth_two_lag_dag_atom")
}

/// The two-lag sustained intervention has exact SCM truth `B1 + B2 = 1.3`.
/// A single posterior atom removes between-graph uncertainty, leaving only
/// the within-DBN Bayesian parameter interval to assess.
#[doc = "antecedent-calibration-group 258 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Bayesian/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_graph_posterior_sustained_effect_multistep_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalDag/graph_posterior/Bayesian/none sustained:2.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_graph_posterior_sustained_effect_multistep_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_dag_graph_posterior_sustained_effect_multistep_nominal_coverage() {
    let key = RecordKey {
        test: "bayesian_temporal_dag_graph_posterior_sustained_effect_multistep_nominal_coverage",
        dgp: "two_lag_series_single_atom_graph_posterior",
        interval: "posterior_quantile",
    };
    let mut tally = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let posterior = single_atom_two_lag_dbn_posterior();
    let runs = map_replicates(n_sim(), |rep| {
        run_dbn_study(
            two_lag_series(grid_n(N), 17_000 + rep),
            multi_sustained(),
            posterior.clone(),
            bayes(),
            0,
            0x19_4751_0000_u64 + rep * 7_919,
        )
    });
    for (study, result) in &runs {
        bind_all(&mut [&mut tally, &mut reported], study, result);
        tally.record(posterior_interval(result.posterior.as_ref()), B1 + B2);
        reported.record(posterior_interval_at(result.posterior.as_ref(), REPORTED_LEVEL), B1 + B2);
    }
    tally.assert();
    reported.emit();
}

#[doc = "antecedent-calibration-group 259 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/accepted/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_response_curve_pointwise_band_coverage.v2_validation_none.v2_structure_accepted.x_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_dag_response_curve_pointwise_band_coverage() {
    let query = CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    );
    // The temporal response publishes a pointwise band at its own level (0.95
    // today); calibrate at the level the result reports, not at 90%. That is
    // the reported level, so there is no second tally. The runtime keys this
    // Bayesian band as the primary `posterior_quantile` interval at that level;
    // its support-diagnostic simultaneous band is a second reported interval,
    // which this test does not score.
    let key = RecordKey {
        test: "bayesian_temporal_dag_response_curve_pointwise_band_coverage",
        dgp: "noisy_xy",
        interval: "posterior_quantile",
    };
    let mut tally: Option<CoverageTally> = None;
    let runs = map_replicates(n_sim(), |s| {
        run_bayes_study(
            noisy_xy(grid_n(N), 18_000 + s),
            xy_dag(),
            query.clone(),
            None,
            RefuteSuite::None,
            s,
        )
    });
    for (study, result) in &runs {
        let response = result.response().expect("curve");
        let ResponseUncertainty::PointwiseBand { level, lower, upper, .. } = &response.uncertainty
        else {
            panic!("temporal MeanCurve must publish a pointwise band");
        };
        let tally =
            tally.get_or_insert_with(|| CoverageTally::for_record(key, *level).labelled("x=1"));
        // The DGP has no intercept, so the mean curve at x = 1 is the effect.
        let interval = (lower.len() >= 2 && upper.len() >= 2).then(|| (lower[1], upper[1]));
        bind(tally, study, result);
        tally.record(interval, XY_TRUTH);
    }
    tally.expect("replicates").assert();
}

fn single_atom_xy_dbn_posterior() -> GraphPosterior {
    GraphPosterior::from_atoms(
        2,
        vec![1.0],
        vec![0_u64],
        vec![0.0; 4],
        vec![0.0; 4],
        SamplingSummary {
            ess: 1.0,
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic(
                "gp_temporal_response_curve",
            ),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, vec![0.0, 1.0, 0.0, 0.0])
    .unwrap()
    .with_lag_masks(vec![2_u64])
    .unwrap()
    .with_algorithm("known_truth_single_temporal_dag_atom")
}

/// Exact-target coverage for the temporal-DAG graph-posterior response curve.
/// Its posterior has one graph atom and the DGP truth is `0.8` at `x = 1`, so
/// this scores the within-atom pointwise posterior interval without conflating
/// between-graph dispersion or an identified-set range with interval width.
#[doc = "antecedent-calibration-group 260 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_graph_posterior_response_curve_x1_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.x_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_dag_graph_posterior_response_curve_x1_nominal_coverage() {
    let test = "bayesian_temporal_dag_graph_posterior_response_curve_x1_nominal_coverage";
    let key = RecordKey {
        test,
        dgp: "noisy_xy_single_atom_graph_posterior",
        interval: "posterior_quantile",
    };
    let mut tally: Option<CoverageTally> = None;
    let query = CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    );
    let posterior = single_atom_xy_dbn_posterior();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 0x19_4750_0000_u64 + rep * 7_919;
        let data = noisy_xy(grid_n(N), 18_000 + rep);
        let study = Study::series(data)
            .graph_posterior(posterior.clone())
            .query(query.clone())
            .inference(bayes())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .expect("one-atom temporal DAG posterior response builds");
        let result = study
            .run(&ExecutionContext::for_tests(seed))
            .expect("one-atom temporal DAG posterior response runs");
        (study, result)
    });
    for (study, result) in &runs {
        let response = result.response().expect("temporal response curve");
        let ResponseUncertainty::PointwiseBand { level, lower, upper, .. } = &response.uncertainty
        else {
            panic!("one-atom temporal DAG posterior must publish a Bayesian pointwise band");
        };
        assert!(lower.len() > 1 && upper.len() > 1);
        let tally =
            tally.get_or_insert_with(|| CoverageTally::for_record(key, *level).labelled("x=1"));
        assert!(
            (*level - REPORTED_LEVEL).abs() <= 1e-12,
            "unexpected posterior interval level {level}"
        );
        bind(tally, study, result);
        tally.record(Some((lower[1], upper[1])), XY_TRUTH);
    }
    tally.expect("at least one replicate").assert();
}

/// The scalar pulse intervention response at `do(X=1)` has exact truth 0.8
/// under `noisy_xy`. As above, the posterior has one DBN atom, so this scores
/// parameter uncertainty conditional on the graph rather than graph spread.
#[doc = "antecedent-calibration-group 261 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_graph_posterior_intervention_response_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_graph_posterior_intervention_response_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_dag_graph_posterior_intervention_response_nominal_coverage() {
    let key = RecordKey {
        test: "bayesian_temporal_dag_graph_posterior_intervention_response_nominal_coverage",
        dgp: "noisy_xy_single_atom_graph_posterior",
        interval: "posterior_quantile",
    };
    // The runtime reports the scalar interval at REPORTED_LEVEL (0.95); the gate
    // asserts the GATE_LEVEL (0.9) interval recomputed from the retained draws and
    // the 0.95 interval is recorded (emitted) at the runtime's reported level, the
    // same split the sibling single-atom mediation graph-posterior test uses.
    let mut gated = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let response = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
    })
    .with_temporal(TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap());
    let posterior = single_atom_xy_dbn_posterior();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 0x19_4752_0000_u64 + rep * 7_919;
        let study = Study::series(noisy_xy(grid_n(N), 19_000 + rep))
            .graph_posterior(posterior.clone())
            .query(CausalQuery::Response(response.clone()))
            .inference(bayes())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .expect("one-atom temporal DAG posterior intervention response builds");
        let result = study
            .run(&ExecutionContext::for_tests(seed))
            .expect("one-atom temporal DAG posterior intervention response runs");
        (study, result)
    });
    for (study, result) in &runs {
        let response = result.response().expect("intervention response");
        let ResponseUncertainty::Scalar { level, .. } = response.uncertainty else {
            panic!("one-atom temporal DAG posterior response must publish scalar uncertainty");
        };
        assert!((level - REPORTED_LEVEL).abs() < 1e-12);
        let pair = response_posterior_pairs(result)
            .expect("posterior draws retained for scalar response")
            .into_iter()
            .next()
            .expect("one intervention coordinate");
        bind_all(&mut [&mut gated, &mut reported], study, result);
        gated.record(pair[1], XY_TRUTH);
        reported.record(pair[0], XY_TRUTH);
    }
    gated.assert();
    reported.emit();
}

// ---------------------------------------------------------------------------
// Frequentist twins of the single-atom TemporalDag graph-posterior response
// templates above. The same posterior (`single_atom_xy_dbn_posterior`, one
// fully identified atom, weight [1.0]) and the same `noisy_xy` DGP, but under
// `InferenceMode::Frequentist` with a circular-block bootstrap: a single
// identified atom mixes to `StructuralAggregationPolicy::SameEstimandWeightedMean`
// and publishes the shared `circular_block_se` interval rather than a posterior
// quantile. The exact truth is the same structural value (`XY_TRUTH = 0.8`),
// because the estimand is unchanged by the inference mode.
// ---------------------------------------------------------------------------

/// The reported Frequentist interval of a response surface's coordinate
/// `index`, read from whichever uncertainty the facade publishes: a single
/// identified point may surface as a scalar interval or as a one-cell pointwise
/// band, and both carry the `circular_block_se` bounds at [`REPORTED_LEVEL`].
fn freq_response_interval(result: &StudyResult, index: usize) -> Option<(f64, f64)> {
    match &result.response()?.uncertainty {
        ResponseUncertainty::PointwiseBand { lower, upper, .. } => {
            (lower.len() > index && upper.len() > index).then(|| (lower[index], upper[index]))
        }
        ResponseUncertainty::Scalar { lower, upper, .. } if index == 0 => Some((*lower, *upper)),
        _ => None,
    }
}

/// Frequentist twin of
/// [`bayesian_temporal_dag_graph_posterior_intervention_response_nominal_coverage`].
/// The scalar pulse intervention response at `do(X = 1)` under `noisy_xy`
/// (`y[t] = 0.8·x[t-1] + noise`, no intercept, `X` set by the do-operator) has
/// exact truth `E[Y | do(X=1)] = 0.8·1 = XY_TRUTH`. The posterior has one
/// identified DBN atom, so this scores the shared circular-block interval
/// conditional on the graph rather than graph spread.
#[doc = "antecedent-calibration-group 271 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_graph_posterior_intervention_response_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_dag_graph_posterior_intervention_response_nominal_coverage() {
    const TEST: &str =
        "frequentist_temporal_dag_graph_posterior_intervention_response_nominal_coverage";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: TEST,
            dgp: "noisy_xy_single_atom_graph_posterior",
            interval: "circular_block_se",
        },
        REPORTED_LEVEL,
    );
    let response = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
    })
    .with_temporal(TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap());
    let posterior = single_atom_xy_dbn_posterior();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 0x19_4762_0000_u64 + rep * 7_919;
        let study = Study::series(noisy_xy(grid_n(N), 19_000 + rep))
            .graph_posterior(posterior.clone())
            .query(CausalQuery::Response(response.clone()))
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(BOOT)
            .build()
            .expect("one-atom temporal DAG posterior frequentist intervention response builds");
        let result = study
            .run(&ExecutionContext::for_tests(seed))
            .expect("one-atom temporal DAG posterior frequentist intervention response runs");
        (study, result)
    });
    for (rep, (study, result)) in runs.iter().enumerate() {
        if rep == 0 {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some("temporal.response.gcomp"),
                "single-atom TemporalDag graph-posterior response uses the g-computation estimator"
            );
            assert!(
                freq_response_interval(result, 0).is_some(),
                "the frequentist graph-posterior intervention response must publish a \
                 circular-block interval; if it withholds the interval this coordinate is blocked"
            );
        }
        bind_all(&mut [&mut tally], study, result);
        // do(X = 1), no intercept: E[Y | do(X=1)] = 0.8·1 = XY_TRUTH.
        match freq_response_interval(result, 0) {
            Some(interval) => tally.record(Some(interval), XY_TRUTH),
            None => tally.skip(),
        }
    }
    tally.assert();
}

/// Frequentist twin of
/// [`bayesian_temporal_dag_graph_posterior_response_curve_x1_nominal_coverage`].
/// `noisy_xy` has no intercept, so the mean curve of `y` on `x` at horizon 1 is
/// `E[Y | do(X=a)] = 0.8·a`: truth `0.0` at `a = 0` and `XY_TRUTH = 0.8` at
/// `a = 1`. Each grid point is scored against its own derived truth via the
/// shared circular-block pointwise band.
#[doc = "antecedent-calibration-group 272 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_graph_posterior_response_curve_x1_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.x_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_graph_posterior_response_curve_x1_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.x_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_dag_graph_posterior_response_curve_x1_nominal_coverage() {
    const TEST: &str =
        "frequentist_temporal_dag_graph_posterior_response_curve_x1_nominal_coverage";
    // Grid {0.0, 1.0}; E[Y | do(X=a)] = 0.8·a under noisy_xy (no intercept).
    const DOSES: [f64; 2] = [0.0, 1.0];
    let mut tallies: Vec<CoverageTally> = DOSES
        .iter()
        .map(|dose| {
            CoverageTally::for_record(
                RecordKey {
                    test: TEST,
                    dgp: "noisy_xy_single_atom_graph_posterior",
                    interval: "circular_block_se",
                },
                REPORTED_LEVEL,
            )
            .labelled(format!("x={dose}"))
        })
        .collect();
    let query = CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from(DOSES.to_vec())),
            ),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    );
    let posterior = single_atom_xy_dbn_posterior();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 0x19_4760_0000_u64 + rep * 7_919;
        let study = Study::series(noisy_xy(grid_n(N), 18_000 + rep))
            .graph_posterior(posterior.clone())
            .query(query.clone())
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(BOOT)
            .build()
            .expect("one-atom temporal DAG posterior frequentist response curve builds");
        let result = study
            .run(&ExecutionContext::for_tests(seed))
            .expect("one-atom temporal DAG posterior frequentist response curve runs");
        (study, result)
    });
    for (rep, (study, result)) in runs.iter().enumerate() {
        if rep == 0 {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some("temporal.response.gcomp"),
                "single-atom TemporalDag graph-posterior curve uses the g-computation estimator"
            );
            assert!(
                freq_response_interval(result, 1).is_some(),
                "the frequentist graph-posterior response curve must publish a pointwise \
                 circular-block band; if it withholds the band this coordinate is blocked"
            );
        }
        bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
        for (index, tally) in tallies.iter_mut().enumerate() {
            // E[Y | do(X=a)] = 0.8·a: 0.0 at x=0, XY_TRUTH at x=1.
            let truth = XY_TRUTH * DOSES[index];
            match freq_response_interval(result, index) {
                Some(interval) => tally.record(Some(interval), truth),
                None => tally.skip(),
            }
        }
    }
    for tally in &tallies {
        tally.assert();
    }
}

// ---------------------------------------------------------------------------
// Bayesian class-prior / DBN mixtures (BMA posterior, θ_G target)
// ---------------------------------------------------------------------------

fn bayesian_cpdag_class_prior_case(
    test: &'static str,
    name: &str,
    query: &TemporalEffectQuery,
    masses: [f64; 2],
    seed: u64,
) {
    let prior = ClassPrior::from_ordered(masses).unwrap();
    let mut tally = BmaTally::new(
        test,
        CONFOUNDED_SERIES,
        name,
        &masses,
        &fixtures::cpdag_completion_truths(0.0),
        seed,
    );
    let runs = map_replicates(n_sim(), |s| {
        run_bayes_study(
            confounded_series(grid_n(N), 0.0, 0.0, seed + s),
            confounded_cpdag(),
            CausalQuery::TemporalEffect(query.clone()),
            Some(prior.clone()),
            RefuteSuite::None,
            s,
        )
    });
    for (s, (study, result)) in runs.iter().enumerate() {
        let structural = result.structural_response.as_ref().expect("class mixture");
        assert_eq!(structural.weight_basis, StructuralWeightBasis::CallerSuppliedClassPrior);
        assert_eq!(structural.unidentified_mass, 0.0, "both completions identify");
        tally.record(u32::try_from(s).unwrap(), study, result);
    }
    tally.assert();
}

#[doc = "antecedent-calibration-group 262 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l90.bayesian_temporal_cpdag_pulse_class_prior_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l95.bayesian_temporal_cpdag_pulse_class_prior_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_cpdag_pulse_class_prior_nominal_90_coverage() {
    bayesian_cpdag_class_prior_case(
        "bayesian_temporal_cpdag_pulse_class_prior_nominal_90_coverage",
        "Bayesian TemporalCpdag Pulse class-prior",
        &pulse_query(),
        [0.5, 0.5],
        19_000,
    );
}

#[doc = "antecedent-calibration-group 263 grid"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalCpdag/accepted/Bayesian/none sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.bayesian.posterior_quantile.l90.bayesian_temporal_cpdag_sustained_class_prior_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:SustainedEffect/TemporalCpdag/accepted/Bayesian/none sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.bayesian.posterior_quantile.l95.bayesian_temporal_cpdag_sustained_class_prior_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_cpdag_sustained_class_prior_nominal_90_coverage() {
    bayesian_cpdag_class_prior_case(
        "bayesian_temporal_cpdag_sustained_class_prior_nominal_90_coverage",
        "Bayesian TemporalCpdag Sustained class-prior",
        &single_sustained(),
        [0.5, 0.5],
        20_000,
    );
}

/// Unequal masses: the mixture must weight atoms by the caller's class prior.
#[doc = "antecedent-calibration-group 264 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l90.class_prior_mixture_functional_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalCpdag/accepted/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l95.class_prior_mixture_functional_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn class_prior_mixture_functional_nominal_90_coverage() {
    bayesian_cpdag_class_prior_case(
        "class_prior_mixture_functional_nominal_90_coverage",
        "class-prior mixture functional [0.3, 0.7]",
        &pulse_query(),
        [0.3, 0.7],
        22_000,
    );
}

/// Class prior `[0.4, 0.6]` over `circle_pag`'s completions: the BMA over the
/// identified completion is that atom's posterior, and the unidentified
/// completion's 0.4 must stay a separate axis.
#[doc = "antecedent-calibration-group 265 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalPag/accepted/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_pag.bayesian.posterior_quantile.l90.bayesian_temporal_pag_pulse_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalPag/accepted/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_pag.bayesian.posterior_quantile.l95.bayesian_temporal_pag_pulse_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_pag_pulse_nominal_90_coverage() {
    let prior = ClassPrior::from_ordered([0.4, 0.6]).unwrap();
    let truth = pag_identified_truth();
    let key = RecordKey {
        test: "bayesian_temporal_pag_pulse_nominal_90_coverage",
        dgp: PAG_SERIES,
        interval: "posterior_quantile",
    };
    let mut tally = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let runs = map_replicates(n_sim(), |s| {
        run_bayes_study(
            pag_series(grid_n(N), 23_000 + s),
            circle_pag(),
            CausalQuery::TemporalEffect(pulse_query()),
            Some(prior.clone()),
            RefuteSuite::None,
            s,
        )
    });
    for (study, result) in &runs {
        let post = result.posterior.as_ref().expect("PAG class-prior posterior");
        assert!((post.unidentified_mass - 0.4).abs() < 1e-12, "got {}", post.unidentified_mass);
        bind_all(&mut [&mut tally, &mut reported], study, result);
        tally.record(posterior_interval(Some(post)), truth);
        reported.record(posterior_interval_at(Some(post), REPORTED_LEVEL), truth);
    }
    tally.assert();
    reported.emit();
}

#[doc = "antecedent-calibration-group 266 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_dbn_posterior_pulse_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/graph_posterior/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_dbn_posterior_pulse_nominal_90_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_dbn_posterior_pulse_nominal_90_coverage() {
    let truths = fixtures::dbn_pulse_atom_truths(0.0);
    let mut tally = BmaTally::new(
        "bayesian_dbn_posterior_pulse_nominal_90_coverage",
        CONFOUNDED_SERIES,
        "Bayesian DBN posterior Pulse",
        &DBN_WEIGHTS[..2],
        &truths,
        24_000,
    );
    let runs = map_replicates(n_sim(), |s| {
        run_dbn_study(
            confounded_series(grid_n(N), B2, 0.0, 24_000 + s),
            pulse_query(),
            heterogeneous_dbn(),
            bayes(),
            0,
            s,
        )
    });
    for (s, (study, result)) in runs.iter().enumerate() {
        let post = result.posterior.as_ref().expect("DBN BMA posterior");
        assert!(
            (post.unidentified_mass - DBN_UNIDENTIFIED_MASS).abs() < 1e-12,
            "unidentified DBN mass must stay a separate axis, got {}",
            post.unidentified_mass
        );
        tally.record(u32::try_from(s).unwrap(), study, result);
    }
    tally.assert();
}

/// A `TemporalCpdag` mediation result publishes no blended interval: the
/// aggregate estimate is NaN and each completion keeps its own composed
/// posterior (`structural_response.atoms[i].posterior`). What is reported is
/// therefore calibrated per completion, each against its own `θ_g` (equal
/// here; see `fixtures::mediation_cpdag_two`). The old "any completion
/// covers" rule was not a property of any reported interval.
fn bayesian_cpdag_mediation_case(name: &str, kappa: f64, seed: u64) {
    let truths = [fixtures::mediation_truth(); 2];
    // No record: a per-completion atom posterior is not an interval the facade
    // reports as the primary, identified-set or simultaneous interval.
    let mut tallies: Vec<CoverageTally> = truths
        .iter()
        .enumerate()
        .map(|(i, t)| CoverageTally::new(format!("{name} completion {i} (θ={t:.3})"), LEVEL))
        .collect();
    let mut mean = [0.0; 2];
    let mut mean_ate = 0.0;
    let runs = map_replicates(n_sim(), |s| {
        run_bayes(
            mediation_series(grid_n(N), kappa, seed + s),
            mediation_cpdag_two(),
            mediated_query(),
            None,
            RefuteSuite::None,
            s,
        )
    });
    for result in &runs {
        // The two completions share the same mediation design here (both against the
        // same truth above), so the class collapses to one canonical shared-design
        // contrast instead of the cross-design NaN sentinel (see 9d45ee10's fix of
        // the sibling fixture sanity test), a real per-replicate estimate rather than
        // NaN; its replicate-mean is checked against the analytic truth below, the
        // same bias check `mean` already runs per completion.
        assert!(
            result.estimate().as_effect().unwrap().ate.is_finite(),
            "class mediation with agreeing completions must publish a shared-design effect"
        );
        mean_ate += result.estimate().as_effect().unwrap().ate / f64::from(n_sim());
        let atoms = &result.structural_response.as_ref().expect("atoms").atoms;
        assert_eq!(atoms.len(), truths.len());
        for (i, ((atom, truth), tally)) in atoms.iter().zip(&truths).zip(&mut tallies).enumerate() {
            if let Some(ResponseValue::Scalar(v)) = atom.value {
                mean[i] += v / f64::from(n_sim());
            }
            tally.record(posterior_interval(atom.posterior.as_ref()), *truth);
        }
    }
    eprintln!(
        "info {name}: mean completion estimates {mean:?}; identified truth {:.4}; \
         t->y-backdoor-only plim {:.4}",
        fixtures::mediation_truth(),
        fixtures::mediation_backdoor_only_plim(kappa)
    );
    if !smoke() {
        close(&format!("{name} shared-design ate"), mean_ate, fixtures::mediation_truth(), 0.02);
    }
    for tally in &tallies {
        tally.assert();
    }
}

/// Mediator-outcome confounding through `z[t-1] -> w[t-1] -> y` that does not
/// confound `t -> y`: both completions identify the path product.
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_cpdag_mediation_envelope_nominal_90_coverage() {
    bayesian_cpdag_mediation_case("Bayesian TemporalCpdag mediation", fixtures::MED_KAPPA, 25_000);
}

/// Same class without mediator-outcome confounding (`kappa = 0`): isolates
/// interval calibration from the adjustment-set question.
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_cpdag_mediation_unconfounded_nominal_90_coverage() {
    bayesian_cpdag_mediation_case("Bayesian TemporalCpdag mediation (kappa=0)", 0.0, 26_000);
}

/// The mediation contrasts and their truths on the mediator-outcome-confounded
/// DGP (`kappa = 0.5`), in the order their records are labelled.
fn confounded_contrasts() -> [(&'static str, MediationContrast, f64); 3] {
    [
        ("total", MediationContrast::Total, fixtures::mediation_total_truth()),
        ("direct", MediationContrast::Direct, fixtures::mediation_direct_truth()),
        ("mediated", MediationContrast::Mediated, fixtures::mediation_truth()),
    ]
}

/// Bayesian `TemporalDag` mediation on the mediator-outcome-confounded DGP
/// (`kappa = 0.5`). Total, Direct and Mediated are three queries, each executed
/// on its own and each bound to its own record through the posterior interval
/// that query reports (the effect column); each 90% equal-tail interval is
/// scored against its path-product truth, with the reported 0.95 interval beside
/// it. The three executions of a replicate share one simulated series: each
/// tally scores one functional of that draw against its own truth and is judged
/// on its own marginal coverage, never combined into a joint claim.
#[doc = "antecedent-calibration-group 269 grid"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/explicit/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_mediation_confounded_nominal_90_coverage.v2_validation_none.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/explicit/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_mediation_confounded_nominal_90_coverage.v2_validation_none.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/explicit/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_mediation_confounded_nominal_90_coverage.v2_validation_none.mediated"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/explicit/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_mediation_confounded_nominal_90_coverage.v2_validation_none.mediated"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/explicit/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_mediation_confounded_nominal_90_coverage.v2_validation_none.total"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/explicit/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_mediation_confounded_nominal_90_coverage.v2_validation_none.total"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_dag_mediation_confounded_nominal_90_coverage() {
    let key = RecordKey {
        test: "bayesian_temporal_dag_mediation_confounded_nominal_90_coverage",
        dgp: MEDIATION_SERIES,
        interval: "posterior_quantile",
    };
    let contrasts = confounded_contrasts();
    let mut tallies: Vec<CoverageTally> = contrasts
        .iter()
        .map(|(label, _, _)| CoverageTally::for_record(key, LEVEL).labelled(*label))
        .collect();
    let mut reported: Vec<CoverageTally> = contrasts
        .iter()
        .map(|(label, _, _)| {
            CoverageTally::for_record(key, REPORTED_LEVEL).labelled(*label).unasserted()
        })
        .collect();
    let runs = map_replicates(n_sim(), |s| {
        contrasts.map(|(_, contrast, _)| {
            run_confounded_mediation_study(grid_n(N), contrast, bayes(), 0, 27_000 + s, s)
        })
    });
    for replicate in &runs {
        for (((_, _, truth), (study, result)), (tally, reported)) in
            contrasts.iter().zip(replicate).zip(tallies.iter_mut().zip(&mut reported))
        {
            bind_all(&mut [&mut *tally, &mut *reported], study, result);
            reported
                .record(posterior_interval_at(result.posterior.as_ref(), REPORTED_LEVEL), *truth);
            tally.record(posterior_interval_at(result.posterior.as_ref(), LEVEL), *truth);
        }
    }
    // Print every contrast's calibration line before failing on any of them.
    let failures: Vec<String> = tallies
        .iter()
        .filter_map(|tally| {
            std::panic::catch_unwind(|| tally.assert()).err().map(|e| {
                e.downcast_ref::<String>().cloned().unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    reported.iter().for_each(CoverageTally::emit);
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

fn single_atom_mediation_dbn_posterior() -> GraphPosterior {
    const VARIABLES: usize = 5;
    let contemporaneous = set_edge(set_edge(0, VARIABLES, 1, 2, true), VARIABLES, 3, 4, true);
    // Lag-1 edges `t@-1 -> m` (0->1), `t@-1 -> y` (0->2), `z@-1 -> m` (3->1) and
    // `w@-1 -> y` (4->2). The DBN lag mask is decoded with the raw
    // `from * VARIABLES + to` bit index (`has_lag_edge` / the lag-1 block), not
    // the compact `set_edge` contemporaneous edge index, so the bits are exactly
    // the `lagged_marginals` indices `[1, 2, 16, 22]`.
    let lagged_edges = [1usize, 2, 16, 22];
    let mut lagged = 0u64;
    for edge in lagged_edges {
        lagged |= 1u64 << edge;
    }
    let mut lagged_marginals = vec![0.0; VARIABLES * VARIABLES];
    for edge in lagged_edges {
        lagged_marginals[edge] = 1.0;
    }
    GraphPosterior::from_atoms(
        VARIABLES,
        vec![1.0],
        vec![contemporaneous],
        vec![0.0; VARIABLES * VARIABLES],
        vec![0.0; VARIABLES * VARIABLES],
        SamplingSummary {
            ess: 1.0,
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("gp_temporal_mediation"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, lagged_marginals)
    .unwrap()
    .with_lag_masks(vec![lagged])
    .unwrap()
    .with_algorithm("known_truth_temporal_mediation_dag_atom")
}

/// One replicate of the single-atom `TemporalDag` mediation posterior for
/// `contrast`, on the series drawn for `rep` (shared by the contrasts).
fn run_single_atom_mediation(
    contrast: MediationContrast,
    inference: InferenceMode,
    boot: u32,
    rep: u64,
    seed: u64,
) -> (Study, StudyResult) {
    let query = CausalQuery::Mediation(
        MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            contrast,
        )
        .with_horizons(vec![1])
        .unwrap(),
    );
    let study = Study::series(mediation_series(grid_n(N), fixtures::MED_KAPPA, 28_000 + rep))
        .graph_posterior(single_atom_mediation_dbn_posterior())
        .query(query)
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(boot)
        .build()
        .expect("one-atom temporal mediation posterior builds");
    let result = study
        .run(&ExecutionContext::for_tests(seed))
        .expect("one-atom temporal mediation posterior runs");
    (study, result)
}

/// Single-atom `TemporalDag` posterior calibration for the Total, Direct and
/// Mediated contrasts, each its own query and its own record. The DGP graph and
/// posterior atom are the same fixed graph, so each interval targets its
/// contrast's path-product truth without graph or identified-set spread. The
/// three executions of a replicate share one simulated series (one functional of
/// a draw per tally, each judged on its own marginal coverage).
#[doc = "antecedent-calibration-group 270 grid"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.mediated"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.mediated"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l90.bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.total"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.total"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage() {
    let key = RecordKey {
        test: "bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage",
        dgp: "mediation_series_single_atom_graph_posterior",
        interval: "posterior_quantile",
    };
    let contrasts = confounded_contrasts();
    let mut tallies: Vec<CoverageTally> = contrasts
        .iter()
        .map(|(label, _, _)| CoverageTally::for_record(key, LEVEL).labelled(*label))
        .collect();
    let mut reported: Vec<CoverageTally> = contrasts
        .iter()
        .map(|(label, _, _)| {
            CoverageTally::for_record(key, REPORTED_LEVEL).labelled(*label).unasserted()
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 0x19_4753_0000_u64 + rep * 7_919;
        contrasts.map(|(_, contrast, _)| run_single_atom_mediation(contrast, bayes(), 0, rep, seed))
    });
    for replicate in &runs {
        for (((_, _, truth), (study, result)), (tally, reported)) in
            contrasts.iter().zip(replicate).zip(tallies.iter_mut().zip(&mut reported))
        {
            let post = result.posterior.as_ref();
            // The single-atom graph-posterior mediation posterior is envelope-aggregated
            // over the effect (the query's contrast), so the draws are the effect column.
            assert!(post.is_some_and(|p| p.effect_column().is_some()), "mediation effect column");
            bind_all(&mut [&mut *tally, &mut *reported], study, result);
            tally.record(posterior_interval_at(post, LEVEL), *truth);
            reported.record(posterior_interval_at(post, REPORTED_LEVEL), *truth);
        }
    }
    for tally in &tallies {
        tally.assert();
    }
    reported.iter().for_each(CoverageTally::emit);
}

/// Frequentist twin of
/// [`bayesian_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage`].
/// The same single-atom `TemporalDag` mediation posterior and `mediation_series`
/// DGP, but under `InferenceMode::Frequentist` with a circular-block bootstrap.
/// The one identified atom carries the mediated (natural indirect) effect, which
/// mixes to a scalar `estimate.ate` with a shared `circular_block_se` interval
/// (`estimate.se_bootstrap`), as `manufacturing_temporal.rs::
/// manufacturing_dbn_posterior_frequentist_mediation_envelope` pins for this
/// construction (estimator `temporal.mediation`, finite/positive bootstrap SE).
/// The mediated-path truth is `MED_ALPHA·MED_DELTA = 0.6·0.5 = 0.30`
/// (`fixtures::mediation_truth`), the path product `t[t-1] -> m -> y`, invariant
/// to `kappa` because the mediation adjustment set blocks the `w` confounding
/// path.
#[doc = "antecedent-calibration-group 273 grid"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Frequentist/none direct.all_observed cov.temporal_mediation_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Frequentist/none mediated.all_observed cov.temporal_mediation_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalDag/graph_posterior/Frequentist/none total.all_observed cov.temporal_mediation_effect.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.total"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn frequentist_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage()
{
    const TEST: &str = "frequentist_temporal_dag_graph_posterior_temporal_mediation_effect_single_atom_nominal_coverage";
    // Bootstrap replicates for the shared circular block. The manufacturing
    // envelope for this construction records replicates_ok in 20..=40 at 40.
    const BOOT_MED: u32 = 40;
    // Each contrast is its own query and its own record; the Mediated record keeps
    // the unlabelled id it always had. The three executions of a replicate share
    // one simulated series and one run seed, so they share the circular-block
    // replicate; each tally scores one functional of that draw against its own
    // truth and is judged on its own marginal coverage.
    let key = RecordKey { test: TEST, dgp: MEDIATION_SERIES, interval: "circular_block_se" };
    let contrasts = confounded_contrasts();
    let mut tallies: Vec<CoverageTally> = contrasts
        .iter()
        .map(|(label, _, _)| {
            let tally = CoverageTally::for_record(key, REPORTED_LEVEL);
            if *label == "mediated" { tally } else { tally.labelled(*label) }
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 0x19_4763_0000_u64 + rep * 7_919;
        contrasts.map(|(_, contrast, _)| {
            run_single_atom_mediation(contrast, InferenceMode::Frequentist, BOOT_MED, rep, seed)
        })
    });
    for (rep, replicate) in runs.iter().enumerate() {
        for (((_, _, truth), (study, result)), tally) in
            contrasts.iter().zip(replicate).zip(&mut tallies)
        {
            if rep == 0 {
                assert_eq!(
                    result.logical_plan.estimator.as_deref(),
                    Some("temporal.mediation"),
                    "single-atom TemporalDag graph-posterior mediation uses the temporal.mediation \
                     estimator"
                );
                assert!(
                    freq_interval_at(result, REPORTED_LEVEL).is_some(),
                    "the frequentist graph-posterior mediation must publish a circular-block SE \
                     interval; if it withholds the interval this coordinate is blocked"
                );
            }
            bind_all(&mut [&mut *tally], study, result);
            match freq_interval_at(result, REPORTED_LEVEL) {
                Some(interval) => tally.record(Some(interval), *truth),
                None => tally.skip(),
            }
        }
    }
    for tally in &tallies {
        tally.assert();
    }
}

// ---------------------------------------------------------------------------
// Fixture truths that depend on enumeration order (pinned below)
// ---------------------------------------------------------------------------

fn pag_identified_truth() -> f64 {
    fixtures::pag_completion_truths().into_iter().flatten().next().expect("identified")
}

// ---------------------------------------------------------------------------
// Non-ignored fixture sanity
// ---------------------------------------------------------------------------

const SANITY_N: usize = 20_000;

fn close(label: &str, got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{label}: got {got}, want {want} ± {tol}");
}

fn atom_values(result: &StudyResult) -> Vec<Option<f64>> {
    result
        .structural_response
        .as_ref()
        .expect("structural atoms")
        .atoms
        .iter()
        .map(|atom| match atom.value {
            Some(ResponseValue::Scalar(v)) => Some(v),
            _ => None,
        })
        .collect()
}

#[test]
fn heterogeneous_dbn_fixture_has_disagreeing_atoms_and_unidentified_mass() {
    for rho in [0.0, 0.5] {
        let data = confounded_series(SANITY_N, B2, rho, 1);
        let [ta, tb] = fixtures::dbn_pulse_atom_truths(rho);
        let a = run_freq_dbn(data.clone(), pulse_query(), fixtures::dbn_atom_a_only(), 0, 41);
        let b = run_freq_dbn(data.clone(), pulse_query(), fixtures::dbn_atom_b_only(), 0, 41);
        close("DBN atom A Pulse plim", a.estimate().as_effect().unwrap().ate, ta, 0.03);
        close("DBN atom B Pulse plim", b.estimate().as_effect().unwrap().ate, tb, 0.03);
        assert!(tb - ta > 0.4, "DBN atoms must disagree materially");
        let mix = run_freq_dbn(data.clone(), pulse_query(), heterogeneous_dbn(), 0, 41);
        close(
            "DBN mixture = frozen-weight mean of atom fits",
            mix.estimate().as_effect().unwrap().ate,
            (DBN_WEIGHTS[0] * a.estimate().as_effect().unwrap().ate
                + DBN_WEIGHTS[1] * b.estimate().as_effect().unwrap().ate)
                / DBN_IDENTIFIED_MASS,
            1e-10,
        );
        let [ma, mb] = fixtures::dbn_multistep_atom_truths(rho);
        let a = run_freq_dbn(data.clone(), multi_sustained(), fixtures::dbn_atom_a_only(), 0, 41);
        let b = run_freq_dbn(data, multi_sustained(), fixtures::dbn_atom_b_only(), 0, 41);
        close("DBN atom A multi-step plim", a.estimate().as_effect().unwrap().ate, ma, 0.04);
        close("DBN atom B multi-step plim", b.estimate().as_effect().unwrap().ate, mb, 0.04);
        assert!(mb - ma > 0.3, "DBN multi-step atoms must disagree materially");
    }
}

/// The Frequentist DBN path exposes its mass split on the
/// `estimate.dbn_posterior.frequentist` diagnostic and as `GraphDependent`
/// status; the Bayesian path on `posterior.unidentified_mass`. Both must equal
/// the fixture's known unidentified weight.
#[test]
fn dbn_mixture_functional_retains_unidentified_mass() {
    let data = confounded_series(grid_n(N), B2, 0.0, 3);
    let freq = run_freq_dbn(data.clone(), pulse_query(), heterogeneous_dbn(), 8, 41);
    assert_eq!(freq.identification.status, IdentificationStatus::GraphDependent);
    let code = "estimate.dbn_posterior.frequentist";
    let unidentified = diagnostic_field(&freq, code, "unidentified_mass").expect("mass field");
    let identified = diagnostic_field(&freq, code, "identified_mass").expect("mass field");
    close("Frequentist unidentified mass", unidentified, DBN_UNIDENTIFIED_MASS, 1e-12);
    close("Frequentist identified mass", identified, DBN_IDENTIFIED_MASS, 1e-12);
    let bayes = run_dbn(data, pulse_query(), heterogeneous_dbn(), bayes(), 0, 41);
    let post = bayes.posterior.as_ref().expect("DBN BMA posterior");
    close("Bayesian unidentified mass", post.unidentified_mass, DBN_UNIDENTIFIED_MASS, 1e-12);
}

/// The shared circular-block SE on frozen weights must carry the cross-atom
/// covariance. With every atom refit on the same resample, the mixture SE lies
/// strictly between the independent-atom combination `sqrt(Σ (w̄_g se_g)²)`
/// (what bootstrapping atoms separately would give) and the comonotone bound
/// `Σ w̄_g se_g` (Cauchy–Schwarz: a frozen-weight mean can never exceed its
/// largest atom SE, so "exceeds each atom's own SE" is read as exceeding each
/// atom's weighted within-atom contribution and their independent combination).
///
/// The DBN atoms' estimates are only mildly correlated on this fixture
/// (sampling correlation ≈ 0.17 between the adjusted and unadjusted slopes), so
/// the shared SE sits a few percent above the independent combination. The
/// 1.1× margin the CPDAG pin uses was only reachable while the raw-row resample
/// inflated every mixture SE; the strict inequality is what the
/// positive cross-atom covariance implies.
#[test]
fn heterogeneous_dbn_shared_block_se_carries_cross_atom_covariance() {
    let data = confounded_series(grid_n(N), B2, 0.0, 5);
    let boot = 99;
    let mix = run_freq_dbn(data.clone(), pulse_query(), heterogeneous_dbn(), boot, 41);
    let a = run_freq_dbn(data.clone(), pulse_query(), fixtures::dbn_atom_a_only(), boot, 41);
    let b = run_freq_dbn(data, pulse_query(), fixtures::dbn_atom_b_only(), boot, 41);
    let se = mix.estimate().as_effect().unwrap().se_bootstrap().expect("shared-block SE");
    let se_a = a.estimate().as_effect().unwrap().se_bootstrap().expect("atom A SE");
    let se_b = b.estimate().as_effect().unwrap().se_bootstrap().expect("atom B SE");
    let (wa, wb) = (DBN_WEIGHTS[0] / DBN_IDENTIFIED_MASS, DBN_WEIGHTS[1] / DBN_IDENTIFIED_MASS);
    let independent = ((wa * se_a).powi(2) + (wb * se_b).powi(2)).sqrt();
    eprintln!("DBN shared SE {se:.5}; atoms {se_a:.5}, {se_b:.5}; independent {independent:.5}");
    assert!(se > wa * se_a && se > wb * se_b);
    assert!(se > independent, "shared SE {se} must exceed independent {independent}");
    assert!(se <= wa * se_a + wb * se_b + 1e-12, "Cauchy–Schwarz bound violated");
}

#[test]
fn heterogeneous_cpdag_fixture_has_disagreeing_completions() {
    for rho in [0.0, 0.5] {
        let data = confounded_series(SANITY_N, 0.0, rho, 7);
        let result = run_freq_class(
            data,
            confounded_cpdag(),
            CausalQuery::TemporalEffect(pulse_query()),
            0,
            41,
        );
        let values = atom_values(&result);
        let truths = fixtures::cpdag_completion_truths(rho);
        assert_eq!(values.len(), 2, "two completions");
        for (value, truth) in values.iter().zip(truths) {
            close("CPDAG completion plim", value.expect("identified"), truth, 0.03);
        }
        assert!(truths[0] - truths[1] > 0.4);
        let structural = result.structural_response.as_ref().unwrap();
        assert_eq!(structural.unidentified_mass, 0.0);
        close(
            "CPDAG mixture",
            result.estimate().as_effect().unwrap().ate,
            f64::midpoint(values[0].unwrap(), values[1].unwrap()),
            1e-10,
        );
    }
}

#[test]
fn heterogeneous_cpdag_shared_block_se_carries_cross_atom_covariance() {
    let data = confounded_series(grid_n(N), 0.0, 0.0, 9);
    let boot = 99;
    let query = CausalQuery::TemporalEffect(pulse_query());
    let mix = run_freq_class(data.clone(), confounded_cpdag(), query.clone(), boot, 41);
    let a = run_freq_class(
        data.clone(),
        fixtures::confounded_cpdag_oriented(false),
        query.clone(),
        boot,
        41,
    );
    let b = run_freq_class(data, fixtures::confounded_cpdag_oriented(true), query, boot, 41);
    let values = atom_values(&mix);
    close(
        "oriented t->z matches completion 0",
        a.estimate().as_effect().unwrap().ate,
        values[0].unwrap(),
        1e-10,
    );
    close(
        "oriented z->t matches completion 1",
        b.estimate().as_effect().unwrap().ate,
        values[1].unwrap(),
        1e-10,
    );
    let se = mix.estimate().as_effect().unwrap().se_bootstrap().expect("shared-block SE");
    let se_a = a.estimate().as_effect().unwrap().se_bootstrap().expect("completion 0 SE");
    let se_b = b.estimate().as_effect().unwrap().se_bootstrap().expect("completion 1 SE");
    let independent = ((0.5 * se_a).powi(2) + (0.5 * se_b).powi(2)).sqrt();
    eprintln!("CPDAG shared SE {se:.5}; atoms {se_a:.5}, {se_b:.5}; independent {independent:.5}");
    assert!(se > 0.5 * se_a && se > 0.5 * se_b);
    assert!(se > 1.1 * independent, "shared SE {se} must exceed independent {independent}");
    assert!(se <= 0.5 * se_a + 0.5 * se_b + 1e-12, "Cauchy–Schwarz bound violated");
}

/// `circle_pag`: two completions from one circle mark, one identified through
/// MAG adjustment and one not amenable. Pins enumeration order, the identified
/// atom's plim, and the retained unidentified mass. Disagreeing identified PAG
/// completions are covered by `fixtures::chain_pag` in
/// `temporal_class_calibration.rs`.
#[test]
fn circle_pag_fixture_identifies_one_completion_and_retains_mass() {
    let data = pag_series(SANITY_N, 11);
    let result =
        run_freq_class(data, circle_pag(), CausalQuery::TemporalEffect(pulse_query()), 0, 41);
    let values = atom_values(&result);
    let truths = fixtures::pag_completion_truths();
    assert_eq!(values.len(), truths.len(), "two PAG completions");
    for (value, truth) in values.iter().zip(&truths) {
        match truth {
            Some(truth) => close("PAG completion plim", value.expect("identified"), *truth, 0.03),
            None => assert!(value.is_none(), "completion must stay unidentified"),
        }
    }
    let structural = result.structural_response.as_ref().unwrap();
    assert_eq!(structural.unidentified_mass, PAG_UNIDENTIFIED_MASS);
    assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
}

/// Two completions whose mediated effects necessarily agree (see
/// `fixtures::mediation_cpdag_two`); each keeps its own composed posterior.
/// With or without mediator-outcome confounding the estimate is the path
/// product: the mediation adjustment set blocks `m <- z[t-1] -> w[t-1] -> y`.
#[test]
fn mediation_cpdag_fixture_has_two_completions_with_own_posteriors() {
    for kappa in [0.0, fixtures::MED_KAPPA] {
        let data = mediation_series(SANITY_N, kappa, 13);
        let result =
            run_bayes(data, mediation_cpdag_two(), mediated_query(), None, RefuteSuite::None, 41);
        // The two completions share the same mediation design (per this fixture's own
        // docstring), so the class collapses to one canonical shared-design contrast
        // instead of the cross-design NaN sentinel; it must land at the same analytic
        // truth each completion's own posterior already does below.
        close(
            &format!("shared-design mediation ate (kappa={kappa})"),
            result.estimate().as_effect().unwrap().ate,
            fixtures::mediation_truth(),
            0.02,
        );
        let atoms = &result.structural_response.as_ref().expect("atoms").atoms;
        assert_eq!(atoms.len(), 2, "two completions");
        let values: Vec<f64> = atoms
            .iter()
            .map(|atom| {
                assert!(atom.posterior.is_some(), "each completion keeps its own posterior");
                match atom.value {
                    Some(ResponseValue::Scalar(v)) => v,
                    _ => panic!("completion must be identified"),
                }
            })
            .collect();
        close("completions agree", values[0], values[1], 0.01);
        close(
            &format!("mediation completion plim (kappa={kappa})"),
            values[0],
            fixtures::mediation_truth(),
            0.02,
        );
    }
}

/// Mediation `Study` on `fixtures::mediation_dag` at `kappa != 0`.
fn run_confounded_mediation(
    n: usize,
    contrast: MediationContrast,
    inference: InferenceMode,
    boot: u32,
    data_seed: u64,
    ctx_seed: u64,
) -> StudyResult {
    run_confounded_mediation_study(n, contrast, inference, boot, data_seed, ctx_seed).1
}

fn run_confounded_mediation_study(
    n: usize,
    contrast: MediationContrast,
    inference: InferenceMode,
    boot: u32,
    data_seed: u64,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(mediation_series(n, fixtures::MED_KAPPA, data_seed))
        .graph(fixtures::mediation_dag())
        .query(CausalQuery::Mediation(
            MediationQuery::binary(
                VariableId::from_raw(0),
                VariableId::from_raw(2),
                [VariableId::from_raw(1)],
                contrast,
            )
            .with_horizons(vec![1])
            .unwrap(),
        ))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(boot)
        .build()
        .unwrap();
    run_study(study, ctx_seed)
}

/// With the mediator-outcome confounder `w[t-1]` present (`kappa =
/// 0.5`), a plain `TemporalDag` recovers Total, Direct and Mediated in both
/// inference modes, for every requested contrast, and reports the adjustment
/// set it used. Adjusting only the `t -> y` back-door set (empty) gave
/// Mediated ≈ `mediation_backdoor_only_plim(0.5)` ≈ 0.519 against a truth of
/// 0.300.
#[test]
fn confounded_mediation_recovers_total_direct_mediated_in_both_modes() {
    let truths = [
        (MediationContrast::Total, fixtures::mediation_total_truth()),
        (MediationContrast::Direct, fixtures::mediation_direct_truth()),
        (MediationContrast::Mediated, fixtures::mediation_truth()),
    ];
    for inference in [InferenceMode::Frequentist, bayes()] {
        for (contrast, truth) in truths {
            let label = format!("{inference:?} {contrast:?}");
            let result = run_confounded_mediation(SANITY_N, contrast, inference.clone(), 0, 13, 41);
            close(&label, result.estimate().as_effect().unwrap().ate, truth, 0.02);
            let slice = &result.mediation_grid().expect("mediation grid").slices[0];
            let adjustment: Vec<(u32, i32)> =
                slice.adjustment.iter().map(|k| (k.variable.raw(), k.offset)).collect();
            assert_eq!(adjustment, vec![(3, -1), (4, -1)], "{label}: S(1) = {{z[t-1], w[t-1]}}");
            let point = &slice.estimate;
            close(&format!("{label} total"), point.total.unwrap(), truths[0].1, 0.02);
            close(&format!("{label} direct"), point.direct.unwrap(), truths[1].1, 0.02);
            close(&format!("{label} mediated"), point.mediated.unwrap(), truths[2].1, 0.02);
            assert!(
                result.identification.required_assumptions.entries.iter().any(|a| matches!(
                    &a.assumption,
                    antecedent_core::Assumption::Custom { id, description }
                        if id.as_ref() == "temporal_mediation.adjustment_sets"
                            && description.contains("S = {v3[t-1], v4[t-1]}")
                )),
                "{label}: the adjustment sets must be recorded as an assumption"
            );
        }
    }
    // Same fixture, the pre-fix plim: the gap the gate found.
    assert!(
        (fixtures::mediation_backdoor_only_plim(fixtures::MED_KAPPA) - fixtures::mediation_truth())
            .abs()
            > 0.2
    );
}

#[test]
fn two_lag_fixture_composes_both_lags() {
    let data = two_lag_series(SANITY_N, 17);
    let result =
        run_freq_class(data, two_lag_dag(), CausalQuery::TemporalEffect(multi_sustained()), 0, 41);
    close(
        "two-lag multi-step Sustained",
        result.estimate().as_effect().unwrap().ate,
        B1 + B2,
        0.03,
    );
}

#[test]
fn bayesian_full_pins_numeric_ppc_summary() {
    let result = run_bayes(
        noisy_xy(grid_n(N), 7),
        xy_dag(),
        CausalQuery::TemporalEffect(pulse_query()),
        None,
        RefuteSuite::Full,
        41,
    );
    assert!(
        result.predictive_checks.iter().any(|c| c.kind == PredictiveCheckKind::Prior),
        "full must run prior PPC"
    );
    let ppc = result
        .predictive_checks
        .iter()
        .find(|c| c.kind == PredictiveCheckKind::Posterior)
        .expect("full must run posterior PPC");
    assert!(result.posterior.as_ref().and_then(|p| p.prior_sensitivity.as_ref()).is_some());
    assert!(ppc.p_value.is_finite());
    assert!(ppc.predictive_mean.is_finite());
    assert!(ppc.predictive_sd.is_finite());
    assert!(ppc.n_sims >= 64, "PPC must run a numeric simulation, n_sims={}", ppc.n_sims);
    assert!(
        (ppc.predictive_mean - ppc.observed).abs() < 0.35,
        "numeric PPC predictive_mean={} observed={}",
        ppc.predictive_mean,
        ppc.observed
    );
    assert!(
        ppc.p_value > 0.01,
        "well-specified conjugate DGP must not reject posterior PPC (p={})",
        ppc.p_value
    );
}
