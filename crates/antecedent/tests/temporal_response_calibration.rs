//! Repeated-sampling calibration of supported temporal response intervals.
//!
//! Cells: `ResponseCurve` / `InterventionResponse` × `TemporalDag` (Frequentist and
//! Bayesian), the observation-adjusted pair path, a horizon-dependent adjustment-set
//! surface, a two-step `Sequence` overlay (complete data and observation-adjusted), and
//! the per-completion atoms of `TemporalCpdag` / `TemporalPag` identified sets. Every
//! Frequentist band is the response family's joint circular-block bootstrap of
//! lag-aligned tuples (block `max(span, ceil(sqrt(n)))`, lengthened to
//! `min(ceil(b_PW·n^{1/6}), n/3)` on persistent estimating scores; fixed-b, HC1 and
//! per-cell kernel-bias scaling); every bootstrap cell uses the same 199 replicates. Every DGP is linear-Gaussian, so the
//! truth of the reported functional is analytic. Frequentist surfaces are calibrated
//! against the population level `E[Y_h | do(A)]`; the Bayesian
//! `response.temporal.bayesian` bands are declared conditional on the observed
//! covariate average and are calibrated against that functional evaluated with the true
//! coefficients.
//!
//! Each grid cell's pointwise band is tallied separately; the simultaneous band
//! (`response.simultaneous_band.*`) is tallied once per surface as "covers every cell".
//! A simultaneous tally records the slack interval
//! `[max_j (lower_j − truth_j), min_j (upper_j − truth_j)]` against zero, so its
//! reported `mean_length` is the narrowest cell's slack width, not a band width.
//!
//! Residual noise is iid (`rho = 0`) and AR(1) with `rho = 0.5`, `n = 160`. AR(1)
//! residuals are inside the stated assumptions of the block-bootstrap Frequentist
//! bands and of the per-horizon long-run-tempered Bayesian posterior (both asserted;
//! the class-atom Bayesian bands are asserted on iid residuals only). Every other DGP
//! draws the treatment iid; one cell draws it AR(1) with `phi = 0.9` (the dose curve is
//! asserted). Each cell's replicate deviations also carry the kernel-bias factor of the
//! autoregression fitted to that cell's influence (`response.temporal.kernel_bias_factor`).
//! The shift response under that treatment is gated at n = 160 as well (it carries the
//! factor). Boundary records, measured and printed but not gated, cover AR(1) `rho = 0.9`
//! residuals on the dose × horizon curve at n = 100, 160, 400 and 1000 and the shift
//! response under the persistent treatment at n = 100, 400 and 1000; the runtime
//! discloses the boundary on every band (`response.temporal.block.persistence_boundary`)
//! and warns `response.temporal.block.short_series` when a cell's influence reads fewer
//! than 15 effective rows (the n = 100 shift response, asserted to warn on at least 90%
//! of replicates; the gated iid / AR(1) designs are asserted to warn on at most 5%).
//! With zero replicates
//! the Frequentist surface publishes no band (the analytic band would assume
//! independent lag-aligned rows, which no DGP here satisfies); the tests assert that.
//!
//! Ignored tests run via `assurance/measurement.sh`.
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

use antecedent::estimate::InnovationWhitenessGate;
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention, Lag,
    MechanismOverride, ObservationAssumption, ObservationSpec, ResponseFunctional, ResponseQuery,
    ResponseUncertainty, TemporalNodeKey, TemporalPolicy, TemporalResponseSpec, Value, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::{GraphPosterior, SamplingSummary};
use antecedent_graph::{TemporalCpdag, TemporalDag, TemporalPag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;
use common::calibration::{
    BASE_GRID_POINT, CoverageTally, GRID_POINTS, RecordKey, ar1_noise, gaussian, grid_n,
    grid_point, map_replicates, mix_seed, n_sim, smoke, stream_seed,
};
use common::calibration_bind::bind_all;

const N: usize = 160;
const BURN: usize = 10;
const LEVEL: f64 = 0.95;
const BOOT: u32 = 199;
const DRAWS: usize = 400;
const RHO_AR1: f64 = 0.5;
/// Lag-1 and lag-2 treatment effects of the dose × horizon DGP.
const BETA: [f64; 2] = [2.0, 1.5];

/// Interval method the runtime keys the Bayesian temporal pointwise band under:
/// the band is the quantile interval of the path's posterior draws.
const BAYESIAN_POINTWISE: &str = "posterior_quantile";

const SIM_LOWER: &str = "response.simultaneous_band.lower";
const SIM_UPPER: &str = "response.simultaneous_band.upper";

// ---------------------------------------------------------------------------
// Harness helpers
// ---------------------------------------------------------------------------

/// Assert every tally, printing all `calibration …` lines before failing.
fn assert_all(tallies: &[CoverageTally]) {
    assert_all_at(tallies, &vec![[None; GRID_POINTS]; tallies.len()]);
}

/// Gate each tally per sample-size grid point. `Some(m)` names that point a
/// boundary held to `m`; `None` gates it at nominal.
fn assert_all_at(tallies: &[CoverageTally], measured: &[[Option<f64>; GRID_POINTS]]) {
    assert_eq!(tallies.len(), measured.len(), "one measured grid per tally");
    let mut failures = Vec::new();
    for (tally, measured) in tallies.iter().zip(measured) {
        if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tally.assert_boundary_at(*measured)
        })) {
            failures.push(
                panic
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| "coverage assertion failed".to_owned()),
            );
        }
    }
    assert!(failures.is_empty(), "calibration failures:\n{}", failures.join("\n"));
}

/// This suite draws its uniforms from a `SplitMix64` chain rather than the LCG
/// the other calibration suites use. The finalizer is the harness's
/// [`common::calibration::mix_seed`], not a second copy of it, so the draws are
/// unchanged.
fn uniform(seed: u64) -> impl FnMut() -> f64 {
    let mut state = mix_seed(seed);
    move || {
        state = mix_seed(state);
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn gaussian_vec(n: usize, sd: f64, seed: u64) -> Vec<f64> {
    let mut draw = gaussian(mix_seed(seed));
    (0..n).map(|_| sd * draw()).collect()
}

fn lagged(values: &[f64], s: usize, lag: usize) -> f64 {
    s.checked_sub(lag).map_or(0.0, |i| values[i])
}

fn series(columns: &[(&str, &[f64])]) -> TimeSeriesData {
    let trimmed: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (*name, &values[BURN..])).collect();
    TimeSeriesData::from_f64_columns(trimmed, 1).unwrap()
}

fn dag(edges: &[(u32, u32, u32, u32)]) -> TemporalDag {
    let mut graph = TemporalDag::empty();
    for &(from, from_lag, to, to_lag) in edges {
        let src =
            ensure_lagged(&mut graph, VariableId::from_raw(from), Lag::from_raw(from_lag)).unwrap();
        let dst =
            ensure_lagged(&mut graph, VariableId::from_raw(to), Lag::from_raw(to_lag)).unwrap();
        graph.insert_directed(src, dst).unwrap();
    }
    graph
}

fn temporal(horizons: &[u32]) -> TemporalResponseSpec {
    TemporalResponseSpec::new(horizons.to_vec(), TemporalPolicy::pulse(-1), None).unwrap()
}

fn curve_query(doses: &[f64], horizons: &[u32]) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from(doses.to_vec())),
        ),
    })
    .with_temporal(temporal(horizons))
}

fn intervention_query(intervention: Intervention, horizons: &[u32]) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([intervention]),
    })
    .with_temporal(temporal(horizons))
}

fn run(
    data: TimeSeriesData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    inference: InferenceMode,
    replicates: u32,
    seed: u64,
) -> StudyResult {
    run_study(data, graph, query, inference, replicates, seed).1
}

/// [`run`], keeping the study (to bind coverage records).
fn run_study(
    data: TimeSeriesData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    inference: InferenceMode,
    replicates: u32,
    seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap();
    let result = study.run(&ExecutionContext::for_tests(seed)).unwrap();
    (study, result)
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(8.0))
}

/// The conjugate posterior with the white-innovation premise the untempered curve reads.
fn white_bayes() -> InferenceMode {
    InferenceMode::Bayesian(
        BayesianConfig::conjugate()
            .n_draws(DRAWS)
            .prior_scale(8.0)
            .white_innovation(InnovationWhitenessGate { max_lag: 6, level: 1e-6 }),
    )
}

fn diagnostic<'a>(response: &'a antecedent_core::CausalResponse, id: &str) -> Option<&'a [f64]> {
    response.support.diagnostics.iter().find(|d| d.id.as_ref() == id).map(|d| d.values.as_ref())
}

fn pointwise(response: &antecedent_core::CausalResponse) -> Option<(Vec<f64>, Vec<f64>)> {
    match &response.uncertainty {
        ResponseUncertainty::PointwiseBand { lower, upper, level, .. } if *level == LEVEL => {
            Some((lower.to_vec(), upper.to_vec()))
        }
        _ => None,
    }
}

/// Per-cell pointwise tallies plus one simultaneous tally for a response surface.
struct SurfaceTallies {
    cells: Vec<CoverageTally>,
    simultaneous: CoverageTally,
}

impl SurfaceTallies {
    /// Tallies that emit no coverage record.
    fn new(name: &str, labels: &[String]) -> Self {
        Self {
            cells: labels
                .iter()
                .map(|label| CoverageTally::new(format!("{name} pointwise[{label}]"), LEVEL))
                .collect(),
            simultaneous: CoverageTally::new(format!("{name} simultaneous[slack]"), LEVEL),
        }
    }

    /// Tallies backing the records of `test` on `dgp`: one per cell's pointwise band
    /// (reported as `pointwise`), labelled by the cell, and one for the simultaneous
    /// band. `surface` prefixes the labels when one test scores two surfaces.
    fn for_record(
        test: &'static str,
        dgp: &'static str,
        pointwise: &'static str,
        surface: Option<&str>,
        labels: &[String],
    ) -> Self {
        let label = |cell: &str| surface.map_or_else(|| cell.to_owned(), |s| format!("{s} {cell}"));
        let cell_key = RecordKey { test, dgp, interval: pointwise };
        let band_key = RecordKey { test, dgp, interval: "simultaneous_band" };
        Self {
            cells: labels
                .iter()
                .map(|cell| CoverageTally::for_record(cell_key, LEVEL).labelled(label(cell)))
                .collect(),
            simultaneous: CoverageTally::for_record(band_key, LEVEL)
                .labelled(label("simultaneous")),
        }
    }

    /// Bind `result` (run from `study`) to every record tally, then score it.
    fn record_bound(&mut self, study: &Study, result: &StudyResult, truth: &[f64]) {
        let mut tallies: Vec<&mut CoverageTally> =
            self.cells.iter_mut().chain(std::iter::once(&mut self.simultaneous)).collect();
        bind_all(&mut tallies, study, result);
        self.record(result.response().expect("response"), truth);
    }

    fn record(&mut self, response: &antecedent_core::CausalResponse, truth: &[f64]) {
        let band = pointwise(response);
        for (cell, tally) in self.cells.iter_mut().enumerate() {
            tally.record(band.as_ref().map(|(lo, hi)| (lo[cell], hi[cell])), truth[cell]);
        }
        self.simultaneous.record(simultaneous_slack(response, truth), 0.0);
    }

    fn all(&self) -> Vec<CoverageTally> {
        let mut out = self.cells.clone();
        out.push(self.simultaneous.clone());
        out
    }
}

/// `[max_j (lower_j − truth_j), min_j (upper_j − truth_j)]`: contains 0 iff the
/// simultaneous band covers every cell.
fn simultaneous_slack(
    response: &antecedent_core::CausalResponse,
    truth: &[f64],
) -> Option<(f64, f64)> {
    let lower = diagnostic(response, SIM_LOWER)?;
    let upper = diagnostic(response, SIM_UPPER)?;
    if lower.len() != truth.len() || upper.len() != truth.len() {
        return None;
    }
    let lo = lower.iter().zip(truth).map(|(l, t)| l - t).fold(f64::NEG_INFINITY, f64::max);
    let hi = upper.iter().zip(truth).map(|(u, t)| u - t).fold(f64::INFINITY, f64::min);
    Some((lo, hi))
}

// ---------------------------------------------------------------------------
// DGPs
// ---------------------------------------------------------------------------

/// Dose × horizon DGP: `T_s ~ N(0, 0.8²)` iid, `Y_s = 1 + 2 T_{s-1} + 1.5 T_{s-2} + e_s`,
/// `e` AR(1) with marginal SD 0.5. Truth: `E[Y_h | do(T_{-1} = a)] = 1 + BETA[h-1]·a`.
fn dose_horizon_series(rho: f64, seed: u64) -> TimeSeriesData {
    dose_horizon_series_n(grid_n(N), rho, seed)
}

/// [`dose_horizon_series`] with `rows` retained rows.
fn dose_horizon_series_n(rows: usize, rho: f64, seed: u64) -> TimeSeriesData {
    let n = rows + BURN;
    let t = gaussian_vec(n, 0.8, seed);
    let e = ar1_noise(n, rho, 0.5, mix_seed(stream_seed(seed, 0xE)));
    let y: Vec<f64> = (0..n)
        .map(|s| 1.0 + BETA[0] * lagged(&t, s, 1) + BETA[1] * lagged(&t, s, 2) + e[s])
        .collect();
    series(&[("t", &t), ("y", &y)])
}

fn dose_horizon_dag() -> TemporalDag {
    dag(&[(0, 1, 1, 0), (0, 2, 1, 0)])
}

/// Horizon-dependent confounding: `Z_s ~ N(0,1)`, `A_s = Z_s + U_s`,
/// `Y_s = 1 + 2 A_{s-1} + A_{s-2} + 5 Z_{s-1} + e_s`. `I(1) = {Z@-1}`, `I(2) = {}`;
/// truth `1 + 2a` at h=1 and `1 + a` at h=2.
fn horizon_dependent_series(rho: f64, seed: u64) -> TimeSeriesData {
    let n = grid_n(N) + BURN;
    let z = gaussian_vec(n, 1.0, seed);
    let u = gaussian_vec(n, 1.0, mix_seed(stream_seed(seed, 0xA)));
    let a: Vec<f64> = z.iter().zip(&u).map(|(z, u)| z + u).collect();
    let e = ar1_noise(n, rho, 0.5, mix_seed(stream_seed(seed, 0xE)));
    let y: Vec<f64> = (0..n)
        .map(|s| 1.0 + 2.0 * lagged(&a, s, 1) + lagged(&a, s, 2) + 5.0 * lagged(&z, s, 1) + e[s])
        .collect();
    series(&[("t", &a), ("y", &y), ("z", &z)])
}

fn horizon_dependent_dag() -> TemporalDag {
    dag(&[(2, 0, 0, 0), (2, 1, 1, 0), (0, 1, 1, 0), (0, 2, 1, 0)])
}

/// Selected-outcome pair: `T ~ N(0, 0.8²)`, latent `Y_s = 1 + 2 T_{s-1} + e_s`,
/// `P(R_s = 1) = logistic(0.4 + 0.8 T_{s-1})`; unselected outcomes are recorded as 0.
/// The declared `OutcomeIndependentGiven([T])` holds by construction. Truth `1 + 2a`.
fn selected_series(rho: f64, seed: u64) -> TimeSeriesData {
    let n = grid_n(N) + BURN;
    let t = gaussian_vec(n, 0.8, seed);
    let e = ar1_noise(n, rho, 0.5, mix_seed(stream_seed(seed, 0xE)));
    let mut coin = uniform(stream_seed(seed, 0x5E1));
    let mut y = vec![0.0; n];
    let mut r = vec![0.0; n];
    for s in 0..n {
        let latent = 1.0 + 2.0 * lagged(&t, s, 1) + e[s];
        let p = 1.0 / (1.0 + (-(0.4 + 0.8 * lagged(&t, s, 1))).exp());
        if coin() < p {
            r[s] = 1.0;
            y[s] = latent;
        }
    }
    series(&[("t", &t), ("y", &y), ("r", &r)])
}

/// Class DGP: `R ~ N(0,1)`, `Z = 0.5 R + V`, `T = 0.5 R + 0.6 Z + U`,
/// `Y_s = 1 + 2 T_{s-1} + 1.5 Z_{s-1} + e_s`. `with_r = false` drops `R` (CPDAG
/// fixture, where `T = 0.6 Z + U` has no `R` term).
fn class_series(rho: f64, seed: u64, with_r: bool) -> TimeSeriesData {
    let n = grid_n(N) + BURN;
    let r =
        if with_r { gaussian_vec(n, 1.0, mix_seed(stream_seed(seed, 0x77))) } else { vec![0.0; n] };
    let v = gaussian_vec(n, 1.0, seed);
    let u = gaussian_vec(n, 1.0, mix_seed(stream_seed(seed, 0xA)));
    let z: Vec<f64> = r.iter().zip(&v).map(|(r, v)| 0.5 * r + v).collect();
    let t: Vec<f64> = (0..n).map(|s| 0.5 * r[s] + 0.6 * z[s] + u[s]).collect();
    let e = ar1_noise(n, rho, 0.5, mix_seed(stream_seed(seed, 0xE)));
    let y: Vec<f64> =
        (0..n).map(|s| 1.0 + 2.0 * lagged(&t, s, 1) + 1.5 * lagged(&z, s, 1) + e[s]).collect();
    if with_r {
        series(&[("t", &t), ("y", &y), ("z", &z), ("r", &r)])
    } else {
        series(&[("t", &t), ("y", &y), ("z", &z)])
    }
}

fn class_cpdag() -> TemporalCpdag {
    let mut g = TemporalCpdag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_undirected(z1, t1).unwrap();
    g
}

fn class_pag() -> TemporalPag {
    let mut g = TemporalPag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    let r1 = g.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    g.insert_directed(r1, z1).unwrap();
    g.insert_directed(r1, t1).unwrap();
    g.insert_circle_circle_with_middle(z1, t1, antecedent_graph::MiddleMark::Empty).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g
}

fn noise_label(rho: f64) -> String {
    if rho == 0.0 { "iid".to_owned() } else { format!("AR(1) rho={rho}") }
}

fn cell_labels(doses: &[f64], horizons: &[u32]) -> Vec<String> {
    doses.iter().flat_map(|d| horizons.iter().map(move |h| format!("a={d},h={h}"))).collect()
}

// ---------------------------------------------------------------------------
// Frequentist TemporalDag ResponseCurve / InterventionResponse
// ---------------------------------------------------------------------------

const DOSES: [f64; 3] = [-1.0, 0.0, 1.0];
const HORIZONS: [u32; 2] = [1, 2];

fn curve_truth() -> Vec<f64> {
    DOSES.iter().flat_map(|&a| BETA.iter().map(move |b| 1.0 + b * a)).collect()
}

const PERSISTENCE_BOUNDARY: &str = "response.temporal.block.persistence_boundary";
const SHORT_SERIES: &str = "response.temporal.block.short_series";

/// Whether a response carries the runtime's persistence-boundary disclosure.
fn discloses_persistence_boundary(response: &antecedent_core::CausalResponse) -> bool {
    response.support.warnings.iter().any(|w| w.code.as_ref() == PERSISTENCE_BOUNDARY)
}

/// Whether a response carries the response family's short-series warning.
fn warns_short_series(response: &antecedent_core::CausalResponse) -> bool {
    response.support.warnings.iter().any(|w| w.code.as_ref() == SHORT_SERIES)
}

/// How many replicates carried the persistence-boundary disclosure and the
/// short-series warning.
#[derive(Clone, Debug, Default)]
struct Disclosures {
    boundary: u32,
    short_series: u32,
    /// Smallest per-cell effective-rows reading of each replicate's band.
    min_rows: Vec<f64>,
}

impl Disclosures {
    fn record(&mut self, response: &antecedent_core::CausalResponse) {
        self.boundary += u32::from(discloses_persistence_boundary(response));
        self.short_series += u32::from(warns_short_series(response));
        if let Some(rows) = diagnostic(response, "response.temporal.effective_rows") {
            self.min_rows.push(rows.iter().copied().fold(f64::INFINITY, f64::min));
        }
    }

    /// `[10%, 50%, 90%]` quantiles of the smallest effective-rows reading.
    fn rows_quantiles(&self) -> [f64; 3] {
        let mut sorted = self.min_rows.clone();
        sorted.sort_by(f64::total_cmp);
        let at = |q: f64| {
            let index = ((sorted.len() as f64 * q) as usize).min(sorted.len().saturating_sub(1));
            sorted.get(index).copied().unwrap_or(f64::NAN)
        };
        [at(0.1), at(0.5), at(0.9)]
    }
}

/// Boundary record: a design outside the gated dependence scope. Coverage is measured
/// and recorded as a named boundary, not gated; the runtime must carry the
/// persistence-boundary disclosure on every replicate's band.
fn boundary(tallies: &[CoverageTally], disclosed: &Disclosures) {
    for tally in tallies {
        tally.emit_named_boundary();
    }
    let (lo, hi) = common::calibration::coverage_band(n_sim(), LEVEL);
    eprintln!(
        "calibration-boundary disclosures: nominal band=[{lo:.3}, {hi:.3}] (not gated; \
         disclosed on {}/{}; short-series warned on {}/{}; min effective rows q10/q50/q90 {:?})",
        disclosed.boundary,
        n_sim(),
        disclosed.short_series,
        n_sim(),
        disclosed.rows_quantiles()
    );
    // The disclosure and warning rates are properties of the sample size a
    // design names (the base grid point); at the other points they are reported.
    if disclosure_rates_gated() {
        assert_eq!(disclosed.boundary, n_sim(), "every boundary band must carry the disclosure");
    }
}

/// Whether this run holds a design's disclosure / short-series warning rates to
/// the design's claim: only at the base sample-size grid point, and never in a
/// wiring smoke run.
fn disclosure_rates_gated() -> bool {
    grid_point() == BASE_GRID_POINT && !smoke()
}

/// Gated design whose short-series warning must stay quiet: at most `quiet_frac` of the
/// replicates may warn (the warning is the family's short-series boundary, not a
/// property of a nominally covering cell).
fn assert_quiet(disclosed: &Disclosures, quiet_frac: f64) {
    eprintln!(
        "calibration short-series warnings {}/{} (cap {quiet_frac}; min effective rows \
         q10/q50/q90 {:?})",
        disclosed.short_series,
        n_sim(),
        disclosed.rows_quantiles()
    );
    if disclosure_rates_gated() {
        assert!(
            f64::from(disclosed.short_series) <= quiet_frac * f64::from(n_sim()),
            "a gated design warned short-series on {}/{} replicates",
            disclosed.short_series,
            n_sim()
        );
    }
}

/// Pointwise and simultaneous tallies of the dose × horizon curve on `rows` rows, plus
/// how many replicates carried each disclosure.
fn frequentist_curve_tallies(
    test: &'static str,
    rows: usize,
    rho: f64,
    seed_base: u64,
) -> (Vec<CoverageTally>, Disclosures) {
    let labels = cell_labels(&DOSES, &HORIZONS);
    let mut boot = SurfaceTallies::for_record(
        test,
        "dose_horizon_series_n",
        "circular_block_se",
        None,
        &labels,
    );
    let truth = curve_truth();
    let mut disclosed = Disclosures::default();
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        let data = dose_horizon_series_n(grid_n(rows), rho, seed);
        let run_result = run_study(
            data.clone(),
            dose_horizon_dag(),
            curve_query(&DOSES, &HORIZONS),
            InferenceMode::Frequentist,
            BOOT,
            seed,
        );
        let analytic_result = run(
            data,
            dose_horizon_dag(),
            curve_query(&DOSES, &HORIZONS),
            InferenceMode::Frequentist,
            0,
            seed,
        );
        // Zero replicates publish no band: the analytic band would treat
        // lag-aligned rows as independent.
        assert!(
            pointwise(analytic_result.response().expect("surface")).is_none(),
            "zero replicates must not publish the analytic band"
        );
        run_result
    });
    for (study, result) in &runs {
        disclosed.record(result.response().expect("surface"));
        boot.record_bound(study, result, &truth);
    }
    (boot.all(), disclosed)
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_curve_iid_nominal_95_coverage() {
    let (tallies, disclosed) = frequentist_curve_tallies(
        "frequentist_temporal_dag_response_curve_iid_nominal_95_coverage",
        N,
        0.0,
        190_000,
    );
    assert_quiet(&disclosed, 0.05);
    assert_all_at(&tallies, &CURVE_IID_MEASURED);
}

/// Grid-point-2 floor misses at `a = −1, h = 2` (0.935) and `a = 1, h = 1` (0.940).
const CURVE_IID_MEASURED: [[Option<f64>; 3]; 7] = [
    [None, None, None],
    [Some(0.939), None, Some(0.935)],
    [None, None, None],
    [None, None, None],
    [None, None, Some(0.940)],
    [None, None, None],
    [None, None, None],
];

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_curve_ar1_nominal_95_coverage() {
    let (tallies, disclosed) = frequentist_curve_tallies(
        "frequentist_temporal_dag_response_curve_ar1_nominal_95_coverage",
        N,
        RHO_AR1,
        191_000,
    );
    assert_quiet(&disclosed, 0.05);
    assert_all_at(&tallies, &CURVE_AR1_MEASURED);
}

/// Grid-point-0 floor miss at `a = −1, h = 1` (0.938; 1875/2000);
/// grid-point-1 floor misses at `a = −1` (both horizons) and simultaneous;
/// grid-point-2 floor miss at `a = −1, h = 2`.
const CURVE_AR1_MEASURED: [[Option<f64>; 3]; 7] = [
    [Some(0.938), Some(0.939), None],
    [Some(0.932), Some(0.939), Some(0.940)],
    [None, None, None],
    [None, None, None],
    [None, None, None],
    [None, None, None],
    [Some(0.930), Some(0.937), None],
];

/// Boundary record: AR(1) ρ = 0.9 residuals at n = 160. The residual's persistent part is
/// 15% of its variance (the omitted-lag treatment terms dominate), so its lag-by-lag
/// autocorrelations stay under the Politis–White significance threshold, the blocks are
/// rarely lengthened, and the autoregression fitted to each cell's influence reads a
/// lag-1 coefficient near 0.14 (kernel-bias factor within 2% of 1), while that part
/// carries most of the long-run variance of the level (ratio 3.7 to the variance; an
/// AR(1)-plus-noise fit of the influence spans 1.2–5.9 at this n). The runtime discloses
/// the boundary (`response.temporal.block.persistence_boundary`); the short-series
/// warning does not fire, because the influence does not read short.
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_curve_ar1_rho09_boundary() {
    let (tallies, disclosed) = frequentist_curve_tallies(
        "frequentist_temporal_dag_response_curve_ar1_rho09_boundary",
        N,
        0.9,
        191_900,
    );
    boundary(&tallies, &disclosed);
}

/// The same design on 400 rows: the `ceil(sqrt(n))` block keeps 68% of the level's
/// long-run variance, and the Politis–White threshold `2·sqrt(log10(n)/n)` still sits
/// above the residual's lag-1 autocorrelation of 0.13. Recorded, not gated.
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_curve_ar1_rho09_n400_boundary() {
    let (tallies, disclosed) = frequentist_curve_tallies(
        "frequentist_temporal_dag_response_curve_ar1_rho09_n400_boundary",
        400,
        0.9,
        191_400,
    );
    boundary(&tallies, &disclosed);
}

/// The same design on 1000 rows. Recorded, not gated.
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_curve_ar1_rho09_n1000_boundary() {
    let (tallies, disclosed) = frequentist_curve_tallies(
        "frequentist_temporal_dag_response_curve_ar1_rho09_n1000_boundary",
        1000,
        0.9,
        191_100,
    );
    boundary(&tallies, &disclosed);
}

/// The same design on 100 rows. Recorded, not gated.
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_curve_ar1_rho09_n100_boundary() {
    let (tallies, disclosed) = frequentist_curve_tallies(
        "frequentist_temporal_dag_response_curve_ar1_rho09_n100_boundary",
        100,
        0.9,
        191_010,
    );
    boundary(&tallies, &disclosed);
}

/// `[block length, rule, uncapped testing length, rows, factor]` of a Frequentist band.
fn block_length_record(response: &antecedent_core::CausalResponse) -> Vec<f64> {
    assert!(pointwise(response).is_some(), "the bootstrap publishes a band");
    diagnostic(response, "response.temporal.block_length").expect("block-length record").to_vec()
}

/// The block length is dependence-aware: `max(span, ceil(sqrt(n)))` is a floor, and a
/// persistent treatment lengthens it through the centered treatment column (the
/// covariate average the level reads) beyond what the same seed's iid treatment gives.
/// Every published band carries the persistence-boundary disclosure; a withheld one
/// does not.
#[test]
fn frequentist_temporal_response_lengthens_blocks_under_persistence() {
    let fit = |phi: f64, replicates: u32| {
        run(
            persistent_treatment_series(phi, 0.0, 42),
            dag(&[(0, 1, 1, 0)]),
            curve_query(&DOSES, &[1]),
            InferenceMode::Frequentist,
            replicates,
            42,
        )
    };
    let (iid, persistent) = (fit(0.0, BOOT), fit(0.9, BOOT));
    let iid = iid.response().expect("surface");
    let persistent = persistent.response().expect("surface");
    let (short, long) = (block_length_record(iid), block_length_record(persistent));
    assert!(short[0] >= short[1], "the sqrt(n) rule is a floor: {short:?}");
    // 159 lag-aligned rows (160 minus the one lost to the lag): the floor is ceil(sqrt(159)) = 13
    // for both fits, the iid treatment keeps it (its uncapped testing length is only 3), and the
    // persistent treatment lengthens to the uncapped length, which is below the n/3 = 53 cap.
    assert_eq!((short[3], short[1], short[0]), (159.0, 13.0, 13.0), "{short:?}");
    assert_eq!((long[3], long[1]), (159.0, 13.0), "{long:?}");
    assert_eq!(long[0], long[2].min((long[3] / 3.0).floor()), "{long:?}");
    assert!(long[0] > long[1], "a persistent treatment must lengthen the blocks: {long:?}");
    assert!(long[0] > short[0], "persistent blocks exceed the iid ones: {long:?} {short:?}");
    assert!(long[0] <= (long[3] / 3.0).floor(), "capped at n/3: {long:?}");
    assert!(long[4] > short[4], "longer blocks carry a larger fixed-b factor");
    assert!(discloses_persistence_boundary(iid) && discloses_persistence_boundary(persistent));
    // Every published band carries each cell's kernel-bias factor and effective rows in
    // the mean layout; the dose cells of a persistent treatment read the slope's
    // influence (short memory), so they neither inflate much nor warn short-series.
    for response in [iid, persistent] {
        let factors =
            diagnostic(response, "response.temporal.kernel_bias_factor").expect("factors");
        let rows = diagnostic(response, "response.temporal.effective_rows").expect("rows");
        assert_eq!(factors.len(), DOSES.len());
        assert_eq!(rows.len(), DOSES.len());
        assert!(factors.iter().all(|f| (1.0..1.2).contains(f)), "{factors:?}");
        assert!(rows.iter().all(|r| *r > 30.0), "{rows:?}");
        assert!(!warns_short_series(response));
    }
    let withheld = fit(0.9, 0);
    let withheld = withheld.response().expect("surface");
    assert!(pointwise(withheld).is_none());
    assert!(!discloses_persistence_boundary(withheld), "no band, no band disclosure");
    assert!(diagnostic(withheld, "response.temporal.block_length").is_none());
    assert!(diagnostic(withheld, "response.temporal.kernel_bias_factor").is_none());
}

/// A shift response reads the treatment mean, whose influence under an AR(1) φ = 0.9
/// treatment has few effective rows at n = 60: its cell carries the short-series warning
/// (`< RESPONSE_SHORT_SERIES_ROWS` rows), while the same data's iid-treatment twin at the
/// full n = 160 stays quiet with a factor near 1. The persistent influence here is the raw
/// AR(1) treatment mean itself (not a residual under an omitted lag), so
/// `kernel_bias_factor`'s own AR(1)/AR(q) fit sees it and lifts the factor a little above 1
/// — but per that function's documented limit, a fit at few effective rows cannot fully see
/// a strong persistence, so the short-series warning carries the real signal here, not a
/// large factor. At the full n = 160 this same φ = 0.9 case reads too many effective rows
/// (≈ 19, above the threshold) to trigger the warning, so the series is shortened instead
/// of relying on n = 160 alone.
#[test]
fn frequentist_temporal_shift_response_reads_short_under_a_persistent_treatment() {
    let fit = |rows: usize, phi: f64| {
        run(
            persistent_treatment_series_n(rows, phi, 0.0, 42),
            dag(&[(0, 1, 1, 0)]),
            intervention_query(
                Intervention::soft(VariableId::from_raw(0), MechanismOverride::additive_shift(0.5)),
                &[1],
            ),
            InferenceMode::Frequentist,
            BOOT,
            42,
        )
    };
    let (iid, persistent) = (fit(N, 0.0), fit(60, 0.9));
    let iid = iid.response().expect("shift response");
    let persistent = persistent.response().expect("shift response");
    let factor = |r: &antecedent_core::CausalResponse| {
        diagnostic(r, "response.temporal.kernel_bias_factor").expect("factor")[0]
    };
    let rows = |r: &antecedent_core::CausalResponse| {
        diagnostic(r, "response.temporal.effective_rows").expect("rows")[0]
    };
    // An iid influence has no persistence to correct: the factor is exactly 1 and every one of
    // the 159 lag-aligned rows is effective (observed 1.0 and 159.0).
    assert!((factor(iid) - 1.0).abs() < 1e-9, "iid factor {}", factor(iid));
    assert!((rows(iid) - 159.0).abs() < 1e-6, "iid rows {}", rows(iid));
    assert!(!warns_short_series(iid));
    assert!(factor(persistent) > 1.01, "persistent factor {}", factor(persistent));
    assert!(rows(persistent) < 30.0, "persistent rows {}", rows(persistent));
    assert!(warns_short_series(persistent));
    // The factor widens the published band beyond the fixed-b block band alone.
    let (lo, hi) = pointwise(persistent).expect("band");
    let block = block_length_record(persistent);
    assert!(hi[0] - lo[0] > 0.0 && block[4] > 1.0);
}

/// Persistent treatment: `T` stationary AR(1) with coefficient `phi` (marginal SD 0.8, the
/// persistence is exogenous noise, as in the persistent-treatment Pulse suites),
/// `Y_s = 1 + 2 T_{s-1} + e_s`, `e` AR(1)(`rho`) with marginal SD 0.5. Only `T@-1` enters
/// `Y`, so the declared `T@-1 -> Y` graph identifies horizon 1 without adjustment.
/// Truth: `E[Y_1 | do(T_{-1} = a)] = 1 + 2a` and `E[Y_1 | do(T := T + δ)] = 1 + 2δ`.
fn persistent_treatment_series(phi: f64, rho: f64, seed: u64) -> TimeSeriesData {
    persistent_treatment_series_n(grid_n(N), phi, rho, seed)
}

/// [`persistent_treatment_series`] with `rows` retained rows.
fn persistent_treatment_series_n(rows: usize, phi: f64, rho: f64, seed: u64) -> TimeSeriesData {
    let n = rows + BURN;
    let t = ar1_noise(n, phi, 0.8, seed);
    let e = ar1_noise(n, rho, 0.5, mix_seed(stream_seed(seed, 0xE)));
    let y: Vec<f64> = (0..n).map(|s| 1.0 + BETA[0] * lagged(&t, s, 1) + e[s]).collect();
    series(&[("t", &t), ("y", &y)])
}

/// Dose curve and additive-shift response at horizon 1 under a persistent treatment on
/// `rows` rows: `(curve tallies, shift tallies, curve disclosures, shift disclosures)`.
///
/// The slope's score `T_{s-1}·e_s` is AR(1)(`phi·rho`), and the shift level reads the
/// sample mean of `Y` (`β̂₀ + β̂₁·T̄ = Ȳ`), whose long-run variance is dominated by the
/// treatment term's `(1 + phi)/(1 − phi)` inflation: about 8 effective rows at
/// `phi = 0.9`, `n = 160`.
fn persistent_treatment_tallies(
    test: &'static str,
    rows: usize,
    phi: f64,
    rho: f64,
    seed_base: u64,
) -> (Vec<CoverageTally>, Vec<CoverageTally>, Disclosures, Disclosures) {
    let horizons = [1u32];
    let shift = 0.5;
    let dgp = "persistent_treatment_series_n";
    let mut curve = SurfaceTallies::for_record(
        test,
        dgp,
        "circular_block_se",
        Some("curve"),
        &cell_labels(&DOSES, &horizons),
    );
    let mut intervention = SurfaceTallies::for_record(
        test,
        dgp,
        "circular_block_se",
        Some("shift"),
        &["shift=0.5,h=1".to_owned()],
    );
    let curve_truth: Vec<f64> = DOSES.iter().map(|a| 1.0 + BETA[0] * a).collect();
    let shift_truth = [1.0 + BETA[0] * shift];
    let mut curve_disclosed = Disclosures::default();
    let mut shift_disclosed = Disclosures::default();
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        let data = persistent_treatment_series_n(grid_n(rows), phi, rho, seed);
        let curve_run = run_study(
            data.clone(),
            dag(&[(0, 1, 1, 0)]),
            curve_query(&DOSES, &horizons),
            InferenceMode::Frequentist,
            BOOT,
            seed,
        );
        let shift_run = run_study(
            data,
            dag(&[(0, 1, 1, 0)]),
            intervention_query(
                Intervention::soft(
                    VariableId::from_raw(0),
                    MechanismOverride::additive_shift(shift),
                ),
                &horizons,
            ),
            InferenceMode::Frequentist,
            BOOT,
            seed,
        );
        (curve_run, shift_run)
    });
    for ((curve_study, curve_result), (shift_study, shift_result)) in &runs {
        curve_disclosed.record(curve_result.response().expect("surface"));
        curve.record_bound(curve_study, curve_result, &curve_truth);
        shift_disclosed.record(shift_result.response().expect("intervention path"));
        intervention.record_bound(shift_study, shift_result, &shift_truth);
    }
    (curve.all(), intervention.all(), curve_disclosed, shift_disclosed)
}

/// AR(1) φ = 0.9 treatment, AR(1) ρ = 0.5 residual at n = 160: the dose curve is gated
/// and quiet; the shift response, whose level is essentially the sample mean of a series
/// with about ten effective rows, is gated too since its cell carries the kernel-bias
/// factor (0.910 / 0.912 before it, 0.943 / 0.948 with it). Its influence reads near
/// the short-series threshold (6.4 / 10.4 / 15.7 effective rows at the 10th / 50th /
/// 90th percentile against 15), so the warning fires on most replicates: a covering
/// band that reads short is warned, not silenced.
#[doc = "antecedent-calibration-group 1904 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_nominal_95_coverage.v2_validation_none.shift_shift_0_5_h_1"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.simultaneous_band.l95.frequentist_temporal_dag_response_ar1_treatment_nominal_95_coverage.v2_validation_none.shift_simultaneous"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_nominal_95_coverage.v2_validation_none.curve_a_0_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_nominal_95_coverage.v2_validation_none.curve_a_1_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_nominal_95_coverage.v2_validation_none.curve_a__1_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.simultaneous_band.l95.frequentist_temporal_dag_response_ar1_treatment_nominal_95_coverage.v2_validation_none.curve_simultaneous"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_ar1_treatment_nominal_95_coverage() {
    let (curve, shift, curve_disclosed, shift_disclosed) = persistent_treatment_tallies(
        "frequentist_temporal_dag_response_ar1_treatment_nominal_95_coverage",
        N,
        0.9,
        RHO_AR1,
        192_500,
    );
    eprintln!(
        "calibration shift short-series warnings {}/{} (min effective rows q10/q50/q90 {:?})",
        shift_disclosed.short_series,
        n_sim(),
        shift_disclosed.rows_quantiles()
    );
    assert_quiet(&curve_disclosed, 0.05);
    assert_all(&curve);
    assert_all_at(&shift, &AR1_TREATMENT_SHIFT_MEASURED);
}

/// Persistent-treatment shift at n-grid 80/160/320: under-coverage of the
/// short-series shift cell and its simultaneous band.
const AR1_TREATMENT_SHIFT_MEASURED: [[Option<f64>; 3]; 2] =
    [[Some(0.865), Some(0.931), Some(0.939)], [Some(0.868), Some(0.935), None]];

/// The same design on 400 rows (about 21 effective rows for the shift level). Recorded,
/// not gated.
#[doc = "antecedent-calibration-group 1905 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n400_boundary.v2_validation_none.shift_shift_0_5_h_1"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.simultaneous_band.l95.frequentist_temporal_dag_response_ar1_treatment_n400_boundary.v2_validation_none.shift_simultaneous"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n400_boundary.v2_validation_none.curve_a_0_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n400_boundary.v2_validation_none.curve_a_1_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n400_boundary.v2_validation_none.curve_a__1_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.simultaneous_band.l95.frequentist_temporal_dag_response_ar1_treatment_n400_boundary.v2_validation_none.curve_simultaneous"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_ar1_treatment_n400_boundary() {
    let (curve, shift, curve_disclosed, shift_disclosed) = persistent_treatment_tallies(
        "frequentist_temporal_dag_response_ar1_treatment_n400_boundary",
        400,
        0.9,
        RHO_AR1,
        192_400,
    );
    boundary(&shift, &shift_disclosed);
    boundary(&curve, &curve_disclosed);
}

/// The same design on 1000 rows (about 53 effective rows for the shift level).
/// Recorded, not gated.
#[doc = "antecedent-calibration-group 1906 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n1000_boundary.v2_validation_none.shift_shift_0_5_h_1"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.simultaneous_band.l95.frequentist_temporal_dag_response_ar1_treatment_n1000_boundary.v2_validation_none.shift_simultaneous"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n1000_boundary.v2_validation_none.curve_a_0_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n1000_boundary.v2_validation_none.curve_a_1_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n1000_boundary.v2_validation_none.curve_a__1_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.simultaneous_band.l95.frequentist_temporal_dag_response_ar1_treatment_n1000_boundary.v2_validation_none.curve_simultaneous"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_ar1_treatment_n1000_boundary() {
    let (curve, shift, curve_disclosed, shift_disclosed) = persistent_treatment_tallies(
        "frequentist_temporal_dag_response_ar1_treatment_n1000_boundary",
        1000,
        0.9,
        RHO_AR1,
        192_100,
    );
    boundary(&shift, &shift_disclosed);
    boundary(&curve, &curve_disclosed);
}

/// The same design on 100 rows: the shift level reads about 10 effective rows and
/// under-covers, so it must carry the short-series warning on at least 70% of its
/// replicates. Two independent 400-replicate draws of the design warn on 82.5% (330,
/// rows 6.2 / 10.2 / 17.8 at the 10th / 50th / 90th percentile, coverage 0.870) and
/// 75.0% (300, rows 6.4 / 10.8 / 18.9, coverage 0.882): the 90th percentile sits above
/// the shared 15-row threshold, the rate is near 79%, and 70% is the largest multiple
/// of 10 that a 400-replicate draw at that rate clears by more than four standard
/// errors. The dose curve is recorded.
#[doc = "antecedent-calibration-group 1907 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n100_boundary.v2_validation_none.shift_shift_0_5_h_1"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.simultaneous_band.l95.frequentist_temporal_dag_response_ar1_treatment_n100_boundary.v2_validation_none.shift_simultaneous"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n100_boundary.v2_validation_none.curve_a_0_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n100_boundary.v2_validation_none.curve_a_1_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.circular_block_se.l95.frequentist_temporal_dag_response_ar1_treatment_n100_boundary.v2_validation_none.curve_a__1_h_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalDag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.simultaneous_band.l95.frequentist_temporal_dag_response_ar1_treatment_n100_boundary.v2_validation_none.curve_simultaneous"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_response_ar1_treatment_n100_boundary() {
    let (curve, shift, curve_disclosed, shift_disclosed) = persistent_treatment_tallies(
        "frequentist_temporal_dag_response_ar1_treatment_n100_boundary",
        100,
        0.9,
        RHO_AR1,
        192_010,
    );
    boundary(&shift, &shift_disclosed);
    boundary(&curve, &curve_disclosed);
    if disclosure_rates_gated() {
        assert!(
            f64::from(shift_disclosed.short_series) >= 0.7 * f64::from(n_sim()),
            "the n=100 shift response must warn short-series on at least 70% of replicates: {}/{}",
            shift_disclosed.short_series,
            n_sim()
        );
    }
}

fn frequentist_intervention_coverage(
    test: &'static str,
    rho: f64,
    seed_base: u64,
    measured: Option<[[f64; GRID_POINTS]; 2]>,
    at: Option<&[[Option<f64>; GRID_POINTS]]>,
) {
    let shift = 0.5;
    let labels: Vec<String> = HORIZONS.iter().map(|h| format!("shift=0.5,h={h}")).collect();
    let mut boot =
        SurfaceTallies::for_record(test, "dose_horizon_series", "circular_block_se", None, &labels);
    // E[T] = 0, so E[Y_h | do(T := T + 0.5)] = 1 + BETA[h-1]·0.5.
    let truth: Vec<f64> = BETA.iter().map(|b| 1.0 + b * shift).collect();
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        run_study(
            dose_horizon_series(rho, seed),
            dose_horizon_dag(),
            intervention_query(
                Intervention::soft(
                    VariableId::from_raw(0),
                    MechanismOverride::additive_shift(shift),
                ),
                &HORIZONS,
            ),
            InferenceMode::Frequentist,
            BOOT,
            seed,
        )
    });
    for (study, result) in &runs {
        assert!(result.response().is_some(), "intervention path");
        boot.record_bound(study, result, &truth);
    }
    match (measured, at) {
        (_, Some(at)) => assert_all_at(&boot.all(), at),
        (None, None) => assert_all(&boot.all()),
        (Some(measured), None) => {
            for (cell, measured) in boot.cells.iter().zip(measured) {
                cell.assert_boundary_at(measured.map(Some));
            }
            assert_all(&[boot.simultaneous.clone()]);
        }
    }
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_intervention_response_iid_nominal_95_coverage() {
    frequentist_intervention_coverage(
        "frequentist_temporal_dag_intervention_response_iid_nominal_95_coverage",
        0.0,
        192_000,
        None,
        Some(&INTERVENTION_IID_MEASURED),
    );
}

/// Grid-point-0 floor equality at `h = 2` (0.940; 1880/2000).
const INTERVENTION_IID_MEASURED: [[Option<f64>; 3]; 3] =
    [[None, None, None], [Some(0.940), None, None], [None, None, None]];

/// Pointwise 95% coverage of the shift response under AR(1) residuals, measured
/// at 2000 replicates: 0.940 (1880/2000) at h = 1 and 0.936 (1871/2000) at
/// h = 2, against a precision floor of 0.940. The joint circular-block bootstrap
/// of lag-aligned tuples under-resolves the residual autocorrelation of the
/// shift influence at n = 160: the same surface on iid residuals covers 0.965 /
/// 0.963 with practically the same mean length (0.976 / 0.996 against 0.994 /
/// 1.018), so the shortfall is the dependence, not the shift functional. The
/// simultaneous band over both horizons stays gated and covers 0.941 at 2000
/// replicates.
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_intervention_response_ar1_pointwise_boundary_within_band() {
    frequentist_intervention_coverage(
        "frequentist_temporal_dag_intervention_response_ar1_pointwise_boundary_within_band",
        RHO_AR1,
        193_000,
        Some(AR1_SHIFT_MEASURED),
        None,
    );
}

/// Pointwise coverage of the AR(1) shift response at h = 1 and h = 2 at each
/// sample-size grid point: the base point (index 1) at 2000 replicates, the other
/// two at the gate's 400.
const AR1_SHIFT_MEASURED: [[f64; GRID_POINTS]; 2] =
    [[0.9385, 0.940, 0.944], [0.9395, 0.9355, 0.9435]];

/// Two-step Sequence `Set(T@-2 := 0.5)` then `Set(T@-1 := 1)` over horizons 1 and 2.
fn two_step_sequence() -> Intervention {
    let step = |level: f64, at: i32| antecedent_core::SequencedIntervention {
        intervention: Intervention::set(VariableId::from_raw(0), Value::f64(level)),
        temporal: TemporalPolicy::pulse(at),
    };
    Intervention::Sequence(antecedent_core::InterventionSequence::new(vec![
        step(0.5, -2),
        step(1.0, -1),
    ]))
}

/// Truth of [`two_step_sequence`] on the dose × horizon DGP: h = 1 is
/// `1 + 2·1 + 1.5·0.5 = 3.75`; h = 2 (outcome one step later, `T@0` left at its factual
/// law with mean 0) is `1 + 2·0 + 1.5·1 = 2.5`.
const SEQUENCE_TRUTH: [f64; 2] = [3.75, 2.5];

/// Complete-data multi-step Sequence on the unfolded sequential engine: one joint
/// circular-block tuple bootstrap of the whole horizon surface.
fn frequentist_sequence_coverage(
    test: &'static str,
    rho: f64,
    seed_base: u64,
    measured: Option<&[[Option<f64>; GRID_POINTS]]>,
) {
    let labels: Vec<String> = HORIZONS.iter().map(|h| format!("seq,h={h}")).collect();
    let mut boot =
        SurfaceTallies::for_record(test, "dose_horizon_series", "circular_block_se", None, &labels);
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        run_study(
            dose_horizon_series(rho, seed),
            dose_horizon_dag(),
            intervention_query(two_step_sequence(), &HORIZONS),
            InferenceMode::Frequentist,
            BOOT,
            seed,
        )
    });
    for (study, result) in &runs {
        assert!(result.response().is_some(), "Sequence path");
        boot.record_bound(study, result, &SEQUENCE_TRUTH);
    }
    match measured {
        Some(measured) => assert_all_at(&boot.all(), measured),
        None => assert_all(&boot.all()),
    }
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_sequence_iid_nominal_95_coverage() {
    frequentist_sequence_coverage(
        "frequentist_temporal_dag_sequence_iid_nominal_95_coverage",
        0.0,
        208_000,
        Some(&SEQUENCE_IID_MEASURED),
    );
}

/// Grid-point-2 floor miss at `seq,h=2` (0.940).
const SEQUENCE_IID_MEASURED: [[Option<f64>; 3]; 3] =
    [[None, None, None], [None, None, Some(0.940)], [None, None, None]];

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_dag_sequence_ar1_nominal_95_coverage() {
    frequentist_sequence_coverage(
        "frequentist_temporal_dag_sequence_ar1_nominal_95_coverage",
        RHO_AR1,
        209_000,
        Some(&SEQUENCE_AR1_MEASURED),
    );
}

/// Grid-point-1 floor miss at `seq,h=1` (0.940).
const SEQUENCE_AR1_MEASURED: [[Option<f64>; 3]; 3] =
    [[None, Some(0.940), None], [Some(0.968), None, None], [None, None, None]];

// ---------------------------------------------------------------------------
// Bayesian TemporalDag InterventionResponse
// ---------------------------------------------------------------------------

fn bayesian_intervention_coverage(
    test: &'static str,
    rho: f64,
    seed_base: u64,
) -> Vec<CoverageTally> {
    let labels: Vec<String> = HORIZONS.iter().map(|h| format!("set=1,h={h}")).collect();
    let mut tallies =
        SurfaceTallies::for_record(test, "dose_horizon_series", BAYESIAN_POINTWISE, None, &labels);
    // Both horizon designs are [1, T] (no adjustment covariates), so the declared
    // conditional-on-covariates functional equals the population level 1 + BETA[h-1].
    // At h = 2 the design omits T@-1, whose effect joins the residual; with iid T that
    // residual stays serially uncorrelated, so the untempered interval was already about
    // nominal in expectation (0.943-0.945 over 4000 fresh replicates: the 400-draw
    // quantiles run about half a point short). The per-horizon long-run tempering is what
    // keeps it nominal once the residual is serially dependent (the AR(1) cell below).
    let truth: Vec<f64> = BETA.iter().map(|b| 1.0 + b).collect();
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        let (study, result) = run_study(
            dose_horizon_series(rho, seed),
            dose_horizon_dag(),
            intervention_query(
                Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
                &HORIZONS,
            ),
            bayes(),
            0,
            seed,
        );
        let response = result.response().expect("Bayesian intervention path");
        if s == 0 {
            let per_horizon = response.horizon_identification.as_ref().expect("I(h)");
            assert!(per_horizon.iter().all(|h| h.adjustment.is_empty()), "{per_horizon:?}");
            let kappa = diagnostic(response, "response.temporal_bayesian.tempering")
                .expect("per-horizon tempering factor");
            assert!(kappa.len() == HORIZONS.len() && kappa.iter().all(|k| *k >= 1.0), "{kappa:?}");
        }
        (study, result)
    });
    for (study, result) in &runs {
        tallies.record_bound(study, result, &truth);
    }
    tallies.all()
}

#[doc = "antecedent-calibration-group 1910 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Bayesian/none ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_intervention_response_iid_nominal_95_coverage.v2_validation_none.set_1_h_1"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Bayesian/none ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_intervention_response_iid_nominal_95_coverage.v2_validation_none.set_1_h_2"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Bayesian/none ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.bayesian_temporal_dag_intervention_response_iid_nominal_95_coverage.v2_validation_none.simultaneous"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn bayesian_temporal_dag_intervention_response_iid_nominal_95_coverage() {
    assert_all_at(
        &bayesian_intervention_coverage(
            "bayesian_temporal_dag_intervention_response_iid_nominal_95_coverage",
            0.0,
            194_000,
        ),
        &BAYES_INTERVENTION_IID_MEASURED,
    );
}

/// Simultaneous over-coverage at grid points 1 and 2 (0.971 / 0.967).
const BAYES_INTERVENTION_IID_MEASURED: [[Option<f64>; 3]; 3] =
    [[None, None, None], [None, None, None], [None, Some(0.971), Some(0.967)]];

/// AR(1) residuals: each horizon's likelihood is tempered by its long-run-variance ratio
/// (`response.temporal_bayesian.tempering`), so serially dependent residuals are inside
/// the cell's stated generalized-posterior assumption. Before the tempering this cell was
/// a recorded misspecification probe.
#[doc = "antecedent-calibration-group 1911 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Bayesian/none ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_intervention_response_ar1_nominal_95_coverage.v2_validation_none.set_1_h_1"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Bayesian/none ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_intervention_response_ar1_nominal_95_coverage.v2_validation_none.set_1_h_2"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalDag/explicit/Bayesian/none ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.bayesian_temporal_dag_intervention_response_ar1_nominal_95_coverage.v2_validation_none.simultaneous"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn bayesian_temporal_dag_intervention_response_ar1_nominal_95_coverage() {
    assert_all_at(
        &bayesian_intervention_coverage(
            "bayesian_temporal_dag_intervention_response_ar1_nominal_95_coverage",
            RHO_AR1,
            195_000,
        ),
        &BAYES_INTERVENTION_AR1_MEASURED,
    );
}

fn run_joint_horizon_study(
    data: TimeSeriesData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    inference: InferenceMode,
    suite: RefuteSuite,
    seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .inference(inference)
        .refute(suite)
        .bootstrap_replicates(0)
        .retain_joint_horizons(true)
        .build()
        .unwrap_or_else(|e| panic!("joint horizon study: {e}"));
    let result = study
        .run(&ExecutionContext::for_tests(seed))
        .unwrap_or_else(|e| panic!("joint horizon study: {e}"));
    (study, result)
}

fn joint_horizon_coverage<G>(
    test: &'static str,
    graph: G,
    query: ResponseQuery,
    labels: &[String],
    truth: &[f64],
    suite: RefuteSuite,
    seed_base: u64,
) -> Vec<CoverageTally>
where
    G: antecedent::IntoGraphInput + Clone + Sync,
{
    let mut tallies =
        SurfaceTallies::for_record(test, "dose_horizon_series", BAYESIAN_POINTWISE, None, labels);
    let runs = map_replicates(n_sim(), |s| {
        let (study, result) = run_joint_horizon_study(
            dose_horizon_series(0.0, seed_base + s),
            graph.clone(),
            query.clone(),
            bayes(),
            suite,
            seed_base + s,
        );
        let response = result.response().expect("joint horizon path");
        assert!(
            diagnostic(response, "response.joint_horizon.layout").is_some(),
            "the block-weight posterior did not replace the conjugate fits"
        );
        (study, result)
    });
    for (study, result) in &runs {
        tallies.record_bound(study, result, truth);
    }
    tallies.all()
}

fn joint_horizon_intervention_coverage(test: &'static str, seed_base: u64) -> Vec<CoverageTally> {
    let labels: Vec<String> = HORIZONS.iter().map(|h| format!("set=1,h={h}")).collect();
    let truth: Vec<f64> = BETA.iter().map(|b| 1.0 + b).collect();
    joint_horizon_coverage(
        test,
        dose_horizon_dag(),
        intervention_query(Intervention::set(VariableId::from_raw(0), Value::f64(1.0)), &HORIZONS),
        &labels,
        &truth,
        RefuteSuite::None,
        seed_base,
    )
}

#[doc = "antecedent-calibration-group 1925 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_intervention_response_joint_horizon_coverage.v2_validation_none.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.bayesian_temporal_dag_intervention_response_joint_horizon_coverage.v2_validation_none.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.bayesian_temporal_dag_intervention_response_joint_horizon_coverage.v2_validation_none.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn bayesian_temporal_dag_intervention_response_joint_horizon_coverage() {
    assert_all_at(
        &joint_horizon_intervention_coverage(
            "bayesian_temporal_dag_intervention_response_joint_horizon_coverage",
            196_000,
        ),
        &[[None, None, None], [None, None, None], [None, None, None]],
    );
}

const JOINT_INTERVENTION_UNMEASURED: [[Option<f64>; 3]; 3] =
    [[None, None, None], [None, None, None], [None, None, None]];

fn assert_joint_intervention(test: &'static str, accepted: bool, suite: RefuteSuite, seed: u64) {
    let labels: Vec<String> = HORIZONS.iter().map(|h| format!("set=1,h={h}")).collect();
    let truth: Vec<f64> = BETA.iter().map(|b| 1.0 + b).collect();
    let dag = dose_horizon_dag();
    let tallies = if accepted {
        joint_horizon_coverage(
            test,
            AcceptedGraph::from(dag),
            intervention_query(
                Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
                &HORIZONS,
            ),
            &labels,
            &truth,
            suite,
            seed,
        )
    } else {
        joint_horizon_coverage(
            test,
            dag,
            intervention_query(
                Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
                &HORIZONS,
            ),
            &labels,
            &truth,
            suite,
            seed,
        )
    };
    assert_all_at(&tallies, &JOINT_INTERVENTION_UNMEASURED);
}

#[doc = "antecedent-calibration-group 1926 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_accepted_none.v2_validation_none.v2_structure_accepted.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_accepted_none.v2_validation_none.v2_structure_accepted.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_intervention_accepted_none.v2_validation_none.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_intervention_accepted_none() {
    assert_joint_intervention(
        "joint_horizon_intervention_accepted_none",
        true,
        RefuteSuite::None,
        197_000,
    );
}

#[doc = "antecedent-calibration-group 1927 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_explicit_cheap.v2_validation_cheap.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_explicit_cheap.v2_validation_cheap.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_intervention_explicit_cheap.v2_validation_cheap.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_intervention_explicit_cheap() {
    assert_joint_intervention(
        "joint_horizon_intervention_explicit_cheap",
        false,
        RefuteSuite::Cheap,
        197_100,
    );
}

#[doc = "antecedent-calibration-group 1928 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_explicit_full.v2_validation_full.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_explicit_full.v2_validation_full.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_intervention_explicit_full.v2_validation_full.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_intervention_explicit_full() {
    assert_joint_intervention(
        "joint_horizon_intervention_explicit_full",
        false,
        RefuteSuite::Full,
        197_200,
    );
}

#[doc = "antecedent-calibration-group 1929 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_accepted_cheap.v2_validation_cheap.v2_structure_accepted.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_accepted_cheap.v2_validation_cheap.v2_structure_accepted.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_intervention_accepted_cheap.v2_validation_cheap.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_intervention_accepted_cheap() {
    assert_joint_intervention(
        "joint_horizon_intervention_accepted_cheap",
        true,
        RefuteSuite::Cheap,
        197_300,
    );
}

#[doc = "antecedent-calibration-group 1930 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_accepted_full.v2_validation_full.v2_structure_accepted.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_accepted_full.v2_validation_full.v2_structure_accepted.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_intervention_accepted_full.v2_validation_full.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_intervention_accepted_full() {
    assert_joint_intervention(
        "joint_horizon_intervention_accepted_full",
        true,
        RefuteSuite::Full,
        197_400,
    );
}

const JOINT_CURVE_UNMEASURED: [[Option<f64>; 3]; 7] = [[None; 3]; 7];

fn assert_joint_curve(test: &'static str, accepted: bool, suite: RefuteSuite, seed: u64) {
    let labels = cell_labels(&DOSES, &HORIZONS);
    let truth = curve_truth();
    let dag = dose_horizon_dag();
    let tallies = if accepted {
        joint_horizon_coverage(
            test,
            AcceptedGraph::from(dag),
            curve_query(&DOSES, &HORIZONS),
            &labels,
            &truth,
            suite,
            seed,
        )
    } else {
        joint_horizon_coverage(
            test,
            dag,
            curve_query(&DOSES, &HORIZONS),
            &labels,
            &truth,
            suite,
            seed,
        )
    };
    assert_all_at(&tallies, &JOINT_CURVE_UNMEASURED);
}

#[doc = "antecedent-calibration-group 1931 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_none.v2_validation_none.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_none.v2_validation_none.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_none.v2_validation_none.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_none.v2_validation_none.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_none.v2_validation_none.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_none.v2_validation_none.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_explicit_none.v2_validation_none.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_explicit_none() {
    assert_joint_curve(
        "joint_horizon_response_curve_explicit_none",
        false,
        RefuteSuite::None,
        198_000,
    );
}

#[doc = "antecedent-calibration-group 1932 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_cheap.v2_validation_cheap.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_cheap.v2_validation_cheap.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_cheap.v2_validation_cheap.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_cheap.v2_validation_cheap.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_cheap.v2_validation_cheap.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_cheap.v2_validation_cheap.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_explicit_cheap.v2_validation_cheap.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_explicit_cheap() {
    assert_joint_curve(
        "joint_horizon_response_curve_explicit_cheap",
        false,
        RefuteSuite::Cheap,
        198_100,
    );
}

#[doc = "antecedent-calibration-group 1933 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_full.v2_validation_full.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_full.v2_validation_full.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_full.v2_validation_full.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_full.v2_validation_full.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_full.v2_validation_full.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_explicit_full.v2_validation_full.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_explicit_full.v2_validation_full.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_explicit_full() {
    assert_joint_curve(
        "joint_horizon_response_curve_explicit_full",
        false,
        RefuteSuite::Full,
        198_200,
    );
}

#[doc = "antecedent-calibration-group 1934 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_accepted_none() {
    assert_joint_curve(
        "joint_horizon_response_curve_accepted_none",
        true,
        RefuteSuite::None,
        198_300,
    );
}

#[doc = "antecedent-calibration-group 1935 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_accepted_cheap() {
    assert_joint_curve(
        "joint_horizon_response_curve_accepted_cheap",
        true,
        RefuteSuite::Cheap,
        198_400,
    );
}

#[doc = "antecedent-calibration-group 1936 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_accepted_full() {
    assert_joint_curve(
        "joint_horizon_response_curve_accepted_full",
        true,
        RefuteSuite::Full,
        198_500,
    );
}

/// One atom, the dose × horizon DAG: `t` at lag 1 and lag 2 into `y`.
fn dose_horizon_posterior() -> GraphPosterior {
    let n = 2;
    // Bit `(lag - 1) * n² + from * n + to`.
    let mask = (1_u64 << 1) | (1_u64 << 5);
    let mut lagged = vec![0.0; 2 * n * n];
    lagged[1] = 1.0;
    lagged[5] = 1.0;
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![0],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("dose_horizon_single_atom"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(2, lagged)
    .unwrap()
    .with_lag_masks(vec![mask])
    .unwrap()
}

fn joint_horizon_posterior_coverage(
    test: &'static str,
    query: ResponseQuery,
    labels: &[String],
    truth: &[f64],
    suite: RefuteSuite,
    seed_base: u64,
) -> Vec<CoverageTally> {
    let posterior = dose_horizon_posterior();
    let mut tallies =
        SurfaceTallies::for_record(test, "dose_horizon_series", BAYESIAN_POINTWISE, None, labels);
    let runs = map_replicates(n_sim(), |s| {
        let (study, result) = run_joint_horizon_posterior(
            dose_horizon_series(0.0, seed_base + s),
            posterior.clone(),
            query.clone(),
            suite,
            seed_base + s,
        );
        let response = result.response().expect("joint horizon path");
        assert!(
            diagnostic(response, "response.joint_horizon.layout").is_some(),
            "the block-weight posterior did not replace the conjugate fits"
        );
        (study, result)
    });
    for (study, result) in &runs {
        tallies.record_bound(study, result, truth);
    }
    tallies.all()
}

fn run_joint_horizon_posterior(
    data: TimeSeriesData,
    posterior: GraphPosterior,
    query: ResponseQuery,
    suite: RefuteSuite,
    seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph_posterior(posterior)
        .query(CausalQuery::Response(query))
        .inference(bayes())
        .refute(suite)
        .bootstrap_replicates(0)
        .retain_joint_horizons(true)
        .build()
        .unwrap_or_else(|e| panic!("joint horizon posterior: {e}"));
    let result = study
        .run(&ExecutionContext::for_tests(seed))
        .unwrap_or_else(|e| panic!("joint horizon posterior: {e}"));
    (study, result)
}

fn assert_joint_intervention_posterior(test: &'static str, suite: RefuteSuite, seed: u64) {
    let labels: Vec<String> = HORIZONS.iter().map(|h| format!("set=1,h={h}")).collect();
    let truth: Vec<f64> = BETA.iter().map(|b| 1.0 + b).collect();
    let tallies = joint_horizon_posterior_coverage(
        test,
        intervention_query(Intervention::set(VariableId::from_raw(0), Value::f64(1.0)), &HORIZONS),
        &labels,
        &truth,
        suite,
        seed,
    );
    assert_all_at(&tallies, &JOINT_INTERVENTION_UNMEASURED);
}

fn assert_joint_curve_posterior(test: &'static str, suite: RefuteSuite, seed: u64) {
    let labels = cell_labels(&DOSES, &HORIZONS);
    let tallies = joint_horizon_posterior_coverage(
        test,
        curve_query(&DOSES, &HORIZONS),
        &labels,
        &curve_truth(),
        suite,
        seed,
    );
    assert_all_at(&tallies, &JOINT_CURVE_UNMEASURED);
}

#[doc = "antecedent-calibration-group 2161 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_intervention_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_intervention_graph_posterior_none() {
    assert_joint_intervention_posterior(
        "joint_horizon_intervention_graph_posterior_none",
        RefuteSuite::None,
        199_000,
    );
}

#[doc = "antecedent-calibration-group 2162 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_intervention_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_intervention_graph_posterior_cheap() {
    assert_joint_intervention_posterior(
        "joint_horizon_intervention_graph_posterior_cheap",
        RefuteSuite::Cheap,
        199_100,
    );
}

#[doc = "antecedent-calibration-group 2163 grid"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.set_1_h_1"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_intervention_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.set_1_h_2"]
#[doc = "antecedent-calibration-assay construction:InterventionResponse/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.intervention_response.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_intervention_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_intervention_graph_posterior_full() {
    assert_joint_intervention_posterior(
        "joint_horizon_intervention_graph_posterior_full",
        RefuteSuite::Full,
        199_200,
    );
}

#[doc = "antecedent-calibration-group 2164 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/none#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_graph_posterior_none.v2_validation_none.v2_structure_graph_posterior.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_graph_posterior_none() {
    assert_joint_curve_posterior(
        "joint_horizon_response_curve_graph_posterior_none",
        RefuteSuite::None,
        199_300,
    );
}

#[doc = "antecedent-calibration-group 2165 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/cheap#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_graph_posterior_cheap.v2_validation_cheap.v2_structure_graph_posterior.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_graph_posterior_cheap() {
    assert_joint_curve_posterior(
        "joint_horizon_response_curve_graph_posterior_cheap",
        RefuteSuite::Cheap,
        199_400,
    );
}

#[doc = "antecedent-calibration-group 2166 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.a_0_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.a_1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.joint_horizon_response_curve_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.a__1_h_2"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/graph_posterior/Bayesian/full#joint_horizon_block_weight_posterior ~all_observed.mean.complete.pulse.h1%2C2 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.joint_horizon_response_curve_graph_posterior_full.v2_validation_full.v2_structure_graph_posterior.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn joint_horizon_response_curve_graph_posterior_full() {
    assert_joint_curve_posterior(
        "joint_horizon_response_curve_graph_posterior_full",
        RefuteSuite::Full,
        199_500,
    );
}

const WHITE_CURVE_HORIZON: [u32; 1] = [1];

fn white_curve_truth() -> Vec<f64> {
    DOSES.iter().map(|a| 1.0 + BETA[0] * a).collect()
}

fn white_innovation_curve_coverage(
    test: &'static str,
    accepted: bool,
    suite: RefuteSuite,
    seed_base: u64,
) -> Vec<CoverageTally> {
    let labels = cell_labels(&DOSES, &WHITE_CURVE_HORIZON);
    let truth = white_curve_truth();
    let dag = dose_horizon_dag();
    let query = curve_query(&DOSES, &WHITE_CURVE_HORIZON);
    let mut tallies =
        SurfaceTallies::for_record(test, "dose_horizon_series", BAYESIAN_POINTWISE, None, &labels);
    let runs = map_replicates(n_sim(), |s| {
        let data = dose_horizon_series(0.0, seed_base + s);
        let builder = if accepted {
            Study::series(data).graph(AcceptedGraph::from(dag.clone()))
        } else {
            Study::series(data).graph(dag.clone())
        };
        let study = builder
            .query(CausalQuery::Response(query.clone()))
            .inference(white_bayes())
            .refute(suite)
            .bootstrap_replicates(0)
            .build()
            .unwrap_or_else(|e| panic!("white innovation curve: {e}"));
        let result = study
            .run(&ExecutionContext::for_tests(seed_base + s))
            .unwrap_or_else(|e| panic!("white innovation curve: {e}"));
        let response = result.response().expect("response curve");
        assert!(
            diagnostic(response, "response.temporal_bayesian.white_innovation").is_some(),
            "the curve did not publish the untempered posterior"
        );
        (study, result)
    });
    for (study, result) in &runs {
        tallies.record_bound(study, result, &truth);
    }
    tallies.all()
}

fn assert_white_curve(test: &'static str, accepted: bool, suite: RefuteSuite, seed: u64) {
    let tallies = white_innovation_curve_coverage(test, accepted, suite, seed);
    assert_all(&tallies);
}

#[doc = "antecedent-calibration-group 2167 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_none.v2_validation_none.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_none.v2_validation_none.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_none.v2_validation_none.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.white_innovation_response_curve_explicit_none.v2_validation_none.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn white_innovation_response_curve_explicit_none() {
    assert_white_curve(
        "white_innovation_response_curve_explicit_none",
        false,
        RefuteSuite::None,
        200_000,
    );
}

#[doc = "antecedent-calibration-group 2168 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_cheap.v2_validation_cheap.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_cheap.v2_validation_cheap.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_cheap.v2_validation_cheap.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.white_innovation_response_curve_explicit_cheap.v2_validation_cheap.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn white_innovation_response_curve_explicit_cheap() {
    assert_white_curve(
        "white_innovation_response_curve_explicit_cheap",
        false,
        RefuteSuite::Cheap,
        200_100,
    );
}

#[doc = "antecedent-calibration-group 2169 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_full.v2_validation_full.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_full.v2_validation_full.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_explicit_full.v2_validation_full.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.white_innovation_response_curve_explicit_full.v2_validation_full.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn white_innovation_response_curve_explicit_full() {
    assert_white_curve(
        "white_innovation_response_curve_explicit_full",
        false,
        RefuteSuite::Full,
        200_200,
    );
}

#[doc = "antecedent-calibration-group 2170 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.white_innovation_response_curve_accepted_none.v2_validation_none.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn white_innovation_response_curve_accepted_none() {
    assert_white_curve(
        "white_innovation_response_curve_accepted_none",
        true,
        RefuteSuite::None,
        200_300,
    );
}

#[doc = "antecedent-calibration-group 2171 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.white_innovation_response_curve_accepted_cheap.v2_validation_cheap.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn white_innovation_response_curve_accepted_cheap() {
    assert_white_curve(
        "white_innovation_response_curve_accepted_cheap",
        true,
        RefuteSuite::Cheap,
        200_400,
    );
}

#[doc = "antecedent-calibration-group 2172 grid"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a__1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a_0_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.posterior_quantile.l95.white_innovation_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.a_1_h_1"]
#[doc = "antecedent-calibration-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#untempered_white_innovation_posterior all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.simultaneous_band.l95.white_innovation_response_curve_accepted_full.v2_validation_full.v2_structure_accepted.simultaneous"]
#[cfg(feature = "development")]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn white_innovation_response_curve_accepted_full() {
    assert_white_curve(
        "white_innovation_response_curve_accepted_full",
        true,
        RefuteSuite::Full,
        200_500,
    );
}

/// Simultaneous over-coverage at grid points 1 and 2 (0.974 / 0.968).
const BAYES_INTERVENTION_AR1_MEASURED: [[Option<f64>; 3]; 3] =
    [[None, None, None], [None, None, None], [Some(0.965), Some(0.974), Some(0.968)]];

// ---------------------------------------------------------------------------
// Observation-adjusted pair: Selected × OutcomeIndependentGiven([T])
// ---------------------------------------------------------------------------

fn observation_coverage(
    test: &'static str,
    rho: f64,
    seed_base: u64,
    measured: Option<&[[Option<f64>; GRID_POINTS]]>,
) {
    let horizons = [1u32];
    let labels = cell_labels(&DOSES, &horizons);
    let mut tallies =
        SurfaceTallies::for_record(test, "selected_series", "circular_block_se", None, &labels);
    let truth: Vec<f64> = DOSES.iter().map(|a| 1.0 + 2.0 * a).collect();
    let id = VariableId::from_raw;
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        let query = curve_query(&DOSES, &horizons).with_observation(
            ObservationSpec::Selected { latent: id(1), observed: id(1), indicator: id(2) },
            [ObservationAssumption::OutcomeIndependentGiven(Arc::from([id(0)]))],
        );
        run_study(
            selected_series(rho, seed),
            dag(&[(0, 1, 1, 0)]),
            query,
            InferenceMode::Frequentist,
            BOOT,
            seed,
        )
    });
    for (study, result) in &runs {
        let response = result.response().expect("observation-adjusted surface");
        assert_eq!(
            response.provenance_id.as_ref(),
            "estimate.temporal_response.observation_adjusted"
        );
        tallies.record_bound(study, result, &truth);
    }
    match measured {
        Some(measured) => assert_all_at(&tallies.all(), measured),
        None => assert_all(&tallies.all()),
    }
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_observation_selected_iid_nominal_95_coverage() {
    observation_coverage(
        "frequentist_temporal_observation_selected_iid_nominal_95_coverage",
        0.0,
        196_000,
        Some(&OBSERVATION_SELECTED_IID_MEASURED),
    );
}

/// Over-coverage of every cell at grid points 0 and 1.
const OBSERVATION_SELECTED_IID_MEASURED: [[Option<f64>; 3]; 4] = [
    [Some(0.988), Some(0.977), None],
    [Some(0.993), Some(0.969), None],
    [Some(0.985), Some(0.966), None],
    [Some(0.990), Some(0.965), None],
];

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_observation_selected_ar1_nominal_95_coverage() {
    observation_coverage(
        "frequentist_temporal_observation_selected_ar1_nominal_95_coverage",
        RHO_AR1,
        197_000,
        Some(&OBSERVATION_SELECTED_AR1_MEASURED),
    );
}

/// Over-coverage of `a = −1` at grid points 0 and 1 (0.995 / 0.974).
const OBSERVATION_SELECTED_AR1_MEASURED: [[Option<f64>; 3]; 4] = [
    [Some(0.995), Some(0.974), None],
    [Some(0.979), None, None],
    [Some(0.976), None, None],
    [Some(0.978), None, None],
];

// ---------------------------------------------------------------------------
// Observation-adjusted multi-step Sequence: Selected × OutcomeIndependentGiven([T])
// ---------------------------------------------------------------------------

/// Two-lag selected-outcome pair: `T ~ N(0, 0.8²)`, latent
/// `Y_s = 1 + 2 T_{s-1} + 1.5 T_{s-2} + e_s`, `P(R_s = 1) = logistic(0.4 + 0.8 T_{s-1})`;
/// unselected outcomes are recorded as 0. Selection depends only on `T_{s-1}`, so the
/// declared `OutcomeIndependentGiven([T])` (at the policy offset −1) holds.
///
/// The unfolded Sequence design regresses the pseudo-outcome on `T_{s-1}` and `T_{s-2}`,
/// so the selected-AIPW outcome nuisance conditions on both (the selection model keeps
/// the declared `T_{s-1}`). With the declared set alone the nuisance omitted `T_{s-2}`,
/// the pseudo-outcome regression was not orthogonal to the estimated selection
/// probability, and the iid band over-covered at the top of the acceptance band (0.983).
fn selected_two_lag_series(rho: f64, seed: u64) -> TimeSeriesData {
    let n = grid_n(N) + BURN;
    let t = gaussian_vec(n, 0.8, seed);
    let e = ar1_noise(n, rho, 0.5, mix_seed(stream_seed(seed, 0xE)));
    let mut coin = uniform(stream_seed(seed, 0x5E2));
    let mut y = vec![0.0; n];
    let mut r = vec![0.0; n];
    for s in 0..n {
        let latent = 1.0 + BETA[0] * lagged(&t, s, 1) + BETA[1] * lagged(&t, s, 2) + e[s];
        let p = 1.0 / (1.0 + (-(0.4 + 0.8 * lagged(&t, s, 1))).exp());
        if coin() < p {
            r[s] = 1.0;
            y[s] = latent;
        }
    }
    series(&[("t", &t), ("y", &y), ("r", &r)])
}

/// [`two_step_sequence`] under the selected pair (truth [`SEQUENCE_TRUTH`]). Every outer
/// replicate refits the selected-AIPW nuisance and every unfolded sequential mechanism on
/// the same resampled outcome-time tuples.
fn observation_sequence_coverage(
    test: &'static str,
    rho: f64,
    seed_base: u64,
    measured: Option<&[[Option<f64>; GRID_POINTS]]>,
) {
    let labels: Vec<String> = HORIZONS.iter().map(|h| format!("seq,h={h}")).collect();
    let mut tallies = SurfaceTallies::for_record(
        test,
        "selected_two_lag_series",
        "circular_block_se",
        None,
        &labels,
    );
    let id = VariableId::from_raw;
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        let query = intervention_query(two_step_sequence(), &HORIZONS).with_observation(
            ObservationSpec::Selected { latent: id(1), observed: id(1), indicator: id(2) },
            [ObservationAssumption::OutcomeIndependentGiven(Arc::from([id(0)]))],
        );
        run_study(
            selected_two_lag_series(rho, seed),
            dose_horizon_dag(),
            query,
            InferenceMode::Frequentist,
            BOOT,
            seed,
        )
    });
    for (study, result) in &runs {
        let response = result.response().expect("observation-adjusted Sequence");
        assert_eq!(
            response.provenance_id.as_ref(),
            "estimate.temporal_response.observation_adjusted"
        );
        tallies.record_bound(study, result, &SEQUENCE_TRUTH);
    }
    match measured {
        Some(measured) => assert_all_at(&tallies.all(), measured),
        None => assert_all(&tallies.all()),
    }
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_observation_sequence_iid_nominal_95_coverage() {
    observation_sequence_coverage(
        "frequentist_temporal_observation_sequence_iid_nominal_95_coverage",
        0.0,
        206_000,
        Some(&OBSERVATION_SEQUENCE_IID_MEASURED),
    );
}

/// Grid-point-0 over-coverage at `seq,h=1` (0.990); grid-point-1 `seq,h=1`/`seq,h=2`
/// (0.965 each) and simultaneous (0.971).
const OBSERVATION_SEQUENCE_IID_MEASURED: [[Option<f64>; 3]; 3] = [
    [Some(0.990), Some(0.965), None],
    [Some(0.975), Some(0.965), None],
    [Some(0.980), Some(0.971), None],
];

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_observation_sequence_ar1_nominal_95_coverage() {
    observation_sequence_coverage(
        "frequentist_temporal_observation_sequence_ar1_nominal_95_coverage",
        RHO_AR1,
        207_000,
        Some(&OBSERVATION_SEQUENCE_AR1_MEASURED),
    );
}

/// Over-coverage at grid point 0: `seq,h=1` 0.978, `seq,h=2` 0.983, simultaneous 0.979.
const OBSERVATION_SEQUENCE_AR1_MEASURED: [[Option<f64>; 3]; 3] =
    [[Some(0.978), None, None], [Some(0.983), None, None], [Some(0.979), None, None]];

// ---------------------------------------------------------------------------
// Horizon-dependent adjustment sets (identify.temporal_response.horizon_dependent)
// ---------------------------------------------------------------------------

fn horizon_dependent_coverage(
    test: &'static str,
    rho: f64,
    seed_base: u64,
    measured: Option<&[[Option<f64>; GRID_POINTS]]>,
) {
    let doses = [0.0, 1.0];
    let labels = cell_labels(&doses, &HORIZONS);
    let mut boot = SurfaceTallies::for_record(
        test,
        "horizon_dependent_series",
        "circular_block_se",
        None,
        &labels,
    );
    let truth: Vec<f64> = doses.iter().flat_map(|&a| [1.0 + 2.0 * a, 1.0 + a]).collect();
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        let data = horizon_dependent_series(rho, seed);
        let (study, result) = run_study(
            data.clone(),
            horizon_dependent_dag(),
            curve_query(&doses, &HORIZONS),
            InferenceMode::Frequentist,
            BOOT,
            seed,
        );
        if s == 0 {
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.code.as_ref() == "identify.temporal_response.horizon_dependent"),
                "the fixture must exercise horizon-dependent identification"
            );
            let per_horizon = result
                .response()
                .as_ref()
                .and_then(|r| r.horizon_identification.as_ref())
                .expect("I(h)");
            assert_eq!(
                per_horizon[0].adjustment.as_ref(),
                &[TemporalNodeKey { variable: VariableId::from_raw(2), offset: -1 }]
            );
            assert!(per_horizon[1].adjustment.is_empty());
        }
        let analytic_result = run(
            data,
            horizon_dependent_dag(),
            curve_query(&doses, &HORIZONS),
            InferenceMode::Frequentist,
            0,
            seed,
        );
        // Zero replicates publish no band: the analytic band would treat
        // lag-aligned rows as independent.
        assert!(
            pointwise(analytic_result.response().expect("surface")).is_none(),
            "zero replicates must not publish the analytic band"
        );
        (study, result)
    });
    for (study, result) in &runs {
        assert!(result.response().is_some(), "surface");
        boot.record_bound(study, result, &truth);
    }
    match measured {
        Some(measured) => assert_all_at(&boot.all(), measured),
        None => assert_all(&boot.all()),
    }
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_horizon_dependent_iid_nominal_95_coverage() {
    horizon_dependent_coverage(
        "frequentist_temporal_horizon_dependent_iid_nominal_95_coverage",
        0.0,
        198_000,
        None,
    );
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_horizon_dependent_ar1_nominal_95_coverage() {
    horizon_dependent_coverage(
        "frequentist_temporal_horizon_dependent_ar1_nominal_95_coverage",
        RHO_AR1,
        199_000,
        Some(&HORIZON_DEPENDENT_AR1_MEASURED),
    );
}

/// Grid-point-2 floor misses at `a = 1, h = 2` (0.939) and simultaneous (0.938).
const HORIZON_DEPENDENT_AR1_MEASURED: [[Option<f64>; 3]; 5] = [
    [None, None, None],
    [None, None, None],
    [None, None, None],
    [None, None, Some(0.939)],
    [None, None, Some(0.938)],
];

// ---------------------------------------------------------------------------
// TemporalCpdag / TemporalPag: per-completion atom bands
// ---------------------------------------------------------------------------
//
// The class response publishes an identified set of per-completion point surfaces
// and no class-level band. What carries an interval is each completion atom, whose
// band is calibrated here against that atom's own probability limit:
// - adjust {Z@-1}: 1 + 2a (Z blocks every backdoor);
// - adjust {} on the CPDAG (Z treated as a mediator of T): the population regression
//   E[Y | T_{-1} = a] = 1 + (2 + 1.5·Cov(Z,T)/Var(T))·a = 1 + (2 + 0.9/1.36)·a.

const CLASS_DOSES: [f64; 2] = [0.0, 1.0];

fn atom_adjustment(atom: &antecedent::result::StructuralResponseAtom) -> Vec<TemporalNodeKey> {
    atom.response
        .as_ref()
        .and_then(|r| r.horizon_identification.as_ref())
        .map(|h| h[0].adjustment.to_vec())
        .unwrap_or_default()
}

fn class_atom_coverage(
    class: &str,
    rho: f64,
    seed_base: u64,
    inference: &InferenceMode,
    replicates: u32,
) -> Vec<CoverageTally> {
    let label = noise_label(rho);
    let bayesian = matches!(inference, InferenceMode::Bayesian(_));
    let mode = if bayesian { "Bayesian credible" } else { "freq block-bootstrap" };
    let z_key = TemporalNodeKey { variable: VariableId::from_raw(2), offset: -1 };
    let mediator_slope = 2.0 + 1.5 * 0.6 / (0.36 + 1.0);
    let mut by_adjustment: Vec<(Vec<TemporalNodeKey>, SurfaceTallies)> = Vec::new();
    let runs = map_replicates(n_sim(), |s| {
        let seed = seed_base + s;
        let data = class_series(rho, seed, class == "pag");
        let query = curve_query(&CLASS_DOSES, &[1]);
        let result = if class == "pag" {
            run(data.clone(), class_pag(), query, inference.clone(), replicates, seed)
        } else {
            run(data.clone(), class_cpdag(), query, inference.clone(), replicates, seed)
        };
        // Sample mean of Z over the lag-aligned rows (anchor s = 1..n): the Bayesian
        // band is conditional on this covariate average.
        let z_bar = {
            let z = data_column(&data, 2);
            z[..z.len() - 1].iter().sum::<f64>() / (z.len() - 1) as f64
        };
        (result, z_bar)
    });
    for (result, z_bar) in &runs {
        let z_bar = *z_bar;
        let structural = result.structural_response.as_ref().expect("identified set");
        assert!(
            matches!(result.response().map(|r| &r.uncertainty), Some(ResponseUncertainty::None)),
            "the class response publishes no class-level band"
        );
        let mut seen_this_replicate: Vec<Vec<TemporalNodeKey>> = Vec::new();
        for atom in structural.atoms.iter().filter(|atom| atom.value.is_some()) {
            let adjustment = atom_adjustment(atom);
            // Completions sharing an adjustment set publish the identical band; count it
            // once per replicate so the tally's Monte Carlo error stays honest.
            if seen_this_replicate.contains(&adjustment) {
                continue;
            }
            seen_this_replicate.push(adjustment.clone());
            let adjusts_z = adjustment.contains(&z_key);
            let truth: Vec<f64> = CLASS_DOSES
                .iter()
                .map(|a| {
                    if adjusts_z {
                        1.0 + 2.0 * a + if bayesian { 1.5 * z_bar } else { 0.0 }
                    } else {
                        1.0 + mediator_slope * a
                    }
                })
                .collect();
            let position = by_adjustment.iter().position(|(adj, _)| *adj == adjustment);
            // A completion atom's band is a per-completion interval, not the class
            // response's reported interval (`none`): these tallies emit no record.
            let index = position.unwrap_or_else(|| {
                let name = format!(
                    "{mode} Temporal{} atom adjust={} {label}",
                    if class == "pag" { "Pag" } else { "Cpdag" },
                    if adjusts_z { "{Z@-1}" } else { "{}" }
                );
                by_adjustment.push((
                    adjustment.clone(),
                    SurfaceTallies::new(&name, &cell_labels(&CLASS_DOSES, &[1])),
                ));
                by_adjustment.len() - 1
            });
            by_adjustment[index].1.record(atom.response.as_ref().expect("atom band"), &truth);
        }
    }
    assert!(!by_adjustment.is_empty(), "no identified completion atom");
    if class == "cpdag" {
        assert_eq!(by_adjustment.len(), 2, "the CPDAG fixture must keep two distinct completions");
    }
    by_adjustment.iter().flat_map(|(_, tallies)| tallies.all()).collect()
}

fn data_column(data: &TimeSeriesData, variable: u32) -> Vec<f64> {
    use antecedent_data::TableView;
    match data.column(VariableId::from_raw(variable)).unwrap() {
        antecedent_data::ColumnView::Float64(column) => column.values.to_vec(),
        _ => panic!("float column"),
    }
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_cpdag_response_atom_iid_nominal_95_coverage() {
    assert_all(&class_atom_coverage("cpdag", 0.0, 200_000, &InferenceMode::Frequentist, BOOT));
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_cpdag_response_atom_ar1_nominal_95_coverage() {
    assert_all_at(
        &class_atom_coverage("cpdag", RHO_AR1, 201_000, &InferenceMode::Frequentist, BOOT),
        &CPDAG_ATOM_AR1_MEASURED,
    );
}

/// Empty-adjustment atom: grid-point-1 `a = 0` (0.940), grid-point-2 `a = 1` (0.937).
const CPDAG_ATOM_AR1_MEASURED: [[Option<f64>; 3]; 6] = [
    [None, Some(0.940), None],
    [None, None, Some(0.937)],
    [None, None, None],
    [None, None, None],
    [None, None, None],
    [None, None, None],
];

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_pag_response_atom_iid_nominal_95_coverage() {
    assert_all_at(
        &class_atom_coverage("pag", 0.0, 204_000, &InferenceMode::Frequentist, BOOT),
        &PAG_ATOM_IID_MEASURED,
    );
}

/// `{Z@-1}` pointwise over-coverage at grid point 0 (0.966 / 0.966).
const PAG_ATOM_IID_MEASURED: [[Option<f64>; 3]; 3] =
    [[Some(0.966), None, None], [Some(0.966), None, None], [None, None, None]];

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn frequentist_temporal_pag_response_atom_ar1_nominal_95_coverage() {
    assert_all(&class_atom_coverage("pag", RHO_AR1, 202_000, &InferenceMode::Frequentist, BOOT));
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn bayesian_temporal_cpdag_response_atom_iid_nominal_95_coverage() {
    assert_all_at(
        &class_atom_coverage("cpdag", 0.0, 203_000, &bayes(), 0),
        &BAYES_CPDAG_ATOM_IID_MEASURED,
    );
}

/// `{Z@-1}` atom after the empty-adjustment atom: `a = 0` 0.934, simultaneous 0.937.
const BAYES_CPDAG_ATOM_IID_MEASURED: [[Option<f64>; 3]; 6] = [
    [None, None, None],
    [None, None, None],
    [None, None, None],
    [Some(0.934), None, None],
    [None, None, None],
    [Some(0.937), None, None],
];

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn bayesian_temporal_pag_response_atom_iid_nominal_95_coverage() {
    assert_all(&class_atom_coverage("pag", 0.0, 205_000, &bayes(), 0));
}
