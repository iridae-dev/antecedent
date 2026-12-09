//! Engineering tests of the surface `temporal_response_measurement.rs` covers. `temporal_response_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::{InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention, Lag,
    MechanismOverride, ResponseFunctional, ResponseQuery, ResponseUncertainty, TemporalPolicy,
    TemporalResponseSpec, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalDag, ensure_lagged};
use common::measurement::{ar1_noise, grid_n, mix_seed, stream_seed};

const N: usize = 160;
const BURN: usize = 10;
const LEVEL: f64 = 0.95;
const BOOT: u32 = 199;
/// Lag-1 and lag-2 treatment effects of the dose × horizon DGP.
const BETA: [f64; 2] = [2.0, 1.5];

// ---------------------------------------------------------------------------
// Harness helpers
// ---------------------------------------------------------------------------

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

fn diagnostic<'a>(response: &'a antecedent_core::CausalResponse, id: &str) -> Option<&'a [f64]> {
    response.support.diagnostics.iter().find(|d| d.id.as_ref() == id).map(|d| d.values.as_ref())
}

fn pointwise(response: &antecedent_core::CausalResponse) -> Option<(Vec<f64>, Vec<f64>)> {
    match &response.uncertainty {
        ResponseUncertainty::PointwiseBand { lower, upper, level, .. }
            if level.to_bits() == LEVEL.to_bits() =>
        {
            Some((lower.to_vec(), upper.to_vec()))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// DGPs
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Frequentist TemporalDag ResponseCurve / InterventionResponse
// ---------------------------------------------------------------------------

const DOSES: [f64; 3] = [-1.0, 0.0, 1.0];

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
    assert_eq!(long[0].to_bits(), long[2].min((long[3] / 3.0).floor()).to_bits(), "{long:?}");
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

// ---------------------------------------------------------------------------
// Bayesian TemporalDag InterventionResponse
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Observation-adjusted pair: Selected × OutcomeIndependentGiven([T])
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Observation-adjusted multi-step Sequence: Selected × OutcomeIndependentGiven([T])
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Horizon-dependent adjustment sets (identify.temporal_response.horizon_dependent)
// ---------------------------------------------------------------------------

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
