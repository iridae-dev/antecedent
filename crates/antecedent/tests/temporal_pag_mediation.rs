//! Natural mediation on one series under a supplied `TemporalPag`, run through the compiled
//! route and checked against the effects computed from the structural equations that generated
//! the series.
//!
//! The template is unfolded over the window the pulse and its outcome need, each stationary
//! MAG completion is read through the ADMGs that share its MAG, and the identified functionals
//! are evaluated on the lag-aligned window table with circular blocks of consecutive windows.
//! The expected values below come from the generating equations, not from the engine.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test fixtures: small exact indices, levels and enumerated probabilities"
)]

use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, ExecutionContext, Lag, MediationContrast, MediationQuery, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::TemporalPag;

const C: u32 = 0;
const X: u32 = 1;
const W: u32 = 2;
const M: u32 = 3;
const Y: u32 = 4;

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn bern(p: f64, level: usize) -> f64 {
    if level == 1 { p } else { 1.0 - p }
}

// The generating equations. `x` is the treatment of the period it is read in.
fn p_w(w: usize) -> f64 {
    bern(0.35, w)
}
fn p_m(m: usize, x: usize, w: usize) -> f64 {
    bern(0.15 + 0.4 * x as f64 + 0.3 * w as f64, m)
}
fn p_y(y: usize, x: usize, m: usize) -> f64 {
    bern(0.1 + 0.2 * x as f64 + 0.3 * m as f64 + 0.2 * (x * m) as f64, y)
}
fn p_m_given(m: usize, x: usize) -> f64 {
    (0..2).map(|w| p_w(w) * p_m(m, x, w)).sum()
}

/// `E[Y(1, M(0))] - E[Y(0, M(0))]`.
fn structural_direct() -> f64 {
    (0..2).map(|m| p_m_given(m, 0) * (p_y(1, 1, m) - p_y(1, 0, m))).sum()
}

/// `c(t-1) -> x(t)`, `x -> m`, `w -> m`, `m -> y`, `x -> y` within a period: every edge into
/// `m` and `y` and out of `x` is visible because `c` points into `x` and `w` into `m`.
fn lagged_template() -> TemporalPag {
    let mut graph = TemporalPag::empty();
    let c1 = graph.add_lagged(var(C), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(var(X), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(var(W), Lag::CONTEMPORANEOUS).unwrap();
    let m0 = graph.add_lagged(var(M), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(var(Y), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    graph
}

/// Deterministic uniform draws (splitmix64).
struct Draws(u64);

impl Draws {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn flip(&mut self, p: f64) -> f64 {
        f64::from(self.unit() < p)
    }
}

fn frame(columns: [&[f64]; 5]) -> TimeSeriesData {
    TimeSeriesData::from_f64_columns(
        [
            ("c", columns[0]),
            ("x", columns[1]),
            ("w", columns[2]),
            ("m", columns[3]),
            ("y", columns[4]),
        ],
        1,
    )
    .unwrap()
}

/// A series whose treatment follows the previous period's `c` and whose other variables follow
/// the generating equations within the period.
fn lagged_series(len: usize, seed: u64) -> TimeSeriesData {
    let mut draws = Draws(seed);
    let (mut c, mut x, mut w, mut m, mut y) =
        (vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    for t in 0..len {
        c[t] = draws.flip(0.45);
        w[t] = draws.flip(0.35);
        let previous = if t == 0 { 0.0 } else { c[t - 1] };
        x[t] = draws.flip(0.25 + 0.5 * previous);
        m[t] = draws.flip(0.15 + 0.4 * x[t] + 0.3 * w[t]);
        y[t] = draws.flip(0.1 + 0.2 * x[t] + 0.3 * m[t] + 0.2 * x[t] * m[t]);
    }
    frame([&c, &x, &w, &m, &y])
}

fn query(contrast: MediationContrast) -> MediationQuery {
    MediationQuery::binary(var(X), var(Y), [var(M)], contrast)
}

fn study(
    series: TimeSeriesData,
    graph: TemporalPag,
    query: MediationQuery,
    inference: InferenceMode,
    replicates: u32,
) -> Study {
    Study::series(series)
        .graph(graph)
        .query(CausalQuery::Mediation(query))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap()
}

/// Block Bayesian bootstrap recovers the structural direct effect within 0.01 and brackets the
/// identified-set bounds.
#[test]
fn the_bayesian_bootstrap_shares_one_weight_per_block_into_an_identified_set_interval() {
    let ctx = ExecutionContext::for_tests(74);
    let series = lagged_series(20_000, 29);
    let inference = InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200));
    let result =
        study(series, lagged_template(), query(MediationContrast::NaturalDirect), inference, 0)
            .run(&ctx)
            .unwrap();
    assert!((result.effect() - structural_direct()).abs() < 0.01, "{}", result.effect());
    // Two candidate ADMGs identify the direct effect by different functionals, so the result is
    // an identified set whose interval comes from the Dirichlet draws of every candidate,
    // each draw shared across a block of consecutive windows.
    let mixture = result.structural_response.as_ref().expect("the identified-set mixture");
    let interval = mixture.identified_set_interval.as_ref().expect("an identified-set interval");
    assert!(interval.lower <= interval.bound_lower && interval.bound_upper <= interval.upper);
    assert!(
        interval.lower - 0.03 <= structural_direct()
            && structural_direct() <= interval.upper + 0.03,
        "[{}, {}] against {}",
        interval.lower,
        interval.upper,
        structural_direct()
    );
}
