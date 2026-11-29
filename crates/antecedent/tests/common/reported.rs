//! The interval a study result reports by default, read the way a consumer
//! reads it, plus the same construction at the calibration gate's level.
//!
//! The facade publishes every interval at 0.95 unless the caller asks for
//! another level ([`REPORTED_LEVEL`]; `IntervalBinding::level`,
//! `ContinuousResponseOptions::confidence_level`, the posterior `q025`/`q975`
//! summaries). The mixture-interval gate measures at 0.90 ([`GATE_LEVEL`]). The
//! `calibration_*` coverage tests score both levels from the same replicates:
//!
//! * a normal interval `est ± z·se` is re-formed at 0.90 from the reported SE
//!   (the 0.95 bounds are checked to be `est ± z_0.975·se` first, so the
//!   0.90 interval is the facade's own construction);
//! * a posterior-quantile interval is re-formed from the effect draws with the
//!   summaries' rounding rule (checked against `q025` / `q975` at 0.95);
//! * a Bayesian response's credible interval or band is re-formed at 0.90
//!   from the draws the estimator retains on it (`CredibleDraws`) under the
//!   estimator's own exchangeable-rank rule (checked to reproduce the
//!   published endpoints at 0.95 exactly), so one execution scores both levels.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    dead_code,
    reason = "each integration test binary includes this module and uses a subset of it"
)]

use antecedent::StudyResult;
use antecedent_core::{ResponseIdentification, ResponseUncertainty, ResponseValue};

use super::calibration::{Z90, normal_interval};

/// Level every facade interval is published at by default.
///
/// Re-exported from the harness, not restated: `common::calibration` owns the
/// levels and their critical values, and every suite that scores "the reported
/// interval" must mean the same one.
pub use super::calibration::{REPORTED_LEVEL, Z95};

/// Level of the calibration gate.
pub const GATE_LEVEL: f64 = 0.9;

/// The published numerical result at one response coordinate.
#[derive(Clone, Copy)]
pub enum ResponseCoordinate {
    Point(f64),
    Envelope(f64, f64),
}

/// Numerical coordinates of a response in publication order.
pub fn response_coordinates(result: &StudyResult) -> Vec<ResponseCoordinate> {
    let response = result.response().expect("a published response");
    let points = match &response.estimate {
        ResponseIdentification::PartiallyIdentified(ResponseValue::Envelope(envelope)) => {
            assert_eq!(envelope.lower.len(), envelope.upper.len(), "matching envelope endpoints");
            return envelope
                .lower
                .iter()
                .zip(envelope.upper.iter())
                .map(|(&lo, &hi)| ResponseCoordinate::Envelope(lo, hi))
                .collect();
        }
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(point)) => {
            std::slice::from_ref(point)
        }
        ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) => mean,
        ResponseIdentification::PointIdentified(
            ResponseValue::Jacobian { values, .. } | ResponseValue::Vector(values),
        ) => values,
        other => panic!("expected published points or envelope coordinates, got {other:?}"),
    };
    points.iter().copied().map(ResponseCoordinate::Point).collect()
}

/// Marginal intervals as published, in the same order as the point coordinates.
pub fn published_response_bounds(result: &StudyResult) -> Vec<(f64, f64)> {
    let response = result.response().expect("a published response");
    let (level, bounds) = match &response.uncertainty {
        ResponseUncertainty::Scalar { level, lower, upper, .. } => (*level, vec![(*lower, *upper)]),
        ResponseUncertainty::PointwiseBand { level, lower, upper, .. } => {
            assert_eq!(lower.len(), upper.len(), "matching pointwise endpoints");
            (*level, lower.iter().copied().zip(upper.iter().copied()).collect())
        }
        other => panic!("expected a published scalar interval or pointwise band, got {other:?}"),
    };
    assert_eq!(level.to_bits(), REPORTED_LEVEL.to_bits(), "the scored level is published");
    bounds
}

/// Replicate count of a test whose tallies are strongly dependent, floored at
/// `floor` unless the caller set `ANTECEDENT_CALIBRATION_NSIM` explicitly.
///
/// The coordinates of a pointwise band are nearly the same event: one
/// replicate's fit moves every coordinate together, so a band test applies the
/// `level ± 3·MCSE` acceptance band to ten strongly dependent tallies at once
/// and a high or low block of 400 seeds trips several of them together. Such a
/// test measures at [`super::calibration::PRECISION_N_SIM`] or more instead,
/// where the harness also enforces the one-sided precision floor. That is a
/// tighter gate than the default count, never a widened tolerance.
#[must_use]
pub fn n_sim_at_least(floor: u32) -> u32 {
    if std::env::var_os("ANTECEDENT_CALIBRATION_NSIM").is_some() {
        super::calibration::n_sim()
    } else {
        super::calibration::n_sim().max(floor)
    }
}

/// Two-sided normal critical value for the two supported levels.
#[must_use]
pub fn z_for(level: f64) -> f64 {
    if (level - REPORTED_LEVEL).abs() < 1e-12 {
        Z95
    } else if (level - GATE_LEVEL).abs() < 1e-12 {
        Z90
    } else {
        panic!("no critical value tabulated for level {level}")
    }
}

/// `est ± z(level)·se`, or `None` when either is not finite / `se <= 0`.
///
/// The level-taking face of [`super::calibration::normal_interval`], which is
/// the one body that forms a normal interval in these suites.
#[must_use]
pub fn normal_at(est: f64, se: f64, level: f64) -> Option<(f64, f64)> {
    normal_interval(est, Some(se), z_for(level))
}

/// SE behind a scalar Frequentist result's reported interval: the bootstrap
/// SE when bootstrap replicates succeeded, otherwise the analytic SE. This is
/// the rule `execute_helpers` uses to choose the interval method.
#[must_use]
pub fn scalar_reported_se(result: &StudyResult) -> (f64, &'static str) {
    match result
        .estimate()
        .as_effect()
        .unwrap()
        .se_bootstrap()
        .filter(|s| s.is_finite() && *s > 0.0)
    {
        Some(se)
            if result
                .estimate()
                .as_effect()
                .unwrap()
                .uncertainty
                .bootstrap
                .replicates_ok
                .unwrap_or(0)
                > 0 =>
        {
            (se, "bootstrap_se")
        }
        _ => (result.estimate().as_effect().unwrap().se_analytic(), "analytic_se"),
    }
}

/// `[reported, gate]` intervals of one coordinate.
pub type IntervalPair = [Option<(f64, f64)>; 2];

/// Reported (0.95) and gate-level (0.90) normal intervals of a scalar result.
#[must_use]
pub fn scalar_normal_pair(result: &StudyResult) -> [Option<(f64, f64)>; 2] {
    let (se, _) = scalar_reported_se(result);
    [
        normal_at(result.estimate().as_effect().unwrap().ate, se, REPORTED_LEVEL),
        normal_at(result.estimate().as_effect().unwrap().ate, se, GATE_LEVEL),
    ]
}

/// Read the scalar interval at the level that the Rust result publishes.
pub fn published_scalar_interval(
    result: &StudyResult,
    posterior_column: Option<usize>,
) -> Option<(f64, f64)> {
    if let Some(column) = posterior_column {
        let posterior = result.posterior.as_ref().expect("a published scalar posterior");
        return Some((posterior.summaries.q025[column], posterior.summaries.q975[column]));
    }
    let estimate = result.estimate().as_effect().expect("a published scalar effect");
    antecedent::PublishedScalarUncertainty::select(estimate).interval(estimate)
}

/// Equal-tailed interval of `draws` at `level` under the type-7 interpolated
/// rule [`antecedent_prob::PosteriorDraws::summarize`] publishes posterior
/// `q025`/`q975` summaries with (fixed at `(0.025, 0.975)`, i.e. 0.95;
/// `crates/antecedent-prob/src/posterior.rs`, `quantile_type7_sorted`).
///
/// This is the one place in this suite the posterior credible interval is
/// re-derived from draws, so it uses the same rule and kernel as the
/// producer (`antecedent_stats::equal_tail_interval_sorted` with
/// `QuantileRule::Interpolated`) rather than [`quantile_interval`]'s simpler
/// nearest-rank rule, which [`posterior_pair`]'s own reproduction check
/// showed no longer matches it bit-for-bit.
#[must_use]
fn published_quantile_interval(draws: &[f64], level: f64) -> Option<(f64, f64)> {
    let mut sorted: Vec<f64> = draws.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.len() < 2 {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    Some(antecedent_stats::equal_tail_interval_sorted(
        &sorted,
        level,
        antecedent_stats::QuantileRule::Interpolated,
    ))
}

/// Reported posterior interval of column `col` (`q025`, `q975`) and the same
/// equal-tailed rule at the gate level from the draws.
///
/// # Panics
///
/// When the draw-level 0.95 rule does not reproduce the published summaries,
/// i.e. the 0.90 interval would not be the facade's construction.
#[must_use]
pub fn posterior_pair(result: &StudyResult, col: usize) -> [Option<(f64, f64)>; 2] {
    let Some(posterior) = result.posterior.as_ref() else {
        return [None, None];
    };
    let reported = (posterior.summaries.q025[col], posterior.summaries.q975[col]);
    let Ok(draws) = posterior.draws.column(col) else {
        return [Some(reported), None];
    };
    let rebuilt = published_quantile_interval(draws, REPORTED_LEVEL);
    if let Some((lo, hi)) = rebuilt {
        assert!(
            (lo - reported.0).abs() <= 1e-9 * lo.abs().max(1.0)
                && (hi - reported.1).abs() <= 1e-9 * hi.abs().max(1.0),
            "posterior summaries [{}, {}] are not the equal-tailed draw quantiles [{lo}, {hi}]",
            reported.0,
            reported.1
        );
    }
    [Some(reported), published_quantile_interval(draws, GATE_LEVEL)]
}

/// Scalar response interval `(lower, upper)` with its level and SE.
#[must_use]
pub fn response_scalar(result: &StudyResult) -> Option<(f64, f64, f64, f64)> {
    match result.response()?.uncertainty {
        ResponseUncertainty::Scalar { standard_error, level, lower, upper, .. } => {
            Some((lower, upper, level, standard_error))
        }
        _ => None,
    }
}

/// Pointwise band `(lower, upper, level)` of a response surface.
#[must_use]
pub fn response_band(result: &StudyResult) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    match &result.response()?.uncertainty {
        ResponseUncertainty::PointwiseBand { level, lower, upper, .. } => {
            Some((lower.to_vec(), upper.to_vec(), *level))
        }
        _ => None,
    }
}

/// Equal-tailed interval of a Bayesian response's retained `draws` at `level`
/// under the rule the response estimator publishes with: exchangeable-rank
/// (Hyndman–Fan type 6) quantiles of the `total_cmp`-sorted draws
/// (`antecedent-estimate`, `summarize_scalar_draws` and
/// `summarize_linear_response_draws`, both
/// `antecedent_stats::equal_tail_interval_sorted(.., QuantileRule::ExchangeableRank)`).
///
/// Not [`published_quantile_interval`]: the posterior `q025`/`q975` summaries
/// are type-7 interpolated and a response interval is not, and neither rule
/// is silently substituted for the other.
#[must_use]
fn response_quantile_interval(draws: &[f64], level: f64) -> Option<(f64, f64)> {
    if draws.len() < 2 || draws.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut sorted = draws.to_vec();
    sorted.sort_by(f64::total_cmp);
    Some(antecedent_stats::equal_tail_interval_sorted(
        &sorted,
        level,
        antecedent_stats::QuantileRule::ExchangeableRank,
    ))
}

/// Reported and gate-level intervals of every coordinate of a Bayesian
/// response's credible scalar interval or pointwise band, the gate level
/// re-summarized from the draws the estimator retained on the uncertainty.
///
/// `None` when the result carries neither a scalar interval nor a pointwise
/// band; otherwise one `[reported, gate]` pair per coordinate.
///
/// # Panics
///
/// When the published level is not [`REPORTED_LEVEL`], when a credible
/// interval retained no draws (the 0.90 interval could then not be the
/// estimator's construction), or when re-summarizing the retained draws at
/// [`REPORTED_LEVEL`] does not reproduce the published endpoints *exactly*:
/// the retained vector must be the one the endpoints were taken from.
#[must_use]
pub fn response_posterior_pairs(result: &StudyResult) -> Option<Vec<IntervalPair>> {
    let uncertainty = &result.response()?.uncertainty;
    let (level, published): (f64, Vec<(f64, f64)>) = match uncertainty {
        ResponseUncertainty::Scalar { level, lower, upper, .. } => (*level, vec![(*lower, *upper)]),
        ResponseUncertainty::PointwiseBand { level, lower, upper, .. } => {
            (*level, lower.iter().copied().zip(upper.iter().copied()).collect())
        }
        _ => return None,
    };
    assert!((level - REPORTED_LEVEL).abs() < 1e-12, "published level {level}");
    let draws = uncertainty
        .credible_draws()
        .expect("a Bayesian response's credible interval retains the draws it was taken from");
    assert_eq!(draws.n_coordinates(), published.len(), "one draw column per coordinate");
    Some(
        published
            .into_iter()
            .enumerate()
            .map(|(j, (lo, hi))| {
                let column = draws.column(j).expect("coordinate in range");
                let rebuilt = response_quantile_interval(column, REPORTED_LEVEL);
                assert!(
                    rebuilt == Some((lo, hi)),
                    "coordinate {j}: the published interval [{lo}, {hi}] is not the \
                     exchangeable-rank quantiles {rebuilt:?} of the retained draws"
                );
                [Some((lo, hi)), response_quantile_interval(column, GATE_LEVEL)]
            })
            .collect(),
    )
}

/// Reported and gate-level intervals of a Frequentist scalar response whose
/// interval is `value ± z·se` (checked).
///
/// # Panics
///
/// When the reported interval is not at [`REPORTED_LEVEL`] or not symmetric
/// `± z_0.975·se` around its midpoint.
#[must_use]
pub fn response_normal_pair(result: &StudyResult) -> [Option<(f64, f64)>; 2] {
    let Some((lower, upper, level, se)) = response_scalar(result) else {
        return [None, None];
    };
    assert!((level - REPORTED_LEVEL).abs() < 1e-12, "response interval level {level}");
    let mid = 0.5 * (lower + upper);
    assert!(
        ((upper - lower) - 2.0 * Z95 * se).abs() <= 1e-9 * (1.0 + se),
        "response interval [{lower}, {upper}] is not ± z·se with se={se}"
    );
    [Some((lower, upper)), normal_at(mid, se, GATE_LEVEL)]
}

/// Record `[reported, gate]` intervals into the matching pair of tallies.
pub fn record_pair(
    tallies: &mut [super::calibration::CoverageTally; 2],
    intervals: [Option<(f64, f64)>; 2],
    truth: f64,
) {
    for (tally, interval) in tallies.iter_mut().zip(intervals) {
        tally.record(interval, truth);
    }
}

/// Skip a replicate in both tallies.
pub fn skip_pair(tallies: &mut [super::calibration::CoverageTally; 2]) {
    for tally in tallies.iter_mut() {
        tally.skip();
    }
}

/// Gate every tally, printing every line before failing on any of them.
/// `measured[i] = Some([m0, m1, m2])` asserts tally `i` as a named boundary cell
/// against its measured coverage at each sample-size grid point; `None` asserts it
/// at nominal.
///
/// # Panics
///
/// When any tally fails its gate.
pub fn gate(
    tallies: &[super::calibration::CoverageTally],
    measured: &[Option<[f64; super::calibration::GRID_POINTS]>],
) {
    assert_eq!(tallies.len(), measured.len(), "one gate entry per tally");
    let failures: Vec<String> = tallies
        .iter()
        .zip(measured)
        .filter_map(|(tally, measured)| {
            std::panic::catch_unwind(|| match measured {
                Some(m) => tally.assert_boundary_at(m.map(Some)),
                None => tally.assert(),
            })
            .err()
            .map(|e| {
                e.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// Gate every tally per sample-size grid point.
///
/// `measured[i] = [m0, m1, m2]`: `Some(m)` at a point names that tally a
/// boundary held to `m`; `None` gates it at nominal. A record is a boundary
/// over its whole range when any point is.
///
/// # Panics
///
/// When any tally fails its gate.
pub fn gate_at(
    tallies: &[super::calibration::CoverageTally],
    measured: &[[Option<f64>; super::calibration::GRID_POINTS]],
) {
    assert_eq!(tallies.len(), measured.len(), "one gate entry per tally");
    let failures: Vec<String> = tallies
        .iter()
        .zip(measured)
        .filter_map(|(tally, measured)| {
            std::panic::catch_unwind(|| tally.assert_boundary_at(*measured)).err().map(|e| {
                e.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("; "));
}
