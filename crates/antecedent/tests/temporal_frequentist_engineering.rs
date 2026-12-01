//! Engineering tests of the surface `temporal_frequentist.rs` covers. `temporal_frequentist.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    unused_doc_comments,
    reason = "calibration declarations on macro invocations are read from the source text"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::estimate::TemporalMediationUncertainty;
use antecedent::{InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, DiagnosticSeverity, ExecutionContext, MediationContrast,
};
use antecedent_data::TimeSeriesData;
use antecedent_estimate::CircularBlockFamily;
use antecedent_graph::TemporalDag;
use common::driven_dgp::{
    A, B, BETA, C, Scenario, mediation_dag, mediation_query, mediation_series, pulse,
    pulse_dag, pulse_series,
};
use common::{fixtures, persistent_dgp};

const IID_160: Scenario = Scenario { label: "iid n=160", rho: 0.0, n: 160, seed: 100_000 };
const AR05_160: Scenario =
    Scenario { label: "AR(1) rho=0.5 n=160", rho: 0.5, n: 160, seed: 200_000 };

fn run(
    data: TimeSeriesData,
    graph: TemporalDag,
    query: CausalQuery,
    boot: u32,
    seed: u64,
) -> StudyResult {
    run_study(data, graph, query, boot, seed).1
}

/// [`run`], returning the study as well (coverage records bind to it).
fn run_study(
    data: TimeSeriesData,
    graph: TemporalDag,
    query: CausalQuery,
    boot: u32,
    seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph(graph)
        .query(query)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(boot)
        .build()
        .unwrap();
    let result = study.run(&ExecutionContext::for_tests(seed)).unwrap();
    (study, result)
}

fn has_diagnostic(result: &StudyResult, code: &str) -> bool {
    result.diagnostics.iter().any(|d| d.code.as_ref() == code)
}

const SHORT_SERIES: &str = "estimate.temporal.circular_block_se.short_series";

/// AR(1) ρ = 0.9 residuals at n = 60 and 160 on the MA(3)-treatment designs:
/// short, strongly autocorrelated series whose estimating score still forgets
/// within a few lags. Coverage is nominal (`short_series_measurement`), so
/// these are gated; the short-series warning fires on part of the n = 60
/// replicates (the single-window and mediation thresholds sit above their
/// effective rows) and on almost none at n = 160, and its rate is reported.
const AR09_160: Scenario =
    Scenario { label: "AR(1) rho=0.9 n=160", rho: 0.9, n: 160, seed: 510_000 };

// Boundary records: an AR(1) treatment as well as residual at n = 60 (ρ = 0.9;
// ρ = 0.95 for multi-step Sustained, whose two-lag contrast averages over more
// of the memory), so the estimating score is itself close to AR(1)(ρ²) and the
// series holds only a handful of its memory spans. No block length or fixed-b
// correction reaches nominal coverage there (0.76-0.83 measured at 2000
// replicates); the runtime warns on (nearly) every replicate, and coverage is
// recorded.

#[test]
fn temporal_dag_pulse_publishes_circular_block_se_only() {
    let result = run(
        pulse_series(IID_160, 7, false),
        pulse_dag(false),
        CausalQuery::TemporalEffect(pulse(1)),
        24,
        7,
    );
    let diag = result
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == "estimate.temporal.circular_block_se")
        .expect("the single-window Frequentist path must record its circular-block SE");
    // 159 lag-aligned rows: ⌈159^(1/3)⌉ = 6 beats the two-slice unfolded window.
    assert!(diag.message.contains("circular-block length 6"), "{}", diag.message);
    assert!(diag.message.contains("n=159 lag-aligned rows"), "{}", diag.message);
    let est = &result.estimate();
    assert!(est.as_effect().unwrap().se_bootstrap().is_some_and(|se| se.is_finite() && se > 0.0));
    assert!(
        est.as_effect().unwrap().se_analytic().is_nan(),
        "the iid OLS SE must not be published on lagged rows"
    );
    assert_eq!(est.as_effect().unwrap().uncertainty.bootstrap.replicates_ok, Some(24));
    // The point estimate recovers the population truth to within four of its own
    // calibrated standard errors (a biased or mis-lagged estimate fails this).
    let pulse_se = est.as_effect().unwrap().se_bootstrap().unwrap();
    assert!(
        (est.as_effect().unwrap().ate - BETA).abs() < 4.0 * pulse_se,
        "pulse ate {} vs truth {BETA} (se {pulse_se})",
        est.as_effect().unwrap().ate
    );
    assert!(!has_diagnostic(&result, "estimate.temporal.circular_block_se.short_series"));

    // Without replicates there is no calibrated SE, and the result says so.
    let bare = run(
        pulse_series(IID_160, 7, false),
        pulse_dag(false),
        CausalQuery::TemporalEffect(pulse(1)),
        0,
        7,
    );
    assert!(bare.estimate().as_effect().unwrap().se_bootstrap().is_none());
    assert!(bare.estimate().as_effect().unwrap().se_analytic().is_nan());
    assert!(
        (bare.estimate().as_effect().unwrap().ate - est.as_effect().unwrap().ate).abs() < 1e-12
    );
    let bare_diag = bare
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == "estimate.temporal.circular_block_se")
        .unwrap();
    assert!(bare_diag.message.contains("request bootstrap_replicates"), "{}", bare_diag.message);
}

#[test]
fn temporal_mediation_shares_one_block_replicate_across_contrasts() {
    let result = run(
        mediation_series(AR05_160, 3),
        mediation_dag(),
        mediation_query(MediationContrast::Total),
        24,
        3,
    );
    assert!(has_diagnostic(&result, "estimate.temporal.circular_block_se"));
    assert!(
        result.estimate().as_effect().unwrap().se_analytic().is_nan(),
        "iid Total SE must be withheld by default"
    );
    let slice = &result.mediation_grid().unwrap().slices[0];
    let TemporalMediationUncertainty::FrequentistBlockBootstrap { requested, block } =
        &slice.uncertainty
    else {
        panic!("expected shared circular-block uncertainty, got {:?}", slice.uncertainty);
    };
    assert_eq!(*requested, block.total);
    assert_eq!(result.estimate().as_effect().unwrap().se_bootstrap(), block.total);
    assert_eq!(block.replicates_attempted, 24);
    for se in [block.total, block.direct, block.mediated] {
        assert!(se.is_some_and(|se| se.is_finite() && se > 0.0));
    }
    // Each contrast's point estimate sits within four of its own block SEs of the
    // population value (C + A*B, C, A*B).
    let points = &slice.estimate;
    for (point, se, truth) in [
        (points.total, block.total, C + A * B),
        (points.direct, block.direct, C),
        (points.mediated, block.mediated, A * B),
    ] {
        let (point, se) = (point.unwrap(), se.unwrap());
        assert!((point - truth).abs() < 4.0 * se, "point {point} vs truth {truth} (se {se})");
    }
    // The mediated and direct parts add to the total.
    assert!(
        (points.total.unwrap() - points.direct.unwrap() - points.mediated.unwrap()).abs() < 1e-9
    );

    // No replicates: every iid analytic SE stays NaN and no interval is claimed.
    let none = run(
        mediation_series(AR05_160, 3),
        mediation_dag(),
        mediation_query(MediationContrast::Direct),
        0,
        3,
    );
    assert!(none.estimate().as_effect().unwrap().se_analytic().is_nan());
    assert!(none.estimate().as_effect().unwrap().se_bootstrap().is_none());
    assert!(matches!(
        none.mediation_grid().unwrap().slices[0].uncertainty,
        TemporalMediationUncertainty::FrequentistPointwise { standard_error: None }
    ));
}

/// The effective rows printed by the `estimate.temporal.circular_block_se`
/// provenance, and whether the short-series warning fired.
fn short_series_state(result: &StudyResult) -> (f64, bool) {
    const KEY: &str = "score effective rows ";
    let message = &result
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == "estimate.temporal.circular_block_se")
        .expect("circular-block provenance")
        .message;
    let rest = &message[message.find(KEY).expect("effective rows") + KEY.len()..];
    let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(rest.len());
    (rest[..end].parse().expect("a number"), has_diagnostic(result, SHORT_SERIES))
}

/// The warning fires exactly below the family threshold, and on this fixed
/// series it does (`expect_warning`) or does not.
fn assert_threshold(result: &StudyResult, family: CircularBlockFamily, expect_warning: bool) {
    let (effective_rows, warned) = short_series_state(result);
    let threshold = family.min_effective_rows();
    assert_eq!(
        warned,
        effective_rows < threshold,
        "{family:?}: warning must fire exactly below {threshold} (effective rows {effective_rows})"
    );
    assert_eq!(
        warned, expect_warning,
        "{family:?}: effective rows {effective_rows} against threshold {threshold}"
    );
    if warned {
        let warning = result.diagnostics.iter().find(|d| d.code.as_ref() == SHORT_SERIES).unwrap();
        assert_eq!(warning.severity, DiagnosticSeverity::Warning);
        assert!(warning.message.contains(family.label()), "{}", warning.message);
    }
}

#[test]
fn short_series_single_window_threshold() {
    let short = Scenario { label: "short", rho: 0.5, n: 30, seed: 9 };
    let thirty_rows = run(
        pulse_series(short, 0, false),
        pulse_dag(false),
        CausalQuery::TemporalEffect(pulse(1)),
        8,
        9,
    );
    assert_threshold(&thirty_rows, CircularBlockFamily::SingleWindow, true);
    // AR(1) treatment and residual at ρ = 0.9, n = 60: coverage 0.79 measured.
    let persistent = run(
        fixtures::chain_pag_series(60, 0.9, 12),
        persistent_dgp::chain_pulse_dag(),
        CausalQuery::TemporalEffect(persistent_dgp::pulse()),
        8,
        11,
    );
    assert_threshold(&persistent, CircularBlockFamily::SingleWindow, true);
    // MA(3) treatment, AR(1) ρ = 0.9 residual, n = 160: nominal, quiet.
    let short_memory = run(
        pulse_series(AR09_160, 0, false),
        pulse_dag(false),
        CausalQuery::TemporalEffect(pulse(1)),
        8,
        13,
    );
    assert_threshold(&short_memory, CircularBlockFamily::SingleWindow, false);
}

#[test]
fn short_series_mediation_threshold() {
    let persistent = run(
        persistent_dgp::mediation_series(60, 0.9, 15),
        persistent_dgp::mediation_dag(),
        mediation_query(MediationContrast::Mediated),
        8,
        15,
    );
    assert_threshold(&persistent, CircularBlockFamily::Mediation, true);
    let short_memory = run(
        mediation_series(AR09_160, 0),
        mediation_dag(),
        mediation_query(MediationContrast::Mediated),
        8,
        17,
    );
    assert_threshold(&short_memory, CircularBlockFamily::Mediation, false);
}

#[test]
fn short_series_sequential_threshold() {
    let persistent = run(
        persistent_dgp::sequential_series(60, 0.9, 19),
        fixtures::two_lag_dag(),
        CausalQuery::TemporalEffect(persistent_dgp::multi_sustained()),
        8,
        19,
    );
    assert_threshold(&persistent, CircularBlockFamily::Sequential, true);
    let long = run(
        fixtures::confounded_series(400, fixtures::B2, 0.5, 21),
        fixtures::confounded_dag(),
        CausalQuery::TemporalEffect(persistent_dgp::multi_sustained()),
        8,
        21,
    );
    assert_threshold(&long, CircularBlockFamily::Sequential, false);
    assert!(
        has_diagnostic(&long, "estimate.temporal.sustained_window"),
        "the multi-step provenance must reach the result"
    );
}
