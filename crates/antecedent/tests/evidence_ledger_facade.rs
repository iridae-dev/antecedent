//! Facade integration of the evidence ledger: overlap before numbers,
//! point-only syntheses against hand derivations, revision with downstream
//! revalidation and stale-use refusal, an atomic refresh, and an artifact a
//! consumer replays.
//!
//! Hand oracles:
//! * y = (1, 3), variances (1, 4): estimate 7/5, variance 4/5, Q 4/5, weights (4/5, 1/5).
//! * y = (1, 3), covariance [[1, 1], [1, 4]]: weights (1, 0), estimate 1, variance 1.
//! * y = (0, 2, 6), v = (1, 2, 4): Q = 52/7, tau^2 = 38/7, `DerSimonian`-Laird
//!   estimate 3330/1457, variance 25740/10199, I^2 = 19/26.
//! * tau = 1 with a flat mean prior on the same studies: mean 56/31, variance
//!   30/31; with a N(0, 1) prior on the mean: 56/61 and 30/61.
//! * y = (1, 3), se = (1, 2): the pooled estimate over a common correlation
//!   rho is (7 - 8 rho)/(5 - 4 rho) (decreasing: 7/5 at 0, -1/7 at 0.9) and
//!   its variance (4 - 4 rho^2)/(5 - 4 rho), which peaks at rho = 1/2 with
//!   value 1 and is 0.76/1.4 at 0.9.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ops::Range;

use antecedent::analysis::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent::{
    BetweenStudy, EvidenceLedgerSession, PoolingDeclaration, PoolingRequest, StudyBuilder,
    StudySummary, SynthesisValue,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::calibration::{CalibrationBasisWire, calibration_slot_in};
use antecedent_io_core::contract_section::CalibrationStatus;
use antecedent_io_core::coverage_records_data::CoverageRecord;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn close(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() <= 1e-12, "{what}: expected {expected}, got {actual}");
}

fn rows(range: Range<u32>) -> Vec<ObservationId> {
    range.map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())).collect()
}

fn data(label: &str, range: Range<u32>) -> SourceDeclaration {
    SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(rows(range))
}

fn summary(source: SourceId, estimate: f64, variance: f64) -> StudySummary {
    StudySummary { source, estimate, variance }
}

fn pooling(label: &str, summaries: Vec<StudySummary>) -> PoolingRequest {
    PoolingRequest { label: label.to_owned(), summaries, replaces: None }
}

// ---------------------------------------------------------------------------
// Overlap and pooling
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Random effects, borrowing, dependence range
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Other operations
// ---------------------------------------------------------------------------

#[test]
fn a_pooled_interval_inside_the_measured_scope_is_bound_to_its_record() {
    // Five studies of 100 observations each: inside the measured fixed-effect
    // and Gaussian study constructions.
    let mut session = StudyBuilder::evidence_ledger();
    let sources: Vec<SourceId> = (0..5)
        .map(|i| session.add_source(data(&format!("study_{i}"), i * 100..(i + 1) * 100)).unwrap())
        .collect();
    let summaries = |shift: f64| -> Vec<StudySummary> {
        sources
            .iter()
            .enumerate()
            .map(|(i, s)| summary(*s, 0.5 + shift * (i as f64 - 2.0), 0.01 + 0.002 * i as f64))
            .collect()
    };
    let c = ctx();
    let fixed = session
        .pool_summaries(pooling("fixed", summaries(0.01)), PoolingDeclaration::Independent, &c)
        .unwrap()
        .result;
    let gaussian =
        session.pool_gaussian_studies(pooling("gaussian", summaries(0.05)), &c).unwrap().result;
    let random_summaries = (5..25)
        .map(|i| {
            let source =
                session.add_source(data(&format!("study_{i}"), i * 100..(i + 1) * 100)).unwrap();
            summary(source, 0.5 + 0.01 * (f64::from(i) - 15.0), 0.02)
        })
        .collect();
    let random = session
        .random_effects(
            pooling("random twenty studies", random_summaries),
            BetweenStudy::DerSimonianLaird,
            &c,
        )
        .unwrap()
        .result;
    for (result, method) in
        [(fixed, "wald_z"), (gaussian, "independent_gaussian_study_t"), (random, "hksj_t")]
    {
        let interval = session
            .pooled_interval_in(result, &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap();
        assert_eq!(interval.method, method);
        assert!(interval.lower < interval.estimate && interval.estimate < interval.upper);
        assert!((interval.level - 0.95).abs() < 1e-12);
        let slot = &interval.report.scalars[0].calibration;
        let basis = slot.basis.as_ref().expect("a pooled interval reports its construction");
        assert_eq!(basis.key.interval_method, method);
        // A record measured over this construction binds the interval: the study counts sit
        // inside its measured scope.
        let fixture = fixture_record(basis);
        let bound = calibration_slot_in(basis, &[fixture]);
        assert_eq!(bound.status, CalibrationStatus::Calibrated, "{method}: {bound:?}");
        assert_eq!(bound.record_id.as_deref(), Some(fixture.id));
    }
    // Three studies are outside the measured study counts: the interval is reported and its
    // calibration says no record measured the count.
    let three = session
        .pool_summaries(
            pooling("three", summaries(0.01)[..3].to_vec()),
            PoolingDeclaration::Independent,
            &c,
        )
        .unwrap()
        .result;
    let interval = session
        .pooled_interval_in(three, &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap();
    assert!(interval.lower < interval.estimate && interval.estimate < interval.upper);
    // A record measured over more studies than these three does not cover them. The shipped
    // measurement records are not read, so refreshing measurement cannot change this.
    let basis = interval.report.scalars[0]
        .calibration
        .basis
        .as_ref()
        .expect("a pooled interval reports its construction");
    let mut narrow = fixture_record(basis);
    narrow.n_min = basis.scope.row_count + 1;
    narrow.n_max = basis.scope.row_count + 100;
    let outside = calibration_slot_in(basis, &[narrow]);
    assert_eq!(outside.status, CalibrationStatus::OutsideMeasuredScope, "{outside:?}");
}

/// Studies `i = 0..k` of 20 observations each (the last has 17), with scattered
/// estimates and unequal variances.
fn study_family(k: usize) -> (EvidenceLedgerSession, Vec<StudySummary>) {
    let mut session = StudyBuilder::evidence_ledger();
    let mut summaries = Vec::with_capacity(k);
    for i in 0..k {
        let start = u32::try_from(i * 20).unwrap();
        let len = if i == k - 1 { 17 } else { 20 };
        let source = session.add_source(data(&format!("study_{i}"), start..start + len)).unwrap();
        let estimate = 0.5 + 0.15 * (((i * 7) % 11) as f64 - 5.0) / 5.0;
        summaries.push(summary(source, estimate, 0.01 + 0.002 * (i % 4) as f64));
    }
    (session, summaries)
}

/// Student-t 0.975 quantiles at `k - 1` degrees of freedom, from tables.
fn t_975(df: usize) -> f64 {
    match df {
        4 => 2.776_445_105_2,
        9 => 2.262_157_162_8,
        14 => 2.144_786_687_9,
        19 => 2.093_024_054_4,
        24 => 2.063_898_561_6,
        29 => 2.045_229_642_1,
        other => panic!("no tabulated quantile at {other} degrees of freedom"),
    }
}

#[test]
fn pooled_intervals_use_the_actual_study_count_across_the_measured_family() {
    antecedent::evidence_unit!("capability", "propagation_chain.evidence_ledger_pooled_interval");
    for k in [5_usize, 10, 15, 20, 25, 30] {
        let (mut session, summaries) = study_family(k);
        let y: Vec<f64> = summaries.iter().map(|s| s.estimate).collect();
        let v: Vec<f64> = summaries.iter().map(|s| s.variance).collect();
        let kf = k as f64;
        let c = ctx();
        // Fixed effect: inverse-variance mean, Wald z at the model variance.
        let w: Vec<f64> = v.iter().map(|x| 1.0 / x).collect();
        let sw: f64 = w.iter().sum();
        let fixed = session
            .pool_summaries(
                pooling("fixed", summaries.clone()),
                PoolingDeclaration::Independent,
                &c,
            )
            .unwrap()
            .result;
        let published = session
            .pooled_interval_in(fixed, &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap();
        let z_half = 1.959_963_984_540_054 / sw.sqrt();
        close(0.5 * (published.upper - published.lower), z_half, "fixed-effect half-width");
        assert_eq!(published.method, "wald_z");
        let basis = published.report.scalars[0]
            .calibration
            .basis
            .as_ref()
            .expect("a pooled interval reports its construction");
        assert_eq!(basis.key.functional.as_str(), "pooled_mean;fixed_effect;studies=5-30");
        // The record is keyed by the smallest study, not by the total.
        assert_eq!(basis.scope.row_count, 17);
        // Random effects: DerSimonian-Laird tau^2, Hartung-Knapp variance, t at k - 1.
        let mu_w = w.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / sw;
        let q: f64 = w.iter().zip(&y).map(|(a, b)| a * (b - mu_w) * (b - mu_w)).sum();
        let sw2: f64 = w.iter().map(|a| a * a).sum();
        let tau2 = ((q - (kf - 1.0)) / (sw - sw2 / sw)).max(0.0);
        let ws: Vec<f64> = v.iter().map(|x| 1.0 / (x + tau2)).collect();
        let sws: f64 = ws.iter().sum();
        let mu = ws.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / sws;
        let spread: f64 = ws.iter().zip(&y).map(|(a, b)| a * (b - mu) * (b - mu)).sum();
        let hk_variance = (spread / (kf - 1.0)).max(1.0) / sws;
        let random = session
            .random_effects(pooling("random", summaries), BetweenStudy::DerSimonianLaird, &c)
            .unwrap()
            .result;
        let published = session
            .pooled_interval_in(random, &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap();
        close(published.estimate, mu, "random-effects estimate");
        // The tabulated quantile carries ten digits.
        let half = 0.5 * (published.upper - published.lower);
        let expected = t_975(k - 1) * hk_variance.sqrt();
        assert!(
            (half - expected).abs() <= 1e-9,
            "Hartung-Knapp half-width at {} degrees of freedom: expected {expected}, got {half}",
            k - 1
        );
        assert_eq!(published.method, "hksj_t");
        let basis = published.report.scalars[0]
            .calibration
            .basis
            .as_ref()
            .expect("a pooled interval reports its construction");
        assert_eq!(basis.key.functional.as_str(), "pooled_mean;random_effects_dl;studies=5-30");
    }
}

// ---------------------------------------------------------------------------
// Revision, stale use and refresh
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Artifact
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cancellation
// ---------------------------------------------------------------------------

#[test]
fn equal_study_gaussian_point_uses_study_dispersion_and_ignores_variance_weights() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.evidence_ledger_equal_study_gaussian"
    );
    let (mut session, mut summaries) = study_family(3);
    for (summary, (estimate, variance)) in
        summaries.iter_mut().zip([(1.0, 0.01), (4.0, 3.0), (7.0, 100.0)])
    {
        summary.estimate = estimate;
        summary.variance = variance;
    }
    let outcome = session.pool_gaussian_studies(pooling("equal study", summaries), &ctx()).unwrap();
    let SynthesisValue::EqualStudyGaussian(fit) = outcome.value else {
        panic!("expected equal-study Gaussian point");
    };
    // Mean 4, squared deviations 9 + 0 + 9, divided by n(n-1) = 6.
    close(fit.estimate, 4.0, "mean");
    close(fit.variance, 3.0, "variance of the mean");
}

/// A synthetic coverage record carrying the construction `basis` reports, measured over five
/// to thirty studies. It exercises matching and scope independently of the shipped records,
/// which measurement earns: the explicit-table resolver treats it as attesting for test
/// purposes only and it can never publish an interval.
fn fixture_record(basis: &CalibrationBasisWire) -> CoverageRecord {
    let text = |value: &str| -> &'static str { Box::leak(value.to_owned().into_boxed_str()) };
    let key = &basis.key;
    CoverageRecord {
        // A schema-2 record names its validation (and a structure other than the fixed graph)
        // in its id.
        id: text(&format!(
            "cov.evidence_synthesis.{}.fixture{}.v2_validation_{}",
            key.interval_method,
            if matches!(key.structure.as_str(), "accepted" | "graph_posterior") {
                format!(".v2_structure_{}", key.structure)
            } else {
                String::new()
            },
            key.validation
        )),
        validation_schema: 2,
        validation: text(&key.validation),
        query: text(&key.query),
        graph_class: text(&key.graph_class),
        structure: text(&key.structure),
        modality: text(&key.modality),
        inference: text(&key.inference),
        estimator: text(&key.estimator),
        interval_method: text(&key.interval_method),
        se_kind: text(&key.se_kind),
        dependence: text(&key.dependence),
        posterior: text(&key.posterior),
        functional: text(&key.functional),
        identification: text(&key.identification),
        nominal: key.level,
        n_min: 0,
        n_max: u64::MAX,
        replicates_min: 0,
        posterior_draws_min: 0,
        unidentified_mass_max: 0.0,
        observed: key.level,
        mcse: 0.001,
        replicates: 10_000,
        boundary: false,
        grid: &[],
        confirmation: &[],
        confirmed_passing_range: None,
        dgp: "synthetic",
        test: "synthetic",
        calibration_sha: "fixture",
    }
}
