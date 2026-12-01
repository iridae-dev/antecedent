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
    ClaimClass, ObservationId, Overlap, RelationKind,
    SourceDeclaration, SourceId, SourceKind,
};
use antecedent::{
    BetweenStudy,
    EvidenceLedgerSession, PoolingDeclaration, PoolingRequest,
    StudyBuilder, StudySummary, SynthesisValue,
};
use antecedent_core::ExecutionContext;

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

#[test]
fn a_pooled_value_matches_the_hand_calculation_and_mass_counts_each_observation_once() {
    let mut session = StudyBuilder::evidence_ledger();
    let s1 = session.add_source(data("study_1", 0..40)).unwrap();
    let s2 = session.add_source(data("study_2", 40..90)).unwrap();
    let outcome = session
        .pool_summaries(
            pooling("pool", vec![summary(s1, 1.0, 1.0), summary(s2, 3.0, 4.0)]),
            PoolingDeclaration::Independent,
            &ctx(),
        )
        .unwrap();
    let SynthesisValue::FixedEffect(fit) = &outcome.value else {
        panic!("independent pooling is a fixed-effect pool");
    };
    close(fit.estimate, 1.4, "estimate");
    close(fit.variance, 0.8, "variance");
    close(fit.heterogeneity_q, 0.8, "Q");
    close(fit.weights[0], 0.8, "weight 0");
    close(fit.weights[1], 0.2, "weight 1");
    assert_eq!(outcome.value.claim_label(), "point_only");
    assert_eq!(outcome.claim_class, ClaimClass::PointOnly);
    assert_eq!(outcome.mass.sources, 2);
    assert_eq!(outcome.mass.declared_slots, 90);
    assert_eq!(outcome.mass.distinct_observations, 90);
    assert_eq!(outcome.mass.repeated_slots, 0);
    assert!(outcome.mass.unknown_sources.is_empty());
    assert_eq!(session.synthesis(outcome.result).unwrap(), Some(&outcome.value));

    // The account of two disjoint studies, and of an overlapping pair.
    let account = session.account_observations(&[s1, s2]).unwrap();
    assert_eq!(account.pairs[0].overlap, Overlap::Independent);
    assert_eq!(account.pairs[0].relation, RelationKind::Independent);
    let s4 = session.add_source(data("study_4", 80..130)).unwrap();
    let account = session.account_observations(&[s2, s4]).unwrap();
    assert_eq!(account.pairs[0].overlap, Overlap::SharedObservations { shared: 10 });
    // 50 + 50 slots over 90 distinct observations: 10 would be double counted.
    assert_eq!(account.mass.declared_slots, 100);
    assert_eq!(account.mass.distinct_observations, 90);
    assert_eq!(account.mass.repeated_slots, 10);
}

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
        let interval = session.pooled_interval(result).unwrap();
        assert_eq!(interval.method, method);
        assert!(interval.lower < interval.estimate && interval.estimate < interval.upper);
        assert!((interval.level - 0.95).abs() < 1e-12);
        let slot = &interval.report.scalars[0].calibration;
        assert_eq!(slot.status, "calibrated", "{method}: {slot:?}");
        assert!(slot.record_id.is_some());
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
    let interval = session.pooled_interval(three).unwrap();
    assert!(interval.lower < interval.estimate && interval.estimate < interval.upper);
    assert_eq!(interval.report.scalars[0].calibration.status, "not_measured");
    assert_eq!(interval.report.calibration, "not_measured");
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
        let candidate = session.pooled_interval_candidate(fixed).unwrap();
        let z_half = 1.959_963_984_540_054 / sw.sqrt();
        close(0.5 * (candidate.upper - candidate.lower), z_half, "fixed-effect half-width");
        assert_eq!(candidate.method, "wald_z");
        assert_eq!(candidate.basis.functional.as_ref(), "pooled_mean;fixed_effect;studies=5-30");
        // The record is keyed by the smallest study, not by the total.
        assert_eq!(candidate.basis.row_count, 17);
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
        let candidate = session.pooled_interval_candidate(random).unwrap();
        close(candidate.estimate, mu, "random-effects estimate");
        // The tabulated quantile carries ten digits.
        let half = 0.5 * (candidate.upper - candidate.lower);
        let expected = t_975(k - 1) * hk_variance.sqrt();
        assert!(
            (half - expected).abs() <= 1e-9,
            "Hartung-Knapp half-width at {} degrees of freedom: expected {expected}, got {half}",
            k - 1
        );
        assert_eq!(candidate.method, "hksj_t");
        assert_eq!(
            candidate.basis.functional.as_ref(),
            "pooled_mean;random_effects_dl;studies=5-30"
        );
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

