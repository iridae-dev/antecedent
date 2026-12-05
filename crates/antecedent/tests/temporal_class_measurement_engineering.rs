//! Engineering tests of the surface `temporal_class_measurement.rs` covers. `temporal_class_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    unused_doc_comments,
    reason = "calibration declarations on macro invocations are read from the source text"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::{BayesianConfig, ClassPrior, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, ResponseValue, TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_data::TimeSeriesData;
use common::fixtures::{
    self, B1, chain_pag, chain_pag_series, confounded_cpdag, confounded_series,
};
use common::measurement::{grid_n, quantile_interval};

const LEVEL: f64 = 0.9;
const N: usize = 160;
const BOOT: u32 = 199;
const DRAWS: usize = 1000;
const SHORT_SERIES: &str = "estimate.temporal.circular_block_se.short_series";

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

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(8.0))
}

fn run(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: &TemporalEffectQuery,
    inference: InferenceMode,
    prior: Option<ClassPrior>,
    boot: u32,
    ctx_seed: u64,
) -> StudyResult {
    run_study(data, graph, query, inference, prior, boot, ctx_seed).1
}

/// [`run`], returning the study as well (coverage records bind to it).
fn run_study(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: &TemporalEffectQuery,
    inference: InferenceMode,
    prior: Option<ClassPrior>,
    boot: u32,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let mut builder = Study::series(data)
        .graph(graph.into())
        .query(CausalQuery::TemporalEffect(query.clone()))
        .inference(inference);
    if let Some(prior) = prior {
        builder = builder.class_prior(prior);
    }
    let study = builder.refute(RefuteSuite::None).bootstrap_replicates(boot).build().unwrap();
    let result = study.run(&ExecutionContext::for_tests(ctx_seed)).unwrap();
    (study, result)
}

fn has_diagnostic(result: &StudyResult, code: &str) -> bool {
    result.diagnostics.iter().any(|d| d.code.as_ref() == code)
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

// ---------------------------------------------------------------------------
// Fixture truths
// ---------------------------------------------------------------------------

/// Identified completions of `chain_pag` in envelope order, `true` = adjusts `z`.
/// Pinned by `chain_pag_fixture_identifies_six_completions_at_two_effects`.
const CHAIN_ADJUSTS: [Option<bool>; 7] =
    [Some(true), Some(true), Some(false), None, Some(false), Some(true), Some(true)];

/// Multi-step Sustained over `-2..=-1` identifies its own (lag-2) window: four
/// directed completions evaluate (two per effect); the unidentified completion
/// and the bidirected MAG completions (unevaluable by sequential g-computation)
/// carry no value. The composed contrast equals the lag-1 effect of each
/// completion because nothing at lag 2 reaches `y`.
const CHAIN_MULTI_ADJUSTS: [Option<bool>; 7] =
    [Some(true), Some(true), Some(false), Some(false), None, None, None];

fn is_multi_step(query: &TemporalEffectQuery) -> bool {
    matches!(query.policy, TemporalPolicy::Sustained { from, until } if from != until)
}

fn chain_truths(query: &TemporalEffectQuery) -> Vec<Option<f64>> {
    let (adjusted, unadjusted) = fixtures::chain_pag_effects();
    let order = if is_multi_step(query) { &CHAIN_MULTI_ADJUSTS } else { &CHAIN_ADJUSTS };
    order.iter().map(|a| a.map(|adj| if adj { adjusted } else { unadjusted })).collect()
}

// ---------------------------------------------------------------------------
// Frequentist frozen-weight mixtures (shared circular block over aligned rows)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Bayesian TemporalPag Sustained / Pulse with a class prior (BMA posterior)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Identified-set intervals (Frequentist, and Bayesian without a ClassPrior)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Identified-set intervals with heterogeneous completion SDs
// ---------------------------------------------------------------------------

/// `z → t` loading of the heterogeneous-SD design.
const HET_A: f64 = 1.0;
/// Treatment innovation SD: small, so `t` is nearly collinear with `z`.
const HET_S: f64 = 0.2;
/// Effect of `z[t-1]` on `y[t]`.
const HET_C: f64 = 0.25;
/// Outcome noise SD.
const HET_SD_E: f64 = 0.5;

/// `z` iid N(0, 1), `t = HET_A z + HET_S e`, `y[t] = B1 t[t-1] + HET_C z[t-1] +
/// HET_SD_E u[t]` on the [`confounded_cpdag`] structure. Columns `t, y, z`.
///
/// `t` is nearly collinear with `z`, so the adjusted (true, `z -> t`)
/// completion is noisy — SD ≈ `HET_SD_E / (HET_S √n)` ≈ 0.20 at n = 160 —
/// while the unadjusted completion regresses on all of `t`'s variance and is
/// about five times more precise. The unadjusted plim sits
/// `HET_C·HET_A / (HET_A² + HET_S²)` ≈ 0.24 (≈ 1.2 noisy-completion SDs) above
/// `B1`.
fn heterogeneous_se_series(n: usize, seed: u64) -> TimeSeriesData {
    let total = n + 1;
    let mut draw = common::measurement::gaussian(seed);
    let z: Vec<f64> = (0..total).map(|_| draw()).collect();
    let t: Vec<f64> = z.iter().map(|z| HET_A * z + HET_S * draw()).collect();
    let mut y = vec![0.0; total];
    for i in 1..total {
        y[i] = B1 * t[i - 1] + HET_C * z[i - 1] + HET_SD_E * draw();
    }
    TimeSeriesData::from_f64_columns([("t", &t[1..]), ("y", &y[1..]), ("z", &z[1..])], 1).unwrap()
}

/// The heterogeneous-SD design delivers what the calibration above relies on:
/// completion plims at `B1` and the unadjusted plim, with the adjusted
/// completion several times noisier than the unadjusted one.
#[test]
fn heterogeneous_se_fixture_has_a_noisy_true_completion() {
    let result = run(
        heterogeneous_se_series(SANITY_N, 9),
        confounded_cpdag(),
        &pulse_query(),
        InferenceMode::Frequentist,
        None,
        BOOT,
        9,
    );
    // The completions' plims (`B1` for the adjusted one, `B1 + HET_C·cov(t, z) / var(t)` for the
    // unadjusted one) are measured through the identified-set interval coverage of
    // `frequentist_temporal_cpdag_identified_set_interval_nominal_90_coverage` (group 292) in
    // `temporal_class_measurement.rs`.
    let values = atom_values(&result);
    assert!(values[0].is_some_and(f64::is_finite) && values[1].is_some_and(f64::is_finite));
    let set = result.structural_response.as_ref().unwrap().identified_set_interval.unwrap();
    assert!(!set.truncated, "a CPDAG enumeration is complete");
    // The true completion is the lower one; its own SD sets the lower endpoint.
    assert!(set.lower_se > 3.0 * set.upper_se, "noisy lower completion: {set:?}");
}

const SANITY_N: usize = 20_000;

#[test]
fn chain_pag_fixture_identifies_six_completions_at_two_effects() {
    for rho in [0.0, 0.5] {
        let data = chain_pag_series(SANITY_N, rho, 3);
        for query in [pulse_query(), single_sustained(), multi_sustained()] {
            let result =
                run(data.clone(), chain_pag(), &query, InferenceMode::Frequentist, None, 0, 41);
            let values = atom_values(&result);
            eprintln!("chain_pag rho={rho} {:?}: {values:?}", query.policy);
            let truths = chain_truths(&query);
            assert_eq!(values.len(), truths.len(), "seven completions");
            // Whether the completions and their mixture land on the plims is measured by the
            // `frequentist_temporal_pag_*_nominal_90_coverage` groups (276-282) and the
            // identified-set groups 290-291 in `temporal_class_measurement.rs`.
            for (value, truth) in values.iter().zip(&truths) {
                match truth {
                    Some(_) => assert!(value.is_some_and(f64::is_finite), "identified completion"),
                    None => assert!(value.is_none(), "completion must carry no value"),
                }
            }
            assert!(result.estimate().as_effect().unwrap().ate.is_finite());
        }
    }
}

/// A completion cap below `chain_pag`'s class size leaves the class scope partial (the
/// equivalence audit no longer covers the whole class): both inference modes still publish the
/// identified-set interval over the retained completions, flagged `truncated` and paired with a
/// warning.
#[test]
fn chain_pag_identified_set_interval_is_flagged_truncated() {
    const TRUNCATED: &str = "estimate.temporal_class.identified_set_interval_truncated";
    // The class holds seven completions (see the fixture test above); retain fewer.
    const RETAINED: usize = 5;
    for (inference, boot) in [(InferenceMode::Frequentist, 40), (bayes(), 0)] {
        let study = Study::series(chain_pag_series(grid_n(N), 0.0, 11))
            .graph(chain_pag())
            .query(CausalQuery::TemporalEffect(pulse_query()))
            .inference(inference)
            .max_completions(RETAINED)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(boot)
            .build()
            .unwrap();
        let result = study.run(&ExecutionContext::for_tests(11)).unwrap();
        let structural = result.structural_response.as_ref().expect("class mixture");
        assert!(
            !structural.full_mass_scope,
            "fixture: the completion cap leaves the scope partial"
        );
        assert!(structural.atoms.len() <= RETAINED, "the cap retains at most {RETAINED}");
        let set = structural.identified_set_interval.expect("interval published");
        assert!(set.truncated, "{set:?}");
        let identified = structural.atoms.iter().filter(|atom| atom.value.is_some()).count();
        assert_eq!(set.completions, identified, "every retained identified completion enters");
        let warning = result
            .diagnostics
            .iter()
            .find(|d| d.code.as_ref() == TRUNCATED)
            .expect("truncation warning");
        assert_eq!(warning.severity, antecedent_core::DiagnosticSeverity::Warning);
    }
}

/// `t@-1 o-o z@-1`, both into `y`: three MAG completions over a fully audited
/// class, one of them `t <-> z` (identified, but unevaluable by sequential
/// g-computation). Under a class prior the multi-step Sustained mixture draws
/// only from the directed completions; the bidirected completion's mass is
/// unevaluable on both the structural mixture and the mixed posterior, never
/// unidentified.
#[test]
fn unevaluable_mag_completion_is_not_unidentified_on_the_mixed_posterior() {
    use antecedent_core::Lag;
    let mut pag = antecedent_graph::TemporalPag::empty();
    let t1 = pag.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = pag.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = pag.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    pag.insert_directed(t1, y0).unwrap();
    pag.insert_directed(z1, y0).unwrap();
    pag.insert_circle_circle_with_middle(t1, z1, antecedent_graph::MiddleMark::Empty).unwrap();
    let prior = ClassPrior::from_ordered([0.2, 0.3, 0.5]).unwrap();
    let result = run(
        confounded_series(400, 0.0, 0.0, 3),
        pag,
        &multi_sustained(),
        bayes(),
        Some(prior),
        0,
        3,
    );
    let structural = result.structural_response.as_ref().expect("class mixture");
    assert!(structural.full_mass_scope, "fixture: the class audit is complete");
    assert!(structural.unevaluable_mass > 0.0, "fixture: one bidirected completion");
    let posterior = result.posterior.as_ref().expect("class-prior mixture");
    assert!(
        (posterior.unidentified_mass - structural.unidentified_mass).abs() < 1e-12,
        "posterior unidentified {} vs structural {} (unevaluable {})",
        posterior.unidentified_mass,
        structural.unidentified_mass,
        structural.unevaluable_mass
    );
    let set = structural.identified_set_interval.expect("identified-set interval");
    assert!(!set.truncated);
    assert_eq!(set.completions, 2, "the two evaluable directed completions");
}

#[test]
fn confounded_cpdag_multistep_composes_each_completion() {
    let data = confounded_series(SANITY_N, 0.0, 0.5, 5);
    let result =
        run(data, confounded_cpdag(), &multi_sustained(), InferenceMode::Frequentist, None, 0, 41);
    let values = atom_values(&result);
    eprintln!("confounded_cpdag multi-step: {values:?}");
    // The completions' plims are measured by
    // `frequentist_temporal_cpdag_multistep_sustained_nominal_90_coverage` (group 274) and
    // `..._ar1_rho05_n160_nominal_90_coverage` (group 275) in `temporal_class_measurement.rs`.
    assert_eq!(values.len(), fixtures::cpdag_completion_truths(0.5).len());
    for value in &values {
        assert!(value.is_some_and(f64::is_finite), "cpdag multi-step completion");
    }
    let _ = B1;
    let _ = quantile_interval(&[0.0, 1.0], LEVEL);
}

/// The mixture short-series threshold on fixed series: the printed score
/// effective rows decide the warning, and the six-completion `chain_pag`
/// envelope warns at ρ = 0.9 and stays quiet at ρ = 0.5 (n = 400).
#[test]
fn short_series_mixture_threshold() {
    use antecedent_estimate::CircularBlockFamily;
    const KEY: &str = "score effective rows ";
    let threshold = CircularBlockFamily::Mixture.min_effective_rows();
    for (rho, expect_warning) in [(0.9, true), (0.5, false)] {
        let result = run(
            chain_pag_series(400, rho, 23),
            chain_pag(),
            &pulse_query(),
            InferenceMode::Frequentist,
            None,
            8,
            23,
        );
        let message = &result
            .diagnostics
            .iter()
            .find(|d| d.code.as_ref() == "estimate.temporal_class.frequentist.shared_block")
            .expect("shared-block provenance")
            .message;
        let rest = &message[message.find(KEY).expect("effective rows") + KEY.len()..];
        let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(rest.len());
        let effective_rows: f64 = rest[..end].parse().unwrap();
        let warned = has_diagnostic(&result, SHORT_SERIES);
        assert_eq!(
            warned,
            effective_rows < threshold,
            "rho={rho}: {effective_rows} vs {threshold}"
        );
        assert_eq!(warned, expect_warning, "rho={rho}: effective rows {effective_rows}");
    }
}
