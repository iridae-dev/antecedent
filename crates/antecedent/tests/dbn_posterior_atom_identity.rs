//! Regression coverage for collision-free DBN-posterior atom identity.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{BayesianConfig, CausalError, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
    SmallRoleSet, TemporalEffectQuery, TemporalPolicy, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_discovery::{GraphPosterior, SamplingSummary, set_edge};
use antecedent_prob::InferenceDiagnostics;

const TREATMENT: VariableId = VariableId::from_raw(0);
const OUTCOME: VariableId = VariableId::from_raw(1);
const CONFOUNDER: VariableId = VariableId::from_raw(2);
const N_SAMPLES: usize = 320;

/// Records every progress label so a test can prove identification was
/// computed exactly where the contract says (fresh run, prepare) and never on
/// a prepared estimate or refresh click.
#[derive(Default)]
struct RecordingProgress(std::sync::Mutex<Vec<String>>);

impl antecedent_core::ProgressSink for RecordingProgress {
    fn report(&self, _fraction: f64, stage: &str) {
        self.0.lock().unwrap().push(stage.to_owned());
    }
}

struct CancelOnEnvelopeIdentify {
    token: antecedent_core::CancellationToken,
}

impl antecedent_core::ProgressSink for CancelOnEnvelopeIdentify {
    fn report(&self, _fraction: f64, stage: &str) {
        if stage == "envelope.identify" {
            self.token.cancel();
        }
    }
}

fn recording_ctx(seed: u64) -> (ExecutionContext, Arc<RecordingProgress>) {
    let sink = Arc::new(RecordingProgress::default());
    let mut ctx = ExecutionContext::for_tests(seed);
    ctx.progress = Some(Arc::clone(&sink) as Arc<dyn antecedent_core::ProgressSink>);
    (ctx, sink)
}

fn cancel_on_envelope_identify_ctx(seed: u64) -> ExecutionContext {
    let mut ctx = ExecutionContext::for_tests(seed);
    let token = ctx.cancellation.clone();
    ctx.progress = Some(Arc::new(CancelOnEnvelopeIdentify { token }));
    ctx
}

fn identify_computations(sink: &RecordingProgress) -> usize {
    sink.0.lock().unwrap().iter().filter(|stage| stage.as_str() == "identify.compute").count()
}

fn cached_count(result: &antecedent::StudyResult) -> usize {
    result.diagnostics.iter().filter(|d| d.code.as_ref() == "exec.identify.cached").count()
}

fn confounded_series(confounder_is_observed: bool) -> (TimeSeriesData, TemporalEffectQuery) {
    confounded_series_of(confounder_is_observed, N_SAMPLES)
}

fn confounded_series_of(
    confounder_is_observed: bool,
    n_samples: usize,
) -> (TimeSeriesData, TemporalEffectQuery) {
    let mut schema = CausalSchemaBuilder::new();
    schema
        .add_variable(
            "treatment",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    schema
        .add_variable(
            "outcome",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    schema
        .add_variable(
            "confounder",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    let schema = schema.build().unwrap();

    // At each lagged sample, P(T=1 | Z=0)=1/4 and
    // P(T=1 | Z=1)=3/4. Thus Y_t = 2 T_{t-1} + 2 Z_{t-1} + e
    // has unadjusted treatment coefficient 3 and adjusted coefficient 2.
    // Paired residuals make both population regressions exact.
    let n = n_samples + 1;
    let mut treatment = vec![0.0; n];
    let mut outcome = vec![0.0; n];
    let mut confounder = vec![0.0; n];
    let mut sample = 0;
    for _ in 0..(n_samples / 16) {
        for (z, t, count) in [(0.0, 0.0, 6), (0.0, 1.0, 2), (1.0, 0.0, 2), (1.0, 1.0, 6)] {
            for row in 0..count {
                let residual = if row % 2 == 0 { -0.2 } else { 0.2 };
                treatment[sample] = t;
                confounder[sample] = z;
                outcome[sample + 1] = 2.0 * t + 2.0 * z + residual;
                sample += 1;
            }
        }
    }
    assert_eq!(sample, n_samples);

    let confounder_validity = if confounder_is_observed {
        ValidityBitmap::all_valid(n)
    } else {
        ValidityBitmap::from_bytes(vec![0_u8; n.div_ceil(8)], n).unwrap()
    };
    let columns = vec![
        OwnedColumn::Float64(
            Float64Column::new(TREATMENT, Arc::from(treatment), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(OUTCOME, Arc::from(outcome), ValidityBitmap::all_valid(n)).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(CONFOUNDER, Arc::from(confounder), confounder_validity).unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    let series = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();
    let query = TemporalEffectQuery::pulse(TREATMENT, OUTCOME, 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1);
    (series, query)
}

fn dbn_posterior(lag_masks: &[u64], weights: &[f64]) -> GraphPosterior {
    assert_eq!(lag_masks.len(), weights.len());
    // Both atoms share Z_t -> T_t and therefore the same public graph key.
    let contemporaneous = set_edge(0, 3, 2, 0, true);
    let mut edge_marginals = vec![0.0; 9];
    edge_marginals[6] = 1.0;
    let mut lagged_marginals = vec![0.0; 9];
    for (&weight, &mask) in weights.iter().zip(lag_masks) {
        for (bit, marginal) in lagged_marginals.iter_mut().enumerate() {
            if mask & (1_u64 << bit) != 0 {
                *marginal += weight;
            }
        }
    }
    let ess = 1.0 / weights.iter().map(|weight| weight * weight).sum::<f64>();
    GraphPosterior::new(
        3,
        weights.to_vec(),
        vec![contemporaneous; weights.len()],
        edge_marginals.clone(),
        edge_marginals,
        SamplingSummary {
            ess,
            diagnostics: InferenceDiagnostics::analytic("dbn_atom_identity"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, lagged_marginals)
    .unwrap()
    .with_lag_masks(lag_masks.to_vec())
    .unwrap()
}

fn posterior_mean(result: &antecedent::StudyResult) -> f64 {
    let posterior = result.posterior.as_ref().expect("DBN analysis must attach a posterior");
    let effect = posterior.effect_column().expect("DBN posterior must carry an effect column");
    posterior.summaries.mean[effect]
}

fn study(
    series: &TimeSeriesData,
    query: &TemporalEffectQuery,
    posterior: GraphPosterior,
) -> antecedent::Study {
    study_with_draws(series, query, posterior, 256)
}

fn study_with_draws(
    series: &TimeSeriesData,
    query: &TemporalEffectQuery,
    posterior: GraphPosterior,
    n_draws: usize,
) -> antecedent::Study {
    Study::series(series.clone())
        .graph_posterior(posterior)
        .temporal_query(query.clone())
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(n_draws).prior_scale(1_000_000.0),
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

#[test]
fn lag_distinct_dbn_atoms_with_the_same_contemporaneous_key_keep_distinct_effects() {
    // Lag mask packing is from * n_vars + to for max_lag=1.
    let treatment_to_outcome = 1_u64 << 1;
    let confounder_to_outcome = 1_u64 << 7;
    let unadjusted = treatment_to_outcome;
    let adjusted = treatment_to_outcome | confounder_to_outcome;
    let weights = [0.25, 0.75];
    let (series, query) = confounded_series(true);
    let ctx = ExecutionContext::for_tests(73);

    let unadjusted_result =
        study(&series, &query, dbn_posterior(&[unadjusted], &[1.0])).run(&ctx).unwrap();
    let adjusted_result =
        study(&series, &query, dbn_posterior(&[adjusted], &[1.0])).run(&ctx).unwrap();
    let unadjusted_mean = posterior_mean(&unadjusted_result);
    let adjusted_mean = posterior_mean(&adjusted_result);
    assert!((unadjusted_mean - 3.0).abs() < 0.03, "unadjusted mean={unadjusted_mean}");
    assert!((adjusted_mean - 2.0).abs() < 0.03, "adjusted mean={adjusted_mean}");

    for (lag_masks, atom_weights) in [
        (vec![unadjusted, adjusted], weights.to_vec()),
        (vec![adjusted, unadjusted], vec![weights[1], weights[0]]),
    ] {
        let (ctx, sink) = recording_ctx(73);
        let analysis = study(&series, &query, dbn_posterior(&lag_masks, &atom_weights));
        let fresh = analysis.clone().run(&ctx).unwrap();
        assert_eq!(identify_computations(&sink), 1, "a fresh run identifies its atoms once");
        let mut prepared = analysis.prepare(&ctx).unwrap();
        assert_eq!(identify_computations(&sink), 2, "prepare identifies the atoms once");
        let click = prepared.estimate_series(&series, &ctx).unwrap();
        let refreshed = prepared.refresh_series(series.clone(), &ctx).unwrap();
        assert_eq!(
            identify_computations(&sink),
            2,
            "estimate and same-schema refresh clicks must not re-identify"
        );
        let expected = weights[0] * unadjusted_mean + weights[1] * adjusted_mean;
        let fresh_mean = posterior_mean(&fresh);
        let click_mean = posterior_mean(&click);
        assert!(
            (fresh_mean - expected).abs() < 1e-9,
            "mixture mean={fresh_mean}, expected={expected}"
        );
        assert!((click_mean - fresh_mean).abs() < 1e-12);
        assert!((posterior_mean(&refreshed) - click_mean).abs() < 1e-12);
        for result in [&fresh, &click, &refreshed] {
            assert!(result.posterior.as_ref().unwrap().unidentified_mass.abs() < f64::EPSILON);
        }
        // The one-shot facade prepares the checked plan and estimates from its
        // retained atom proofs, so the fresh run reports the cached identification.
        assert_eq!(cached_count(&fresh), 1);
        assert_eq!(cached_count(&click), 1);
        assert_eq!(cached_count(&refreshed), 1, "same-schema refresh must reuse identification");
    }
}

#[test]
fn lag_distinct_dbn_fit_failure_demotes_the_correct_weight_in_either_order() {
    let treatment_to_outcome = 1_u64 << 1;
    let confounder_to_outcome = 1_u64 << 7;
    let unadjusted = treatment_to_outcome;
    let adjusted = treatment_to_outcome | confounder_to_outcome;
    let failed_weight = 0.7;
    let retained_weight = 1.0 - failed_weight;
    let (series, query) = confounded_series_of(false, 64);
    let ctx = ExecutionContext::for_tests(73);

    // The unadjusted atom does not consume the entirely missing confounder and
    // remains estimable; the adjusted atom is softly demoted at prepare/fit.
    let retained = study_with_draws(&series, &query, dbn_posterior(&[unadjusted], &[1.0]), 16)
        .run(&ctx)
        .unwrap();
    assert!(retained.estimand.adjustment_set.is_empty());
    let retained_mean = posterior_mean(&retained);

    for (lag_masks, atom_weights) in [
        (vec![unadjusted, adjusted], vec![retained_weight, failed_weight]),
        (vec![adjusted, unadjusted], vec![failed_weight, retained_weight]),
    ] {
        let (ctx, sink) = recording_ctx(73);
        let analysis =
            study_with_draws(&series, &query, dbn_posterior(&lag_masks, &atom_weights), 16);
        let fresh = analysis.clone().run(&ctx).unwrap();
        let mut prepared = analysis.prepare(&ctx).unwrap();
        let click = prepared.estimate_series(&series, &ctx).unwrap();
        let refreshed = prepared.refresh_series(series.clone(), &ctx).unwrap();
        assert_eq!(identify_computations(&sink), 2, "only the fresh run and prepare identify");
        for result in [&fresh, &click, &refreshed] {
            assert!((posterior_mean(result) - retained_mean).abs() < 1e-12);
            assert!(result.estimand.adjustment_set.is_empty());
            // The adjusted atom is identified; its failed estimation is
            // unevaluable mass, never structural non-identification.
            let posterior = result.posterior.as_ref().unwrap();
            assert!(posterior.unidentified_mass.abs() < 1e-12, "{}", posterior.unidentified_mass);
            assert!(
                (posterior.unevaluable_mass - failed_weight).abs() < 1e-12,
                "{}",
                posterior.unevaluable_mass
            );
            let demotion = result
                .diagnostics
                .iter()
                .find(|d| d.code.as_ref() == "estimate.dbn_posterior.atom_demotion")
                .expect("DBN atom demotion must be a summary diagnostic");
            assert_eq!(demotion.severity, antecedent_core::DiagnosticSeverity::Warning);
            assert!(
                demotion.message.contains(
                    "identify_unidentified=0 (invalid_graph=0 identify_failed=0 not_identified=0 no_estimand=0)"
                ),
                "{}",
                demotion.message
            );
            assert!(
                demotion.message.contains("estimate_demoted=1 (prepare=1 fit=0 draws=0)"),
                "{}",
                demotion.message
            );
        }
        // The one-shot facade prepares the checked plan and estimates from its
        // retained atom proofs, so the fresh run reports the cached identification.
        assert_eq!(cached_count(&fresh), 1);
        assert_eq!(cached_count(&click), 1);
        assert_eq!(cached_count(&refreshed), 1);
    }
}

#[test]
fn dbn_posterior_with_a_static_query_is_refused_rather_than_panicking() {
    // A plain AverageEffect on a series reads as the lag-0 pulse and is supported. A
    // static AverageEffect with an effect modifier has no temporal reading: a series study
    // that pairs a DBN posterior with it must answer with a typed refusal at build or
    // prepare, never reach an internal unreachable branch.
    let treatment_to_outcome = 1_u64 << 1;
    let (series, _query) = confounded_series(true);
    let ctx = ExecutionContext::for_tests(73);
    let built = Study::series(series)
        .graph_posterior(dbn_posterior(&[treatment_to_outcome], &[1.0]))
        .query(
            AverageEffectQuery::binary_ate(TREATMENT, OUTCOME).with_effect_modifiers([CONFOUNDER]),
        )
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(16)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build();
    let error = match built {
        Err(error) => error,
        Ok(study) => {
            study.prepare(&ctx).expect_err("a static query on a DBN posterior must not prepare")
        }
    };
    assert!(
        matches!(error, CausalError::Support { .. } | CausalError::Unsupported { .. }),
        "expected a typed support refusal, got {error:?}"
    );
}

#[test]
fn fresh_dbn_posterior_cancelled_during_identification_returns_typed_error() {
    let treatment_to_outcome = 1_u64 << 1;
    let (series, query) = confounded_series(true);
    let ctx = cancel_on_envelope_identify_ctx(79);
    let error = study(
        &series,
        &query,
        dbn_posterior(&[treatment_to_outcome, treatment_to_outcome], &[0.5, 0.5]),
    )
    .run(&ctx)
    .expect_err("identification cancellation must not become unidentified mass");

    assert!(
        matches!(error, CausalError::Cancelled { stage } if stage == "identify"),
        "expected identify-stage cancellation, got {error:?}"
    );
}

#[test]
fn repeated_dbn_atoms_contribute_their_combined_mass_once() {
    let treatment_to_outcome = 1_u64 << 1;
    let confounder_to_outcome = 1_u64 << 7;
    let unadjusted = treatment_to_outcome;
    let adjusted = treatment_to_outcome | confounder_to_outcome;
    let (series, query) = confounded_series(true);
    let ctx = ExecutionContext::for_tests(73);
    let third = 1.0 / 3.0;
    let repeated = || dbn_posterior(&[unadjusted, unadjusted, adjusted], &[third; 3]);
    let coalesced = || dbn_posterior(&[unadjusted, adjusted], &[2.0 * third, third]);

    let frequentist = |posterior: GraphPosterior| {
        Study::series(series.clone())
            .graph_posterior(posterior)
            .temporal_query(query.clone())
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(64)
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap()
            .estimate()
            .clone()
    };
    let only_unadjusted =
        frequentist(dbn_posterior(&[unadjusted], &[1.0])).as_effect().unwrap().ate;
    let only_adjusted = frequentist(dbn_posterior(&[adjusted], &[1.0])).as_effect().unwrap().ate;
    // Known truth of each atom on this law (paired residuals): unadjusted coefficient 3,
    // adjusted 2, so the mixture is anchored to values that do not come from the product.
    assert!((only_unadjusted - 3.0).abs() < 0.03, "unadjusted atom {only_unadjusted}");
    assert!((only_adjusted - 2.0).abs() < 0.03, "adjusted atom {only_adjusted}");
    let expected = (2.0 * only_unadjusted + only_adjusted) / 3.0;
    let mixed = frequentist(repeated());
    assert!(
        (mixed.as_effect().unwrap().ate - expected).abs() < 1e-10,
        "mixture={} expected={expected}",
        mixed.as_effect().unwrap().ate
    );
    let reference = frequentist(coalesced());
    assert!((mixed.as_effect().unwrap().ate - reference.as_effect().unwrap().ate).abs() < 1e-10);
    let (se, reference_se) = (
        mixed.as_effect().unwrap().se_bootstrap().unwrap(),
        reference.as_effect().unwrap().se_bootstrap().unwrap(),
    );
    assert!(
        se.is_finite() && (se - reference_se).abs() < 1e-10,
        "se={se} reference={reference_se}"
    );

    let bayesian = study(&series, &query, repeated()).run(&ctx).unwrap();
    let mean = posterior_mean(&bayesian);
    let unadjusted_mean = posterior_mean(
        &study(&series, &query, dbn_posterior(&[unadjusted], &[1.0])).run(&ctx).unwrap(),
    );
    let adjusted_mean = posterior_mean(
        &study(&series, &query, dbn_posterior(&[adjusted], &[1.0])).run(&ctx).unwrap(),
    );
    assert!((unadjusted_mean - 3.0).abs() < 0.03, "unadjusted mean={unadjusted_mean}");
    assert!((adjusted_mean - 2.0).abs() < 0.03, "adjusted mean={adjusted_mean}");
    let expected = (2.0 * unadjusted_mean + adjusted_mean) / 3.0;
    assert!((mean - expected).abs() < 1e-9, "mixture mean={mean}, expected={expected}");
    assert!(bayesian.posterior.as_ref().unwrap().unidentified_mass.abs() < f64::EPSILON);
}

/// A series whose lagged treatment effect is 1 on the first half and 3 on the second half.
fn two_regime_series() -> TimeSeriesData {
    let mut schema = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("treatment", RoleHint::TreatmentCandidate),
        ("outcome", RoleHint::OutcomeCandidate),
        ("confounder", RoleHint::Context),
    ] {
        schema
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = schema.build().unwrap();
    let n: u32 = 200;
    let treatment: Vec<f64> = (0..n)
        .map(|t| f64::from((t * 7919) % 17) / 17.0 + 0.3 * (f64::from(t) * 0.37).sin())
        .collect();
    let confounder: Vec<f64> = (0..n).map(|t| (f64::from(t) * 0.23).cos()).collect();
    let mut outcome = vec![0.0; n as usize];
    for t in 1..n as usize {
        let effect = if t < 100 { 1.0 } else { 3.0 };
        outcome[t] = effect * treatment[t - 1] + 0.05 * (t as f64 * 1.7).sin();
    }
    let len = n as usize;
    let columns = vec![
        OwnedColumn::Float64(
            Float64Column::new(TREATMENT, Arc::from(treatment), ValidityBitmap::all_valid(len))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(OUTCOME, Arc::from(outcome), ValidityBitmap::all_valid(len))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(CONFOUNDER, Arc::from(confounder), ValidityBitmap::all_valid(len))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: len },
    )
    .unwrap()
}

/// The point of a Frequentist DBN-posterior effect is fit on the estimation rows of a declared
/// split, so discovery rows from a different regime do not enter it.
#[test]
fn dbn_posterior_frequentist_estimates_on_the_estimation_split() {
    let series = two_regime_series();
    let query = TemporalEffectQuery::pulse(TREATMENT, OUTCOME, 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1);
    let treatment_to_outcome = 1_u64 << 1;
    let ate = |split: Option<antecedent_data::DiscoveryEstimationSplit>| {
        let mut builder = Study::series(series.clone())
            .graph_posterior(dbn_posterior(&[treatment_to_outcome], &[1.0]))
            .temporal_query(query.clone())
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0);
        if let Some(split) = split {
            builder = builder.split(split);
        }
        builder
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(21))
            .unwrap()
            .estimate()
            .as_effect()
            .unwrap()
            .ate
    };
    let full = ate(None);
    let split =
        ate(Some(antecedent_data::DiscoveryEstimationSplit::from_sizes(200, 95, 10, 95).unwrap()));
    assert!((full - 2.0).abs() < 0.4, "the full sample blends both regimes: {full}");
    assert!((split - 3.0).abs() < 0.15, "the estimation half has effect 3, got {split}");
}

/// Atoms whose horizon estimands use different adjustment sets are not one estimand: the
/// response publishes that policy and a graph-dependent status instead of a fixed-weight mean.
#[test]
fn dbn_posterior_response_with_distinct_adjustment_sets_is_graph_dependent() {
    let (series, _) = confounded_series(true);
    let treatment_to_outcome = 1_u64 << 1;
    let confounder_to_outcome = 1_u64 << 7;
    let query = antecedent_core::ResponseQuery::new(
        antecedent_core::ResponseFunctional::InterventionResponse {
            outcome: OUTCOME,
            interventions: Arc::from([antecedent_core::Intervention::set(
                TREATMENT,
                antecedent_core::Value::f64(1.0),
            )]),
        },
    )
    .with_temporal(
        antecedent_core::TemporalResponseSpec::new(vec![1], TemporalPolicy::pulse(-1), None)
            .unwrap(),
    );
    let result = Study::series(series)
        .graph_posterior(dbn_posterior(
            &[treatment_to_outcome, treatment_to_outcome | confounder_to_outcome],
            &[0.5, 0.5],
        ))
        .query(antecedent_core::CausalQuery::Response(query))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(22))
        .unwrap();
    let structural = result.structural_response.as_ref().expect("structural mixture");
    assert_eq!(
        structural.aggregation_policy,
        Some(antecedent::StructuralAggregationPolicy::GraphDependentAtoms)
    );
    assert_eq!(result.identification.status, antecedent_core::IdentificationStatus::GraphDependent);
    assert!(matches!(
        result.response().unwrap().estimate,
        antecedent_core::ResponseIdentification::GraphDependent(_)
    ));
}
