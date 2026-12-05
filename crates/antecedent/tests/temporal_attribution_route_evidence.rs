//! Lag-aligned `TemporalDag` attribution: known truth, checked execution, typed refusals.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::RetainedOperation;
use antecedent::{
    AcceptedGraph, BayesianConfig, CellStatus, EstimatorId, IdentifierId, InferenceMode,
    RefuteSuite, Study, SupportCell, classify, refused_message,
};
use antecedent_core::{
    AnomalyAttributionQuery, CausalQuery, ChangeAttributionQuery, ExecutionContext, IntervalMethod,
    Lag, PopulationSelector, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalDag, ensure_lagged};
use antecedent_identify::IdentificationStatus;

fn temporal_chain() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let parent = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let child = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(parent, child).unwrap();
    graph
}

fn series(x: &[f64], y: &[f64]) -> TimeSeriesData {
    TimeSeriesData::from_f64_columns([("x", x), ("y", y)], 1).unwrap()
}

fn anomaly_series(outlier: f64) -> TimeSeriesData {
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = (0..20).map(|i| if i == 19 { outlier } else { 2.0 * f64::from(i) }).collect();
    series(&x, &y)
}

/// The information-theoretic anomaly score of every lag-aligned tick of
/// `anomaly_series(200.0)`, from its definition: `-ln P(|Z| >= |y - median| / (1.4826 * MAD))`
/// for a standard normal `Z`, over the target's aligned marginal. A lag-one graph scores ticks
/// 1..20, whose `y` is 2, 4, ..., 36 and 200: median 20, MAD 10, scale 14.82602218505602
/// (1.482602218505602 = 1 / Phi^-1(3/4)), so the outlier at tick 19 sits at z = 12.1409 and
/// scores `-ln erfc(z / sqrt 2)` = 76.4287. Evaluated in double precision with Python's
/// `math.erfc`, never the code under test. Index `tick - 1`.
const LAG_ONE_IT_SCORES: [f64; 19] = [
    1.492_915_295_173_389_7,
    1.271_160_559_766_433_3,
    1.064_142_177_867_212,
    0.871_575_107_810_935_6,
    0.693_147_180_559_945_3,
    0.528_516_907_824_258_3,
    0.377_311_326_521_408_14,
    0.239_123_964_199_094_54,
    0.113_513_034_685_681_15,
    0.0,
    0.113_513_034_685_681_15,
    0.239_123_964_199_094_54,
    0.377_311_326_521_408_14,
    0.528_516_907_824_258_3,
    0.693_147_180_559_945_3,
    0.871_575_107_810_935_6,
    1.064_142_177_867_212,
    1.271_160_559_766_433_3,
    76.428_737_753_109_52,
];

/// Every published tick score equals its definition value. A double-precision Gaussian tail
/// at z near 12 is accurate to a relative 1e-10 or better, which enters `-ln` as an absolute
/// error of the same size; 1e-8 leaves room for the two evaluations' rounding.
fn assert_lag_one_it_scores(rows: &[usize], scores: &[f64]) {
    assert_eq!(rows.len(), LAG_ONE_IT_SCORES.len(), "every aligned tick is scored");
    for (tick, score) in rows.iter().zip(scores) {
        let want = LAG_ONE_IT_SCORES[*tick - 1];
        assert!((score - want).abs() <= 1e-8, "tick {tick}: IT score {score} vs {want}");
    }
}

fn change_series(second_shift: f64) -> TimeSeriesData {
    let x: Vec<f64> = (0..80).map(|i| f64::from(i % 40) * 0.1).collect();
    let y: Vec<f64> = (0..80)
        .map(|i| {
            let x = f64::from(i % 40) * 0.1;
            if i < 40 { 1.0 + 2.0 * x } else { 6.0 + second_shift + 2.0 * x }
        })
        .collect();
    series(&x, &y)
}

// The query names original ticks [0, 40) and [40, 80). A lag-one graph
// excludes only tick 0, so the means use 39 and 40 observations respectively.
// The DGP is 1 + 2*x before tick 40 and 6 + second_shift + 2*x afterwards;
// its original x ramp restarts at tick 40. Compute the resulting finite-window
// mean difference directly, independently of the fitted attribution machinery.
fn complete_window_mean_shift(second_shift: f64) -> f64 {
    let x = |tick: u32| f64::from(tick % 40) * 0.1;
    let mean_baseline_x = (1..40).map(x).sum::<f64>() / 39.0;
    let mean_comparison_x = (40..80).map(x).sum::<f64>() / 40.0;
    5.0 + second_shift + 2.0 * (mean_comparison_x - mean_baseline_x)
}

fn staged_attribution() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_attribution/expected.json"
    ))
    .unwrap()
}

fn refuse(cell: SupportCell, reason: &str) {
    assert!(matches!(classify(cell), CellStatus::NotSupported));
    assert!(refused_message(cell).contains(reason), "refusal was {}", refused_message(cell));
}

/// Independent check previously cited by the claim of capability `structural.gcm_attribute_dag`,
/// matrix `AnomalyAttribution/TemporalDag/explicit/Frequentist/none`, matrix
/// `ChangeAttribution/TemporalDag/explicit/Frequentist/none`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn temporal_attribution_frequentist_known_truth() {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(frequentist_body)
        .expect("spawn evidence thread")
        .join()
        .expect("evidence body panicked");
}

#[allow(
    clippy::too_many_lines,
    reason = "the route-evidence body: builds, seals, executes and re-executes each frequentist temporal attribution"
)]
#[allow(
    clippy::float_cmp,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn frequentist_body() {
    let ctx = ExecutionContext::for_tests(13);
    let truth = staged_attribution();
    let graph = temporal_chain();

    let anomaly = anomaly_series(200.0);
    let anomaly_query = CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
        [VariableId::from_raw(1)],
        100,
    ));
    let anomaly_builder = Study::series(anomaly.clone())
        .graph(graph.clone())
        .query(anomaly_query.clone())
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let mut anomaly_prepared = anomaly_builder.prepare(&ctx).unwrap();
    let RetainedOperation::Attribution(plan) = anomaly_prepared.retained_operation() else {
        panic!("sealed anomaly operation")
    };
    assert_eq!(plan.query, anomaly_query);
    assert_eq!(plan.identifier, IdentifierId::GcmParametric);
    assert_eq!(plan.estimator, EstimatorId::GcmFit);
    assert_eq!(plan.graph_edges.as_ref(), &[(2, 1)]);
    assert_eq!(
        plan.identification_status,
        IdentificationStatus::IdentifiedUnderParametricRestrictions
    );
    drop(anomaly_builder);
    let anomaly_result = anomaly_prepared.estimate_series(&anomaly, &ctx).unwrap();
    assert!(anomaly_result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    assert!(
        anomaly_result.diagnostics.iter().any(|d| d.code.as_ref() == "gcm.attribution.lag_aligned")
    );
    assert!(anomaly_result.posterior.is_none());
    assert_eq!(
        anomaly_result.interval().as_ref().map(|binding| binding.method),
        Some(IntervalMethod::None)
    );
    let scores = anomaly_result.anomaly().expect("anomaly result");
    let score = scores.iter().find(|score| score.target == VariableId::from_raw(1)).unwrap();
    let top = score.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    let top_row = usize::try_from(truth["anomaly"]["top_row"].as_u64().unwrap()).unwrap();
    assert!(score.scores[top.0] >= truth["anomaly"]["score_min"].as_f64().unwrap());
    assert_eq!(score.rows[top.0], top_row, "the injected outlier is the top anomaly");
    assert_lag_one_it_scores(&score.rows, &score.scores);
    let refreshed = anomaly_prepared.refresh_series(anomaly_series(220.0), &ctx).unwrap();
    assert!(refreshed.anomaly().unwrap()[0].scores.iter().any(|score| score.is_finite()));
    let artifact = anomaly_prepared
        .encode_contracted_result(&refreshed, "checked-temporal-anomaly-attribution", &ctx)
        .unwrap();
    let consumed = antecedent_io::replay_analysis_result(&artifact).unwrap();
    assert!(
        consumed
            .acceptance
            .unresolved
            .iter()
            .any(|reason| { reason.as_ref() == "dependencies.checked_attribution_operation" })
    );
    assert!(!consumed.acceptance.accepts_as_replayed_program());

    let change = change_series(0.0);
    let change_query = ChangeAttributionQuery::new(
        VariableId::from_raw(1),
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
    );
    let change_target = CausalQuery::ChangeAttribution(change_query);
    let change_builder = Study::series(change.clone())
        .graph(temporal_chain())
        .query(change_target.clone())
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let mut change_prepared = change_builder.prepare(&ctx).unwrap();
    let RetainedOperation::Attribution(plan) = change_prepared.retained_operation() else {
        panic!("sealed change operation")
    };
    assert_eq!(plan.query, change_target);
    assert_eq!(plan.identifier, IdentifierId::GcmParametric);
    assert_eq!(plan.estimator, EstimatorId::GcmFit);
    assert_eq!(plan.graph_edges.as_ref(), &[(2, 1)]);
    drop(change_builder);
    let initial = change_prepared.estimate_series(&change, &ctx).unwrap();
    assert_eq!(truth["change"]["total_change"].as_f64().unwrap(), 5.0);
    let expected = complete_window_mean_shift(0.0);
    assert!((expected - 4.9).abs() < 1e-12);
    // Keep the original 0.1 model-sampling band around the complete-window truth.
    let tolerance = truth["change"]["tolerance"].as_f64().unwrap().min(0.1);
    let initial_change = initial.change_attribution().unwrap().total_change;
    assert!(
        (initial_change - expected).abs() < tolerance,
        "known population mean shift: {initial_change}"
    );
    assert!(initial.posterior.is_none());
    assert_eq!(
        initial.interval().as_ref().map(|binding| binding.method),
        Some(IntervalMethod::None)
    );
    let refreshed = change_prepared.refresh_series(change_series(0.5), &ctx).unwrap();
    let refreshed_change = refreshed.change_attribution().unwrap().total_change;
    assert!(
        (refreshed_change - complete_window_mean_shift(0.5)).abs() < tolerance,
        "refreshed known population shift: {refreshed_change}"
    );
    let artifact = change_prepared
        .encode_contracted_result(&refreshed, "checked-temporal-change-attribution", &ctx)
        .unwrap();
    let consumed = antecedent_io::replay_analysis_result(&artifact).unwrap();
    assert!(
        consumed
            .acceptance
            .unresolved
            .iter()
            .any(|reason| { reason.as_ref() == "dependencies.checked_attribution_operation" })
    );
    assert!(!consumed.acceptance.accepts_as_replayed_program());

    let cheap = Study::series(anomaly.clone())
        .graph(temporal_chain())
        .query(anomaly_query.clone())
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::Cheap)
        .build();
    // Cheap and full validation are the functional refuter state: an executing, unsupported cell.
    assert!(cheap.is_ok(), "{:?}", cheap.err());
    let full = Study::series(anomaly.clone())
        .graph(temporal_chain())
        .query(anomaly_query.clone())
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::Full)
        .build();
    assert!(full.is_ok(), "{:?}", full.err());
    let accepted = Study::series(anomaly.clone())
        .graph(AcceptedGraph::from(temporal_chain()))
        .query(anomaly_query)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .build();
    // An accepted TemporalDag is attributed as a supplied one.
    assert!(accepted.is_ok(), "{:?}", accepted.err());
    // The class and posterior cells are supported by their own known-truth evidence
    // (class_attribution_known_truth); only a change attribution's validation is refused.
    let supported = |query, graph, structure, inference, validation| {
        let cell = SupportCell::from_labels(query, graph, structure, inference, validation)
            .expect("support axis");
        assert!(matches!(classify(cell), CellStatus::Supported), "{cell:?}");
    };
    supported("AnomalyAttribution", "TemporalCpdag", "explicit", "Frequentist", "none");
    supported("ChangeAttribution", "TemporalPag", "explicit", "Bayesian", "none");
    supported("AnomalyAttribution", "TemporalCpdag", "graph_posterior", "Frequentist", "none");
    refuse(
        SupportCell::from_labels(
            "ChangeAttribution",
            "TemporalPag",
            "explicit",
            "Bayesian",
            "cheap",
        )
        .expect("support axis"),
        "Cheap and full validation of a change attribution",
    );
}

/// An accepted `TemporalDag` is attributed as a supplied one: the accepted record is the
/// structure's provenance, not a different graph. Both queries and both inference modes hold
/// the lag-aligned truth of the staged fixture.
#[test]
fn temporal_accepted_attribution_known_truth() {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(accepted_body)
        .expect("spawn evidence thread")
        .join()
        .expect("evidence body panicked");
}

#[allow(
    clippy::float_cmp,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn accepted_body() {
    let ctx = ExecutionContext::for_tests(13);
    let truth = staged_attribution();
    let top_row = usize::try_from(truth["anomaly"]["top_row"].as_u64().unwrap()).unwrap();
    assert_eq!(truth["change"]["total_change"].as_f64().unwrap(), 5.0);
    let expected = complete_window_mean_shift(0.0);
    assert!((expected - 4.9).abs() < 1e-12);
    for (inference, anomaly_estimator, change_estimator) in [
        (InferenceMode::Frequentist, EstimatorId::GcmFit, EstimatorId::GcmFit),
        (
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(4)),
            EstimatorId::GcmFitBayesian,
            EstimatorId::GcmAttributionBayesian,
        ),
    ] {
        let anomaly = anomaly_series(200.0);
        let anomaly_query = CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            100,
        ));
        let anomaly_builder = Study::series(anomaly.clone())
            .graph(AcceptedGraph::from(temporal_chain()))
            .query(anomaly_query.clone())
            .inference(inference.clone())
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let anomaly_prepared = anomaly_builder.prepare(&ctx).unwrap();
        let RetainedOperation::Attribution(plan) = anomaly_prepared.retained_operation() else {
            panic!("sealed anomaly operation")
        };
        assert_eq!(plan.query, anomaly_query);
        assert_eq!(plan.identifier, IdentifierId::GcmParametric);
        assert_eq!(plan.estimator, anomaly_estimator);
        assert_eq!(plan.graph_edges.as_ref(), &[(2, 1)]);
        drop(anomaly_builder);
        let result = anomaly_prepared.estimate_series(&anomaly, &ctx).unwrap();
        assert_eq!(result.posterior.is_some(), matches!(inference, InferenceMode::Bayesian(_)));
        let scores = result.anomaly().expect("anomaly result");
        let score = scores.iter().find(|score| score.target == VariableId::from_raw(1)).unwrap();
        let top = score.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        assert_eq!(score.rows[top.0], top_row, "the injected outlier is the top anomaly");
        assert!(score.scores[top.0] >= truth["anomaly"]["score_min"].as_f64().unwrap());
        assert_lag_one_it_scores(&score.rows, &score.scores);
        if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
            antecedent::evidence_unit!("matrix", &unit.record_id());
        }

        let change = change_series(0.0);
        let change_target = CausalQuery::ChangeAttribution(ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        ));
        let change_builder = Study::series(change.clone())
            .graph(AcceptedGraph::from(temporal_chain()))
            .query(change_target.clone())
            .inference(inference.clone())
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let change_prepared = change_builder.prepare(&ctx).unwrap();
        let RetainedOperation::Attribution(plan) = change_prepared.retained_operation() else {
            panic!("sealed change operation")
        };
        assert_eq!(plan.query, change_target);
        assert_eq!(plan.estimator, change_estimator);
        drop(change_builder);
        let result = change_prepared.estimate_series(&change, &ctx).unwrap();
        let total = result.change_attribution().unwrap().total_change;
        let tolerance = truth["change"]["tolerance"].as_f64().unwrap().min(0.1);
        assert!((total - expected).abs() < tolerance, "known population mean shift: {total}");
        if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
            antecedent::evidence_unit!("matrix", &unit.record_id());
        }
    }
}

/// Independent check previously cited by the claim of capability `structural.gcm_attribute_dag`,
/// matrix `AnomalyAttribution/TemporalDag/explicit/Bayesian/none`, matrix
/// `ChangeAttribution/TemporalDag/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn temporal_attribution_bayesian_known_truth() {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(bayesian_body)
        .expect("spawn evidence thread")
        .join()
        .expect("evidence body panicked");
}

#[allow(
    clippy::too_many_lines,
    reason = "the route-evidence body: builds, seals, executes and re-executes each Bayesian temporal attribution"
)]
#[allow(
    clippy::float_cmp,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn bayesian_body() {
    let ctx = ExecutionContext::for_tests(13);
    let truth = staged_attribution();
    let inference = InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(4));

    let anomaly = anomaly_series(200.0);
    let anomaly_query = CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
        [VariableId::from_raw(1)],
        100,
    ));
    let anomaly_builder = Study::series(anomaly.clone())
        .graph(temporal_chain())
        .query(anomaly_query.clone())
        .inference(inference.clone())
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let anomaly_prepared = anomaly_builder.prepare(&ctx).unwrap();
    let RetainedOperation::Attribution(plan) = anomaly_prepared.retained_operation() else {
        panic!("sealed anomaly operation")
    };
    assert_eq!(plan.identifier, IdentifierId::GcmParametric);
    assert_eq!(plan.estimator, EstimatorId::GcmFitBayesian);
    drop(anomaly_builder);
    let anomaly_result = anomaly_prepared.estimate_series(&anomaly, &ctx).unwrap();
    // The block Bayesian bootstrap publishes its posterior and credible interval.
    assert!(anomaly_result.posterior.is_some());
    assert!(anomaly_result.effect().is_finite());
    assert_eq!(
        anomaly_result.interval().as_ref().map(|binding| binding.method),
        Some(IntervalMethod::PosteriorQuantile)
    );
    assert!(
        anomaly_result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "gcm.attribution.block_bayesian_bootstrap")
    );
    let scores = anomaly_result.anomaly().unwrap();
    let score = scores.iter().find(|score| score.target == VariableId::from_raw(1)).unwrap();
    let top = score.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    assert_eq!(
        score.rows[top.0],
        usize::try_from(truth["anomaly"]["top_row"].as_u64().unwrap()).unwrap()
    );
    assert_lag_one_it_scores(&score.rows, &score.scores);
    let artifact = anomaly_prepared
        .encode_contracted_result(&anomaly_result, "checked-temporal-bayesian-anomaly", &ctx)
        .unwrap();
    let consumed = antecedent_io::replay_analysis_result(&artifact).unwrap();
    assert!(
        consumed
            .acceptance
            .unresolved
            .iter()
            .any(|reason| { reason.as_ref() == "dependencies.checked_attribution_operation" })
    );
    assert!(!consumed.acceptance.accepts_as_replayed_program());

    let change = change_series(0.0);
    let change_target = CausalQuery::ChangeAttribution(ChangeAttributionQuery::new(
        VariableId::from_raw(1),
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
    ));
    let change_builder = Study::series(change.clone())
        .graph(temporal_chain())
        .query(change_target)
        .inference(inference)
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let change_prepared = change_builder.prepare(&ctx).unwrap();
    let RetainedOperation::Attribution(plan) = change_prepared.retained_operation() else {
        panic!("sealed change operation")
    };
    assert_eq!(plan.estimator, EstimatorId::GcmAttributionBayesian);
    drop(change_builder);
    let result = change_prepared.estimate_series(&change, &ctx).unwrap();
    assert_eq!(truth["change"]["total_change"].as_f64().unwrap(), 5.0);
    let expected = complete_window_mean_shift(0.0);
    assert!((expected - 4.9).abs() < 1e-12);
    // Keep the original 0.1 model-sampling band around the complete-window truth.
    let tolerance = truth["change"]["tolerance"].as_f64().unwrap().min(0.1);
    let total = result.change_attribution().unwrap().total_change;
    assert!((total - expected).abs() < tolerance, "known population mean shift: {total}");
    assert!(result.posterior.is_some());
    assert!(result.effect().is_finite());
    // Retain the existing 0.5 posterior band for the four-draw estimate; the
    // center is the DGP mean difference on the complete observed windows.
    assert!(
        (result.effect() - expected).abs() < 0.5,
        "posterior mean {} stays near the shift {expected}",
        result.effect()
    );
    assert_eq!(
        result.interval().as_ref().map(|binding| binding.method),
        Some(IntervalMethod::PosteriorQuantile)
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "gcm.attribution.block_bayesian_bootstrap")
    );
    let artifact = change_prepared
        .encode_contracted_result(&result, "checked-temporal-bayesian-change", &ctx)
        .unwrap();
    let consumed = antecedent_io::replay_analysis_result(&artifact).unwrap();
    assert!(
        consumed
            .acceptance
            .unresolved
            .iter()
            .any(|reason| { reason.as_ref() == "dependencies.checked_attribution_operation" })
    );
    assert!(!consumed.acceptance.accepts_as_replayed_program());

    let mut prior = BayesianConfig::conjugate().n_draws(4);
    prior.prior_artifact = Some(Arc::<[u8]>::from([1u8]));
    let refused = Study::series(anomaly)
        .graph(temporal_chain())
        .query(anomaly_query)
        .inference(InferenceMode::Bayesian(prior))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&ctx);
    assert!(refused.unwrap_err().to_string().contains("does not accept coefficient priors"));
}

/// The same two source-tick windows still define the change after the suite refits the lagged
/// program on subsets and block resamples. Tick zero has no lagged history.
#[test]
fn temporal_dag_change_validation_keeps_the_two_lag_aligned_populations() {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(|| {
            let data = change_series(0.0);
            let query = CausalQuery::ChangeAttribution(ChangeAttributionQuery::new(
                VariableId::from_raw(1),
                PopulationSelector::TimeRange { start: 0, end: 40 },
                PopulationSelector::TimeRange { start: 40, end: 80 },
            ));
            let ctx = ExecutionContext::for_tests(13);
            let observed = complete_window_mean_shift(0.0);
            let truth = staged_attribution();
            let tolerance = truth["change"]["tolerance"].as_f64().unwrap().min(0.1);
            for (inference_name, inference) in [
                ("Frequentist", InferenceMode::Frequentist),
                ("Bayesian", InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64))),
            ] {
                for (suite, validation) in [(RefuteSuite::Cheap, "cheap"), (RefuteSuite::Full, "full")] {
                    for (accepted, structure) in [(false, "explicit"), (true, "accepted")] {
                        let builder = Study::series(data.clone());
                        let graph = temporal_chain();
                        let builder = if accepted { builder.graph(AcceptedGraph::from(graph)) } else { builder.graph(graph) };
                        let label = format!("ChangeAttribution/TemporalDag/{structure}/{inference_name}/{validation}");
                        let result = builder.query(query.clone()).inference(inference.clone()).refute(suite)
                            .bootstrap_replicates(0).build().unwrap().run(&ctx)
                            .unwrap_or_else(|error| panic!("{label}: {error}"));
                        assert_eq!(result.support_status(), Some(CellStatus::Supported), "{label}");
                        let unit = result.unit().expect("the temporal change suite publishes an exact cell");
                        assert_eq!(unit.record_id(), label);
                        let change = result.change_attribution().unwrap();
                        assert!((change.observed_change.unwrap_or(change.total_change) - observed).abs() < tolerance, "{label}: {change:?}");
                        assert!((change.contribution_sum() - change.total_change).abs() < 1e-8, "{label}");
                        for refuter in ["target.subset_stability", "target.bootstrap_stability"] {
                            if suite == RefuteSuite::Cheap && refuter == "target.bootstrap_stability" {
                                continue;
                            }
                            let report = result.refutations.iter().find(|r| r.refuter.as_ref() == refuter)
                                .unwrap_or_else(|| panic!("{label}: missing {refuter}"));
                            assert!(report.informative, "{label}: {report:?}");
                        }
                        antecedent::evidence_unit!("matrix", &unit.record_id());
                    }
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
