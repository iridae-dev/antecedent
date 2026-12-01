//! Engineering tests of the surface `pag_identified_envelope_numeric_pins.rs` covers. `pag_identified_envelope_numeric_pins.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::analysis::RetainedOperation;
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ConditionalEffectQuery, ExecutionContext, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag};

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/pag_ate_envelope_identified/expected.json"
    ))
    .unwrap()
}

fn columns(pin: &serde_json::Value) -> Vec<&str> {
    pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect()
}

fn expand_contingency(pin: &serde_json::Value) -> TabularData {
    let columns = columns(pin);
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (i, name) in columns.iter().enumerate() {
            values[i].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(values.iter()).map(|(name, col)| (*name, col.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn index(pin: &serde_json::Value, name: &str) -> u32 {
    u32::try_from(columns(pin).iter().position(|c| *c == name).unwrap()).unwrap()
}

fn endpoint(mark: &str) -> Endpoint {
    match mark {
        "tail" => Endpoint::Tail,
        "arrow" => Endpoint::Arrow,
        "circle" => Endpoint::Circle,
        other => panic!("unknown endpoint {other}"),
    }
}

fn pag_from_pin(pin: &serde_json::Value) -> Pag {
    let mut pag = Pag::with_variables(u32::try_from(columns(pin).len()).unwrap());
    for edge in pin["graph"]["marked_edges"].as_array().unwrap() {
        pag.insert_marked(MarkedEdge {
            a: DenseNodeId::from_raw(index(pin, edge[0].as_str().unwrap())),
            b: DenseNodeId::from_raw(index(pin, edge[1].as_str().unwrap())),
            at_a: endpoint(edge[2].as_str().unwrap()),
            at_b: endpoint(edge[3].as_str().unwrap()),
            middle: MiddleMark::Empty,
        })
        .unwrap();
    }
    pag
}

fn ate_query(pin: &serde_json::Value) -> AverageEffectQuery {
    AverageEffectQuery::with_levels(
        VariableId::from_raw(index(pin, pin["query"]["treatment"].as_str().unwrap())),
        VariableId::from_raw(index(pin, pin["query"]["outcome"].as_str().unwrap())),
        pin["query"]["control_level"].as_f64().unwrap(),
        pin["query"]["active_level"].as_f64().unwrap(),
    )
}

fn conditional_query(pin: &serde_json::Value) -> ConditionalEffectQuery {
    let modifier = index(pin, pin["conditional"]["modifier"].as_str().unwrap());
    ConditionalEffectQuery::try_new(
        ate_query(pin).with_effect_modifiers([VariableId::from_raw(modifier)]),
    )
    .unwrap()
}

#[derive(Default)]
struct RecordingProgress(std::sync::Mutex<Vec<String>>);

impl antecedent_core::ProgressSink for RecordingProgress {
    fn report(&self, _fraction: f64, stage: &str) {
        self.0.lock().unwrap().push(stage.to_owned());
    }
}

fn recording_ctx(seed: u64) -> (ExecutionContext, Arc<RecordingProgress>) {
    let sink = Arc::new(RecordingProgress::default());
    let mut ctx = ExecutionContext::for_tests(seed);
    ctx.progress = Some(Arc::clone(&sink) as Arc<dyn antecedent_core::ProgressSink>);
    (ctx, sink)
}

fn identify_computations(sink: &RecordingProgress) -> usize {
    sink.0.lock().unwrap().iter().filter(|stage| stage.as_str() == "identify.compute").count()
}

fn cached_count(result: &antecedent::StudyResult) -> usize {
    result.diagnostics.iter().filter(|d| d.code.as_ref() == "exec.identify.cached").count()
}

fn build(
    data: &TabularData,
    pag: &Pag,
    accepted: bool,
    query: CausalQuery,
    inference: InferenceMode,
    suite: RefuteSuite,
) -> Study {
    let builder = Study::tabular(data.clone());
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(pag.clone()))
    } else {
        builder.graph(pag.clone())
    };
    builder.query(query).inference(inference).refute(suite).bootstrap_replicates(0).build().unwrap()
}

fn bayes(block: &serde_json::Value) -> InferenceMode {
    InferenceMode::Bayesian(
        BayesianConfig::conjugate()
            .n_draws(usize::try_from(block["n_draws"].as_u64().unwrap()).unwrap())
            .prior_scale(block["prior_scale"].as_f64().unwrap()),
    )
}

/// The envelope itself: seven completions, six identified at the pinned
/// adjustment sets (so the mixture really averages two different effects),
/// one unidentified.
#[test]
fn pag_identified_envelope_completions_match_the_fixture() {
    let pin = pin();
    let pag = pag_from_pin(&pin);
    for query in [ate_query(&pin), conditional_query(&pin).inner] {
        let env = antecedent_identify::GeneralizedAdjustmentIdentifier::new()
            .identify_pag_envelope(&pag, &query)
            .unwrap();
        let id = &pin["identification"];
        assert_eq!(env.cases.len() as u64, id["completion_count"].as_u64().unwrap());
        assert_eq!(env.identified_weight.0, id["identified_mass"].as_f64().unwrap());
        assert_eq!(env.unidentified_weight.0, id["unidentified_mass"].as_f64().unwrap());
        let sets: Vec<Vec<String>> = env
            .cases
            .iter()
            .filter(|c| !c.result.estimands.is_empty())
            .map(|c| {
                c.result.estimands[0]
                    .adjustment_set
                    .iter()
                    .map(|v| columns(&pin)[v.raw() as usize].to_owned())
                    .collect()
            })
            .collect();
        let expected: Vec<Vec<String>> = pin["identified_completions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                c["adjustment_set"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_owned())
                    .collect()
            })
            .collect();
        assert_eq!(sets, expected, "identified completion adjustment sets");
        assert!(sets.iter().any(Vec::is_empty) && sets.iter().any(|s| !s.is_empty()));
    }
}

#[test]
fn pag_effect_executes_from_retained_plan_after_builder_is_dropped() {
    let fixture = pin();
    let data = expand_contingency(&fixture);
    let graph = pag_from_pin(&fixture);
    let query = ate_query(&fixture);
    let expected = fixture["frequentist"]["expected_ate"].as_f64().unwrap();
    let context = ExecutionContext::for_tests(23);
    let builder = build(
        &data,
        &graph,
        false,
        CausalQuery::AverageEffect(query),
        InferenceMode::Frequentist,
        RefuteSuite::None,
    );
    let prepared = builder.prepare(&context).unwrap();
    assert!(matches!(prepared.retained_operation(), RetainedOperation::StaticClassEffect(..)));
    drop(builder);

    let result = prepared.estimate(&data, &context).unwrap();
    assert!((result.estimate().as_effect().unwrap().ate - expected).abs() < 1e-10);
    assert!(result.diagnostics.iter().any(|item| item.code.as_ref() == "exec.identify.cached"));
    let artifact = prepared
        .encode_contracted_result(&result, "checked-static-class-effect", &context)
        .unwrap();
    let consumed = antecedent_io::replay_analysis_result(&artifact).unwrap();
    assert!(
        consumed.acceptance.unresolved.iter().any(|reason| {
            reason.as_ref() == "dependencies.checked_static_class_effect_operation"
        })
    );
    assert!(!consumed.acceptance.accepts_as_replayed_program());
}

fn response_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/class_aware_envelope/pag_identified.json"
    ))
    .unwrap()
}

/// Fresh run and prepared click of a response study; the click must reuse the
/// frozen envelope.
fn fresh_and_click(study: &Study, data: &TabularData, seed: u64) -> Vec<antecedent::StudyResult> {
    let (ctx, sink) = recording_ctx(seed);
    let fresh = study.clone().run(&ctx).unwrap();
    let click = study.prepare(&ctx).unwrap().estimate(data, &ctx).unwrap();
    assert_eq!(identify_computations(&sink), 2, "the click must reuse the prepared envelope");
    // A one-shot class response executes its retained prepared plan, so the
    // fresh result reports the identification it reused from that plan.
    assert_eq!(cached_count(&fresh), 1);
    assert_eq!(cached_count(&click), 1);
    vec![fresh, click]
}

/// `ResponseCurve × Pag` for both inferences on explicit and accepted
/// structure (`class_aware_envelope/pag_identified.json`, curve section): a
/// continuous linear law on a PAG whose four MAG completions all identify by
/// adjusting `{z}`. The agreeing completions publish a point-identified curve
/// whose `[0, 1]` levels match the structural sample-covariate levels and
/// whose contrast matches both the structural slope and the `AverageEffect`
/// cell on the same PAG and table.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for pag identified envelope response curve pins structural contrast"
)]
fn pag_identified_envelope_response_curve_pins_structural_contrast() {
    use antecedent_core::{
        ContinuousDomain, GridSpec, ResponseFunctional, ResponseIdentification, ResponseQuery,
        ResponseValue,
    };
    let rpin = response_pin();
    let spec = &rpin["curve"];
    let n = usize::try_from(spec["law"]["n"].as_u64().unwrap()).unwrap();
    let wave = |i: usize, freq: f64| (i as f64 * freq).sin();
    let z: Vec<f64> = (0..n).map(|i| wave(i, 0.37)).collect();
    let r: Vec<f64> = (0..n).map(|i| wave(i, 0.53)).collect();
    let t: Vec<f64> = (0..n).map(|i| 0.5 + 0.5 * z[i] + 0.4 * r[i] + 0.5 * wave(i, 0.61)).collect();
    let noise: Vec<f64> = (0..n).map(|i| 0.02 * wave(i, 0.29)).collect();
    let slope = spec["true_contrast"].as_f64().unwrap();
    let y: Vec<f64> = (0..n).map(|i| 0.1 + slope * t[i] + 0.2 * z[i] + noise[i]).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let grid: Vec<f64> =
        spec["grid"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let truth: Vec<f64> =
        grid.iter().map(|a| 0.1 + slope * a + 0.2 * mean(&z) + mean(&noise)).collect();
    let columns: Vec<&str> =
        spec["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(columns, ["t", "y", "z", "r"]);
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("r", r.as_slice()),
    ])
    .unwrap();
    let mut pag = Pag::with_variables(4);
    let node = |name: &str| {
        DenseNodeId::from_raw(
            u32::try_from(columns.iter().position(|c| *c == name).unwrap()).unwrap(),
        )
    };
    for edge in spec["graph"]["marked_edges"].as_array().unwrap() {
        pag.insert_marked(MarkedEdge {
            a: node(edge[0].as_str().unwrap()),
            b: node(edge[1].as_str().unwrap()),
            at_a: endpoint(edge[2].as_str().unwrap()),
            at_b: endpoint(edge[3].as_str().unwrap()),
            middle: MiddleMark::Empty,
        })
        .unwrap();
    }
    let (treatment, outcome) = (VariableId::from_raw(0), VariableId::from_raw(1));
    let curve = CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome,
        treatment: ContinuousDomain::new(treatment, GridSpec::Values(grid.clone().into())),
    }));
    let id = &spec["identification"];
    let envelope = format!(
        "identified_mass={}, unidentified_mass={}, cases={}",
        id["identified_mass"].as_f64().unwrap(),
        id["unidentified_mass"].as_f64().unwrap(),
        id["completion_count"].as_u64().unwrap()
    );
    for bayesian in [false, true] {
        let block = if bayesian { &spec["bayesian"] } else { &spec["frequentist"] };
        let inference = if bayesian { bayes(block) } else { InferenceMode::Frequentist };
        let level_tol = block["level_tolerance"].as_f64().unwrap();
        let contrast_tol = block["contrast_tolerance"].as_f64().unwrap();
        for accepted in [false, true] {
            let label = format!("bayesian={bayesian} accepted={accepted}");
            let ate = build(
                &data,
                &pag,
                accepted,
                CausalQuery::AverageEffect(AverageEffectQuery::with_levels(
                    treatment, outcome, grid[0], grid[1],
                )),
                inference.clone(),
                RefuteSuite::None,
            )
            .run(&ExecutionContext::for_tests(1))
            .unwrap()
            .estimate()
            .as_effect()
            .unwrap()
            .ate;
            let study =
                build(&data, &pag, accepted, curve.clone(), inference.clone(), RefuteSuite::None);
            for result in fresh_and_click(&study, &data, 1) {
                assert_eq!(result.support_status().unwrap().as_str(), "supported", "{label}");
                assert_eq!(
                    result.logical_plan.estimator.as_deref(),
                    block["estimator"].as_str(),
                    "{label}"
                );
                assert!(
                    result.diagnostics.iter().any(|d| d.code.as_ref() == "identify.pag.envelope"
                        && d.message.contains(&envelope)),
                    "{label}: envelope must report {envelope}"
                );
                let atoms = &result.structural_response.as_ref().expect("completion atoms").atoms;
                assert_eq!(atoms.len() as u64, id["completion_count"].as_u64().unwrap());
                let ResponseIdentification::PointIdentified(ResponseValue::Surface {
                    mean: curve,
                    ..
                }) = &result.response().unwrap().estimate
                else {
                    panic!("{label}: agreeing completions publish a point-identified curve");
                };
                for atom in atoms {
                    let Some(ResponseValue::Surface { mean, .. }) = &atom.value else {
                        panic!("{label}: every completion is evaluable");
                    };
                    assert_eq!(mean.as_ref(), curve.as_ref(), "{label}: completions agree");
                }
                for (value, level) in curve.iter().zip(&truth) {
                    assert!((value - level).abs() < level_tol, "{label}: level {value} vs {level}");
                }
                let contrast = curve[1] - curve[0];
                assert!(
                    (contrast - slope).abs() < contrast_tol,
                    "{label}: curve contrast {contrast} vs structural {slope}"
                );
                assert!(
                    (contrast - ate).abs() < contrast_tol,
                    "{label}: curve contrast {contrast} vs AverageEffect {ate}"
                );
                assert!(result.refutations.is_empty(), "{label}: validation none");
            }
        }
    }
}

