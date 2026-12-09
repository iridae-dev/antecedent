//! Engineering tests of the surface `temporal_window_route_evidence.rs` covers. `temporal_window_route_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "one loop covers every supported coordinate; fixture states are small exact indices"
)]

use antecedent::{AcceptedGraph, CausalError, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, ExecutionContext, Lag, MediationContrast, MediationQuery, TemporalEffectQuery,
    TemporalPolicy, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalAdmg, TemporalPag};
use antecedent_identify::IdentificationError;
use serde_json::Value;

const ALPHABET: &str = "0123456789abcdefghijklmnopqrstuv";

fn pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_window_truth/expected.json"
    ))
    .unwrap()
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn states(text: &str) -> Vec<u32> {
    text.chars().map(|c| ALPHABET.find(c).unwrap() as u32).collect()
}

fn bit(states: &[u32], position: u32) -> Vec<f64> {
    states.iter().map(|state| f64::from((state >> position) & 1)).collect()
}

// ---------------------------------------------------------------------------
// The contrast process: columns x, y, w.
// ---------------------------------------------------------------------------

const X: u32 = 0;
const Y: u32 = 1;
const W: u32 = 2;

fn contrast_frame(states: &[u32]) -> TimeSeriesData {
    let (x, y, w) = (bit(states, 0), bit(states, 1), bit(states, 2));
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
        1,
    )
    .unwrap()
}

/// The series whose windows are exactly the law of the process.
fn contrast_series() -> TimeSeriesData {
    contrast_frame(&states(pin()["contrast"]["series"].as_str().unwrap()))
}

/// The pulse at the first treated period read at the next period, the sustained policy on that
/// period and the one after it, and each conditioned on `w` at the first treated period.
fn contrast_query(kind: &str) -> TemporalEffectQuery {
    let base = TemporalEffectQuery::pulse(v(X), v(Y), 1.0).with_horizon_steps(2);
    match kind {
        "pulse" => base,
        "sustained" => base.with_policy(TemporalPolicy::sustained(0, 1)),
        "conditional_pulse" => base.with_effect_modifiers([v(W)]),
        "conditional_sustained" => {
            base.with_policy(TemporalPolicy::sustained(0, 1)).with_effect_modifiers([v(W)])
        }
        other => panic!("unknown contrast kind {other}"),
    }
}

#[allow(
    dead_code,
    reason = "a shape shared with temporal_window_route_evidence.rs, whose tests use the rest"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// `x -> y`, `w -> y` within a period and `y(t-1) -> y(t)`.
    Generating,
    /// The generating template with a declared latent cause of `w(t-1)` and `y(t)`.
    DeclaredLatent,
    /// The generating template without `x -> y`: the treatment reaches nothing.
    NoEffect,
    /// The generating template with `x(t-1) -> y(t)` and `x(t-1) <-> y(t)`: a bow arc.
    Bow,
    /// The generating template with `x -> w`: the modifier is a consequence of the treatment.
    ModifierReached,
}

fn contrast_template(shape: Shape) -> TemporalAdmg {
    let mut graph = TemporalAdmg::empty();
    let y1 = graph.add_lagged(v(Y), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(v(X), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(W), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(Y), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(y1, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    if shape != Shape::NoEffect {
        graph.insert_directed(x0, y0).unwrap();
    }
    match shape {
        Shape::DeclaredLatent => {
            let w1 = graph.add_lagged(v(W), Lag::from_raw(1)).unwrap();
            graph.insert_bidirected(w1, y0).unwrap();
        }
        Shape::Bow => {
            let x1 = graph.add_lagged(v(X), Lag::from_raw(1)).unwrap();
            graph.insert_directed(x1, y0).unwrap();
            graph.insert_bidirected(x1, y0).unwrap();
        }
        Shape::ModifierReached => graph.insert_directed(x0, w0).unwrap(),
        Shape::Generating | Shape::NoEffect => {}
    }
    graph
}

fn contrast_study(
    data: &TimeSeriesData,
    structure: &str,
    template: TemporalAdmg,
    query: TemporalEffectQuery,
    inference: InferenceMode,
    suite: RefuteSuite,
) -> Study {
    let base = Study::series(data.clone());
    let base = if structure == "accepted" {
        base.graph(AcceptedGraph::from(template))
    } else {
        base.graph(template)
    };
    base.temporal_query(query)
        .inference(inference)
        .refute(suite)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

#[test]
fn the_fixture_enumerates_distinct_pulse_and_sustained_truths_and_a_bow_that_is_not_identified() {
    let pin = pin();
    let truth = &pin["contrast"]["truth"];
    assert!((truth["pulse"].as_f64().unwrap() - 0.125).abs() < 1e-15);
    assert!((truth["sustained"].as_f64().unwrap() - 0.375).abs() < 1e-15);
    // Two structural models over one observed law whose effects differ: the effect is not a
    // function of the observed law, so a window that holds a bow arc has no identified value.
    let bow = &pin["bow_witness"];
    assert_eq!(bow["observed_law_with_effect"], bow["observed_law_without_effect"]);
    assert_ne!(bow["effect_with"], bow["effect_without"]);
}

// ---------------------------------------------------------------------------
// A TemporalAdmg supplied or accepted: pulse, sustained and the conditional contrasts.
// ---------------------------------------------------------------------------

#[test]
#[allow(
    clippy::no_effect_underscore_binding,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn temporal_admg_window_contrasts_refuse_a_hedge_and_a_modifier_the_treatment_reaches() {
    let _inferences = ("Frequentist", "Bayesian");
    let data = contrast_series();
    let ctx = ExecutionContext::for_tests(41_003);
    for kind in ["pulse", "sustained", "conditional_pulse", "conditional_sustained"] {
        let built = contrast_study(
            &data,
            "explicit",
            contrast_template(Shape::Bow),
            contrast_query(kind),
            InferenceMode::Frequentist,
            RefuteSuite::None,
        );
        for refusal in [built.run(&ctx).unwrap_err(), built.prepare(&ctx).unwrap_err()] {
            assert_eq!(refusal.reason_code(), Some("effect_not_identified"), "{kind}: {refusal}");
        }
    }
    let refusal = contrast_study(
        &data,
        "explicit",
        contrast_template(Shape::ModifierReached),
        contrast_query("conditional_pulse"),
        InferenceMode::Frequentist,
        RefuteSuite::None,
    )
    .run(&ctx)
    .unwrap_err();
    assert!(
        matches!(
            refusal.peeled(),
            CausalError::Identify(IdentificationError::UnsupportedQuery { .. })
        ),
        "{refusal}"
    );
}

// ---------------------------------------------------------------------------
// A graph posterior over lagged TemporalAdmg atoms: the window contrasts.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The mediation process: columns c, x, w, m, y.
// ---------------------------------------------------------------------------

const C: u32 = 0;
const MX: u32 = 1;
const MW: u32 = 2;
const MM: u32 = 3;
const MY: u32 = 4;

fn mediation_series() -> TimeSeriesData {
    let states = states(pin()["mediation"]["series"].as_str().unwrap());
    let columns: Vec<Vec<f64>> = (0..5).map(|position| bit(&states, position)).collect();
    TimeSeriesData::from_f64_columns(
        [
            ("c", columns[0].as_slice()),
            ("x", columns[1].as_slice()),
            ("w", columns[2].as_slice()),
            ("m", columns[3].as_slice()),
            ("y", columns[4].as_slice()),
        ],
        1,
    )
    .unwrap()
}

fn mediation_query(contrast: MediationContrast) -> MediationQuery {
    MediationQuery::binary(v(MX), v(MY), [v(MM)], contrast)
}

#[allow(
    dead_code,
    reason = "a shape shared with temporal_window_route_evidence.rs, whose tests use the rest"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum MediationShape {
    /// `c(t-1) -> x`, `x -> m`, `w -> m`, `m -> y`, `x -> y`.
    Generating,
    /// The generating template with a latent common cause of the mediator and the outcome.
    Recanting,
}

fn mediation_template(shape: MediationShape) -> TemporalAdmg {
    let mut graph = TemporalAdmg::empty();
    let c1 = graph.add_lagged(v(C), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(v(MX), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(MW), Lag::CONTEMPORANEOUS).unwrap();
    let m0 = graph.add_lagged(v(MM), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(MY), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    if shape == MediationShape::Recanting {
        graph.insert_bidirected(m0, y0).unwrap();
    }
    graph
}

fn mediation_study(
    data: &TimeSeriesData,
    structure: &str,
    template: TemporalAdmg,
    contrast: MediationContrast,
    inference: InferenceMode,
    suite: RefuteSuite,
) -> Study {
    let base = Study::series(data.clone());
    let base = if structure == "accepted" {
        base.graph(AcceptedGraph::from(template))
    } else {
        base.graph(template)
    };
    base.query(CausalQuery::Mediation(mediation_query(contrast)))
        .inference(inference)
        .refute(suite)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

#[test]
#[allow(
    clippy::no_effect_underscore_binding,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn temporal_admg_window_mediation_refuses_a_recanting_district() {
    let _inferences = ("Frequentist", "Bayesian");
    let data = mediation_series();
    let ctx = ExecutionContext::for_tests(42_003);
    let refusal = mediation_study(
        &data,
        "explicit",
        mediation_template(MediationShape::Recanting),
        MediationContrast::NaturalIndirect,
        InferenceMode::Frequentist,
        RefuteSuite::None,
    )
    .run(&ctx)
    .unwrap_err();
    assert_eq!(refusal.reason_code(), Some("effect_not_identified"), "{refusal}");
}

// ---------------------------------------------------------------------------
// A graph posterior over lagged TemporalAdmg atoms: the mediation decomposition.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// A TemporalPag: the same process read through the ADMGs that share its maximal ancestral graph.
// ---------------------------------------------------------------------------

/// The same template with nothing pointing into `x`: every edge out of the treatment is invisible.
fn invisible_pag_template() -> TemporalPag {
    let mut graph = TemporalPag::empty();
    let x0 = graph.add_lagged(v(MX), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(MW), Lag::CONTEMPORANEOUS).unwrap();
    let m0 = graph.add_lagged(v(MM), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(MY), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    graph
}

fn pag_study(
    data: &TimeSeriesData,
    structure: &str,
    template: TemporalPag,
    contrast: MediationContrast,
    inference: InferenceMode,
    suite: RefuteSuite,
) -> Study {
    let base = Study::series(data.clone());
    let base = if structure == "accepted" {
        base.graph(AcceptedGraph::from(template))
    } else {
        base.graph(template)
    };
    base.query(CausalQuery::Mediation(mediation_query(contrast)))
        .inference(inference)
        .refute(suite)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

#[test]
#[allow(
    clippy::no_effect_underscore_binding,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn temporal_pag_window_mediation_refuses_a_treatment_with_only_invisible_edges() {
    let _inferences = ("Frequentist", "Bayesian");
    let data = mediation_series();
    let ctx = ExecutionContext::for_tests(43_003);
    let error = pag_study(
        &data,
        "explicit",
        invisible_pag_template(),
        MediationContrast::NaturalIndirect,
        InferenceMode::Frequentist,
        RefuteSuite::None,
    )
    .run(&ctx)
    .unwrap_err();
    assert_eq!(error.reason_code(), Some("effect_not_identified"), "{error}");
}
