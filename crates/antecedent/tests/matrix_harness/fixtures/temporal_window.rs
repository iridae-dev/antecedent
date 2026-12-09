//! The window analyses of a stationary template: pulse, sustained and the two conditional
//! contrasts on a `TemporalAdmg` (supplied, accepted or drawn from a graph posterior), and the
//! natural-effect decomposition on a `TemporalAdmg` and a `TemporalPag`.
//!
//! Every expected value is read from
//! `assurance/verification/conformance/estimate/temporal_window_truth`, where an independent
//! generator enumerates the noise cells of the unrolled structural model with exact rational
//! arithmetic: the effects of an intervention at a period of the window on an outcome at a later
//! period (no identification formula is involved), and a series whose consecutive windows have
//! exactly the law of the process. The window plug-in therefore reproduces the enumerated effects
//! to rounding error and the Bayesian bootstrap to its declared band. Factored from
//! `temporal_window_route_evidence.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "one design covers every supported coordinate; fixture states are small exact indices"
)]

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, Study, StudyResult,
};
use antecedent_core::{
    CausalQuery, ExecutionContext, IdentificationStatus, Lag, MediationContrast, MediationQuery,
    ResponseValue, TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, LagMask, SamplingSummary,
    TemporalAdmgAtom, with_lagged_edge,
};
use antecedent_graph::{TemporalAdmg, TemporalPag};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;
use serde_json::Value;

use crate::matrix_harness::{Case, Run};

const ALPHABET: &str = "0123456789abcdefghijklmnopqrstuv";

/// Posterior-mean tolerance of the Bayesian bootstrap around the enumerated truth.
const BAYESIAN_TOLERANCE: f64 = 3.0e-2;

fn pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/temporal_window_truth/expected.json"
    ))
    .unwrap()
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn inference_of(case: &Case) -> (InferenceMode, f64) {
    if case.bayesian() {
        (InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(100)), BAYESIAN_TOLERANCE)
    } else {
        (InferenceMode::Frequentist, 1.0e-9)
    }
}

fn states(text: &str) -> Vec<u32> {
    text.chars().map(|c| ALPHABET.find(c).unwrap() as u32).collect()
}

fn bit(states: &[u32], position: u32) -> Vec<f64> {
    states.iter().map(|state| f64::from((state >> position) & 1)).collect()
}

fn report<'a>(result: &'a StudyResult, id: &str) -> &'a RefutationReport {
    result
        .refutations
        .iter()
        .find(|report| report.refuter.as_ref() == id)
        .unwrap_or_else(|| panic!("no report {id} in {:?}", refuter_ids(result)))
}

fn refuter_ids(result: &StudyResult) -> Vec<String> {
    result.refutations.iter().map(|report| report.refuter.to_string()).collect()
}

fn discloses(result: &StudyResult, code: &str) -> bool {
    result.diagnostics.iter().any(|diagnostic| diagnostic.code.as_ref() == code)
}

fn scalar(value: Option<&ResponseValue>) -> Option<f64> {
    match value? {
        ResponseValue::Scalar(value) => Some(*value),
        _ => None,
    }
}

fn contemporaneous(edges: &[(usize, usize)], n_vars: usize) -> AdjacencyMask {
    edges
        .iter()
        .fold(AdjacencyMask::EMPTY, |mask, &(from, to)| set_edge(mask, n_vars, from, to, true))
}

fn lagged(entries: &[(u32, usize, usize)], n_vars: usize) -> LagMask {
    entries.iter().fold(LagMask::EMPTY, |word, &(lag, from, to)| {
        with_lagged_edge(word, n_vars, lag, from, to, true).unwrap()
    })
}

fn atom_posterior(weights: &[f64], atoms: &[TemporalAdmgAtom], n_vars: usize) -> GraphPosterior {
    GraphPosterior::from_atoms(
        n_vars,
        weights.to_vec(),
        atoms.iter().map(|atom| atom.contemporaneous.clone()),
        vec![0.0; n_vars * n_vars],
        vec![0.0; n_vars * n_vars],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal_window_truth"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::TemporalAdmg)
    .with_lagged_marginals(1, vec![0.0; n_vars * n_vars])
    .unwrap()
    .with_lag_masks(atoms.iter().map(|atom| atom.lagged_directed.clone()).collect::<Vec<_>>())
    .unwrap()
    .with_lag_bidirected_masks(
        atoms.iter().map(|atom| atom.lagged_bidirected.clone()).collect::<Vec<_>>(),
    )
    .unwrap()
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

/// The process followed by the process whose treatment has no effect: stationary in each half
/// with one support, the contrast an exact zero in the second.
fn broken_series() -> TimeSeriesData {
    let pin = pin();
    let mut joined = states(pin["contrast"]["series"].as_str().unwrap());
    joined.extend(states(pin["contrast"]["planted_series"].as_str().unwrap()));
    contrast_frame(&joined)
}

fn kind_of(query: Q) -> Option<&'static str> {
    Some(match query {
        Q::PulseEffect => "pulse",
        Q::SustainedEffect => "sustained",
        Q::TemporalConditionalPulse => "conditional_pulse",
        Q::TemporalConditionalSustained => "conditional_sustained",
        _ => return None,
    })
}

fn contrast_truth(kind: &str) -> f64 {
    pin()["contrast"]["truth"][kind].as_f64().unwrap()
}

fn planted_truth(kind: &str) -> f64 {
    pin()["contrast"]["planted_truth"][kind].as_f64().unwrap()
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

/// `x -> y`, `w -> y` within a period and `y(t-1) -> y(t)`.
fn contrast_template() -> TemporalAdmg {
    let mut graph = TemporalAdmg::empty();
    let y1 = graph.add_lagged(v(Y), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(v(X), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(W), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(Y), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(y1, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    graph.insert_directed(x0, y0).unwrap();
    graph
}

const XI: usize = 0;
const YI: usize = 1;
const WI: usize = 2;

/// The generating template.
fn generating_atom() -> TemporalAdmgAtom {
    TemporalAdmgAtom {
        contemporaneous: contemporaneous(&[(XI, YI), (WI, YI)], 3),
        lagged_directed: lagged(&[(1, YI, YI)], 3),
        lagged_bidirected: LagMask::EMPTY,
    }
}

/// The treatment reaches nothing: the contrast of this template is exactly zero.
fn no_effect_atom() -> TemporalAdmgAtom {
    TemporalAdmgAtom {
        contemporaneous: contemporaneous(&[(WI, YI)], 3),
        lagged_directed: lagged(&[(1, YI, YI)], 3),
        lagged_bidirected: LagMask::EMPTY,
    }
}

/// `x(t-1) -> y(t)` with `x(t-1) <-> y(t)`: a bow arc, so the window holds a hedge.
fn bow_atom() -> TemporalAdmgAtom {
    TemporalAdmgAtom {
        contemporaneous: contemporaneous(&[(XI, YI), (WI, YI)], 3),
        lagged_directed: lagged(&[(1, YI, YI), (1, XI, YI)], 3),
        lagged_bidirected: lagged(&[(1, XI, YI)], 3),
    }
}

/// The two window refuters of a cheap suite and the four of a full one.
fn window_refuters(suite: RefuteSuite) -> Vec<&'static str> {
    match suite {
        RefuteSuite::Full => vec![
            "window.stretch_80",
            "window.stretch_50",
            "window.placebo_treatment",
            "window.split_half",
        ],
        _ => vec!["window.stretch_80", "window.placebo_treatment"],
    }
}

/// Pulse, sustained and the conditional contrasts of a `TemporalAdmg` window.
pub fn prepare_effect(case: &Case) -> Result<Run, String> {
    let kind = kind_of(case.query()).ok_or_else(|| case.no_design())?;
    if case.estimator != EstimatorId::FunctionalEffect || case.graph_class() != G::TemporalAdmg {
        return Err(case.no_design());
    }
    let (inference, tolerance) = inference_of(case);
    let truth = contrast_truth(kind);
    let data = contrast_series();
    let base = Study::series(data);
    if case.graph_posterior() {
        // The validation tiers use the identified pair of atoms (the generating template at 0.6
        // and the treatment-free template at 0.4); the unvalidated tier adds the bow atom, whose
        // mass is unidentified mass and is not redistributed.
        let none = case.suite() == RefuteSuite::None;
        let (weights, atoms, mass) = if none {
            (vec![0.5, 0.3, 0.2], vec![generating_atom(), no_effect_atom(), bow_atom()], 0.2)
        } else {
            (vec![0.6, 0.4], vec![generating_atom(), no_effect_atom()], 0.0)
        };
        let expected = if none { (0.5 * truth + 0.3 * 0.0) / 0.8 } else { 0.6 * truth };
        let gp = atom_posterior(&weights, &atoms, 3);
        assert!(gp.is_lagged_temporal_admg());
        let builder = base
            .graph_posterior(gp)
            .temporal_query(contrast_query(kind))
            .inference(inference)
            .bootstrap_replicates(0);
        return Ok(Run::new(builder, 41_005, move |case, result| {
            assert_eq!(result.logical_plan.identifier.as_deref(), Some("general.id"));
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
            let mixture = result.structural_response.as_ref().expect("the atom mixture");
            assert_eq!(mixture.atoms.len(), atoms_len(none));
            assert!((mixture.unidentified_mass - mass).abs() < 1e-12, "{kind}");
            assert!(mixture.unevaluable_mass.abs() < 1e-12);
            let by_key =
                |key: u64| mixture.atoms.iter().find(|atom| atom.graph_key == key).unwrap();
            assert!((by_key(0).weight - weights[0]).abs() < 1e-12);
            assert!((by_key(1).weight - weights[1]).abs() < 1e-12);
            if !case.bayesian() {
                let atom = scalar(by_key(0).value.as_ref()).expect("the generating atom");
                assert!((atom - truth).abs() < 1e-9, "{kind}: {atom} vs {truth}");
                let zero = scalar(by_key(1).value.as_ref()).expect("the treatment-free atom");
                assert!(zero.abs() < 1e-9, "{kind}: {zero}");
            }
            if none {
                assert!(scalar(by_key(2).value.as_ref()).is_none(), "the bow atom has no value");
                assert_eq!(by_key(2).status, IdentificationStatus::NotIdentified);
            }
            let effect = result.estimate().as_effect().unwrap().ate;
            assert!((effect - expected).abs() < tolerance, "{kind}: {effect} vs {expected}");
            if none {
                // The bow atom's unidentified mass makes the answer graph dependent; the
                // validation tiers' atoms all identify the contrast.
                assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
            }
            let window = result
                .diagnostics
                .iter()
                .find(|d| d.code.as_ref() == "estimate.graph_posterior.temporal_admg_window")
                .expect("window disclosure");
            assert!(
                window.fields.iter().any(|(key, value)| {
                    key.as_ref() == "window_periods"
                        && value.split(',').any(|periods| periods == "3")
                }),
                "{:?}",
                window.fields
            );
            if case.suite() != RefuteSuite::None {
                // One mixed report per refuter, not one per atom.
                let mut found = refuter_ids(result);
                let mut want = window_refuters(case.suite());
                found.sort();
                want.sort_unstable();
                assert_eq!(found, want, "{kind} {:?}", case.suite());
                let stretch = report(result, "window.stretch_80");
                assert!((stretch.original_ate - result.effect()).abs() < tolerance, "{stretch:?}");
                assert!((stretch.refuted_ate - stretch.original_ate).abs() < 0.1, "{stretch:?}");
                let placebo = report(result, "window.placebo_treatment");
                assert!(placebo.refuted_ate.abs() < 0.1, "{kind}: {placebo:?}");
                if case.suite() == RefuteSuite::Full && !case.bayesian() {
                    // The planted break: the same posterior over the series whose treatment
                    // loses its effect halfway is flagged by the mixed split-half check.
                    let ctx = ExecutionContext::for_tests(41_007);
                    let broken = Study::series(broken_series())
                        .graph_posterior(atom_posterior(
                            &[0.6, 0.4],
                            &[generating_atom(), no_effect_atom()],
                            3,
                        ))
                        .temporal_query(contrast_query(kind))
                        .refute(RefuteSuite::Full)
                        .bootstrap_replicates(0)
                        .build()
                        .unwrap()
                        .run(&ctx)
                        .unwrap();
                    let split = report(&broken, "window.split_half");
                    assert!(!split.passed, "{kind}: {split:?}");
                }
            }
        }));
    }
    let builder = if case.accepted() {
        base.graph(AcceptedGraph::from(contrast_template()))
    } else {
        base.graph(contrast_template())
    };
    let builder =
        builder.temporal_query(contrast_query(kind)).inference(inference).bootstrap_replicates(0);
    Ok(Run::new(builder, 41_001, move |case, result| {
        assert!(
            (result.effect() - truth).abs() < tolerance,
            "{kind}: {} vs {truth}",
            result.effect()
        );
        assert!(discloses(result, "estimate.temporal_admg.window"));
        if case.suite() == RefuteSuite::None {
            return;
        }
        assert_eq!(refuter_ids(result), window_refuters(case.suite()), "{kind} {:?}", case.suite());
        // A contiguous stretch of a stationary exact-law series refits to its own contrast, near
        // the truth.
        let stretch = report(result, "window.stretch_80");
        assert!((stretch.refuted_ate - truth).abs() < 0.1, "{kind}: {stretch:?}");
        // The rotated treatment keeps its law and loses its link to the outcome.
        let placebo = report(result, "window.placebo_treatment");
        assert_eq!(placebo.replicates, 20);
        assert!(placebo.refuted_ate.abs() < 0.1, "{kind}: {placebo:?}");
        assert!((0.0..=1.0).contains(&placebo.comparison));
        if case.suite() == RefuteSuite::Full {
            // Each half of a stationary series carries the process's contrast.
            let split = report(result, "window.split_half");
            assert!(split.informative, "{kind}: {split:?}");
            assert!((split.original_ate - truth).abs() < 0.1, "{kind}: {split:?}");
            assert!((split.refuted_ate - truth).abs() < 0.1, "{kind}: {split:?}");
            if !case.bayesian() && !case.accepted() {
                // The planted violation: the effect of the treatment vanishes in the second half
                // of the series. Each half is the exact law of its own process, so the halves
                // carry the contrast and an exact zero; the split-half check detects the break.
                let ctx = ExecutionContext::for_tests(41_004);
                let broken = Study::series(broken_series())
                    .graph(contrast_template())
                    .temporal_query(contrast_query(kind))
                    .refute(RefuteSuite::Full)
                    .bootstrap_replicates(0)
                    .build()
                    .unwrap()
                    .run(&ctx)
                    .unwrap();
                let split = report(&broken, "window.split_half");
                assert!(split.informative && !split.passed, "{kind}: {split:?}");
                assert!(split.comparison < 0.01, "{kind}: {}", split.comparison);
                // The two junction windows are foreign rows of the first half, and a sustained
                // policy reads sparse conditioning cells, so the first half is only near its
                // regime's contrast.
                assert!((split.original_ate - truth).abs() < 0.15, "{kind}: {split:?}");
                assert!(
                    (split.refuted_ate - planted_truth(kind)).abs() < 0.05,
                    "{kind}: {split:?}"
                );
            }
        }
    }))
}

fn atoms_len(none: bool) -> usize {
    if none { 3 } else { 2 }
}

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

fn mediation_truth(key: &str) -> f64 {
    pin()["mediation"]["truth"][key].as_f64().unwrap()
}

fn mediation_query(contrast: MediationContrast) -> MediationQuery {
    MediationQuery::binary(v(MX), v(MY), [v(MM)], contrast)
}

/// `c(t-1) -> x`, `x -> m`, `w -> m`, `m -> y`, `x -> y`.
fn mediation_template() -> TemporalAdmg {
    let mut graph = TemporalAdmg::empty();
    let c1 = graph.add_lagged(v(C), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(v(MX), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(MW), Lag::CONTEMPORANEOUS).unwrap();
    let m0 = graph.add_lagged(v(MM), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(MY), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    graph
}

const CHEAP_IDS: [&str; 8] = [
    "mediation.sequential_ignorability",
    "mediation.placebo_mediator_total",
    "mediation.placebo_mediator_direct",
    "mediation.placebo_mediator_indirect",
    "mediation.subset_total",
    "mediation.subset_direct",
    "mediation.subset_indirect",
    "mediation.joint_stability_subset",
];

const FULL_ONLY_IDS: [&str; 5] = [
    "mediation.half_sample_total",
    "mediation.half_sample_direct",
    "mediation.half_sample_indirect",
    "mediation.joint_stability_half_sample",
    "mediation.joint_bootstrap_range",
];

fn assert_mediation_suite(result: &StudyResult, suite: RefuteSuite) {
    let found = refuter_ids(result);
    let expected = if suite == RefuteSuite::Full {
        CHEAP_IDS.len() + FULL_ONLY_IDS.len()
    } else {
        CHEAP_IDS.len()
    };
    assert_eq!(found.len(), expected, "{found:?}");
    for id in CHEAP_IDS {
        assert!(found.iter().any(|f| f == id), "missing {id} in {found:?}");
    }
    for id in FULL_ONLY_IDS {
        assert_eq!(found.iter().any(|f| f == id), suite == RefuteSuite::Full, "{id}: {found:?}");
    }
}

const CI: usize = 0;
const XM: usize = 1;
const WM: usize = 2;
const MM_I: usize = 3;
const YM: usize = 4;

/// `c(t-1) -> x`, `x -> m`, `w -> m`, `m -> y`, `x -> y`.
fn mediation_atom() -> TemporalAdmgAtom {
    TemporalAdmgAtom {
        contemporaneous: contemporaneous(&[(XM, MM_I), (WM, MM_I), (MM_I, YM), (XM, YM)], 5),
        lagged_directed: lagged(&[(1, CI, XM)], 5),
        lagged_bidirected: LagMask::EMPTY,
    }
}

/// The treatment also causes `w`, which causes both the mediator and the outcome: `w` starts a
/// path through the mediator and a path around it, a recanting witness, so the pure natural
/// indirect effect is not identified and the atom keeps its mass as unidentified mass. The total
/// effect is identified all the same.
fn recanting_witness_atom() -> TemporalAdmgAtom {
    TemporalAdmgAtom {
        contemporaneous: contemporaneous(
            &[(XM, MM_I), (XM, WM), (WM, MM_I), (WM, YM), (MM_I, YM), (XM, YM)],
            5,
        ),
        lagged_directed: lagged(&[(1, CI, XM)], 5),
        lagged_bidirected: LagMask::EMPTY,
    }
}

/// A latent cause `w(t-1)` of both the mediator and the outcome puts them in one district; no
/// node of that district has both a mediated and an unmediated edge out of it, so the pure
/// natural indirect effect is still identified, by the district formula.
fn recanting_atom() -> TemporalAdmgAtom {
    TemporalAdmgAtom {
        lagged_bidirected: lagged(&[(1, WM, MM_I), (1, WM, YM)], 5),
        ..mediation_atom()
    }
}

fn mediation_posterior() -> GraphPosterior {
    atom_posterior(
        &[0.5, 0.3, 0.2],
        &[mediation_atom(), recanting_witness_atom(), recanting_atom()],
        5,
    )
}

/// Two `TemporalPag` atoms: the template whose edges are visible (weight 0.7) and the template
/// with nothing into the treatment (weight 0.3, not identified).
fn pag_posterior() -> GraphPosterior {
    let n_vars = 5;
    let cell = n_vars * n_vars;
    let edges = [(XM, MM_I), (WM, MM_I), (MM_I, YM), (XM, YM)];
    let adjacency = contemporaneous(&edges, n_vars);
    GraphPosterior::from_atoms(
        n_vars,
        vec![0.7, 0.3],
        vec![adjacency.clone(), adjacency],
        vec![0.0; cell],
        vec![0.0; cell],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal_window_truth_pag"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Pag)
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(vec![lagged(&[(1, CI, XM)], n_vars), LagMask::EMPTY])
    .unwrap()
}

/// `c(t-1) -> x`, `x -> m`, `w -> m`, `m -> y`, `x -> y`: every edge into `m` and `y` and out of
/// `x` is visible because `c` points into `x` and `w` into `m`.
fn pag_template() -> TemporalPag {
    let mut graph = TemporalPag::empty();
    let c1 = graph.add_lagged(v(C), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(v(MX), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(MW), Lag::CONTEMPORANEOUS).unwrap();
    let m0 = graph.add_lagged(v(MM), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(MY), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    graph
}

/// The enumerated truth lies in the identified set the result publishes (the range of the
/// functionals over the candidates), or equals the point when one functional identifies it.
fn assert_brackets(result: &StudyResult, truth: f64, tolerance: f64, label: &str) {
    match result.structural_response.as_ref().and_then(|mixture| mixture.identified_set.as_ref()) {
        Some(set) => {
            assert!(
                set.lower[0] - tolerance <= truth && truth <= set.upper[0] + tolerance,
                "{label}: [{}, {}] against {truth}",
                set.lower[0],
                set.upper[0]
            );
        }
        None => {
            assert!((result.effect() - truth).abs() < tolerance, "{label}: {}", result.effect());
        }
    }
}

/// The natural indirect effect of the window mediation process on a `TemporalAdmg` or a
/// `TemporalPag`, the decomposition published beside it.
pub fn prepare_mediation(case: &Case) -> Result<Run, String> {
    if case.estimator != EstimatorId::FunctionalEffect {
        return Err(case.no_design());
    }
    let (inference, tolerance) = inference_of(case);
    let base = Study::series(mediation_series());
    let want = mediation_truth("natural_indirect_effect");
    let query = CausalQuery::Mediation(mediation_query(MediationContrast::NaturalIndirect));
    let pag = match case.graph_class() {
        G::TemporalAdmg => false,
        G::TemporalPag => true,
        _ => return Err(case.no_design()),
    };
    let builder = match (case.structure(), pag) {
        (_, _) if case.graph_posterior() && pag => base.graph_posterior(pag_posterior()),
        (_, _) if case.graph_posterior() => base.graph_posterior(mediation_posterior()),
        (_, true) if case.accepted() => base.graph(AcceptedGraph::from(pag_template())),
        (_, true) => base.graph(pag_template()),
        (_, false) if case.accepted() => base.graph(AcceptedGraph::from(mediation_template())),
        (_, false) => base.graph(mediation_template()),
    }
    .query(query)
    .inference(inference)
    .bootstrap_replicates(0);
    Ok(Run::new(builder, 42_001, move |case, result| {
        let label = format!("{:?} {:?}", case.structure(), case.suite());
        if pag {
            // The enumerated truth lies in the identified set, or equals the point.
            assert_brackets(result, want, tolerance, &label);
            if !case.graph_posterior() {
                assert!(discloses(result, "estimate.temporal_pag.window"));
            }
            if case.graph_posterior() {
                let mixture = result.structural_response.as_ref().expect("the atom mixture");
                assert!((mixture.unidentified_mass - 0.3).abs() < 1e-12, "{label}");
                assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
            }
            if case.suite() != RefuteSuite::None {
                let found = refuter_ids(result);
                let has = |prefix: &str| found.iter().any(|id| id.starts_with(prefix));
                assert!(has("mediation.sequential_ignorability"), "{found:?}");
                assert!(has("mediation.joint_stability_subset"), "{found:?}");
                assert_eq!(
                    has("mediation.joint_bootstrap_range"),
                    case.suite() == RefuteSuite::Full
                );
                let placebos: Vec<_> = result
                    .refutations
                    .iter()
                    .filter(|r| r.refuter.starts_with("mediation.placebo_mediator_indirect"))
                    .collect();
                assert!(!placebos.is_empty(), "{found:?}");
                for placebo in &placebos {
                    // The rotated mediator carries no indirect effect.
                    assert!(placebo.refuted_ate.abs() < 0.05, "{placebo:?}");
                }
                let low = placebos.iter().map(|p| p.original_ate).fold(f64::MAX, f64::min);
                let high = placebos.iter().map(|p| p.original_ate).fold(f64::MIN, f64::max);
                assert!(
                    low - tolerance.max(0.05) <= want && want <= high + tolerance.max(0.05),
                    "[{low}, {high}] against {want}"
                );
            }
            return;
        }
        assert!(
            (result.effect() - want).abs() < tolerance,
            "{label}: {} vs {want}",
            result.effect()
        );
        let components = result.payload().mediation().expect("the decomposition");
        if case.graph_posterior() {
            // The indirect effect: the generating atom (weight 0.5) and the latent-cause atom
            // (0.2) identify it to the enumerated value; the recanting-witness atom's 0.3 is
            // unidentified mass, never redistributed. The total is identified by every atom.
            let mixture = result.structural_response.as_ref().expect("the atom mixture");
            assert!(
                (mixture.unidentified_mass - 0.3).abs() < 1e-12,
                "{}",
                mixture.unidentified_mass
            );
            assert!(mixture.unevaluable_mass.abs() < 1e-12);
            assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
            let by_key =
                |key: u64| mixture.atoms.iter().find(|atom| atom.graph_key == key).unwrap();
            assert_eq!(by_key(1).status, IdentificationStatus::NotIdentified);
            if !case.bayesian() {
                for key in [0, 2] {
                    let atom = scalar(by_key(key).value.as_ref()).expect("an identified atom");
                    assert!((atom - want).abs() < 1e-9, "atom {key}: {atom}");
                }
            }
            assert!(
                (components.total.unwrap() - mediation_truth("total_effect")).abs() < tolerance,
                "{:?}",
                components.total
            );
        } else {
            for (published, key) in [
                (components.total, "total_effect"),
                (components.direct, "natural_direct_effect"),
                (components.mediated, "natural_indirect_effect"),
            ] {
                let published = published.expect("every component is identified");
                assert!(
                    (published - mediation_truth(key)).abs() < tolerance,
                    "{label} {key}: {published}"
                );
            }
            assert!(discloses(result, "estimate.temporal_admg.window"));
        }
        if case.suite() == RefuteSuite::None {
            return;
        }
        if case.graph_posterior() {
            let found = refuter_ids(result);
            for id in [
                "mediation.sequential_ignorability",
                "mediation.placebo_mediator_indirect",
                "mediation.joint_stability_subset",
            ] {
                assert!(found.iter().any(|f| f == id), "missing {id} in {found:?}");
            }
            assert_eq!(
                found.iter().any(|id| id == "mediation.joint_bootstrap_range"),
                case.suite() == RefuteSuite::Full,
                "{found:?}"
            );
        } else {
            assert_mediation_suite(result, case.suite());
            // The mediator rotated by whole windows loses its link to the outcome: the indirect
            // effect the series carries is removed and the total is kept.
            let placebo = report(result, "mediation.placebo_mediator_indirect");
            assert!((placebo.original_ate - want).abs() < tolerance, "{placebo:?}");
            assert!(placebo.refuted_ate.abs() < 0.05, "{placebo:?}");
            let total = report(result, "mediation.placebo_mediator_total");
            assert!(
                (total.refuted_ate - mediation_truth("total_effect")).abs() < 0.05,
                "{total:?}"
            );
            // Every stability refit returns the enumerated component on the exact-law table.
            let subset = report(result, "mediation.subset_indirect");
            assert!((subset.refuted_ate - want).abs() < 0.05, "{subset:?}");
        }
    }))
}
