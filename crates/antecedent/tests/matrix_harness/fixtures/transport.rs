//! Transport of a mean curve from a trial to a target population on a selection diagram, read
//! under every graph class the support matrix names. Factored from the transport half of
//! `transport_interference_cell_evidence.rs`; every expected value is computed without the engine:
//!
//! * the closed-form two-row inverse-odds sum pinned in
//!   `assurance/verification/conformance/estimate/staged_transport`
//!   (`(+2 * 3 - 2 * 1) / 2 = 2`) and its delta-method standard error, `sqrt(36 + 4 + 4 + 4) / 2`
//!   from the per-row influences `+6`, `-2` (trial rows) and `-2`, `-2` (target rows);
//! * the Dirichlet(1, 1) row-weight moments pinned in
//!   `assurance/verification/conformance/estimate/bayesian_trial_transport` (the draw is
//!   `8 U - 2`);
//! * the Poisson-binomial moments of the fixture, counted by hand: two trial rows where the
//!   supplied selection probabilities (one half, four rows) imply two, one treated trial row where
//!   the arm probabilities (one half, two trial rows) imply one.
//!
//! The query is the same on every structure, so one value is checked on all of them; what differs
//! is how sID reads the supplied structure. A point-identified structure (an explicit or accepted
//! graph, empty selection target set) certifies the direct formula on every class; a graph
//! posterior over the covariate `z` as selection target mixes the atoms sID certifies and states
//! the mass of the atoms it does not.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::support::SupportGraphClass as G;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, Study, StudyBuilder,
    StudyResult, TransportTrialSpec,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, DeclaredSamplingDesign, ExecutionContext, GridSpec,
    IdentificationStatus, ResponseFunctional, ResponseQuery, ResponseValue, TransportQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, adjacency_mask_from_admg,
    adjacency_mask_from_cpdag, adjacency_masks_from_pag,
};
use antecedent_estimate::ScoreDependence;
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, Pag, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

use crate::matrix_harness::{Case, Run};

const SEED: u64 = 8_101;

const A: u32 = 0;
const Y: u32 = 1;
const TRIAL: u32 = 2;
const SEL: u32 = 3;
const PROP: u32 = 4;
const Z: u32 = 5;
const NODES: u32 = 6;

fn sampling(label: &str) -> SamplingSummary {
    SamplingSummary {
        ess: 1.0,
        diagnostics: InferenceDiagnostics::analytic(label),
        rejected_invalid: 0,
    }
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn ids(result: &StudyResult) -> Vec<String> {
    result.refutations.iter().map(|report| report.refuter.to_string()).collect()
}

fn report<'a>(result: &'a StudyResult, id: &str) -> &'a RefutationReport {
    result
        .refutations
        .iter()
        .find(|report| report.refuter.as_ref() == id)
        .unwrap_or_else(|| panic!("no report {id} in {:?}", ids(result)))
}

/// The pinned two-trial-row fixture with a covariate column. `selection` is the selection
/// probability the caller supplies on every row.
fn transport_data(selection: f64) -> TabularData {
    TabularData::from_f64_columns([
        ("a", &[1.0, 0.0, 0.0, 0.0][..]),
        ("y", &[3.0, 1.0, 0.0, 0.0][..]),
        ("trial", &[1.0, 1.0, 0.0, 0.0][..]),
        ("s", &[selection; 4][..]),
        ("e", &[0.5, 0.5, 0.5, 0.5][..]),
        ("z", &[0.0, 1.0, 0.0, 1.0][..]),
    ])
    .unwrap()
}

fn transport_query() -> TransportQuery {
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(Y),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(A),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    });
    TransportQuery::new(response, "trial", "target", [VariableId::from_raw(A)])
}

fn trial_spec() -> TransportTrialSpec {
    TransportTrialSpec {
        trial: VariableId::from_raw(TRIAL),
        selection_probability: VariableId::from_raw(SEL),
        treatment_probability: VariableId::from_raw(PROP),
    }
}

fn targets(raw: &[u32]) -> Arc<[VariableId]> {
    Arc::from(raw.iter().map(|id| VariableId::from_raw(*id)).collect::<Vec<_>>())
}

fn transport_inference(bayesian: bool) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(2_000))
    } else {
        InferenceMode::Frequentist
    }
}

/// The closed-form values the transport cells are checked against.
struct TransportPins {
    ipw: f64,
    ipw_tolerance: f64,
    mean: f64,
    mean_tolerance: f64,
    variance: f64,
    variance_tolerance: f64,
}

fn transport_pins() -> TransportPins {
    let ipw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/staged_transport/expected.json"
    ))
    .unwrap();
    let posterior: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/bayesian_trial_transport/expected.json"
    ))
    .unwrap();
    TransportPins {
        ipw: ipw["ipw"].as_f64().unwrap(),
        ipw_tolerance: ipw["tolerance"].as_f64().unwrap(),
        mean: posterior["expected_mean"].as_f64().unwrap(),
        mean_tolerance: posterior["mean_tolerance"].as_f64().unwrap(),
        variance: posterior["expected_variance"].as_f64().unwrap(),
        variance_tolerance: posterior["variance_tolerance"].as_f64().unwrap(),
    }
}

/// `sqrt(sum of squared per-row influences) / target rows` for the pinned fixture: the trial
/// rows contribute `+6` and `-2`, the two target rows `-ipw = -2` each.
fn delta_method_se() -> f64 {
    (36.0_f64 + 4.0 + 4.0 + 4.0).sqrt() / 2.0
}

/// A `TemporalAdmg` reads the rows as one series: the Bartlett long-run variance of the same
/// influences `(+6, -2, -2, -2)` at the default lag of four rows, two. The autocovariances are
/// `48` at lag zero, `-4` at lag one and `-8` at lag two, so the long-run variance is
/// `48 + 2 * (2/3 * -4 + 1/3 * -8) = 112 / 3`.
fn newey_west_se() -> f64 {
    (112.0_f64 / 3.0).sqrt() / 2.0
}

/// A temporal structure reads the four fixture rows as one series. The fixture declares that
/// series with a Newey-West lag of two, so the closed-form pins hold: the Bartlett error of
/// [`newey_west_se`] and blocks of two rows in the Bayesian draws. Without the declaration the
/// route sizes the series on the contrast's influence and reports the equal-weighted cosine
/// error, which four rows have no closed form for.
fn declared_series(builder: StudyBuilder, temporal: bool) -> StudyBuilder {
    if temporal {
        builder
            .sampling_design(DeclaredSamplingDesign::DependentTimeSeries)
            .score_dependence(ScoreDependence::NeweyWest { lag: 2 })
    } else {
        builder
    }
}

/// `a -> y`: the selection diagram of a model with no latent confounding.
fn direct_dag() -> Dag {
    let mut dag = Dag::with_variables(NODES);
    dag.insert_directed(node(A), node(Y)).unwrap();
    dag
}

fn directed_admg(directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(NODES);
    for &(from, to) in directed {
        graph.insert_directed(node(from), node(to)).unwrap();
    }
    for &(left, right) in bidirected {
        graph.insert_bidirected(node(left), node(right)).unwrap();
    }
    graph
}

/// `a - y - z`: no collider, so three DAG completions (`a -> y -> z`, `a <- y -> z` and
/// `a <- y <- z`). With the covariate `z` as the selection target the first two certify the
/// direct formula (`z` is not an ancestor of `y`) and the third standardizes over `z`.
fn open_chain() -> Cpdag {
    let mut graph = Cpdag::with_variables(NODES);
    graph.insert_undirected(node(A), node(Y)).unwrap();
    graph.insert_undirected(node(Z), node(Y)).unwrap();
    graph
}

/// `a -> y <- z` as a Cpdag: the collider is compelled, so the class is the single DAG, and with
/// the covariate `z` as the selection target sID standardizes over it.
fn collider_cpdag() -> Cpdag {
    let mut dag = Dag::with_variables(NODES);
    dag.insert_directed(node(A), node(Y)).unwrap();
    dag.insert_directed(node(Z), node(Y)).unwrap();
    Cpdag::from_dag(&dag)
}

/// `a o-o y`: every completion and every ADMG sharing its m-separation model certifies the
/// direct formula when the selection target is not an ancestor of the outcome.
fn open_pag() -> Pag {
    let mut pag = Pag::with_variables(NODES);
    pag.insert_circle_circle(node(A), node(Y)).unwrap();
    pag
}

/// `a -> y` as a Pag: its MAG completion is itself.
fn direct_pag() -> Pag {
    let mut pag = Pag::with_variables(NODES);
    pag.insert_directed(node(A), node(Y)).unwrap();
    pag
}

/// `a -> z -> y` with `trial <-> s`: the non-singleton c-component leaves sID without a
/// certificate.
fn uncertified_pag() -> Pag {
    let mut pag = Pag::with_variables(NODES);
    pag.insert_directed(node(A), node(Z)).unwrap();
    pag.insert_directed(node(Z), node(Y)).unwrap();
    pag.insert_bidirected(node(TRIAL), node(SEL)).unwrap();
    pag
}

/// The selection diagram as the case's graph class reads it, with the empty selection target set
/// (so the formula is the direct one on every class and member).
fn bind(builder: StudyBuilder, case: &Case) -> Result<StudyBuilder, String> {
    macro_rules! with {
        ($graph:expr) => {
            if case.accepted() {
                builder.graph(AcceptedGraph::from($graph))
            } else {
                builder.graph($graph)
            }
        };
    }
    Ok(match case.graph_class() {
        G::Dag => with!(direct_dag()),
        G::Admg => with!(directed_admg(&[(A, Y)], &[])),
        G::TemporalAdmg => with!(
            TemporalAdmg::from_static_contemporaneous(&directed_admg(&[(A, Y)], &[])).unwrap()
        ),
        G::Cpdag => with!(open_chain()),
        G::Pag => with!(open_pag()),
        other => return Err(format!("{}: no transport structure for {other:?}", case.unit_id())),
    })
}

/// The atoms of the Dag, Admg and `TemporalAdmg` posteriors, with the covariate `z` as the
/// selection target:
///
/// * `direct`: `a -> y`; no population-varying mechanism is an ancestor of `y`.
/// * `standardized`: `a -> y <- z`; `z` is a parentless pre-treatment covariate.
/// * `recursive`: `a -> z -> y`; sID certifies a recursive factorization the weighting cannot
///   evaluate.
/// * `uncertified`: `a -> z -> y` with `trial <-> s`: the non-singleton c-component leaves sID
///   without a certificate (an ADMG only).
fn posterior_atoms() -> [Admg; 4] {
    [
        directed_admg(&[(A, Y)], &[]),
        directed_admg(&[(A, Y), (Z, Y)], &[]),
        directed_admg(&[(A, Z), (Z, Y)], &[]),
        directed_admg(&[(A, Z), (Z, Y)], &[(TRIAL, SEL)]),
    ]
}

fn mask_posterior(
    kind: GraphPosteriorAtomKind,
    weights: &[f64],
    graphs: &[Admg],
    label: &str,
) -> GraphPosterior {
    let n = NODES as usize;
    let masks: Vec<_> = graphs.iter().map(|g| adjacency_mask_from_admg(g).unwrap()).collect();
    GraphPosterior::new(
        n,
        weights.to_vec(),
        masks,
        vec![0.0; n * n],
        vec![0.0; n * n],
        sampling(label),
    )
    .unwrap()
    .with_atom_kind(kind)
}

fn cpdag_posterior(weights: &[f64], graphs: &[Cpdag]) -> GraphPosterior {
    let n = NODES as usize;
    let masks: Vec<_> =
        graphs.iter().map(|graph| adjacency_mask_from_cpdag(graph).unwrap()).collect();
    GraphPosterior::new(
        n,
        weights.to_vec(),
        masks,
        vec![0.0; n * n],
        vec![0.0; n * n],
        sampling("graph_posterior_transport_cpdag"),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Cpdag)
}

fn pag_posterior(weights: &[f64], graphs: &[Pag]) -> GraphPosterior {
    let n = NODES as usize;
    let mut masks = Vec::new();
    let mut marks = Vec::new();
    for graph in graphs {
        let (mask, mark) = adjacency_masks_from_pag(graph).unwrap();
        masks.push(mask);
        marks.push(mark);
    }
    GraphPosterior::new(
        n,
        weights.to_vec(),
        masks,
        vec![0.0; n * n],
        vec![0.0; n * n],
        sampling("graph_posterior_transport_pag"),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Pag)
    .with_mark_atoms(marks)
    .unwrap()
}

/// The posterior of one atom kind and the mass each lost axis holds, decided atom by atom by sID
/// on its own selection diagram.
struct PosteriorCase {
    posterior: GraphPosterior,
    identified: f64,
    unidentified: f64,
    unevaluable: f64,
    status: IdentificationStatus,
}

fn posterior_case(class: G) -> Result<PosteriorCase, String> {
    let atoms = posterior_atoms();
    Ok(match class {
        // direct, standardized and recursive.
        G::Dag | G::TemporalAdmg => PosteriorCase {
            posterior: mask_posterior(
                if matches!(class, G::Dag) {
                    GraphPosteriorAtomKind::Dag
                } else {
                    GraphPosteriorAtomKind::TemporalAdmg
                },
                &[0.5, 0.3, 0.2],
                &atoms[..3],
                "graph_posterior_transport_dag",
            ),
            identified: 0.8,
            unidentified: 0.0,
            unevaluable: 0.2,
            status: IdentificationStatus::GraphDependent,
        },
        // direct, standardized, recursive and uncertified.
        G::Admg => PosteriorCase {
            posterior: mask_posterior(
                GraphPosteriorAtomKind::Admg,
                &[0.35, 0.25, 0.2, 0.2],
                &atoms,
                "graph_posterior_transport_admg",
            ),
            identified: 0.6,
            unidentified: 0.2,
            unevaluable: 0.2,
            status: IdentificationStatus::GraphDependent,
        },
        // The open chain (two direct completions, one standardizing) and the compelled collider.
        G::Cpdag => PosteriorCase {
            posterior: cpdag_posterior(&[0.7, 0.3], &[open_chain(), collider_cpdag()]),
            identified: 1.0,
            unidentified: 0.0,
            unevaluable: 0.0,
            status: IdentificationStatus::PartiallyIdentified,
        },
        // `a o-o y`, `a -> z -> y` with `trial <-> s`, and `a -> y`.
        G::Pag => PosteriorCase {
            posterior: pag_posterior(
                &[0.5, 0.25, 0.25],
                &[open_pag(), uncertified_pag(), direct_pag()],
            ),
            identified: 0.75,
            unidentified: 0.25,
            unevaluable: 0.0,
            status: IdentificationStatus::GraphDependent,
        },
        other => return Err(format!("no transport posterior for {other:?}")),
    })
}

/// The case's study with `selection` as the supplied selection probability: a point-identified
/// structure has the empty selection target set, a graph posterior the covariate `z`.
fn study_builder(case: &Case, selection: f64) -> Result<StudyBuilder, String> {
    let temporal = matches!(case.graph_class(), G::TemporalAdmg);
    let data = Study::tabular(transport_data(selection));
    let (base, selection_targets): (StudyBuilder, &[u32]) = if case.graph_posterior() {
        let posterior = posterior_case(case.graph_class())?.posterior;
        (data.graph_posterior(posterior), &[Z][..])
    } else {
        (bind(data, case)?, &[][..])
    };
    Ok(declared_series(base, temporal)
        .query(CausalQuery::Transport(transport_query()))
        .selection_targets(targets(selection_targets))
        .transport_trial(trial_spec())
        .inference(transport_inference(case.bayesian()))
        .bootstrap_replicates(0))
}

/// The weighting values and publishes the pinned contrast.
fn assert_point(result: &StudyResult, bayesian: bool, temporal: bool) {
    let pins = transport_pins();
    let effect = result.estimate().as_effect().unwrap();
    assert_eq!(result.logical_plan.identifier.as_deref(), Some("transport.sid"));
    if bayesian {
        // Dirichlet(1, 1) over the two trial rows makes the draw 8 U - 2.
        let posterior = result.posterior.as_ref().expect("a transport posterior");
        assert_eq!(posterior.draws.n_draws, 2_000);
        assert!((posterior.summaries.mean[0] - pins.mean).abs() < pins.mean_tolerance);
        let variance = posterior.summaries.sd[0].powi(2);
        if temporal {
            // The rows are one series: the draw weights circular blocks, so only the mean is
            // pinned by the independent row-Dirichlet moments.
            assert!(variance.is_finite() && variance > 0.0, "{variance}");
        } else {
            assert!((variance - pins.variance).abs() < pins.variance_tolerance, "{variance}");
        }
        assert!((effect.ate - posterior.summaries.mean[0]).abs() < 1e-12);
        assert_eq!(
            result.logical_plan.estimator.as_deref(),
            Some("transport.trial_bayesian_bootstrap")
        );
    } else {
        assert!((effect.ate - pins.ipw).abs() <= pins.ipw_tolerance, "{}", effect.ate);
        assert!((result.transport().unwrap().ipw - pins.ipw).abs() <= pins.ipw_tolerance);
        let want = if temporal { newey_west_se() } else { delta_method_se() };
        assert!((effect.se_analytic() - want).abs() < 1e-12, "{}", effect.se_analytic());
        assert_eq!(result.logical_plan.estimator.as_deref(), Some("transport.trial_ipw"));
    }
}

const TRANSPORT_CHEAP: [&str; 4] = [
    "transport.selection_calibration",
    "transport.arm_calibration",
    "transport.selection_overlap",
    "transport.treatment_overlap",
];

/// The transport-native suite on the pinned fixture, each statistic counted by hand.
fn assert_suite(result: &StudyResult, suite: RefuteSuite) {
    let found = ids(result);
    if suite == RefuteSuite::None {
        assert!(found.is_empty(), "{found:?}");
        return;
    }
    for id in TRANSPORT_CHEAP {
        assert!(found.iter().any(|f| f == id), "{id} in {found:?}");
    }
    assert_eq!(
        found.iter().any(|f| f.starts_with("transport.bootstrap_range")),
        suite == RefuteSuite::Full,
        "{found:?}"
    );
    // Two trial rows where the selection probabilities (one half each, four rows) imply two: the
    // z statistic is exactly zero.
    let selection = report(result, "transport.selection_calibration");
    assert!((selection.original_ate - 2.0).abs() < 1e-12);
    assert!((selection.refuted_ate - 2.0).abs() < 1e-12);
    assert!((selection.comparison - 1.0).abs() < 1e-12 && selection.passed);
    // One treated trial row where the arm probabilities (one half each, two trial rows) imply one.
    let arm = report(result, "transport.arm_calibration");
    assert!((arm.original_ate - 1.0).abs() < 1e-12);
    assert!((arm.refuted_ate - 1.0).abs() < 1e-12);
    assert!((arm.comparison - 1.0).abs() < 1e-12 && arm.passed);
    // Equal probabilities give weights of equal size: the effective share is one.
    for id in ["transport.selection_overlap", "transport.treatment_overlap"] {
        let overlap = report(result, id);
        assert!((overlap.comparison - 1.0).abs() < 1e-9 && overlap.passed, "{id}");
    }
    if suite == RefuteSuite::Full {
        let range = report(result, "transport.bootstrap_range");
        // Resampled tables with no trial row, no target row or a single arm are failed replicates
        // and are not counted.
        assert!(range.replicates >= 20, "{}", range.replicates);
        assert!(range.passed, "{range:?}");
    }
}

/// A selection probability the rows contradict fails its calibration: with the supplied
/// probability 0.9 the four rows imply 3.6 trial rows against the two observed,
/// `z = (2 - 3.6) / sqrt(4 * 0.9 * 0.1) = -2.667`, outside the 5% band (two-sided normal
/// p-value 0.00766); the arm probabilities are untouched and still pass. On one dependent series
/// (a `TemporalAdmg`) the variance is the batch-means one: the residuals `(0.1, 0.1, -0.9, -0.9)`
/// in blocks of two sum to `(0.2, -1.8)`, so the variance is `0.04 + 3.24 = 3.28`,
/// `z = -1.6 / sqrt(3.28) = -0.883` and the p-value is 0.37699: four rows carry too little
/// information for the dependence-aware test to reject.
fn assert_planted_selection_violation(case: &Case, series: bool) {
    let study = study_builder(case, 0.9)
        .unwrap()
        .refute(case.suite())
        .build()
        .unwrap_or_else(|e| panic!("planted build: {e}"));
    let planted = study
        .run(&ExecutionContext::for_tests(SEED))
        .unwrap_or_else(|e| panic!("planted run: {e}"));
    let selection = report(&planted, "transport.selection_calibration");
    assert!((selection.original_ate - 2.0).abs() < 1e-12);
    assert!((selection.refuted_ate - 3.6).abs() < 1e-9);
    if series {
        assert!(selection.passed, "{selection:?}");
        assert!((selection.comparison - 0.376_992).abs() < 1e-5);
    } else {
        assert!(!selection.passed, "{selection:?}");
        assert!((selection.comparison - 0.007_660_8).abs() < 1e-4);
    }
    assert!(report(&planted, "transport.arm_calibration").passed);
}

/// Three atoms are members of the posterior's class and carry the one design identification;
/// the mass the other atoms hold is stated on the lost axis.
fn assert_posterior_masses(result: &StudyResult, expected: &PosteriorCase, bayesian: bool) {
    let mixture = result.structural_response.as_ref().expect("a structural mixture");
    assert!((mixture.identified_mass - expected.identified).abs() < 1e-9);
    assert!((mixture.unidentified_mass - expected.unidentified).abs() < 1e-9);
    assert!((mixture.unevaluable_mass - expected.unevaluable).abs() < 1e-9);
    let pins = transport_pins();
    for atom in mixture.atoms.iter().filter(|atom| atom.value.is_some()) {
        match atom.value {
            Some(ResponseValue::Scalar(value)) => {
                if bayesian {
                    assert!((value - pins.mean).abs() < pins.mean_tolerance, "{value}");
                } else {
                    assert!((value - pins.ipw).abs() < 1e-12, "{value}");
                }
            }
            ref other => panic!("a transport atom value is a scalar: {other:?}"),
        }
    }
    assert_eq!(result.identification.status, expected.status);
}

/// The graph-posterior result: the pinned contrast, the masses and the suite.
fn assert_posterior(
    result: &StudyResult,
    expected: &PosteriorCase,
    bayesian: bool,
    temporal: bool,
) {
    let pins = transport_pins();
    let effect = result.estimate().as_effect().unwrap();
    if bayesian {
        let posterior = result.posterior.as_ref().expect("a transport posterior");
        assert_eq!(posterior.draws.n_draws, 2_000);
        assert!((posterior.summaries.mean[0] - pins.mean).abs() < pins.mean_tolerance);
        assert!((effect.ate - posterior.summaries.mean[0]).abs() < 1e-12);
        assert!((posterior.unidentified_mass - expected.unidentified).abs() < 1e-9);
        assert!((posterior.unevaluable_mass - expected.unevaluable).abs() < 1e-9);
    } else {
        assert!((effect.ate - pins.ipw).abs() <= pins.ipw_tolerance);
        let want = if temporal { newey_west_se() } else { delta_method_se() };
        assert!((effect.se_analytic() - want).abs() < 1e-12);
    }
    assert_posterior_masses(result, expected, bayesian);
}

#[allow(
    clippy::single_match_else,
    reason = "The fixture keeps its typed case and the oracle for each side together."
)]
/// The transport cases of a graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    // The estimator follows the inference mode: the trial inverse-odds weighting for the
    // frequentist cells, its Bayesian bootstrap for the Bayesian ones.
    match (case.estimator, case.bayesian()) {
        (EstimatorId::TransportTrialIpw, false)
        | (EstimatorId::TransportTrialBayesianBootstrap, true) => {}
        _ => return Err(case.no_design()),
    }
    let builder = study_builder(case, 0.5)?;
    Ok(Run::new(builder, SEED, move |case, result| {
        let bayesian = case.bayesian();
        let temporal = matches!(case.graph_class(), G::TemporalAdmg);
        match case.graph_posterior().then(|| posterior_case(case.graph_class()).unwrap()) {
            Some(expected) => assert_posterior(result, &expected, bayesian, temporal),
            None => {
                assert_point(result, bayesian, temporal);
                assert_eq!(
                    result.identification.status,
                    IdentificationStatus::NonparametricallyIdentified
                );
                if matches!(case.graph_class(), G::Cpdag | G::Pag) {
                    assert!(result.structural_response.is_none(), "a point, not an identified set");
                }
                assert!(result.estimand.method.as_ref().starts_with("transport.sid"));
            }
        }
        assert_suite(result, case.suite());
        if case.suite() != RefuteSuite::None && !bayesian {
            assert_planted_selection_violation(case, temporal);
        }
    }))
}
