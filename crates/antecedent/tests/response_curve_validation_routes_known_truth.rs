//! Known-truth evidence for the cheap and full validation of response curves whose route runs
//! an executor of its own: a temporal series (`TemporalDag`), the per-completion temporal class
//! (`TemporalCpdag`, `TemporalPag`), graph posteriors of temporal atoms (`TemporalDag` and
//! class atoms) and of static `Dag` atoms.
//!
//! Reference: `assurance/verification/conformance/response/curve_refuter_route_states/expected.json`. Each law is
//! linear with deterministic near-Gaussian noise (the fixture's reference regenerates the
//! stream and the exact least-squares coefficients), so the interventional mean curve has a
//! closed form: `1.2 + 1.8 x` for the lag-one series law, `1.4 x + 0.6 mean(z)` for the
//! class law, `1 + 2 x` for the static posterior law. Tolerance argument: with residual sd
//! 0.3 and a treatment sd near 0.8 to 1.2 over 600 to 1200 rows the pointwise standard error
//! of each curve is a few hundredths, so the declared band of 0.15 is several standard errors.
//!
//! Every route is validated by re-running its whole executor on perturbed data (a block-shuffled
//! placebo treatment and, under full, a circular 80% window for series, or a permuted placebo
//! and a row subset for tables) and judging the curve it publishes by the sup-norm typicality
//! statistic. On these correctly specified designs every curve report passes; the random common
//! cause is not applicable (the certified graph fixes the covariates) and that is asserted. A
//! grid point beyond the observed treatment range (the planted violation the fixture declares)
//! must fail `curve.support`. The refuters' power against planted breaks of the procedure is
//! pinned on injected refits in `analysis::execute::curve_refutation`.
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "retained_run/mod.rs"]
mod retained;

use retained::run_retained;

use std::sync::{Arc, OnceLock};

use antecedent::{
    AcceptedGraph, BayesianConfig, CellStatus, EstimatorId, IdentifierId, InferenceMode,
    RefuteSuite, Study, StudyResult,
};
use antecedent_contract::DataClassification;
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention, Lag,
    ResponseFunctional, ResponseIdentification, ResponseQuery, ResponseValue, TemporalEffectQuery,
    TemporalPolicy, TemporalResponseSpec, Value as InterventionValue, VariableId,
};
use antecedent_data::{MultiEnvironmentData, PanelData, PanelUnit, TabularData, TimeSeriesData};
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, temporal_cpdag_from_dbn_masks,
    temporal_pag_from_dbn_masks,
};
use antecedent_graph::{Admg, DenseNodeId, TemporalAdmg, TemporalDag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/curve_refuter_route_states/expected.json"
    ))
    .expect("curve_refuter_route_states fixture parses")
}

fn number(document: &Value, path: &[&str]) -> f64 {
    let mut node = document;
    for key in path {
        node = &node[*key];
    }
    node.as_f64().unwrap_or_else(|| panic!("fixture lacks number `{path:?}`"))
}

fn numbers(document: &Value, key: &str) -> Vec<f64> {
    document[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

/// A 64-bit linear congruential stream: `uniform` is `(state >> 11) / 2^53`, `gauss` is the sum
/// of twelve uniforms minus six.
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss, reason = "a 53-bit uniform is exact in f64")]
        let value = (self.0 >> 11) as f64 / 9_007_199_254_740_992.0;
        value
    }

    fn gauss(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// Law 1: `x_t = 4 u - 2`, `y_t = 1.2 + 1.8 x_{t-1} + 0.3 e`.
fn pinned_usize(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).expect("pinned count fits usize")
}

fn pinned_u32(value: &Value) -> u32 {
    u32::try_from(value.as_u64().unwrap()).expect("pinned count fits u32")
}

fn lag_series(pin: &Value) -> TimeSeriesData {
    let n = pinned_usize(&pin["lag_series"]["rows"]);
    let mut stream = Stream(pin["lag_series"]["seed"].as_u64().unwrap());
    let x: Vec<f64> = (0..n).map(|_| 4.0 * stream.uniform() - 2.0).collect();
    let mut y = vec![0.0; n];
    for i in 1..n {
        y[i] = 1.2 + 1.8 * x[i - 1] + 0.3 * stream.gauss();
    }
    TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

/// Law 2: `z_t = sin(.37 t)`, `x_t = cos(.61 t) + .3 e`, `y_t = 1.4 x_{t-1} + .6 z_{t-1} + .3 e`.
/// Returns the series and `mean(z)` over the lag-aligned rows.
fn class_series(pin: &Value) -> (TimeSeriesData, f64) {
    let n = pinned_usize(&pin["class_series"]["rows"]);
    let mut stream = Stream(pin["class_series"]["seed"].as_u64().unwrap());
    let z: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.61).cos() + 0.3 * stream.gauss()).collect();
    let mut y = vec![0.0; n];
    for i in 1..n {
        y[i] = 1.4 * x[i - 1] + 0.6 * z[i - 1] + 0.3 * stream.gauss();
    }
    let mean_z = z[..n - 1].iter().sum::<f64>() / (n - 1) as f64;
    let data = TimeSeriesData::from_f64_columns(
        [("t", x.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())],
        1,
    )
    .unwrap();
    (data, mean_z)
}

/// Law 4: `z = sin(.37 i)`, `t = .5 z + .8 sin(.61 i) + .3 e`, `y = 1 + 2 t + .3 e`.
fn static_table(pin: &Value) -> TabularData {
    let n = pinned_usize(&pin["static_table"]["rows"]);
    let mut stream = Stream(pin["static_table"]["seed"].as_u64().unwrap());
    let z: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let t: Vec<f64> =
        (0..n).map(|i| 0.5 * z[i] + 0.8 * (i as f64 * 0.61).sin() + 0.3 * stream.gauss()).collect();
    let y: Vec<f64> = t.iter().map(|t| 1.0 + 2.0 * t + 0.3 * stream.gauss()).collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

fn lag_graph() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x, y).unwrap();
    graph
}

fn spec(history: Option<u32>) -> TemporalResponseSpec {
    TemporalResponseSpec::new(vec![1], TemporalPolicy::pulse(-1), history).unwrap()
}

fn curve(grid: &[f64], outcome: u32, history: Option<u32>) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(outcome),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from(grid.to_vec())),
        ),
    })
    .with_temporal(spec(history))
}

fn bayesian() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(256))
}

fn report<'a>(
    result: &'a StudyResult,
    name: &str,
) -> Option<&'a antecedent_validate::RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

fn published(result: &StudyResult) -> Vec<f64> {
    let surface = |value: &ResponseValue| match value {
        ResponseValue::Surface { mean, .. } => Some(mean.to_vec()),
        // An identified set of curves (the completions of an equivalence class): its midpoint.
        ResponseValue::Envelope(envelope) => Some(
            envelope
                .lower
                .iter()
                .zip(envelope.upper.iter())
                .map(|(lower, upper)| 0.5 * (lower + upper))
                .collect(),
        ),
        _ => None,
    };
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(value)
        | ResponseIdentification::PartiallyIdentified(value) => surface(value),
        _ => result
            .structural_response
            .as_ref()
            .and_then(|mixture| mixture.conditional_on_identified.as_ref())
            .and_then(surface),
    }
    .expect("a published curve")
}

/// The published curve paired with its grid: a curve on fewer points than the grid fails rather
/// than letting a truncated zip pass vacuously.
fn on_grid(result: &StudyResult, grid: &[f64]) -> Vec<(f64, f64)> {
    let values = published(result);
    assert_eq!(values.len(), grid.len(), "the curve is published on every grid point");
    values.into_iter().zip(grid.iter().copied()).collect()
}

/// The reports every route must carry on a correctly specified design, by suite.
fn assert_curve_reports(label: &str, result: &StudyResult, suite: RefuteSuite) {
    for name in ["curve.support", "curve.placebo_treatment"] {
        let found = report(result, name).unwrap_or_else(|| panic!("{label}: no `{name}` report"));
        assert!(found.passed, "{label}: {name}: {:?}", found.failure_condition);
    }
    let subset = report(result, "curve.data_subset");
    assert_eq!(subset.is_some(), suite == RefuteSuite::Full, "{label}");
    if let Some(subset) = subset {
        assert!(subset.passed, "{label}: data_subset: {:?}", subset.failure_condition);
    }
    assert!(report(result, "curve.random_common_cause").is_none(), "{label}");
    assert!(
        result.diagnostics.iter().any(|d| d.code.as_ref() == "refute.curve.check_not_applicable"
            && d.fields.iter().any(|(key, value)| {
                key.as_ref() == "check" && value.as_ref() == "random_common_cause"
            })),
        "{label}: the inapplicable random common cause is not stated"
    );
}

fn fixed_structure(accepted: bool) -> &'static str {
    if accepted { "accepted" } else { "explicit" }
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
fn assert_curve_owner(
    label: &str,
    result: &StudyResult,
    (graph, structure, bayes, suite): (&str, &str, bool, RefuteSuite),
    construction: Option<&'static str>,
) {
    use antecedent::support::UnitRef;

    let inference = if bayes { "Bayesian" } else { "Frequentist" };
    let validation = match suite {
        RefuteSuite::Cheap => "cheap",
        RefuteSuite::Full => "full",
        other => panic!("{label}: unexpected validation suite {other:?}"),
    };
    let coordinate = format!("ResponseCurve:{graph}:{structure}:{inference}:{validation}");
    let cell = antecedent::support_cell_from_coordinate(&coordinate).expect("known response cell");
    let mut standing = antecedent::classify(cell);
    let owner = if let Some(key) = construction {
        let owner = UnitRef::Construction { cell, key };
        static SNAPSHOT: OnceLock<Value> = OnceLock::new();
        let snapshot = SNAPSHOT.get_or_init(|| {
            serde_json::from_str(antecedent_io_core::graphless_support::UNIT_STATUS)
                .expect("valid unit support snapshot")
        });
        let id = owner.record_id();
        let row = snapshot["constructions"]
            .as_array()
            .expect("construction rows")
            .iter()
            .find(|row| row["id"].as_str() == Some(id.as_str()))
            .unwrap_or_else(|| panic!("{label}: missing exact construction {id}"));
        if !antecedent_io_core::graphless_support::admits_snapshot_row(
            row["status"].as_str().unwrap(),
            row["candidate"].as_bool(),
        ) {
            standing = CellStatus::NotSupported;
        }
        owner
    } else {
        UnitRef::Matrix(cell)
    };
    assert_eq!(result.unit(), Some(&owner), "{label}: returned owner");
    assert_eq!(result.support_status(), Some(standing), "{label}: observed admission");
    if let Some(key) = construction {
        let id = format!("ResponseCurve/{graph}/{structure}/{inference}/{validation}#{key}");
        assert_eq!(owner.record_id(), id, "{label}: declared construction");
        antecedent::evidence_unit!("construction", &id);
    }
}

/// Independent check previously cited by the claim of matrix
/// `ResponseCurve/TemporalDag/accepted/Bayesian/cheap`, matrix
/// `ResponseCurve/TemporalDag/accepted/Bayesian/full`, matrix
/// `ResponseCurve/TemporalDag/accepted/Frequentist/cheap`, matrix
/// `ResponseCurve/TemporalDag/accepted/Frequentist/full`, matrix
/// `ResponseCurve/TemporalDag/explicit/Bayesian/cheap`, matrix
/// `ResponseCurve/TemporalDag/explicit/Bayesian/full` and 2 more; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn response_curve_validation_temporal_dag_known_truth() {
    let pin = fixture();
    let data = lag_series(&pin);
    let grid = numbers(&pin["lag_series"], "grid");
    let band = number(&pin, &["curve_absolute_tolerance"]);
    for accepted in [false, true] {
        for bayes in [false, true] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let label = format!("temporal dag accepted={accepted} bayesian={bayes} {suite:?}");
                let base = Study::series(data.clone());
                let builder = if accepted {
                    base.graph(AcceptedGraph::temporal_dag(lag_graph()))
                } else {
                    base.graph(lag_graph())
                };
                let builder = builder
                    .query(CausalQuery::Response(curve(&grid, 1, None)))
                    .refute(suite)
                    .bootstrap_replicates(0);
                let builder = if bayes { builder.inference(bayesian()) } else { builder };
                let result = run_retained(builder, &label, &ExecutionContext::for_tests(931));
                assert_curve_owner(
                    &label,
                    &result,
                    ("TemporalDag", fixed_structure(accepted), bayes, suite),
                    None,
                );
                for (value, x) in on_grid(&result, &grid) {
                    assert!((value - (1.2 + 1.8 * x)).abs() <= band, "{label}: {value} at {x}");
                }
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                assert_curve_reports(&label, &result, suite);
            }
        }
    }
    // Planted violation: a grid point beyond the observed treatment range.
    let mut planted = grid.clone();
    planted.push(number(&pin["lag_series"], &["off_support_at"]));
    let broken = run_retained(
        Study::series(data.clone())
            .graph(lag_graph())
            .query(CausalQuery::Response(curve(&planted, 1, None)))
            .refute(RefuteSuite::Cheap)
            .bootstrap_replicates(0),
        "retained run",
        &ExecutionContext::for_tests(932),
    );
    assert!(
        report(&broken, "curve.support").is_some_and(|r| !r.passed),
        "an off-support grid point was not detected"
    );
}

fn variables() -> Vec<VariableId> {
    vec![VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2)]
}

fn lag_bit(n: usize, from: usize, to: usize) -> u64 {
    1u64 << (from * n + to)
}

/// `t@1 -> y`, `z@1 -> y` with no contemporaneous structure.
fn temporal_cpdag() -> antecedent_graph::TemporalCpdag {
    let lag = lag_bit(3, 0, 1) | lag_bit(3, 2, 1);
    temporal_cpdag_from_dbn_masks(0, lag, 3, 1, &variables()).unwrap()
}

/// `z -> t`, `z -> y` contemporaneously and `t@1 -> y`.
fn temporal_pag() -> antecedent_graph::TemporalPag {
    let contemporaneous = set_edge(set_edge(0, 3, 2, 0, true), 3, 2, 1, true)
        .to_word()
        .expect("a three-variable graph fits one word");
    temporal_pag_from_dbn_masks(contemporaneous, lag_bit(3, 0, 1), 0, 3, 1, &variables()).unwrap()
}

/// Independent check previously cited by the claim of matrix
/// `ResponseCurve/TemporalCpdag/accepted/Bayesian/cheap`, matrix
/// `ResponseCurve/TemporalCpdag/accepted/Bayesian/full`, matrix
/// `ResponseCurve/TemporalCpdag/accepted/Frequentist/cheap`, matrix
/// `ResponseCurve/TemporalCpdag/accepted/Frequentist/full`, matrix
/// `ResponseCurve/TemporalCpdag/explicit/Bayesian/cheap`, matrix
/// `ResponseCurve/TemporalCpdag/explicit/Bayesian/full` and 10 more; kept a scientific row after
/// the per-unit citation fields were removed.
#[test]
fn response_curve_validation_temporal_class_known_truth() {
    let pin = fixture();
    let (data, mean_z) = class_series(&pin);
    let grid = numbers(&pin["class_series"], "grid");
    let band = number(&pin, &["curve_absolute_tolerance"]);
    for pag in [false, true] {
        for accepted in [false, true] {
            for bayes in [false, true] {
                for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                    let label = format!(
                        "temporal {} accepted={accepted} bayesian={bayes} {suite:?}",
                        if pag { "pag" } else { "cpdag" }
                    );
                    let base = Study::series(data.clone());
                    let builder = match (pag, accepted) {
                        (false, false) => base.graph(temporal_cpdag()),
                        (false, true) => base.graph(AcceptedGraph::from(temporal_cpdag())),
                        (true, false) => base.graph(temporal_pag()),
                        (true, true) => base.graph(AcceptedGraph::from(temporal_pag())),
                    };
                    let builder = builder
                        .query(CausalQuery::Response(curve(&grid, 1, Some(1))))
                        .refute(suite)
                        .bootstrap_replicates(0);
                    let builder = if bayes { builder.inference(bayesian()) } else { builder };
                    let result = run_retained(builder, &label, &ExecutionContext::for_tests(933));
                    assert_curve_owner(
                        &label,
                        &result,
                        (
                            if pag { "TemporalPag" } else { "TemporalCpdag" },
                            fixed_structure(accepted),
                            bayes,
                            suite,
                        ),
                        None,
                    );
                    for (value, x) in on_grid(&result, &grid) {
                        let truth = 1.4 * x + 0.6 * mean_z;
                        assert!((value - truth).abs() <= band, "{label}: {value} vs {truth}");
                    }
                    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                        antecedent::evidence_unit!("matrix", &unit.record_id());
                    }
                    assert_curve_reports(&label, &result, suite);
                }
            }
        }
    }
}

/// One-atom posterior over the lag-one `TemporalDag` (`x@1 -> y`) with all mass on that atom.
fn dbn_posterior() -> GraphPosterior {
    let lag = lag_bit(2, 0, 1);
    GraphPosterior::from_atoms(
        2,
        vec![1.0],
        vec![0],
        vec![0.0; 4],
        vec![0.0; 4],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("curve_validation_dbn"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, vec![0.0, 1.0, 0.0, 0.0])
    .unwrap()
    .with_lag_masks(vec![lag])
    .unwrap()
}

/// One-atom class posterior (`t@1 -> y`, `z@1 -> y` for a Cpdag; the oriented PAG otherwise).
fn class_posterior(kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let n = 3;
    let (contemporaneous, lag) = match kind {
        GraphPosteriorAtomKind::Pag => {
            (set_edge(set_edge(0, 3, 2, 0, true), 3, 2, 1, true), lag_bit(3, 0, 1))
        }
        _ => (antecedent_discovery::AdjacencyMask::EMPTY, lag_bit(3, 0, 1) | lag_bit(3, 2, 1)),
    };
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![contemporaneous],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("curve_validation_class"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
    .with_lagged_marginals(1, vec![0.0; n * n])
    .unwrap()
    .with_lag_masks(vec![lag])
    .unwrap()
}

/// The support-matrix cell a study compiles to (`query:graph_class:structure:inference:
/// validation`), so a test pins the coordinate it executes rather than inferring it.
fn compiled_cell(builder: &antecedent::analysis::StudyBuilder) -> String {
    builder
        .clone()
        .build()
        .unwrap()
        .compile(&ExecutionContext::for_tests(0))
        .unwrap()
        .lowered()
        .expect("compile attaches a lowered program")
        .scientific()
        .support_coordinate()
        .expect("the study is on the support-matrix axis")
        .to_owned()
}

/// Independent check previously cited by the claim of matrix
/// `ResponseCurve/TemporalCpdag/graph_posterior/Bayesian/cheap`, matrix
/// `ResponseCurve/TemporalCpdag/graph_posterior/Bayesian/full`, matrix
/// `ResponseCurve/TemporalCpdag/graph_posterior/Frequentist/cheap`, matrix
/// `ResponseCurve/TemporalCpdag/graph_posterior/Frequentist/full`, matrix
/// `ResponseCurve/TemporalDag/graph_posterior/Bayesian/cheap`, matrix
/// `ResponseCurve/TemporalDag/graph_posterior/Bayesian/full` and 6 more; kept a scientific row
/// after the per-unit citation fields were removed.
#[test]
fn response_curve_validation_temporal_posterior_known_truth() {
    let pin = fixture();
    let band = number(&pin, &["curve_absolute_tolerance"]);
    let (class_data, mean_z) = class_series(&pin);
    let lag_data = lag_series(&pin);
    let lag_grid = numbers(&pin["lag_series"], "grid");
    let class_grid = numbers(&pin["class_series"], "grid");
    for bayes in [false, true] {
        let inference = if bayes { "Bayesian" } else { "Frequentist" };
        for (suite, validation) in [(RefuteSuite::Cheap, "cheap"), (RefuteSuite::Full, "full")] {
            let label = format!("dbn posterior bayesian={bayes} {suite:?}");
            let builder = Study::series(lag_data.clone())
                .graph_posterior(dbn_posterior())
                .query(CausalQuery::Response(curve(&lag_grid, 1, None)))
                .refute(suite)
                .bootstrap_replicates(0);
            let builder = if bayes { builder.inference(bayesian()) } else { builder };
            assert_eq!(
                compiled_cell(&builder),
                format!("ResponseCurve:TemporalDag:graph_posterior:{inference}:{validation}"),
                "{label}"
            );
            let result = run_retained(builder, &label, &ExecutionContext::for_tests(934));
            assert_curve_owner(
                &label,
                &result,
                ("TemporalDag", "graph_posterior", bayes, suite),
                None,
            );
            for (value, x) in on_grid(&result, &lag_grid) {
                assert!((value - (1.2 + 1.8 * x)).abs() <= band, "{label}: {value} at {x}");
            }
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            assert_curve_reports(&label, &result, suite);

            // Class atoms on a series are the temporal class of their kind.
            for (kind, class) in [
                (GraphPosteriorAtomKind::Cpdag, "TemporalCpdag"),
                (GraphPosteriorAtomKind::Pag, "TemporalPag"),
            ] {
                let label = format!("{kind:?} posterior bayesian={bayes} {suite:?}");
                let builder = Study::series(class_data.clone())
                    .graph_posterior(class_posterior(kind))
                    .query(CausalQuery::Response(curve(&class_grid, 1, Some(1))))
                    .refute(suite)
                    .bootstrap_replicates(0);
                let builder = if bayes { builder.inference(bayesian()) } else { builder };
                assert_eq!(
                    compiled_cell(&builder),
                    format!("ResponseCurve:{class}:graph_posterior:{inference}:{validation}"),
                    "{label}"
                );
                let result = run_retained(builder, &label, &ExecutionContext::for_tests(935));
                assert_curve_owner(&label, &result, (class, "graph_posterior", bayes, suite), None);
                for (value, x) in on_grid(&result, &class_grid) {
                    assert!((value - (1.4 * x + 0.6 * mean_z)).abs() <= band, "{label}: {value}");
                }
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                assert_curve_reports(&label, &result, suite);
            }
        }
    }
}

/// `z -> t -> y` as an adjacency mask over `(t, y, z)`.
fn chain_mask() -> u64 {
    set_edge(set_edge(0, 3, 0, 1, true), 3, 2, 0, true)
        .to_word()
        .expect("a three-variable graph fits one word")
}

/// `y -> t` (reverse causal): no adjustment identifies `do(t)`, so this atom is unidentified mass.
fn reverse_mask() -> u64 {
    set_edge(0, 3, 1, 0, true).to_word().expect("a three-variable graph fits one word")
}

fn dag_posterior(masks: Vec<u64>, weights: Vec<f64>) -> GraphPosterior {
    let ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
    GraphPosterior::from_atoms(
        3,
        weights,
        masks,
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess,
            diagnostics: InferenceDiagnostics::analytic("curve_validation_dag"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Dag)
    .with_algorithm("known_truth_fixture")
}

fn static_curve(grid: &[f64]) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from(grid.to_vec())),
        ),
    })
}

/// A posterior of `Dag` atoms: one identified chain atom, and in the second case an atom that
/// cannot be identified (its mass stays unidentified and the published curve is the
/// conditional-on-identified curve, which the refuter state refits whole).
#[test]
fn response_curve_validation_dag_posterior_known_truth() {
    let pin = fixture();
    let data = static_table(&pin);
    let grid = numbers(&pin["static_table"], "grid");
    let band = number(&pin, &["curve_absolute_tolerance"]);
    for lost_mass in [false, true] {
        for bayes in [false, true] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let label =
                    format!("dag posterior lost_mass={lost_mass} bayesian={bayes} {suite:?}");
                let posterior = if lost_mass {
                    dag_posterior(vec![chain_mask(), reverse_mask()], vec![0.8, 0.2])
                } else {
                    dag_posterior(vec![chain_mask(), chain_mask()], vec![0.6, 0.4])
                };
                let builder = Study::tabular(data.clone())
                    .graph_posterior(posterior)
                    .query(CausalQuery::Response(static_curve(&grid)))
                    .refute(suite)
                    .bootstrap_replicates(0);
                let builder = if bayes { builder.inference(bayesian()) } else { builder };
                let result = run_retained(builder, &label, &ExecutionContext::for_tests(936));
                assert_curve_owner(&label, &result, ("Dag", "graph_posterior", bayes, suite), None);
                for (value, x) in on_grid(&result, &grid) {
                    assert!((value - (1.0 + 2.0 * x)).abs() <= band, "{label}: {value} at {x}");
                }
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                assert_curve_reports(&label, &result, suite);
            }
        }
    }
}

/// Eight units of law 1, drawn unit after unit from one stream.
fn lag_panel(pin: &Value) -> PanelData {
    let units = pinned_u32(&pin["panel"]["units"]);
    let rows = pinned_usize(&pin["panel"]["rows"]);
    let mut stream = Stream(pin["panel"]["seed"].as_u64().unwrap());
    let members: Vec<PanelUnit> = (0..units)
        .map(|unit_id| {
            let x: Vec<f64> = (0..rows).map(|_| 4.0 * stream.uniform() - 2.0).collect();
            let mut y = vec![0.0; rows];
            for i in 1..rows {
                y[i] = 1.2 + 1.8 * x[i - 1] + 0.3 * stream.gauss();
            }
            let series =
                TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1)
                    .unwrap();
            PanelUnit { unit_id, series }
        })
        .collect();
    PanelData::try_new(Arc::<[PanelUnit]>::from(members)).unwrap()
}

/// A panel of units is validated by re-running the panel executor on a panel whose units each
/// have their treatment block-shuffled (placebo) and, under full, on a random 80% of whole units.
#[test]
fn response_curve_validation_panel_known_truth() {
    let pin = fixture();
    let panel = lag_panel(&pin);
    let grid = numbers(&pin["panel"], "grid");
    let band = number(&pin, &["curve_absolute_tolerance"]);
    for accepted in [false, true] {
        for bayes in [false, true] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let label = format!("panel accepted={accepted} bayesian={bayes} {suite:?}");
                let base = Study::panel(panel.clone());
                let builder = if accepted {
                    base.graph(AcceptedGraph::temporal_dag(lag_graph()))
                } else {
                    base.graph(lag_graph())
                };
                let builder = builder
                    .query(CausalQuery::Response(curve(&grid, 1, None)))
                    .refute(suite)
                    .bootstrap_replicates(0);
                let builder = if bayes { builder.inference(bayesian()) } else { builder };
                let result = run_retained(builder, &label, &ExecutionContext::for_tests(937));
                assert_curve_owner(
                    &label,
                    &result,
                    ("TemporalDag", fixed_structure(accepted), bayes, suite),
                    Some("panel_temporal_response_dag"),
                );
                for (value, x) in on_grid(&result, &grid) {
                    assert!((value - (1.2 + 1.8 * x)).abs() <= band, "{label}: {value} at {x}");
                }
                assert_curve_reports(&label, &result, suite);
            }
        }
    }
}

/// The lag-one law gives a contrast of 1.8 for both interventions.
fn assert_dag_effects(
    builder: impl Fn() -> antecedent::analysis::StudyBuilder,
    classification: DataClassification,
    construction: &str,
    tolerance: f64,
    ctx: &ExecutionContext,
) {
    for (effect, policy) in [
        ("PulseEffect", TemporalPolicy::pulse(-1)),
        ("SustainedEffect", TemporalPolicy::sustained(-1, -1)),
    ] {
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(policy)
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1));
        for accepted in [false, true] {
            let structure = fixed_structure(accepted);
            for (inference, mode) in
                [("Frequentist", InferenceMode::Frequentist), ("Bayesian", bayesian())]
            {
                for (validation, suite) in [
                    ("none", RefuteSuite::None),
                    ("cheap", RefuteSuite::Cheap),
                    ("full", RefuteSuite::Full),
                ] {
                    let cell = format!("{effect}/TemporalDag/{structure}/{inference}/{validation}");
                    let builder = builder();
                    let builder = if accepted {
                        builder.graph(AcceptedGraph::temporal_dag(lag_graph()))
                    } else {
                        builder.graph(lag_graph())
                    };
                    let builder = builder
                        .temporal_query(query.clone())
                        .inference(mode.clone())
                        .refute(suite)
                        .bootstrap_replicates(0);
                    let result = run_retained(builder, &cell, ctx);
                    let unit = result.unit().expect("the temporal effect has a publishing owner");
                    assert_eq!(unit.kind(), "construction", "{cell}");
                    let id = format!("{cell}#{construction}");
                    assert_eq!(unit.record_id(), id);
                    antecedent::evidence_unit!("construction", &id);
                    assert_eq!(result.logical_plan.data_classification, classification, "{cell}");
                    assert_eq!(result.posterior.is_some(), inference == "Bayesian", "{cell}");
                    assert_eq!(result.refutations.is_empty(), suite == RefuteSuite::None, "{cell}");
                    let estimate = result.estimate().as_effect().unwrap();
                    assert!((estimate.ate - 1.8).abs() <= tolerance, "{cell}: {}", estimate.ate);
                }
            }
        }
    }
}

#[test]
fn panel_dag_effect_validation_known_truth() {
    let pin = fixture();
    let panel = lag_panel(&pin);
    assert_dag_effects(
        || Study::panel(panel.clone()),
        DataClassification::Panel,
        "panel_temporal_effect_dag",
        number(&pin, &["curve_absolute_tolerance"]),
        &ExecutionContext::for_tests(941),
    );
}

#[test]
fn multi_environment_dag_effect_validation_known_truth() {
    let pin = fixture();
    let environments =
        lag_panel(&pin).units().iter().map(|unit| unit.series.clone()).collect::<Vec<_>>();
    let data = MultiEnvironmentData::try_new(environments).unwrap();
    assert_dag_effects(
        || Study::series_multi(data.clone()),
        DataClassification::MultiEnvironment,
        "multi_environment_temporal_effect",
        number(&pin, &["curve_absolute_tolerance"]),
        &ExecutionContext::for_tests(942),
    );
}

/// The front-door ADMG fixture read as a `TemporalAdmg` template (`from_static_contemporaneous`),
/// which the executor projects to its contemporaneous ADMG and runs as the general-ID plug-in.
/// Returns the table, the template, the curve query on the grid `[0, 1]` and the fixture document.
fn temporal_admg_frontdoor() -> (TabularData, TemporalAdmg, ResponseQuery, Value) {
    let pin: Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
    ))
    .unwrap();
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut values = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (index, name) in columns.iter().enumerate() {
            values[index].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(&values).map(|(name, values)| (*name, values.as_slice())).collect();
    let data = TabularData::from_f64_columns(pairs).unwrap();
    let node = |name: &str| {
        DenseNodeId::from_raw(
            u32::try_from(columns.iter().position(|col| *col == name).unwrap()).unwrap(),
        )
    };
    let mut graph = Admg::with_variables(u32::try_from(columns.len()).unwrap());
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        graph
            .insert_directed(node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap()))
            .unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        graph
            .insert_bidirected(node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap()))
            .unwrap();
    }
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(2),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    });
    (data, TemporalAdmg::from_static_contemporaneous(&graph).unwrap(), query, pin)
}

const FRONTDOOR_DRAWS: usize = 256;

/// The front-door contrast `E[Y | do(1)] - E[Y | do(0)]` read off the curve published on the
/// grid `[0, 1]` equals the fixture's enumerated `expected_ate` (0.282). The Frequentist plug-in
/// is exact. The Bayesian posterior mean of `FRONTDOOR_DRAWS` draws with a negligible prior
/// (`prior_scale = 1e6`): each level is a functional of binary proportions on `N` rows with
/// posterior sd at most `2 / sqrt(N)`, so the mean lies within `5 sd / sqrt(draws)` of the
/// posterior mean, which differs from the plug-in by at most the nonlinearity bias `sd^2`.
fn assert_frontdoor_contrast(label: &str, pin: &Value, result: &StudyResult, bayes: bool) {
    let truth = pin["frequentist"]["expected_ate"].as_f64().expect("fixture expected_ate");
    let tolerance = if bayes {
        let rows: u64 = pin["contingency_table"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["count"].as_u64().unwrap())
            .sum();
        let (rows, draws) = (rows as f64, FRONTDOOR_DRAWS as f64);
        let sd = 2.0 / rows.sqrt();
        5.0 * sd / draws.sqrt() + sd * sd
    } else {
        1e-9
    };
    let curve = published(result);
    assert_eq!(curve.len(), 2, "{label}: the curve is published on the grid [0, 1]");
    let contrast = curve[1] - curve[0];
    assert!(
        (contrast - truth).abs() <= tolerance,
        "{label}: front-door contrast {contrast} vs fixture {truth} (tolerance {tolerance})"
    );
}

/// Independent check previously cited by the claim of matrix
/// `ResponseCurve/TemporalAdmg/accepted/Bayesian/cheap`, matrix
/// `ResponseCurve/TemporalAdmg/accepted/Bayesian/full`, matrix
/// `ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap`, matrix
/// `ResponseCurve/TemporalAdmg/accepted/Frequentist/full`, matrix
/// `ResponseCurve/TemporalAdmg/explicit/Bayesian/cheap`, matrix
/// `ResponseCurve/TemporalAdmg/explicit/Bayesian/full` and 2 more; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn response_curve_validation_temporal_admg_known_truth() {
    let (data, graph, query, pin) = temporal_admg_frontdoor();
    for accepted in [false, true] {
        for bayes in [false, true] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let label = format!("temporal admg accepted={accepted} bayesian={bayes} {suite:?}");
                let base = Study::tabular(data.clone())
                    .query(CausalQuery::Response(query.clone()))
                    .identifier(IdentifierId::GeneralId)
                    .estimator(EstimatorId::FunctionalEffect)
                    .refute(suite)
                    .bootstrap_replicates(if bayes { 24 } else { 30 });
                let builder = if accepted {
                    base.graph(AcceptedGraph::from(graph.clone()))
                } else {
                    base.graph(graph.clone())
                };
                let builder = if bayes {
                    builder.inference(InferenceMode::Bayesian(
                        BayesianConfig::conjugate()
                            .n_draws(FRONTDOOR_DRAWS)
                            .prior_scale(1_000_000.0),
                    ))
                } else {
                    builder
                };
                let result = run_retained(builder, &label, &ExecutionContext::for_tests(938));
                assert_curve_owner(
                    &label,
                    &result,
                    ("TemporalAdmg", fixed_structure(accepted), bayes, suite),
                    None,
                );
                assert_frontdoor_contrast(&label, &pin, &result, bayes);
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                for name in ["curve.support", "curve.placebo_treatment"] {
                    let found = report(&result, name)
                        .unwrap_or_else(|| panic!("{label}: no {name} report"));
                    assert!(found.passed, "{label}: {name}: {:?}", found.failure_condition);
                }
                assert_eq!(
                    report(&result, "curve.data_subset").is_some(),
                    suite == RefuteSuite::Full,
                    "{label}"
                );
                assert!(report(&result, "curve.random_common_cause").is_none(), "{label}");
            }
        }
    }
}

/// Six units of law 2 (the shared confounder `z` is the same wave in every unit), drawn unit
/// after unit from one stream. Returns the panel and `mean(z)` over the lag-aligned rows.
fn class_panel(pin: &Value) -> (PanelData, f64) {
    let units = pinned_u32(&pin["class_panel"]["units"]);
    let n = pinned_usize(&pin["class_panel"]["rows"]);
    let mut stream = Stream(pin["class_panel"]["seed"].as_u64().unwrap());
    let z: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let members: Vec<PanelUnit> = (0..units)
        .map(|unit_id| {
            let x: Vec<f64> =
                (0..n).map(|i| (i as f64 * 0.61).cos() + 0.3 * stream.gauss()).collect();
            let mut y = vec![0.0; n];
            for i in 1..n {
                y[i] = 1.4 * x[i - 1] + 0.6 * z[i - 1] + 0.3 * stream.gauss();
            }
            let series = TimeSeriesData::from_f64_columns(
                [("t", x.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())],
                1,
            )
            .unwrap();
            PanelUnit { unit_id, series }
        })
        .collect();
    let mean_z = z[..n - 1].iter().sum::<f64>() / (n - 1) as f64;
    (PanelData::try_new(Arc::<[PanelUnit]>::from(members)).unwrap(), mean_z)
}

/// The class panel executor (`TemporalCpdag` and `TemporalPag` on panel data) is validated by the
/// same wrapper as the series route: each unit's treatment block-shuffled, and under full a random
/// 80% of whole units.
#[test]
fn response_curve_validation_panel_class_known_truth() {
    let pin = fixture();
    let (panel, mean_z) = class_panel(&pin);
    let grid = numbers(&pin["class_panel"], "grid");
    let band = number(&pin, &["curve_absolute_tolerance"]);
    for pag in [false, true] {
        for accepted in [false, true] {
            for bayes in [false, true] {
                for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                    let label = format!(
                        "panel {} accepted={accepted} bayesian={bayes} {suite:?}",
                        if pag { "pag" } else { "cpdag" }
                    );
                    let base = Study::panel(panel.clone());
                    let builder = match (pag, accepted) {
                        (false, false) => base.graph(temporal_cpdag()),
                        (false, true) => base.graph(AcceptedGraph::from(temporal_cpdag())),
                        (true, false) => base.graph(temporal_pag()),
                        (true, true) => base.graph(AcceptedGraph::from(temporal_pag())),
                    };
                    let builder = builder
                        .query(CausalQuery::Response(curve(&grid, 1, Some(1))))
                        .refute(suite)
                        .bootstrap_replicates(0);
                    let builder = if bayes { builder.inference(bayesian()) } else { builder };
                    let result = run_retained(builder, &label, &ExecutionContext::for_tests(940));
                    assert_curve_owner(
                        &label,
                        &result,
                        (
                            if pag { "TemporalPag" } else { "TemporalCpdag" },
                            fixed_structure(accepted),
                            bayes,
                            suite,
                        ),
                        Some("panel_temporal_response_class"),
                    );
                    for (value, x) in on_grid(&result, &grid) {
                        let truth = 1.4 * x + 0.6 * mean_z;
                        assert!((value - truth).abs() <= band, "{label}: {value} vs {truth}");
                    }
                    assert_curve_reports(&label, &result, suite);
                }
            }
        }
    }
}

/// Fit the missing panel response cells on a declared linear law. Intervention responses
/// produce a singleton surface and do not use the mean-curve refuter.
fn assert_other_panel_responses(
    graph: &str,
    construction: &str,
    builder: impl Fn(bool) -> antecedent::analysis::StudyBuilder,
    responses: (&[f64], Option<u32>),
    truth: impl Fn(f64) -> f64,
    tolerance: f64,
) {
    let (grid, history) = responses;
    let dose = 0.5;
    let intervention = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(
            VariableId::from_raw(0),
            InterventionValue::f64(dose),
        )]),
    })
    .with_temporal(spec(history));
    let ctx = ExecutionContext::for_tests(943);
    for (kind, query, doses) in [
        ("ResponseCurve", curve(grid, 1, history), grid),
        ("InterventionResponse", intervention, &[dose][..]),
    ] {
        for accepted in [false, true] {
            let structure = fixed_structure(accepted);
            for (inference, mode) in
                [("Frequentist", InferenceMode::Frequentist), ("Bayesian", bayesian())]
            {
                for (validation, suite) in [
                    ("none", RefuteSuite::None),
                    ("cheap", RefuteSuite::Cheap),
                    ("full", RefuteSuite::Full),
                ] {
                    if kind == "ResponseCurve" && suite != RefuteSuite::None {
                        continue;
                    }
                    let cell = format!("{kind}/{graph}/{structure}/{inference}/{validation}");
                    let builder = builder(accepted)
                        .query(query.clone())
                        .inference(mode.clone())
                        .refute(suite)
                        .bootstrap_replicates(0);
                    let result = run_retained(builder, &cell, &ctx);
                    let owner = result.unit().expect("the response publishes a construction");
                    assert_eq!(owner.kind(), "construction", "{cell}");
                    let id = format!("{cell}#{construction}");
                    assert_eq!(owner.record_id(), id);
                    antecedent::evidence_unit!("construction", &id);
                    assert_eq!(result.logical_plan.data_classification, DataClassification::Panel);
                    assert!(result.refutations.is_empty(), "{cell}: unexpected curve refutation");
                    let values = published(&result);
                    assert_eq!(values.len(), doses.len(), "{cell}");
                    for (value, &dose) in values.iter().zip(doses) {
                        let expected = truth(dose);
                        assert!(
                            (value - expected).abs() <= tolerance,
                            "{cell}: {value} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn other_panel_dag_responses_match_known_truth() {
    let pin = fixture();
    let panel = lag_panel(&pin);
    let grid = numbers(&pin["panel"], "grid");
    assert_other_panel_responses(
        "TemporalDag",
        "panel_temporal_response_dag",
        |accepted| {
            let study = Study::panel(panel.clone());
            if accepted {
                study.graph(AcceptedGraph::temporal_dag(lag_graph()))
            } else {
                study.graph(lag_graph())
            }
        },
        (&grid, None),
        |dose| 1.2 + 1.8 * dose,
        number(&pin, &["curve_absolute_tolerance"]),
    );
}

#[test]
fn other_panel_class_responses_match_known_truth() {
    let pin = fixture();
    let (panel, mean_z) = class_panel(&pin);
    let grid = numbers(&pin["class_panel"], "grid");
    for (graph, pag) in [("TemporalCpdag", false), ("TemporalPag", true)] {
        assert_other_panel_responses(
            graph,
            "panel_temporal_response_class",
            |accepted| fixed_class_panel(&panel, pag, accepted),
            (&grid, Some(1)),
            |dose| 1.4 * dose + 0.6 * mean_z,
            number(&pin, &["curve_absolute_tolerance"]),
        );
    }
}

fn fixed_class_panel(
    panel: &PanelData,
    pag: bool,
    accepted: bool,
) -> antecedent::analysis::StudyBuilder {
    let study = Study::panel(panel.clone());
    match (pag, accepted) {
        (false, false) => study.graph(temporal_cpdag()),
        (false, true) => study.graph(AcceptedGraph::from(temporal_cpdag())),
        (true, false) => study.graph(temporal_pag()),
        (true, true) => study.graph(AcceptedGraph::from(temporal_pag())),
    }
}

#[test]
fn other_panel_class_effects_match_known_truth() {
    let pin = fixture();
    let (panel, _) = class_panel(&pin);
    let tolerance = number(&pin, &["curve_absolute_tolerance"]);
    let ctx = ExecutionContext::for_tests(944);
    for (kind, policy) in [
        ("PulseEffect", TemporalPolicy::pulse(-1)),
        ("SustainedEffect", TemporalPolicy::sustained(-1, -1)),
    ] {
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(policy)
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1));
        for (graph, pag) in [("TemporalCpdag", false), ("TemporalPag", true)] {
            for accepted in [false, true] {
                let structure = fixed_structure(accepted);
                for (inference, mode) in
                    [("Frequentist", InferenceMode::Frequentist), ("Bayesian", bayesian())]
                {
                    for (validation, suite) in [
                        ("none", RefuteSuite::None),
                        ("cheap", RefuteSuite::Cheap),
                        ("full", RefuteSuite::Full),
                    ] {
                        let cell = format!("{kind}/{graph}/{structure}/{inference}/{validation}");
                        let builder = fixed_class_panel(&panel, pag, accepted)
                            .temporal_query(query.clone())
                            .inference(mode.clone())
                            .refute(suite)
                            .bootstrap_replicates(0);
                        let result = run_retained(builder, &cell, &ctx);
                        let owner =
                            result.unit().expect("the class effect publishes a construction");
                        assert_eq!(owner.kind(), "construction", "{cell}");
                        let id = format!("{cell}#panel_temporal_effect_class");
                        assert_eq!(owner.record_id(), id);
                        antecedent::evidence_unit!("construction", &id);
                        assert_eq!(
                            result.logical_plan.data_classification,
                            DataClassification::Panel
                        );
                        assert_eq!(
                            result.refutations.is_empty(),
                            suite == RefuteSuite::None,
                            "{cell}"
                        );
                        let mixture =
                            result.structural_response.as_ref().expect("completion atoms");
                        assert_eq!(
                            mixture.weight_basis,
                            antecedent::StructuralWeightBasis::CompletionEnumeration
                        );
                        assert!(result.posterior.is_none(), "{cell}: no pooled class posterior");
                        assert!(mixture.identified_mass > 0.0, "{cell}: no fitted completion");
                        for atom in &mixture.atoms {
                            if let Some(value) = &atom.value {
                                let ResponseValue::Scalar(effect) = value else {
                                    panic!("{cell}: a fitted atom must return a scalar effect");
                                };
                                assert!(
                                    (effect - 1.4).abs() <= tolerance,
                                    "{cell}: {effect} vs 1.4"
                                );
                                assert_eq!(
                                    atom.posterior.is_some(),
                                    inference == "Bayesian",
                                    "{cell}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
