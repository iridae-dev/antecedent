//! Engineering tests of the surface `temporal_class_envelope_numeric_pins.rs` covers. `temporal_class_envelope_numeric_pins.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

// The pinned temporal-PAG structure, in one owner. This file keeps its own
// series builder: it stamps an explicit schema and time index rather than
// taking `from_f64_columns`'s defaults, so it is a different construction, not
// a copy of `pinned_pag_series`.
use common::fixtures::pinned_pag as identified_pag;

use std::sync::Arc;

use antecedent::{AcceptedGraph, PreparedStudy, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, CausalSchemaBuilder, ContinuousDomain, ExecutionContext, GridSpec, Intervention,
    Lag, MeasurementSpec, MechanismOverride, ResponseFunctional,
    ResponseQuery, ResponseValue, RoleHint, SmallRoleSet, TemporalEffectQuery, TemporalPolicy,
    TemporalResponseSpec, Value, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{TemporalCpdag, TemporalPag};
use common::lagged_ols::Eval;

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_class_envelope/expected.json"
    ))
    .unwrap()
}

fn series(pin: &serde_json::Value) -> TimeSeriesData {
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    for i in 0..n {
        z[i] = if i % 2 == 0 { 0.0 } else { 1.0 };
        t[i] = 0.3 + 0.4 * z[i] + 0.05 * ((i as f64) * 0.017).sin();
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.5 * z[i - 1];
        }
    }
    let mut builder = CausalSchemaBuilder::new();
    for name in ["t", "y", "z"] {
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let columns = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(t), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(2), Arc::from(z), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

fn pulse_query(pin: &serde_json::Value) -> CausalQuery {
    let mut q = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0);
    q.policy = TemporalPolicy::pulse(-1);
    q.horizon_steps = u32::try_from(pin["query"]["horizon_steps"].as_u64().unwrap()).unwrap();
    CausalQuery::TemporalEffect(q)
}

fn sustained_query(pin: &serde_json::Value) -> CausalQuery {
    let mut q =
        TemporalEffectQuery::sustained(VariableId::from_raw(0), VariableId::from_raw(1), 0, 1.0);
    q.policy = TemporalPolicy::sustained(-1, -1);
    q.horizon_steps = u32::try_from(pin["query"]["horizon_steps"].as_u64().unwrap()).unwrap();
    CausalQuery::TemporalEffect(q)
}

fn lagged(g: &mut TemporalCpdag, var: u32, lag: u32) -> antecedent_graph::DenseNodeId {
    g.add_lagged(VariableId::from_raw(var), Lag::from_raw(lag)).unwrap()
}

fn cpdag() -> TemporalCpdag {
    let mut g = TemporalCpdag::empty();
    let t1 = lagged(&mut g, 0, 1);
    let y0 = lagged(&mut g, 1, 0);
    let z1 = lagged(&mut g, 2, 1);
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_undirected(z1, t1).unwrap();
    g
}

fn pag() -> TemporalPag {
    let mut g = TemporalPag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_circle_circle_with_middle(z1, t1, antecedent_graph::MiddleMark::Empty).unwrap();
    g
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

enum ClassGraph {
    Cpdag(TemporalCpdag),
    Pag(TemporalPag),
}

fn build(data: &TimeSeriesData, graph: &ClassGraph, accepted: bool, query: CausalQuery) -> Study {
    let builder = Study::series(data.clone());
    let builder = match (graph, accepted) {
        (ClassGraph::Cpdag(g), true) => builder.graph(AcceptedGraph::from(g.clone())),
        (ClassGraph::Cpdag(g), false) => builder.graph(g.clone()),
        (ClassGraph::Pag(g), true) => builder.graph(AcceptedGraph::from(g.clone())),
        (ClassGraph::Pag(g), false) => builder.graph(g.clone()),
    };
    builder.query(query).refute(RefuteSuite::None).bootstrap_replicates(0).build().unwrap()
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for temporal class pulse pins and reuses envelope"
)]
fn temporal_class_pulse_pins_and_reuses_envelope() {
    let pin = pin();
    let data = series(&pin);
    let query = pulse_query(&pin);
    let graphs = [
        ("cpdag", ClassGraph::Cpdag(cpdag()), "identify.temporal_cpdag.envelope"),
        ("pag", ClassGraph::Pag(pag()), "identify.temporal_pag.envelope"),
    ];
    for (class, graph, diag) in graphs {
        if class == "pag" {
            for accepted in [false, true] {
                let error = build(&data, &graph, accepted, query.clone())
                    .run(&ExecutionContext::for_tests(1))
                    .unwrap_err();
                assert!(error.to_string().contains("no identified mass"));
            }
            continue;
        }
        let section = &pin[class];
        let expected = section["pulse"]["ate"].as_f64().unwrap();
        let tol = section["pulse"]["absolute_tolerance"].as_f64().unwrap();
        for accepted in [false, true] {
            let study = build(&data, &graph, accepted, query.clone());
            let (ctx, sink) = recording_ctx(1);
            let fresh = study.clone().run(&ctx).unwrap();
            assert_eq!(identify_computations(&sink), 1);
            let prepared: PreparedStudy = study.prepare(&ctx).unwrap();
            assert_eq!(identify_computations(&sink), 2);
            let click = prepared.estimate_series(&data, &ctx).unwrap();
            assert_eq!(identify_computations(&sink), 2);
            assert_eq!(
                fresh.logical_plan.identifier.as_deref(),
                Some(section["identification"]["identifier"].as_str().unwrap())
            );
            assert_eq!(
                fresh.logical_plan.estimator.as_deref(),
                Some(section["pulse"]["estimator"].as_str().unwrap())
            );
            for result in [&fresh, &click] {
                assert_eq!(format!("{:?}", result.identification.status), "PartiallyIdentified");
                assert!(
                    result.diagnostics.iter().any(|d| d.code.as_ref() == diag),
                    "{class} missing {diag}: {:?}",
                    result.diagnostics
                );
                assert!(
                    (result.estimate().as_effect().unwrap().ate - expected).abs() < tol,
                    "{class} ate {} vs {expected}",
                    result.estimate().as_effect().unwrap().ate
                );
            }
            assert!(fresh.diagnostics.iter().all(|d| d.code.as_ref() != "exec.identify.cached"));
            assert!(click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
            assert!(
                fresh.diagnostics.iter().any(|d| {
                    d.code.as_ref() == "estimate.envelope.se_omits_between_atom_variance"
                }),
                "{class} with zero replicates must disclose envelope SE limitation"
            );
            let bootstrapped = match &graph {
                ClassGraph::Cpdag(g) => Study::series(data.clone()).graph(g.clone()),
                ClassGraph::Pag(g) => Study::series(data.clone()).graph(g.clone()),
            }
            .query(query.clone())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(16)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(1))
            .unwrap();
            let se = bootstrapped
                .estimate()
                .as_effect()
                .unwrap()
                .se_bootstrap()
                .unwrap_or_else(|| panic!("{class} mixture SE"));
            assert!(se.is_finite() && se > 0.0, "{class} mixture SE {se}");
            assert!(
                bootstrapped.diagnostics.iter().any(|d| {
                    d.code.as_ref() == "estimate.temporal_class.frequentist.shared_block"
                }),
                "{class} must publish shared circular-block SE"
            );
            assert!(
                bootstrapped.diagnostics.iter().all(|d| {
                    d.code.as_ref() != "estimate.envelope.se_omits_between_atom_variance"
                }),
                "{class} must not omit between-atom variance when atoms align"
            );
            assert!((bootstrapped.estimate().as_effect().unwrap().ate - expected).abs() < tol);
        }
        let cheap = match &graph {
            ClassGraph::Cpdag(g) => Study::series(data.clone()).graph(g.clone()),
            ClassGraph::Pag(g) => Study::series(data.clone()).graph(g.clone()),
        }
        .query(query.clone())
        .refute(RefuteSuite::Cheap)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(1))
        .unwrap();
        assert!(!cheap.refutations.is_empty(), "{class} supported cheap must execute a refuter");
        assert!(
            cheap.diagnostics.iter().any(|d| d.code.as_ref() == "refute.envelope.effect_mixture"),
            "{class} cheap must mix refuters across temporal completions"
        );
        assert!((cheap.estimate().as_effect().unwrap().ate - expected).abs() < tol);
    }
}

/// Deterministic, non-degenerate class-response law: `r → {z, t}`, `z → t`,
/// `{t, z}@-1 → y`, with small aperiodic wiggles so every lagged design is full rank
/// and completions that do and do not adjust for `z` disagree.
fn class_response_columns(n: usize) -> Vec<Vec<f64>> {
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut r = vec![0.0; n];
    for i in 0..n {
        let s = i as f64;
        r[i] = (s * 0.29).sin();
        z[i] = 0.4 * r[i] + (s * 0.13).cos() + 0.3 * (s * 1.7).sin();
        t[i] = 0.3 + 0.5 * r[i] + 0.2 * z[i] + 0.4 * (s * 2.3).cos();
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.6 * z[i - 1] + 0.1 * (s * 0.77).sin();
        }
    }
    vec![t, y, z, r]
}

fn class_response_series(columns: &[Vec<f64>], with_r: bool) -> TimeSeriesData {
    let names = ["t", "y", "z", "r"];
    let used = if with_r { 4 } else { 3 };
    let named: Vec<(&str, &[f64])> = (0..used).map(|i| (names[i], columns[i].as_slice())).collect();
    TimeSeriesData::from_f64_columns(named, 1).unwrap()
}

/// `z@-1 — t@-1` with both → `y@0`: one completion adjusts for `z`, the other
/// treats `z` as a mediator, so the two completions' surfaces differ.
fn two_completion_cpdag() -> TemporalCpdag {
    cpdag()
}

/// Shielded `z@-1 o-o t@-1` with `r@-1 → {z, t}@-1` and both → `y@0`: the `z → t` and
/// `z ↔ t` completions identify by adjusting `z@-1` (a non-descendant of `t` blocking every
/// back-door path); the `t → z` completion does not, because its causal path `t → z → y`
/// starts with an invisible edge (`r`, the only node into `t`, is adjacent to `z`), so the
/// MAG admits a latent `t ↔ z` alongside `t → z`. Hence `{z@-1}` is the only adjustment set.
fn mixed_id_pag() -> TemporalPag {
    let mut g = TemporalPag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    let r1 = g.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    g.insert_directed(r1, z1).unwrap();
    g.insert_directed(r1, t1).unwrap();
    g.insert_circle_circle_with_middle(z1, t1, antecedent_graph::MiddleMark::Empty).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g
}

fn class_response_queries() -> Vec<(&'static str, CausalQuery, Vec<Eval>)> {
    let temporal = || TemporalResponseSpec::new(vec![1u32, 2], TemporalPolicy::pulse(-1), None);
    vec![
        (
            "curve",
            CausalQuery::Response(
                ResponseQuery::new(ResponseFunctional::MeanCurve {
                    outcome: VariableId::from_raw(1),
                    treatment: ContinuousDomain::new(
                        VariableId::from_raw(0),
                        GridSpec::Values(Arc::from([0.0, 1.0])),
                    ),
                })
                .with_temporal(temporal().unwrap()),
            ),
            vec![Eval::Dose(0.0), Eval::Dose(1.0)],
        ),
        (
            "set",
            CausalQuery::Response(
                ResponseQuery::new(ResponseFunctional::InterventionResponse {
                    outcome: VariableId::from_raw(1),
                    interventions: Arc::from([Intervention::set(
                        VariableId::from_raw(0),
                        Value::f64(1.0),
                    )]),
                })
                .with_temporal(temporal().unwrap()),
            ),
            vec![Eval::Dose(1.0)],
        ),
        (
            "shift",
            CausalQuery::Response(
                ResponseQuery::new(ResponseFunctional::InterventionResponse {
                    outcome: VariableId::from_raw(1),
                    interventions: Arc::from([Intervention::soft(
                        VariableId::from_raw(0),
                        MechanismOverride::additive_shift(0.5),
                    )]),
                })
                .with_temporal(temporal().unwrap()),
            ),
            vec![Eval::Shift(0.5)],
        ),
    ]
}

/// The identified set must contain the structural value, not only agree with an in-test
/// OLS that shares the estimator's lag convention. `class_response_columns` with noise
/// added to the outcome equation `y_t = 1 + 2 t_{t-1} + 0.6 z_{t-1} + 0.3 e_t`: at h = 1 the
/// level of `E[y | do(t@-1 := 1)]` is `1 + 2 + 0.6 mean(z)`. The completion that adjusts for
/// `z` estimates it within sampling error, so the set's lower end sits within a few
/// standard errors of it, and a set whose completions all share a shifted alignment
/// (both ends off the same way) is caught. The `z`-as-mediator completion is biased up.
#[test]
fn temporal_class_response_identified_set_contains_the_structural_level() {
    const N: usize = 300;
    let mut columns = class_response_columns(N);
    let mut noise = common::calibration::gaussian(0x20_2609);
    for i in 1..N {
        columns[1][i] = 1.0 + 2.0 * columns[0][i - 1] + 0.6 * columns[2][i - 1] + 0.3 * noise();
    }
    let mean_z = columns[2][..N - 1].iter().sum::<f64>() / (N - 1) as f64;
    let truth = 1.0 + 2.0 * 1.0 + 0.6 * mean_z;
    let (_, query, _) =
        class_response_queries().into_iter().find(|(kind, ..)| *kind == "set").unwrap();
    let cases = [
        (
            "cpdag",
            ClassGraph::Cpdag(two_completion_cpdag()),
            class_response_series(&columns, false),
        ),
        ("pag", ClassGraph::Pag(mixed_id_pag()), class_response_series(&columns, true)),
    ];
    for (class, graph, data) in &cases {
        let result =
            build(data, graph, false, query.clone()).run(&ExecutionContext::for_tests(17)).unwrap();
        let envelope = result
            .structural_response
            .as_ref()
            .and_then(|s| s.identified_set.as_ref())
            .expect("identified set");
        // Cell 0 is horizon 1 (cells are dose-major, horizons 1 and 2 within a dose).
        let (lower, upper) = (envelope.lower[0], envelope.upper[0]);
        assert!(
            lower - 0.08 <= truth && truth <= upper + 0.08,
            "{class}: identified set [{lower:.4}, {upper:.4}] misses the structural level {truth:.4}"
        );
        assert!(
            (lower - truth).abs() < 0.08,
            "{class}: the z-adjusting completion must estimate the level: {lower:.4} vs {truth:.4}"
        );
        assert!(upper >= lower);
    }
}

#[test]
fn temporal_class_single_step_sustained_matches_pulse() {
    let pin = pin();
    let data = series(&pin);
    let graphs = [("cpdag", ClassGraph::Cpdag(cpdag())), ("pag", ClassGraph::Pag(pag()))];
    for (class, graph) in graphs {
        if class == "pag" {
            for query in [pulse_query(&pin), sustained_query(&pin)] {
                let error = build(&data, &graph, false, query)
                    .run(&ExecutionContext::for_tests(1))
                    .unwrap_err();
                assert!(error.to_string().contains("no identified mass"));
            }
            continue;
        }
        let pulse = build(&data, &graph, false, pulse_query(&pin))
            .run(&ExecutionContext::for_tests(1))
            .unwrap()
            .estimate()
            .as_effect()
            .unwrap()
            .ate;
        let sustained = build(&data, &graph, false, sustained_query(&pin))
            .run(&ExecutionContext::for_tests(1))
            .unwrap()
            .estimate()
            .as_effect()
            .unwrap()
            .ate;
        assert!(
            (pulse - sustained).abs() < 1e-10,
            "{class} pulse {pulse} vs sustained {sustained}"
        );
    }
}

fn identified_pag_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_class_envelope/identified_pag.json"
    ))
    .unwrap()
}

/// Deterministic series of `identified_pag.json` (`law`), rebuilt exactly by
/// `identified_pag_reference.py`.
fn identified_pag_series(pin: &serde_json::Value) -> TimeSeriesData {
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let names: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut cols = vec![vec![0.0; n]; names.len()];
    let [t, y, z, m, v] = [0, 1, 2, 3, 4];
    for i in 0..n {
        let x = i as f64;
        cols[z][i] = (0.37 * x).sin() + 0.5 * (1.3 * x).cos();
        cols[t][i] = 0.6 * cols[z][i] + 0.8 * (0.23 * x + 0.4).sin();
        cols[v][i] = 0.5 * cols[t][i] + (0.41 * x).cos();
        cols[m][i] = 0.7 * cols[z][i] + 0.6 * (0.29 * x + 0.2).cos();
        if i > 0 {
            cols[y][i] = 1.0 + 2.0 * cols[t][i - 1] + 1.5 * cols[m][i - 1] + 0.3 * (0.53 * x).sin();
        }
    }
    let mut builder = CausalSchemaBuilder::new();
    for name in &names {
        builder
            .add_variable(
                *name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let columns = cols
        .into_iter()
        .enumerate()
        .map(|(k, values)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(k).unwrap()),
                    Arc::from(values),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

/// Exact completion weighting of the identified multi-completion `TemporalPag`
/// (`oracle_data/temporal_class_envelope_weighting_reference.py`, exact Fractions from
/// the least-squares definition, no product code). Six identified completions at two
/// distinct effects (adjust `z`: 4 completions, adjust nothing: 2) and one unidentified
/// completion: the point is the 4:2 enumeration-weighted mean, the unidentified mass is
/// reported and never mixed, and the identified-set interval is built on the exact
/// bounds `min`/`max` of the completion effects. A uniform-over-models mean, a dropped
/// unidentified mass counted as zero, or a single model's effect each differ from the
/// pinned point by far more than the tolerance, so any of those weighting errors fails.
///
/// (At least 40 successful replicates are required before the interval is published.)
/// The Imbens-Manski endpoints themselves depend on seeded block-bootstrap standard
/// deviations, which have no closed form, so they are checked through the bounds they
/// are built from, the stated construction `lower = bound_lower - c * lower_se` and
/// `upper = bound_upper + c * upper_se`, and the critical-value bracket between the
/// one-sided and two-sided normal quantiles at the 0.9 level.
#[test]
fn temporal_class_pag_completion_weighting_and_identified_set_bounds_are_exact() {
    use antecedent_estimate::IdentifiedSetIntervalMethod;
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "oracle_data/temporal_class_envelope_weighting_reference.json"
    ))
    .unwrap();
    let f = |v: &serde_json::Value| v.as_f64().unwrap();
    let tol = f(&reference["absolute_tolerance"]);
    let point = f(&reference["point"]);
    let (lo, hi) = (f(&reference["bound_lower"]), f(&reference["bound_upper"]));
    let pin = identified_pag_pin();
    let data = identified_pag_series(&pin);
    let mut query =
        TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0);
    query.policy = TemporalPolicy::pulse(-1);
    query.horizon_steps = 1;
    let result = Study::series(data)
        .graph(identified_pag(&pin))
        .query(CausalQuery::TemporalEffect(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(64)
        .build()
        .unwrap()
        .run(&recording_ctx(1).0)
        .unwrap();
    let ate = result.estimate().as_effect().unwrap().ate;
    assert!((ate - point).abs() < tol, "class point {ate} vs exact weighted mean {point}");
    for (name, wrong) in reference["wrong_weightings"].as_object().unwrap() {
        assert!(
            (ate - f(wrong)).abs() > 0.1,
            "the point {ate} must not coincide with the {name} weighting {wrong}"
        );
    }
    let structural = result.structural_response.as_ref().expect("structural mixture retained");
    assert!((structural.identified_mass - f(&reference["identified_mass"])).abs() < 1e-12);
    assert!((structural.unidentified_mass - f(&reference["unidentified_mass"])).abs() < 1e-12);
    let mut identified: Vec<f64> = structural
        .atoms
        .iter()
        .filter_map(|atom| match atom.value {
            Some(ResponseValue::Scalar(x)) => Some(x),
            _ => None,
        })
        .collect();
    identified.sort_by(f64::total_cmp);
    let mut expected: Vec<f64> =
        reference["completion_effects"].as_array().unwrap().iter().map(f).collect();
    expected.sort_by(f64::total_cmp);
    assert_eq!(identified.len(), expected.len(), "atom values {identified:?}");
    for (got, want) in identified.iter().zip(&expected) {
        assert!((got - want).abs() < tol, "completion effect {got} vs exact {want}");
    }
    assert!(structural.atoms.iter().all(|atom| (atom.weight - 1.0).abs() < 1e-12));
    let set = structural.identified_set_interval.as_ref().unwrap_or_else(|| {
        panic!(
            "no interval; diagnostics {:?}",
            result.diagnostics.iter().map(|d| d.code.to_string()).collect::<Vec<_>>()
        )
    });
    assert_eq!(set.method, IdentifiedSetIntervalMethod::ImbensManskiSharedBlock);
    assert_eq!(set.completions, expected.len());
    assert!((set.level - f(&reference["interval_level"])).abs() < 1e-12);
    assert!((set.bound_lower - lo).abs() < tol, "lower bound {} vs {lo}", set.bound_lower);
    assert!((set.bound_upper - hi).abs() < tol, "upper bound {} vs {hi}", set.bound_upper);
    assert!(set.lower_se > 0.0 && set.upper_se > 0.0);
    assert!(
        set.critical_value >= f(&reference["critical_value_one_sided"]) - 1e-9
            && set.critical_value <= f(&reference["critical_value_two_sided"]) + 1e-9,
        "critical value {}",
        set.critical_value
    );
    assert!((set.lower - (set.bound_lower - set.critical_value * set.lower_se)).abs() < 1e-9);
    assert!((set.upper - (set.bound_upper + set.critical_value * set.upper_se)).abs() < 1e-9);
    assert!(set.lower < lo && set.upper > hi, "the interval must cover the exact bounds");
}

