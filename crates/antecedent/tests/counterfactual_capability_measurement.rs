//! Exact fixtures for counterfactual, inverse, mixed-source and joint-response capabilities that
//! publish a point and had no assay.
//!
//! * Path-specific edge contrasts of the linear mediation SCM `M = 0.8 X + U_M`,
//!   `Y = 1.7 X + 4 M`, whose disturbance is orthogonal to the constant and `X`: the direct edge
//!   contributes `1.7 delta` and the mediated route `4 * 0.8 delta`, for every one of the eight
//!   edge sets.
//! * The staged temporal executor on the two-slice SCM with known coefficients: every unit's
//!   outcome under always-treat and never-treat equals the hand abduction with its own noise.
//! * The finite-action inverse of `E[Y | do(a)] = 1 + 2a >= 3`: feasible exactly for `a >= 1`.
//! * The mixed-source proof search on a chain whose two studies measure `{X, Z}` and `{Z, Y}`:
//!   the formula it proves equals the enumerated `P(Y = 1 | do(X))`.
//! * The prepared joint linear response of the worlds `(a, b) = (1, 1)` and `(0, 0)` under the
//!   additive law `y = 3 + 2a - 1.5b + 0.5z + noise`: the contrast is `2 - 1.5 = 0.5`.
//!
//! The estimate crate's enumerated-SCM fixtures are the crate root's `common`, as in
//! `mixed_source_measurement.rs`; this crate's calibration support is `calibration_support`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

#[path = "common/mod.rs"]
mod calibration_support;
#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod common;
#[path = "../../antecedent-estimate/tests/common/mixed_fixture.rs"]
mod mixed_fixture;

use std::sync::Arc;

use antecedent::analysis::compile_inverse_outcome;
use antecedent::analysis::temporal_counterfactual::{
    ActionHistoryWire, FactualUnitWire, FitWire, TemporalCounterfactualRequestWire,
    execute_selective,
};
use antecedent::cross_world::{CrossWorldOptions, compile_cross_world_effect};
use antecedent::{
    ActionSpec, ActionStatus, EnumeratedStatus, ForwardEvaluation, InferenceMode, InverseQuery,
    RefuteSuite, Study, StudyBuilder, SupportBasis, TargetDirection,
};
use antecedent_core::{
    AssumptionSet, Conditioning, CrossWorldQuery, ExecutionContext, GraphFamily,
    InferenceSelection, Intervention, InterventionContrast, InterventionWorld, ModelAssumptions,
    ObservationUnit, OutcomeQuantity, QuantityUnits, ScientificTarget, ScientificWorldId,
    SupportStatus, TargetForm, TargetPopulation, TimeFrame, Value, VariableId, WorldAction,
    WorldBinding, WorldCollection,
};
use antecedent_counterfactual::selective::TemporalExecutor;
use antecedent_data::TabularData;
use antecedent_expr::ExactEvaluationLimits;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_identify::{
    MIXED_SOURCE_DEFAULT_LIMITS, MixedSourceDecision, bind_mixed_source_catalog,
    decide_mixed_source,
};

use antecedent_io::temporal_counterfactual_artifact::{
    CounterfactualTemporalGraphWire, TemporalCounterfactualMechanismWire,
};

use calibration_support::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};
use common::z_scm::risk_of;

const LEVEL: f64 = 0.95;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// Score one exact comparison of a published point against its known truth.
#[allow(clippy::too_many_arguments, reason = "one record coordinate per argument")]
fn exact(
    unit: &str,
    product: &'static str,
    test: &'static str,
    label: &'static str,
    query: &str,
    graph_class: &str,
    rows: u64,
    values: &[f64],
    passed: bool,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: label, interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: graph_class.into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), passed);
    tally.assert_exact_fixture("within_the_known_truth_tolerance");
}

// ---------------------------------------------------------------- path-specific edge contrast

const X: u32 = 0;
const M: u32 = 1;
const Y: u32 = 2;
const EDGES: [(u32, u32); 3] = [(X, M), (X, Y), (M, Y)];

fn mediation_dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (from, to) in EDGES {
        graph
            .insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to))
            .expect("edge");
    }
    graph
}

/// `M = 0.8 X + U_M`, `Y = 1.7 X + 4 M`, with `U_M` orthogonal to the constant and `X`, so an
/// ordinary least-squares fit recovers every structural coefficient exactly.
fn linear_mediation(n: usize) -> TabularData {
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let raw: Vec<f64> = (0..n).map(|i| (i as f64 * 0.91).cos()).collect();
    let count = n as f64;
    let (mean_raw, mean_x) = (raw.iter().sum::<f64>() / count, x.iter().sum::<f64>() / count);
    let sxx: f64 = x.iter().map(|a| (a - mean_x).powi(2)).sum();
    let sxr: f64 = x.iter().zip(&raw).map(|(a, b)| (a - mean_x) * (b - mean_raw)).sum();
    let slope = sxr / sxx;
    let u: Vec<f64> =
        x.iter().zip(&raw).map(|(a, b)| (b - mean_raw) - slope * (a - mean_x)).collect();
    let m: Vec<f64> = x.iter().zip(&u).map(|(x, u)| 0.8 * x + u).collect();
    let y: Vec<f64> = x.iter().zip(&m).map(|(x, m)| 1.7 * x + 4.0 * m).collect();
    TabularData::from_f64_columns([("x", x.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .expect("table")
}

#[doc = "antecedent-measurement-group 2307 once"]
#[doc = "antecedent-measurement-assay capability:structural.cross_world_edge_contrast counterfactual.path_specific_edge.point cov.cross_world.dag.frequentist.none.l95.edge_contrasts_match_the_linear_scm.v2_validation_not_applicable.linear_scm"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn edge_contrasts_match_the_linear_scm() {
    let test = "edge_contrasts_match_the_linear_scm";
    let rows = 400;
    let data = linear_mediation(rows);
    let (control, active) = (-1.0, 2.0);
    let delta = active - control;
    let all = EDGES.map(|(a, b)| (v(a), v(b)));
    let mut values = Vec::with_capacity(16);
    let mut passed = true;
    for mask in 0_u32..8 {
        let set: Vec<(u32, u32)> = EDGES
            .iter()
            .enumerate()
            .filter(|(index, _)| (mask >> index) & 1 == 1)
            .map(|(_, edge)| *edge)
            .collect();
        let has = |edge: (u32, u32)| set.contains(&edge);
        let truth = 1.7 * delta * f64::from(u8::from(has((X, Y))))
            + 4.0 * 0.8 * delta * f64::from(u8::from(has((X, M)) && has((M, Y))));
        let chosen: Vec<_> = set.iter().map(|&(a, b)| (v(a), v(b))).collect();
        let query = CrossWorldQuery::path_specific(v(X), v(Y), control, active, &all, &chosen)
            .expect("edge query");
        let ctx = ExecutionContext::for_tests(11);
        let got = compile_cross_world_effect(
            mediation_dag(),
            data.clone(),
            query,
            CrossWorldOptions::default(),
            &ctx,
        )
        .and_then(|program| program.execute(&ctx))
        .unwrap_or_else(|error| panic!("{test}: edge set {set:?}: {error}"))
        .point;
        passed &= (got - truth).abs() < 1e-9;
        values.push(got);
        values.push(truth);
    }
    assert!(passed, "{test}: {values:?}");
    exact(
        "structural.cross_world_edge_contrast",
        "counterfactual.path_specific_edge.point",
        test,
        "linear_scm",
        "CrossWorld",
        "Dag",
        rows as u64,
        &values,
        passed,
    );
}

// ---------------------------------------------------------------- staged temporal cross-world

/// `L0 = 1 + u0`, `L1 = 0.5 + 0.8 L0 + 1.5 A0 + u1`,
/// `Y = -1 + 0.5 L0 + 0.7 A0 + 2 L1 + 1.2 A1 + u2`.
fn two_slice(noise: [f64; 3], a: [f64; 2]) -> [f64; 5] {
    let l0 = 1.0 + noise[0];
    let l1 = 0.5 + 0.8 * l0 + 1.5 * a[0] + noise[1];
    let y = -1.0 + 0.5 * l0 + 0.7 * a[0] + 2.0 * l1 + 1.2 * a[1] + noise[2];
    [l0, a[0], l1, a[1], y]
}

const SLICE_NOISE: [[f64; 3]; 4] =
    [[0.3, -0.2, 0.5], [-0.4, 0.6, -0.1], [0.0, 0.1, 0.9], [1.1, -0.7, -0.3]];
const FACTUAL_ACTIONS: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
const ALWAYS: [f64; 2] = [1.0, 1.0];
const NEVER: [f64; 2] = [0.0, 0.0];

fn mechanism(
    node: &str,
    intercept: f64,
    parents: &[(&str, f64)],
) -> TemporalCounterfactualMechanismWire {
    TemporalCounterfactualMechanismWire {
        node: node.into(),
        intercept,
        parent_coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        noise_halfwidth: None,
    }
}

fn two_slice_request() -> TemporalCounterfactualRequestWire {
    let units: Vec<String> = (0..4).map(|i| format!("unit-{i}")).collect();
    let edges = [
        ("covariate_0", "covariate_1"),
        ("action_0", "covariate_1"),
        ("covariate_0", "outcome"),
        ("action_0", "outcome"),
        ("covariate_1", "outcome"),
        ("action_1", "outcome"),
    ]
    .iter()
    .map(|(p, c)| ((*p).to_owned(), (*c).to_owned()))
    .collect();
    TemporalCounterfactualRequestWire {
        graph: CounterfactualTemporalGraphWire { horizon: 2, edges, latent_confounding: false },
        fit: FitWire {
            fit_id: "fit-known-coefficients".into(),
            mechanisms: vec![
                mechanism("covariate_0", 1.0, &[]),
                mechanism("covariate_1", 0.5, &[("covariate_0", 0.8), ("action_0", 1.5)]),
                mechanism(
                    "outcome",
                    -1.0,
                    &[
                        ("covariate_0", 0.5),
                        ("action_0", 0.7),
                        ("covariate_1", 2.0),
                        ("action_1", 1.2),
                    ],
                ),
            ],
        },
        snapshot: "snapshot-1".into(),
        factual: (0..4)
            .map(|i| FactualUnitWire {
                unit: units[i].clone(),
                history: format!("hist-{i}"),
                times: [0, 1],
                values: two_slice(SLICE_NOISE[i], FACTUAL_ACTIONS[i]),
            })
            .collect(),
        plus: ActionHistoryWire {
            name: "always_treat".into(),
            times: [0, 1],
            actions: ALWAYS,
            units: units.clone(),
        },
        minus: ActionHistoryWire {
            name: "never_treat".into(),
            times: [0, 1],
            actions: NEVER,
            units,
        },
    }
}

#[doc = "antecedent-measurement-group 2308 once"]
#[doc = "antecedent-measurement-assay capability:temporal.temporal_selective_execution cross_world_execution.temporal_selective.point cov.temporal_cross_world.not_applicable.frequentist.none.l95.staged_worlds_match_the_hand_abduction.v2_validation_not_applicable.two_slice_scm"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn staged_worlds_match_the_hand_abduction() {
    // Each unit keeps its own three disturbances in both worlds, so its outcome under
    // always-treat and never-treat is the structural law at that noise; the mean contrast is
    // 0.7 + 2 * 1.5 + 1.2 = 4.9 for every unit.
    let test = "staged_worlds_match_the_hand_abduction";
    let mut executor = TemporalExecutor::new();
    let staged =
        execute_selective(&mut executor, &two_slice_request(), &ExecutionContext::for_tests(7))
            .unwrap_or_else(|error| panic!("{test}: {error}"));
    let result = &staged.report;
    let mut values = Vec::with_capacity(11);
    let mut passed = result.units.len() == 4;
    for (index, unit) in result.units.iter().enumerate() {
        let plus = two_slice(SLICE_NOISE[index], ALWAYS)[4];
        let minus = two_slice(SLICE_NOISE[index], NEVER)[4];
        passed &= unit.unit == format!("unit-{index}");
        passed &= (unit.plus_outcome - plus).abs() < 1e-12;
        passed &= (unit.minus_outcome - minus).abs() < 1e-12;
        values.push(unit.plus_outcome);
        values.push(unit.minus_outcome);
    }
    passed &= (result.mean_contrast - 4.9).abs() < 1e-12;
    values.push(result.mean_contrast);
    assert!(passed, "{test}: {values:?}");
    exact(
        "temporal.temporal_selective_execution",
        "cross_world_execution.temporal_selective.point",
        test,
        "two_slice_scm",
        "TemporalCrossWorld",
        "NotApplicable",
        4,
        &values,
        passed,
    );
}

// ---------------------------------------------------------------- finite-action inverse

#[doc = "antecedent-measurement-group 2309 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.finite_action_inverse decision.finite_action_inverse.classification cov.inverse_outcome.not_applicable.frequentist.none.l95.inverse_classification_matches_the_analytic_inverse.v2_validation_not_applicable.linear_response"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn inverse_classification_matches_the_analytic_inverse() {
    // E[Y | do(a)] = 1 + 2a. At least 3 holds exactly when a >= 1, at most 3 when a <= 1; the
    // boundary action a = 1 sits on the threshold within the tolerance.
    let test = "inverse_classification_matches_the_analytic_inverse";
    let grid = [0.0, 0.5, 1.0, 1.5, 2.0];
    let forward = ForwardEvaluation {
        outcome: "y".into(),
        population: "source".into(),
        claim_id: None,
        program_id: None,
        data_snapshot_id: None,
        mean_response: true,
        point_identified: true,
        dimension: 1,
        points: grid.iter().map(|a| vec![*a]).collect(),
        mean: grid.iter().map(|a| 1.0 + 2.0 * a).collect(),
        support: vec![SupportStatus::Supported; grid.len()],
        support_basis: SupportBasis::SurfaceWorstCase,
        interval: None,
        assumptions: vec!["backdoor adjustment on z".into()],
    };
    let actions: Vec<ActionSpec> = grid
        .iter()
        .map(|a| ActionSpec {
            label: format!("dose_{a}"),
            point: vec![*a],
            cost: a.abs(),
            constraints: Vec::new(),
        })
        .collect();
    let mut values = Vec::with_capacity(12);
    let mut passed = true;
    for direction in [TargetDirection::AtLeast, TargetDirection::AtMost] {
        let ctx = ExecutionContext::for_tests(11);
        let program = compile_inverse_outcome(
            InverseQuery::TargetMean { threshold: 3.0, direction },
            forward.clone(),
            actions.clone(),
            None,
            1e-12,
            &ctx,
        )
        .unwrap_or_else(|error| panic!("{test}: {error}"));
        let report = program.execute(&ctx).unwrap_or_else(|error| panic!("{test}: {error}"));
        for (dose, outcome) in grid.iter().zip(&report.outcomes) {
            let meets = match direction {
                TargetDirection::AtLeast => *dose >= 1.0,
                TargetDirection::AtMost => *dose <= 1.0,
            };
            let want = if meets { ActionStatus::Feasible } else { ActionStatus::Infeasible };
            passed &= outcome.label == format!("dose_{dose}") && outcome.status == want;
            values.push(if outcome.status == ActionStatus::Feasible { 1.0 } else { 0.0 });
        }
        passed &= report.enumerated == EnumeratedStatus::Reachable;
        let boundary = report.outcomes.iter().find(|o| o.label == "dose_1");
        passed &= boundary.is_some_and(|o| o.within_tolerance);
        values.push(boundary.and_then(|o| o.margin).unwrap_or(f64::NAN));
    }
    assert!(passed, "{test}: {values:?}");
    exact(
        "propagation_chain.finite_action_inverse",
        "decision.finite_action_inverse.classification",
        test,
        "linear_response",
        "InverseOutcome",
        "NotApplicable",
        grid.len() as u64,
        &values,
        passed,
    );
}

// ---------------------------------------------------------------- mixed-source proof search

#[doc = "antecedent-measurement-group 2310 once"]
#[doc = "antecedent-measurement-assay capability:structural.mixed_source_point transport.mixed_source_point.complementary_laws cov.mixed_source.not_applicable.frequentist.none.l95.proved_formula_matches_the_enumerated_chain.v2_validation_not_applicable.complementary_studies"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn proved_formula_matches_the_enumerated_chain() {
    // X -> Z -> Y. No study measures X and Y together: one measures {X, Z} and the other
    // {Z, Y}. The search proves P(Y | do(X)) = sum_z P(z | x) P(Y | z), and its value equals the
    // structural model's interventional risk enumerated with X set.
    use mixed_fixture::{
        X as MX, Y as MY, Z as MZ, build, chain_scm, graph, query, request, study,
    };
    let test = "proved_formula_matches_the_enumerated_chain";
    let ctx = ExecutionContext::for_tests(3);
    let scm = chain_scm();
    let diagram = graph(3, &[(0, 1), (1, 2)], &[]);
    let (catalog, data) =
        build(&scm, &[study("study-1", &[], &[MX, MZ]), study("study-2", &[], &[MZ, MY])]);
    let MixedSourceDecision::Identified { derivation, .. } =
        decide_mixed_source(&diagram, &query(MY, MX), &catalog, MIXED_SOURCE_DEFAULT_LIMITS, &ctx)
            .unwrap_or_else(|error| panic!("{test}: {error}"))
    else {
        panic!("{test}: the complementary catalog identifies the query");
    };
    let functional = bind_mixed_source_catalog(&diagram, &derivation, &catalog)
        .unwrap_or_else(|error| panic!("{test}: {error}"));
    let result = StudyBuilder::mixed_source(
        diagram,
        functional,
        MIXED_SOURCE_DEFAULT_LIMITS,
        data,
        vec![request(MX, false), request(MX, true)],
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error}"))
    .estimate(&ctx)
    .unwrap_or_else(|error| panic!("{test}: {error}"));
    let values: Vec<f64> = result.distributions().iter().map(risk_of).collect();
    let expected = [scm.risk(&[(MX, 0)], MY), scm.risk(&[(MX, 1)], MY)];
    let passed = values.len() == 2
        && values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12)
        && (expected[1] - expected[0]).abs() > 1e-3;
    assert!(passed, "{test}: {values:?} vs {expected:?}");
    exact(
        "structural.mixed_source_point",
        "transport.mixed_source_point.complementary_laws",
        test,
        "complementary_studies",
        "MixedSource",
        "NotApplicable",
        8,
        &values,
        passed,
    );
}

// ---------------------------------------------------------------- joint linear response worlds

/// `y = 3 + 2a - 1.5b + 0.5z + 0.1 cos(0.31 i)` with `a`, `b` balanced on `{-1, 0, 1}`.
fn additive_rows() -> TabularData {
    let mut columns = [vec![], vec![], vec![], vec![]];
    for index in 0_u32..360 {
        let a = f64::from(index % 3) - 1.0;
        let b = f64::from((index / 3) % 3) - 1.0;
        let z = (f64::from(index) * 0.23).sin();
        let y = 3.0 + 2.0 * a - 1.5 * b + 0.5 * z + 0.1 * (f64::from(index) * 0.31).cos();
        for (column, value) in columns.iter_mut().zip([a, b, y, z]) {
            column.push(value);
        }
    }
    TabularData::from_f64_columns(
        ["a", "b", "y", "z"].into_iter().zip(columns.iter().map(Vec::as_slice)),
    )
    .expect("table")
}

fn two_world_target() -> ScientificTarget {
    let binding = WorldBinding::new(
        TargetPopulation::AllObserved,
        ObservationUnit::new("row").expect("unit"),
        OutcomeQuantity::mean(v(2), QuantityUnits::new("unspecified").expect("units"))
            .expect("quantity"),
        Conditioning::unconditional(),
    )
    .expect("binding");
    let worlds = WorldCollection::new([(0.0, 0.0), (1.0, 1.0)].into_iter().enumerate().map(
        |(index, (a, b))| {
            InterventionWorld::new(
                ScientificWorldId::from_raw(u32::try_from(index).expect("world")),
                WorldAction::at_decision([
                    Intervention::set(v(0), Value::f64(a)),
                    Intervention::set(v(1), Value::f64(b)),
                ])
                .expect("action"),
                index == 0,
                binding.clone(),
                TimeFrame::static_decision(),
            )
            .expect("world")
        },
    ))
    .expect("worlds");
    let id = ScientificWorldId::from_raw;
    ScientificTarget::new(
        TargetForm::Contrast(
            InterventionContrast::difference(worlds, id(1), id(0), id(0)).expect("contrast"),
        ),
        ModelAssumptions::new(GraphFamily::Dag, AssumptionSet::new()),
        InferenceSelection::Unspecified,
    )
}

#[doc = "antecedent-measurement-group 2311 once"]
#[doc = "antecedent-measurement-assay capability:static_response.joint_linear_response_worlds response.joint_linear_worlds.point cov.joint_response.dag.frequentist.none.l95.joint_world_contrast_matches_the_additive_law.v2_validation_not_applicable.additive_law"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_world_contrast_matches_the_additive_law() {
    // The fitted mean is additive, so the contrast of (a, b) = (1, 1) against (0, 0) is
    // 2 - 1.5 = 0.5 whatever covariates it conditions on; the bounded cosine term leaves the
    // least-squares slopes within 0.03 of the generating ones. The contrast's standard error is
    // the difference of the two world means under their shared covariance.
    let test = "joint_world_contrast_matches_the_additive_law";
    let ctx = ExecutionContext::for_tests(19);
    let data = additive_rows();
    let graph = Dag::from_named_edges(
        antecedent_data::TableView::schema(&data),
        &[("a", "y"), ("b", "y"), ("z", "y")],
    )
    .expect("graph");
    let query = antecedent_core::ResponseQuery::new(
        antecedent_core::ResponseFunctional::InterventionResponse {
            outcome: v(2),
            interventions: Arc::from([
                Intervention::set(v(0), Value::f64(1.0)),
                Intervention::set(v(1), Value::f64(1.0)),
            ]),
        },
    );
    let prepared = Study::tabular(data)
        .graph(graph)
        .query(query)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap_or_else(|error| panic!("{test}: {error}"))
        .prepare(&ctx)
        .unwrap_or_else(|error| panic!("{test}: {error}"));
    let result = prepared
        .compile_joint_response(&two_world_target(), &ctx)
        .unwrap_or_else(|error| panic!("{test}: {error}"))
        .execute(&ctx)
        .unwrap_or_else(|error| panic!("{test}: {error}"));
    let evaluation = result.evaluation();
    let contrast = evaluation.contrast.unwrap_or_else(|| panic!("{test}: a contrast"));
    let covariance = &evaluation.covariance;
    let shared = covariance.get(0, 0) + covariance.get(1, 1) - 2.0 * covariance.get(0, 1);
    let passed = (contrast.value - 0.5).abs() < 0.03
        && (contrast.se.powi(2) - shared).abs() < 1e-12
        && contrast.se > 0.0;
    let values = [contrast.value, contrast.se, shared];
    assert!(passed, "{test}: {values:?}");
    exact(
        "static_response.joint_linear_response_worlds",
        "response.joint_linear_worlds.point",
        test,
        "additive_law",
        "JointResponse",
        "Dag",
        360,
        &values,
        passed,
    );
}
