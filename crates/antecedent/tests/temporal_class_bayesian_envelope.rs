//! Bayesian temporal-class envelope pins.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use common::lagged_ols::{Eval, lagged_ols_level};

use antecedent::{BayesianConfig, ClassPrior, InferenceMode, PreparedStudy, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, CausalSchemaBuilder, ContinuousDomain, ExecutionContext, GridSpec,
    IdentificationStatus, Intervention, Lag, MeasurementSpec, ResponseFunctional, ResponseQuery,
    ResponseUncertainty, ResponseValue, RoleHint, SmallRoleSet, TemporalEffectQuery,
    TemporalPolicy, TemporalResponseSpec, Value, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{Endpoint, TemporalCpdag, TemporalPag};

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/temporal_class_envelope/expected.json"
    ))
    .unwrap()
}

fn series_from_law(n: usize, two_lag: bool) -> TimeSeriesData {
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    for i in 0..n {
        z[i] = if i % 2 == 0 { 0.0 } else { 1.0 };
        t[i] = 0.3 + 0.4 * z[i] + 0.05 * ((i as f64) * 0.017).sin();
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.5 * z[i.saturating_sub(1)];
            if two_lag && i > 1 {
                y[i] = 1.0 + 2.0 * t[i - 1] + 3.0 * t[i - 2];
            }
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
    TimeSeriesData::try_new(
        OwnedColumnarStorage::try_new(builder.build().unwrap(), columns, None, None).unwrap(),
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

/// The identification the compiled study derives for `graph` and `query`, over a series that
/// names the fixture's three variables and holds no rows.
fn identify(
    graph: &antecedent::AcceptedGraph,
    query: &CausalQuery,
) -> Result<antecedent::Identification, antecedent::CausalError> {
    let empty: &[f64] = &[];
    let data =
        TimeSeriesData::from_f64_columns([("t", empty), ("y", empty), ("z", empty)], 1).unwrap();
    Study::series(data).graph(graph.clone()).query(query.clone()).identify_structure()
}

fn cpdag() -> TemporalCpdag {
    let mut g = TemporalCpdag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_undirected(z1, t1).unwrap();
    g
}

fn two_lag_cpdag() -> TemporalCpdag {
    let mut g = TemporalCpdag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let t2 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(2)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_directed(t2, y0).unwrap();
    g.insert_undirected(z1, t1).unwrap();
    g
}

fn pulse_query() -> CausalQuery {
    let mut q = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0);
    q.policy = TemporalPolicy::pulse(-1);
    q.horizon_steps = 1;
    CausalQuery::TemporalEffect(q)
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64))
}

/// Explicit (`accepted = false`) or accepted `TemporalCpdag` structure.
fn class_study(
    data: TimeSeriesData,
    graph: TemporalCpdag,
    accepted: bool,
) -> antecedent::StudyBuilder {
    let builder = Study::series(data);
    if accepted {
        builder.graph(antecedent::AcceptedGraph::temporal_cpdag(graph).unwrap())
    } else {
        builder.graph(graph)
    }
}

/// Every supported Bayesian `TemporalCpdag` Pulse coordinate (explicit and accepted
/// structure × none / cheap / full) mixes the completions under the fixture's
/// `ClassPrior` and recovers the prior-weighted mixture of the completions' exact
/// effects on the noise-free law (`with_class_prior.pulse_effect`, within
/// `pulse_effect_tolerance`) with no unidentified mass; cheap / full run envelope
/// refuters and none runs none. The prepared click reuses identification.
#[test]
fn temporal_class_bayesian_pulse_with_class_prior_mixes() {
    let pin = pin();
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let truth = &pin["assertions"]["with_class_prior"];
    let effect = truth["pulse_effect"].as_f64().unwrap();
    let tol = truth["pulse_effect_tolerance"].as_f64().unwrap();
    let ordered: Vec<f64> = pin["class_prior_ordered"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_f64().unwrap())
        .collect();
    let data = series_from_law(n, false);
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let case = format!("accepted={accepted} {suite:?}");
            let result = class_study(data.clone(), cpdag(), accepted)
                .query(pulse_query())
                .inference(bayes())
                .class_prior(ClassPrior::from_ordered(ordered.clone()).unwrap())
                .refute(suite)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ExecutionContext::for_tests(7))
                .unwrap();
            assert!(result.posterior.is_some(), "{case}");
            assert!(
                (result.estimate().as_effect().unwrap().ate - effect).abs() < tol,
                "{case}: mixed pulse effect {} vs known truth {effect}",
                result.estimate().as_effect().unwrap().ate
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            let structural = result.structural_response.as_ref().expect("structural envelope");
            assert_eq!(
                structural.weight_basis,
                antecedent::result::StructuralWeightBasis::CallerSuppliedClassPrior,
                "{case}"
            );
            assert!(structural.unidentified_mass.abs() < 1e-9, "{case}");
            if suite == RefuteSuite::None {
                assert!(result.refutations.is_empty(), "{case}: none runs no refuter");
            } else {
                assert!(!result.refutations.is_empty(), "{case}: must run envelope refuters");
            }
        }
    }
    let ctx = ExecutionContext::for_tests(7);
    let prepared: PreparedStudy = Study::series(data.clone())
        .graph(cpdag())
        .query(pulse_query())
        .inference(bayes())
        .class_prior(ClassPrior::from_ordered(ordered).unwrap())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let click = prepared.estimate_series(&data, &ctx).unwrap();
    assert!(click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    assert!(
        (click.estimate().as_effect().unwrap().ate - effect).abs() < tol,
        "prepared click {}",
        click.estimate().as_effect().unwrap().ate
    );
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = click.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
}

/// Every supported Bayesian `TemporalCpdag` multi-step Sustained coordinate
/// (explicit and accepted structure × none / cheap / full) recovers the full-window
/// effect of the two-lag law (`multi_step.full_window_effect`) and does not collapse
/// to the last step; cheap / full run refuters and none runs none.
#[test]
fn temporal_class_multi_step_is_not_last_step_collapse() {
    let pin = pin();
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let data = series_from_law(n, true);
    let mut multi =
        TemporalEffectQuery::sustained(VariableId::from_raw(0), VariableId::from_raw(1), 0, 1.0);
    multi.policy = TemporalPolicy::sustained(-2, -1);
    multi.horizon_steps = 1;
    let last_step = pin["multi_step"]["last_step_effect"].as_f64().unwrap();
    let full = pin["multi_step"]["full_window_effect"].as_f64().unwrap();
    let tol = pin["multi_step"]["absolute_tolerance"].as_f64().unwrap();
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let case = format!("accepted={accepted} {suite:?}");
            let result = class_study(data.clone(), two_lag_cpdag(), accepted)
                .query(CausalQuery::TemporalEffect(multi.clone()))
                .inference(bayes())
                .class_prior(ClassPrior::from_ordered([0.5, 0.5]).unwrap())
                .refute(suite)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ExecutionContext::for_tests(3))
                .unwrap();
            assert!(
                (result.estimate().as_effect().unwrap().ate - last_step).abs() > 1.0,
                "{case}: multi-step {} collapsed toward last-step {last_step}",
                result.estimate().as_effect().unwrap().ate
            );
            assert!(
                (result.estimate().as_effect().unwrap().ate - full).abs() < tol,
                "{case}: multi-step {} vs window {full}",
                result.estimate().as_effect().unwrap().ate
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            if suite == RefuteSuite::None {
                assert!(result.refutations.is_empty(), "{case}: none runs no refuter");
            } else {
                assert!(!result.refutations.is_empty(), "{case}: must run envelope refuters");
            }
        }
    }
}

/// The closed-form structural truth of the horizon-1 response for the deterministic class
/// law of the test below (`assurance/verification/conformance/estimate/temporal_class_response_truth`): `(value per
/// cell, tolerance)` for the completion with the given adjustment set. The z-adjusting
/// completion identifies the interventional level `1 + 2 x + 0.6 mean(z) + mean(w)`; the
/// completion without `z` identifies the association, whose closed form is the
/// omitted-variable-bias line through the sample means.
fn horizon_one_truth(kind: &str, adjustment: &[(usize, i32)]) -> (Vec<f64>, f64) {
    let truth: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_class_response_truth/expected.json"
    ))
    .unwrap();
    let key = match adjustment {
        [] => "z_as_mediator",
        [(2, -1)] => "adjusting_z",
        other => panic!("no closed-form truth for adjustment set {other:?}"),
    };
    let values = truth["horizon_1"][key][kind]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect();
    (values, truth["tolerance"][key].as_f64().unwrap())
}

/// Independent check previously cited by the claim of matrix
/// `InterventionResponse/TemporalCpdag/accepted/Bayesian/none`, matrix
/// `InterventionResponse/TemporalCpdag/explicit/Bayesian/none`, matrix
/// `InterventionResponse/TemporalPag/accepted/Bayesian/none`, matrix
/// `InterventionResponse/TemporalPag/explicit/Bayesian/none`, matrix
/// `ResponseCurve/TemporalCpdag/accepted/Bayesian/none`, matrix
/// `ResponseCurve/TemporalCpdag/explicit/Bayesian/none` and 2 more; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for temporal class bayesian response is identified set"
)]
fn temporal_class_bayesian_response_is_identified_set() {
    // Deterministic law with aperiodic wiggles: r → {z, t}, z → t, {t, z}@-1 → y.
    let n = 300;
    let mut columns = vec![vec![0.0; n]; 4];
    for i in 0..n {
        let s = i as f64;
        columns[3][i] = (s * 0.29).sin();
        columns[2][i] = 0.4 * columns[3][i] + (s * 0.13).cos() + 0.3 * (s * 1.7).sin();
        columns[0][i] = 0.3 + 0.5 * columns[3][i] + 0.2 * columns[2][i] + 0.4 * (s * 2.3).cos();
        if i > 0 {
            columns[1][i] =
                1.0 + 2.0 * columns[0][i - 1] + 0.6 * columns[2][i - 1] + 0.1 * (s * 0.77).sin();
        }
    }
    let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let series = |with_r: bool| {
        let names = ["t", "y", "z", "r"];
        let used = if with_r { 4 } else { 3 };
        TimeSeriesData::from_f64_columns(
            (0..used).map(|i| (names[i], columns[i].as_slice())).collect::<Vec<_>>(),
            1,
        )
        .unwrap()
    };
    let temporal = || TemporalResponseSpec::new(vec![1u32, 2], TemporalPolicy::pulse(-1), None);
    let queries = [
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
    ];
    let graphs = [("cpdag", series(false)), ("pag", series(true))];
    let horizons = [1u32, 2];
    // Near-flat coefficient prior: each atom's posterior mean is its OLS g-computation
    // up to Monte Carlo error of the 400 draws. Each horizon's likelihood is tempered by
    // its long-run-variance ratio, which is large on this deterministic, strongly
    // autocorrelated series, so the tolerance scales with the published posterior SD
    // (4 Monte Carlo SEs of the mean, SD read off the 95% band) above a 0.01 floor.
    let inference =
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400).prior_scale(1000.0));
    for (class, data) in &graphs {
        for (accepted, (kind, query, evals)) in
            [false, true].into_iter().flat_map(|a| queries.iter().map(move |q| (a, q)))
        {
            let label = format!("{class}/{kind}/accepted={accepted}");
            let builder = Study::series(data.clone());
            let builder = match (*class, accepted) {
                ("cpdag", false) => builder.graph(cpdag()),
                ("cpdag", true) => builder.graph(antecedent::AcceptedGraph::from(cpdag())),
                (_, false) => builder.graph(mixed_id_pag()),
                (_, true) => builder.graph(antecedent::AcceptedGraph::from(mixed_id_pag())),
            };
            let result = builder
                .query(query.clone())
                .inference(inference.clone())
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ExecutionContext::for_tests(17))
                .unwrap();
            let structural = result.structural_response.as_ref().expect("response set");
            assert_eq!(
                structural.weight_basis,
                antecedent::result::StructuralWeightBasis::CompletionEnumeration
            );
            assert!(structural.conditional_on_identified.is_none());
            assert!(
                result.diagnostics.iter().any(|d| {
                    d.code.as_ref() == "estimate.envelope.response_posterior_not_mixed"
                })
            );
            let envelope = structural.identified_set.as_ref().expect("identified set");
            let mut distinct_h1 = std::collections::BTreeSet::new();
            for (h_index, &horizon) in horizons.iter().enumerate() {
                let mut surfaces = Vec::new();
                for atom in structural.atoms.iter().filter(|atom| {
                    usize::try_from(atom.graph_key >> 32).unwrap() == h_index
                        && atom.value.is_some()
                }) {
                    let response = atom.response.as_ref().expect("atom posterior response");
                    assert_eq!(
                        response.provenance_id.as_ref(),
                        "estimate.response.temporal.bayesian"
                    );
                    let adjustment: Vec<(usize, i32)> =
                        response.horizon_identification.as_ref().expect("atom identification")[0]
                            .adjustment
                            .iter()
                            .map(|key| (key.variable.raw() as usize, key.offset))
                            .collect();
                    let Some(ResponseValue::Surface { mean, .. }) = atom.value.as_ref() else {
                        panic!("{label}: atom value is not a surface");
                    };
                    let ResponseUncertainty::PointwiseBand { lower, upper, .. } =
                        &response.uncertainty
                    else {
                        panic!("{label}: atom carries no pointwise credible band");
                    };
                    for (cell, (got, &eval)) in mean.iter().zip(evals).enumerate() {
                        let want = lagged_ols_level(&refs, 1, 0, -1, horizon, &adjustment, eval);
                        let posterior_sd = (upper[cell] - lower[cell]) / (2.0 * 1.96);
                        let tolerance = 0.01_f64.max(4.0 * posterior_sd / 400.0_f64.sqrt());
                        assert!(
                            (got - want).abs() < tolerance,
                            "{label} h={horizon} adj={adjustment:?}: posterior mean {got} vs OLS {want} (tolerance {tolerance})"
                        );
                        if horizon == 1 {
                            // Closed-form structural value of this completion; the
                            // posterior mean may sit its Monte Carlo tolerance from the
                            // fitted OLS, which itself sits within the truth tolerance.
                            let (structural_values, truth_tolerance) =
                                horizon_one_truth(kind, &adjustment);
                            assert!(
                                (got - structural_values[cell]).abs() < tolerance + truth_tolerance,
                                "{label} adj={adjustment:?}: posterior mean {got} vs closed-form {} (tolerance {})",
                                structural_values[cell],
                                tolerance + truth_tolerance
                            );
                        }
                    }
                    if h_index == 0 {
                        distinct_h1.insert(adjustment);
                    }
                    surfaces.push(mean.to_vec());
                }
                assert!(!surfaces.is_empty(), "{label} h={horizon}: no identified atom");
                for cell in 0..evals.len() {
                    let lo = surfaces.iter().map(|s| s[cell]).fold(f64::INFINITY, f64::min);
                    let hi = surfaces.iter().map(|s| s[cell]).fold(f64::NEG_INFINITY, f64::max);
                    let at = cell * horizons.len() + h_index;
                    assert!((envelope.lower[at] - lo).abs() < 1e-12, "{label} lower[{at}]");
                    assert!((envelope.upper[at] - hi).abs() < 1e-12, "{label} upper[{at}]");
                }
            }
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            let expected_h1: std::collections::BTreeSet<Vec<(usize, i32)>> = if *class == "cpdag" {
                [vec![], vec![(2, -1)]].into_iter().collect()
            } else {
                [vec![(2, -1)]].into_iter().collect()
            };
            assert_eq!(distinct_h1, expected_h1, "{label}: completion adjustment sets at h=1");
        }
    }
}

fn mixed_id_pag() -> TemporalPag {
    // Shielded Z—T, the temporal lift of the static mixed-ID PAG: R@-1 → {Z,T}@-1,
    // Z@-1 o-o T@-1, and both Z and T cause Y@0. The Z→T and Z↔T completions identify
    // by adjusting Z@-1; the T→Z completion does not (see
    // `mixed_id_completion_adjustment`). Both masses stay on the envelope.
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

/// Hand derivation of one MAG completion of `mixed_id_pag` (`z@-1 o-o t@-1` resolved), from
/// the completion's marks alone: `Some(adjustment)` when the generalized adjustment criterion
/// (Perković et al. 2018) identifies the pulse effect of `t@-1` on `y@0`, `None` when no
/// adjustment set does.
///
/// - `z → t`: `t → y` is visible (`r → t` with `r` not adjacent to `y`); the back-door paths
///   `t ← z → y` and `t ← r → z → y` are blocked by `{z@-1}`.
/// - `z ↔ t`: `t → y` is visible through `r`; `z` is not a descendant of `t`, and it is a
///   non-collider on both `t ↔ z → y` and `t ← r → z → y`, so `{z@-1}` blocks them.
/// - `t → z`: `z` mediates `t → z → y`, and `t → z` is invisible (the only node into `t`, `r`,
///   is adjacent to `z`), so the MAG also stands for `t → z` with a latent `t ↔ z` (a bow
///   arc). The causal path starts with an invisible edge: no adjustment set identifies it,
///   and `{r@-1}` would only be valid were `t → z` known to be unconfounded.
///
/// The time order puts no constraint on the contemporaneous `z@-1`–`t@-1` edge.
fn mixed_id_completion_adjustment(graph: &TemporalPag) -> Option<Vec<(usize, i32)>> {
    let find = |variable: u32| {
        graph
            .nodes()
            .iter()
            .position(|node| {
                *node
                    == antecedent_graph::NodeRef::Lagged {
                        variable: VariableId::from_raw(variable),
                        lag: Lag::from_raw(1),
                    }
            })
            .map(|i| antecedent_graph::DenseNodeId::from_raw(u32::try_from(i).unwrap()))
            .expect("completion keeps the fixture's nodes")
    };
    let (t, z) = (find(0), find(2));
    let edge = graph.edge_between(t, z).expect("completion keeps the z–t adjacency");
    let (at_t, at_z) = if edge.a == t { (edge.at_a, edge.at_b) } else { (edge.at_b, edge.at_a) };
    match (at_t, at_z) {
        // z → t and z ↔ t.
        (Endpoint::Arrow, Endpoint::Tail | Endpoint::Arrow) => Some(vec![(2, -1)]),
        // t → z.
        (Endpoint::Tail, Endpoint::Arrow) => None,
        other => panic!("not a MAG completion of z o-o t: {other:?}"),
    }
}

/// Raw `[t, y, z, r]` columns of the noise-free mixed-identification law.
fn mixed_id_columns(n: usize) -> [Vec<f64>; 4] {
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut r = vec![0.0; n];
    for i in 0..n {
        r[i] = ((i as f64) * 0.29).sin();
        z[i] = 0.4 * r[i] + ((i as f64) * 0.13).cos();
        t[i] = 0.3 + 0.5 * r[i] + 0.2 * z[i];
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.6 * z[i - 1];
        }
    }
    [t, y, z, r]
}

fn mixed_id_series(n: usize) -> TimeSeriesData {
    let [t, y, z, r] = mixed_id_columns(n);
    TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice()), ("r", r.as_slice())],
        1,
    )
    .unwrap()
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
/// Every supported Bayesian `TemporalPag` Pulse and single-step Sustained
/// coordinate (explicit and accepted structure × none / cheap / full) runs on the
/// mixed-identification PAG under the fixture's `ClassPrior` and must reproduce the
/// fixture's known truth (`temporal_class_envelope` →
/// `temporal_pag_mixed_identification`). The truth is derived per completion: each
/// completion's identification comes from `mixed_id_completion_adjustment` (its marks, not
/// the identifier), each identified completion's effect from an independent lag-aligned
/// OLS g-computation under its adjustment set, and the published effect is their
/// prior-weighted mean over the identified mass (0.7); the `t → z` completion's 0.3 is never
/// renormalized away. Cheap / full must execute refuters; none runs none.
#[test]
fn temporal_pag_bayesian_pulse_and_sustained_all_structures_and_suites() {
    let pin = pin();
    let truth = &pin["temporal_pag_mixed_identification"];
    let n = usize::try_from(truth["n"].as_u64().unwrap()).unwrap();
    let seed = truth["seed"].as_u64().unwrap();
    let tol = truth["absolute_tolerance"].as_f64().unwrap();
    let identified_mass = truth["identified_mass"].as_f64().unwrap();
    let unidentified_mass = truth["unidentified_mass"].as_f64().unwrap();
    let masses: Vec<f64> = truth["class_prior_ordered"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_f64().unwrap())
        .collect();
    let mut sustained =
        TemporalEffectQuery::sustained(VariableId::from_raw(0), VariableId::from_raw(1), 0, 1.0);
    sustained.policy = TemporalPolicy::sustained(-1, -1);
    sustained.horizon_steps = 1;
    let queries = [
        ("pulse", pulse_query(), truth["pulse_effect"].as_f64().unwrap()),
        (
            "sustained",
            CausalQuery::TemporalEffect(sustained),
            truth["sustained_single_step_effect"].as_f64().unwrap(),
        ),
    ];
    let antecedent::Identification::TemporalEnvelope { envelope, .. } =
        identify(&antecedent::AcceptedGraph::temporal_pag(mixed_id_pag()), &pulse_query()).unwrap()
    else {
        panic!("mixed-ID TemporalPag Pulse returns an envelope");
    };
    assert_eq!(
        envelope.envelope.cases.len() as u64,
        truth["completion_count"].as_u64().unwrap(),
        "completion count"
    );
    assert_eq!(masses.len(), envelope.envelope.cases.len(), "one prior mass per completion");
    // Per-completion truth: identification by hand from each completion's marks, the effect
    // by OLS g-computation under that completion's adjustment set on the noise-free law.
    let columns = mixed_id_columns(n);
    let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let (mut derived_identified_mass, mut weighted_effect) = (0.0, 0.0);
    for (case, &mass) in envelope.envelope.cases.iter().zip(&masses) {
        let antecedent_identify::TemporalCompletionGraph::Mag(graph) = &case.graph else {
            panic!("a TemporalPag enumerates MAG completions");
        };
        let adjustment = mixed_id_completion_adjustment(graph);
        assert_eq!(
            case.result.status == IdentificationStatus::NotIdentified,
            adjustment.is_none(),
            "completion identification disagrees with the hand derivation: {:?}",
            case.result.status
        );
        if let Some(adjustment) = adjustment {
            let level = |dose| lagged_ols_level(&refs, 1, 0, -1, 1, &adjustment, Eval::Dose(dose));
            derived_identified_mass += mass;
            weighted_effect += mass * (level(1.0) - level(0.0));
        }
    }
    let derived_effect = weighted_effect / derived_identified_mass;
    assert!((derived_identified_mass - identified_mass).abs() < 1e-12, "identified mass");
    // Noise-free law: the per-completion OLS is exact up to floating-point round-off.
    for (label, _, pinned) in &queries {
        assert!(
            (derived_effect - pinned).abs() < 1e-9,
            "{label}: fixture truth {pinned} vs per-completion derivation {derived_effect}"
        );
    }
    for (label, query, _) in queries {
        let effect = derived_effect;
        for accepted in [false, true] {
            for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
                let builder = Study::series(mixed_id_series(n));
                let builder = if accepted {
                    builder.graph(antecedent::AcceptedGraph::temporal_pag(mixed_id_pag()))
                } else {
                    builder.graph(mixed_id_pag())
                };
                let result = builder
                    .query(query.clone())
                    .inference(bayes())
                    .class_prior(ClassPrior::from_ordered(masses.clone()).unwrap())
                    .refute(suite)
                    .bootstrap_replicates(0)
                    .build()
                    .unwrap()
                    .run(&ExecutionContext::for_tests(seed))
                    .unwrap();
                let case = format!("{label} accepted={accepted} {suite:?}");
                assert_eq!(result.support_status().unwrap().as_str(), "supported", "{case}");
                assert!(
                    (result.estimate().as_effect().unwrap().ate - effect).abs() < tol,
                    "{case}: effect {} vs known truth {effect}",
                    result.estimate().as_effect().unwrap().ate
                );
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                let structural = result.structural_response.as_ref().expect("structural envelope");
                assert!((structural.identified_mass - identified_mass).abs() < 1e-9, "{case}");
                assert!((structural.unidentified_mass - unidentified_mass).abs() < 1e-9, "{case}");
                let unidentified_atoms = structural
                    .atoms
                    .iter()
                    .filter(|atom| atom.status == IdentificationStatus::NotIdentified)
                    .count() as u64;
                assert_eq!(
                    unidentified_atoms,
                    truth["unidentified_completions"].as_u64().unwrap(),
                    "{case}"
                );
                let mixed = result.posterior.as_ref().expect("mixed posterior");
                assert!(
                    (mixed.unidentified_mass - unidentified_mass).abs() < 1e-9,
                    "{case}: mass must not be renormalized"
                );
                if suite == RefuteSuite::None {
                    assert!(result.refutations.is_empty(), "{case}: none runs no refuter");
                } else {
                    assert!(!result.refutations.is_empty(), "{case}: suite must execute");
                }
            }
        }
    }
}
