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
    Assumption, AssumptionSet, CausalQuery, CausalSchemaBuilder, ContinuousDomain,
    ExecutionContext, GridSpec, IdentificationStatus, Intervention, InterventionSequence, Lag,
    MeasurementSpec, MediationContrast, MediationQuery, ObservationAssumption, ObservationSpec,
    ResponseFunctional, ResponseQuery, ResponseUncertainty, ResponseValue, RoleHint,
    SequencedIntervention, SmallRoleSet, TemporalEffectQuery, TemporalPolicy, TemporalResponseSpec,
    Value, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{Endpoint, MarkedEdge, TemporalCpdag, TemporalPag};

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/temporal_class_envelope/expected.json"
    ))
    .unwrap()
}

fn transfer_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/temporal_class_prior_transfer/expected.json"
    ))
    .unwrap()
}

fn observation_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/temporal_class_observation/expected.json"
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

fn directed_pag() -> TemporalPag {
    let mut g = TemporalPag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    g.insert_directed(z1, t1).unwrap();
    g.insert_directed(t1, y0).unwrap();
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

#[test]
fn temporal_class_bayesian_pulse_without_prior_is_identified_set() {
    let pin = pin();
    let data = series_from_law(usize::try_from(pin["n"].as_u64().unwrap()).unwrap(), false);
    let result = Study::series(data)
        .graph(cpdag())
        .query(pulse_query())
        .inference(bayes())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(7))
        .unwrap();
    assert!(result.posterior.is_none());
    assert!(!result.estimate().as_effect().unwrap().ate.is_finite());
    let structural = result.structural_response.as_ref().expect("structural envelope");
    assert_eq!(
        structural.weight_basis,
        antecedent::result::StructuralWeightBasis::CompletionEnumeration
    );
    assert!(structural.identified_set.is_some());
    assert!(structural.atoms.len() >= 2);
    assert!(
        structural
            .atoms
            .iter()
            .all(|atom| atom.posterior.as_ref().is_some_and(|p| p.draws.n_draws == 64))
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| { d.code.as_ref() == "estimate.temporal_class.enumeration_not_probability" })
    );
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
            let expected_h1: std::collections::BTreeSet<Vec<(usize, i32)>> = if *class == "cpdag" {
                [vec![], vec![(2, -1)]].into_iter().collect()
            } else {
                [vec![(2, -1)]].into_iter().collect()
            };
            assert_eq!(distinct_h1, expected_h1, "{label}: completion adjustment sets at h=1");
        }
    }
}

#[test]
fn temporal_class_prior_missing_key_refuses() {
    let pin = pin();
    let data = series_from_law(usize::try_from(pin["n"].as_u64().unwrap()).unwrap(), false);
    let err = Study::series(data)
        .graph(cpdag())
        .query(pulse_query())
        .inference(bayes())
        .class_prior(ClassPrior::from_pairs([(1_u64, 1.0)]).unwrap())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(1))
        .unwrap_err();
    assert!(err.to_string().contains("class prior"), "{err}");
}

#[test]
fn temporal_pag_directed_bayesian_pulse_identifies() {
    let pin = pin();
    let data = series_from_law(usize::try_from(pin["n"].as_u64().unwrap()).unwrap(), false);
    let result = Study::series(data)
        .graph(directed_pag())
        .query(pulse_query())
        .inference(bayes())
        .class_prior(ClassPrior::from_ordered([1.0]).unwrap())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(5))
        .unwrap();
    let ate = result.estimate().as_effect().unwrap().ate;
    // The drawn graph has z -> t -> y and no z -> y edge, so the empty adjustment set is supported
    // and the estimand is the simple regression slope of y_i on t_{i-1} (the data also carry
    // 0.5 z_{i-1}, with z = (t - 0.3) / 0.4 up to the sine wiggle, so the slope sits near 3.25,
    // not the coefficient 2). Closed-form OLS slope over the rows i = 1..n-1:
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let t: Vec<f64> = (0..n)
        .map(|i| {
            let z = if i % 2 == 0 { 0.0 } else { 1.0 };
            0.3 + 0.4 * z + 0.05 * ((i as f64) * 0.017).sin()
        })
        .collect();
    let xs: Vec<f64> = (1..n).map(|i| t[i - 1]).collect();
    let ys: Vec<f64> = (1..n)
        .map(|i| 1.0 + 2.0 * t[i - 1] + 0.5 * if (i - 1) % 2 == 0 { 0.0 } else { 1.0 })
        .collect();
    let (mx, my) =
        (xs.iter().sum::<f64>() / xs.len() as f64, ys.iter().sum::<f64>() / ys.len() as f64);
    let slope = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum::<f64>()
        / xs.iter().map(|x| (x - mx) * (x - mx)).sum::<f64>();
    assert!((ate - slope).abs() < 0.005, "directed-PAG pulse effect {ate} vs OLS slope {slope}");
    let structural = result.structural_response.as_ref().expect("pag envelope");
    assert!(structural.unidentified_mass.abs() < 1e-9);
}

#[test]
fn temporal_class_sequence_unidentified_coordinate_keeps_class() {
    let pin = pin();
    let data = series_from_law(usize::try_from(pin["n"].as_u64().unwrap()).unwrap(), false);
    let seq = InterventionSequence::new(vec![SequencedIntervention {
        intervention: Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
        temporal: TemporalPolicy::pulse(-1),
    }]);
    let query = CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(1),
            interventions: Arc::from([Intervention::Sequence(seq)]),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    );
    let result = Study::series(data)
        .graph(cpdag())
        .query(query)
        .inference(bayes())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(11))
        .unwrap();
    let structural = result.structural_response.as_ref().expect("sequence set");
    assert!(structural.atoms.iter().any(|atom| atom.value.is_some()));
    // y = 1 + 2 t_{-1} + 0.5 z_{-1}; set t@-1 := 1 with z adjusted gives 3 + 0.5 mean(z) = 3.25
    // (z alternates 0/1 over 800 rows, so its mean is 0.5).
    let level = |atom: &antecedent::result::StructuralResponseAtom| match atom.value.as_ref() {
        Some(antecedent_core::ResponseValue::Scalar(v)) => Some(*v),
        _ => None,
    };
    assert!(
        structural.atoms.iter().filter_map(level).any(|v| (v - 3.25).abs() < 0.05),
        "the z-adjusting completion must land on the structural level 3.25"
    );
    assert!(
        result.diagnostics.iter().any(|d| d.code.as_ref() == "estimate.temporal.sequence_overlay")
    );
}

#[test]
fn temporal_class_identify_response_returns_envelope() {
    let identified = identify(
        &antecedent::AcceptedGraph::from(cpdag()),
        &CausalQuery::Response(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: VariableId::from_raw(1),
                treatment: ContinuousDomain::new(
                    VariableId::from_raw(0),
                    GridSpec::Values(Arc::from([0.0, 1.0])),
                ),
            })
            .with_temporal(
                TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap(),
            ),
        ),
    )
    .unwrap();
    assert!(!identified.completion_keys().is_empty());
    assert!(matches!(identified, antecedent::Identification::TemporalEnvelope { .. }));
}

#[test]
fn temporal_class_observation_does_not_reuse_complete_band() {
    let pin = observation_pin();
    assert_eq!(pin["case"].as_str(), Some("temporal_class_observation"));
    let n = 800usize;
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut r = vec![0.0; n];
    let mut z = vec![0.0; n];
    for i in 0..n {
        z[i] = if i % 2 == 0 { 0.0 } else { 1.0 };
        t[i] = 0.3 + 0.4 * z[i] + 0.05 * ((i as f64) * 0.017).sin();
        r[i] = if i % 7 == 0 { 0.0 } else { 1.0 };
        if i > 0 {
            y[i] = if r[i] > 0.5 { 1.0 + 2.0 * t[i - 1] } else { 0.0 };
        }
    }
    let data = TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice()), ("r", r.as_slice())],
        1,
    )
    .unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    })
    .with_temporal(TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap())
    .with_observation(
        ObservationSpec::Selected {
            latent: VariableId::from_raw(1),
            observed: VariableId::from_raw(1),
            indicator: VariableId::from_raw(3),
        },
        [ObservationAssumption::OutcomeIndependentGiven(Arc::from([
            VariableId::from_raw(0),
            VariableId::from_raw(2),
        ]))],
    );
    let mut oriented = TemporalCpdag::empty();
    let t1 = oriented.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = oriented.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = oriented.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    oriented.insert_directed(z1, t1).unwrap();
    oriented.insert_directed(t1, y0).unwrap();
    let result = Study::series(data)
        .graph(oriented)
        .query(CausalQuery::Response(query))
        .observation_options(antecedent_estimate::ObservationEstimatorOptions {
            selected_correction: antecedent_estimate::SelectedOutcomeCorrection::Ipw,
            ..antecedent_estimate::ObservationEstimatorOptions::default()
        })
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(13))
        .unwrap();
    let response = result.response().expect("class observation response");
    assert!(matches!(response.uncertainty, antecedent_core::ResponseUncertainty::None));
    let carries_claim = |set: &AssumptionSet| {
        set.entries.iter().any(|record| {
            matches!(
                &record.assumption,
                Assumption::Custom { id, .. } if id.as_ref() == "observation.outcome_independent_given"
            )
        })
    };
    assert!(
        carries_claim(&response.assumptions),
        "the observation claim must ride the class response, not vanish with the adjusted series"
    );
    assert!(carries_claim(&result.identification.required_assumptions));
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| { d.code.as_ref() == "estimate.temporal_class.observation_no_complete_band" })
    );
}

#[test]
fn temporal_class_prior_transfer_conflict_does_not_flip_identification() {
    let pin = transfer_pin();
    assert_eq!(pin["compatibility_filter"].as_str(), Some("PriorCatalog.filter_compatible"));
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let n_draws = usize::try_from(pin["n_draws"].as_u64().unwrap()).unwrap();
    let seed = pin["seed"].as_u64().unwrap();
    let source = Study::series(series_from_law(n, false))
        .graph(cpdag())
        .query(pulse_query())
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(n_draws)))
        .class_prior(ClassPrior::from_ordered([0.5, 0.5]).unwrap())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed))
        .unwrap();
    let bytes =
        antecedent::io::encode_causal_posterior_bytes(source.posterior.as_ref().unwrap(), "source")
            .unwrap();
    let target = Study::series(series_from_law(n, false))
        .graph(cpdag())
        .query(pulse_query())
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(n_draws).prior_from_artifact(bytes, None),
        ))
        .class_prior(ClassPrior::from_ordered([0.5, 0.5]).unwrap())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed.wrapping_add(1)));
    // The source posterior carries no coefficient at the target's treatment lag, so the mapping is
    // refused with its typed message; the refusal is not an identification failure.
    let error =
        target.expect_err("a source without the target's treatment-lag coefficient refuses");
    let message = error.to_string();
    assert!(message.contains("temporal prior transfer refused"), "{message}");
    assert!(message.contains("declare PriorMapping::NamedParameters"), "{message}");
    assert!(
        !message.contains("NotIdentified"),
        "prior transfer must not flip identification: {message}"
    );
}

#[test]
fn temporal_class_sequence_refuses_prior_transfer() {
    let pin = transfer_pin();
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let n_draws = usize::try_from(pin["n_draws"].as_u64().unwrap()).unwrap();
    let seed = pin["seed"].as_u64().unwrap();
    let source = Study::series(series_from_law(n, false))
        .graph(cpdag())
        .query(pulse_query())
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(n_draws)))
        .class_prior(ClassPrior::from_ordered([0.5, 0.5]).unwrap())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed))
        .unwrap();
    let bytes =
        antecedent::io::encode_causal_posterior_bytes(source.posterior.as_ref().unwrap(), "source")
            .unwrap();
    let seq = InterventionSequence::new(vec![
        SequencedIntervention {
            intervention: Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
            temporal: TemporalPolicy::pulse(-2),
        },
        SequencedIntervention {
            intervention: Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
            temporal: TemporalPolicy::pulse(-1),
        },
    ]);
    let query = CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(1),
            interventions: Arc::from([Intervention::Sequence(seq)]),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32], TemporalPolicy::sustained(-2, -1), None).unwrap(),
        ),
    );
    let err = Study::series(series_from_law(n, true))
        .graph(two_lag_cpdag())
        .query(query)
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(n_draws).prior_from_artifact(bytes, None),
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed))
        .unwrap_err();
    let needle = pin["sequence_refuses"]["message_contains"].as_str().unwrap();
    let _ = needle;
    assert!(
        err.to_string()
            .contains("multi-step Sequence transfer stays refused on incomplete classes"),
        "{err}"
    );
}

#[test]
fn class_curve_prior_is_used_and_atom_uncertainty_survives() {
    let query = CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1, 2], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    );
    let run = |weights: [f64; 2]| {
        Study::series(series_from_law(800, false))
            .graph(cpdag())
            .query(query.clone())
            .inference(bayes())
            .class_prior(ClassPrior::from_ordered(weights).unwrap())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(17))
            .unwrap()
    };
    let result = run([0.2, 0.8]);
    let structural = result.structural_response.as_ref().unwrap();
    assert_eq!(
        structural.weight_basis,
        antecedent::result::StructuralWeightBasis::CallerSuppliedClassPrior
    );
    let Some(antecedent_core::ResponseValue::Surface { mean, .. }) =
        &structural.conditional_on_identified
    else {
        panic!("missing class-prior curve")
    };
    assert_eq!(mean.len(), 4);
    // The caller's masses (0.2, 0.8) are what the atoms carry, in the order given, at each horizon.
    for horizon in 0..2u64 {
        let weights: Vec<f64> = structural
            .atoms
            .iter()
            .filter(|atom| atom.graph_key >> 32 == horizon)
            .map(|atom| atom.weight)
            .collect();
        assert_eq!(weights.len(), 2);
        assert!(
            (weights[0] - 0.2).abs() < 1e-12 && (weights[1] - 0.8).abs() < 1e-12,
            "horizon {horizon}: atom weights {weights:?} are not the supplied (0.2, 0.8)"
        );
    }
    for horizon in 0..2 {
        for cell in 0..2 {
            let expected: f64 = structural
                .atoms
                .iter()
                .filter(|atom| atom.graph_key >> 32 == horizon as u64)
                .map(|atom| {
                    assert!(atom.response.is_some());
                    let Some(antecedent_core::ResponseValue::Surface { mean, .. }) = &atom.value
                    else {
                        panic!("missing atom surface")
                    };
                    atom.weight * mean[cell]
                })
                .sum();
            assert!((mean[cell * 2 + horizon] - expected).abs() < 1e-10);
        }
    }
    for masses in [[2e-100, 8e-100], [2e307, 8e307]] {
        let scaled = run(masses);
        let Some(antecedent_core::ResponseValue::Surface { mean: scaled_mean, .. }) =
            scaled.structural_response.as_ref().unwrap().conditional_on_identified.as_ref()
        else {
            panic!("scaled class prior lost conditional surface")
        };
        for (actual, expected) in scaled_mean.iter().zip(mean.iter()) {
            assert!((actual - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn bayesian_class_selection_matches_directed_observation_likelihood() {
    let n = 400;
    let t: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.31).sin()).collect();
    let r: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| if r[i] == 0.0 { -1000.0 } else { 1.0 + 2.0 * t[i.saturating_sub(1)] })
        .collect();
    let data = TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("r", r.as_slice())],
        1,
    )
    .unwrap();
    let mut graph = TemporalCpdag::empty();
    let t1 = graph.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    })
    .with_temporal(TemporalResponseSpec::new(vec![1], TemporalPolicy::pulse(-1), None).unwrap())
    .with_observation(
        ObservationSpec::Selected {
            latent: VariableId::from_raw(1),
            observed: VariableId::from_raw(1),
            indicator: VariableId::from_raw(2),
        },
        [ObservationAssumption::OutcomeIndependentGiven(Arc::from([VariableId::from_raw(0)]))],
    );
    let result = Study::series(data.clone())
        .graph(graph.clone())
        .query(CausalQuery::Response(query.clone()))
        .inference(bayes())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(19))
        .unwrap();
    let atom = &result.structural_response.as_ref().unwrap().atoms[0];
    let Some(antecedent_core::ResponseValue::Surface { mean, .. }) = &atom.value else {
        panic!("missing curve")
    };
    assert!((mean[1] - mean[0] - 2.0).abs() < 0.01, "{mean:?}");
    let mut sequence_query = query;
    sequence_query.functional = ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::Sequence(InterventionSequence::new(vec![
            SequencedIntervention {
                intervention: Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
                temporal: TemporalPolicy::pulse(-2),
            },
            SequencedIntervention {
                intervention: Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
                temporal: TemporalPolicy::pulse(-1),
            },
        ]))]),
    };
    let sequence = Study::series(data)
        .graph(graph)
        .query(CausalQuery::Response(sequence_query))
        .inference(bayes())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(19))
        .unwrap();
    let atom = &sequence.structural_response.as_ref().unwrap().atoms[0];
    let Some(antecedent_core::ResponseValue::Scalar(mean)) = atom.value else {
        panic!("missing sequence response")
    };
    assert!((mean - 3.0).abs() < 0.01, "{mean}");
    assert!(atom.posterior.is_some());
}

#[test]
fn temporal_class_valid_mechanism_prior_transfer_executes() {
    let data = series_from_law(800, false);
    let source = Study::series(data.clone())
        .graph(directed_pag())
        .query(pulse_query())
        .inference(bayes())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(5))
        .unwrap();
    let atom_posterior =
        source.structural_response.as_ref().unwrap().atoms[0].posterior.as_ref().unwrap();
    let bytes = antecedent::io::encode_causal_posterior_bytes(atom_posterior, "mechanism").unwrap();
    let target = Study::series(data)
        .graph(directed_pag())
        .query(pulse_query())
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(64).prior_from_artifact(bytes, None),
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(6))
        .unwrap();
    let target_atom = &target.structural_response.as_ref().unwrap().atoms[0];
    assert_eq!(source.identification.status, target.identification.status);
    assert!(target_atom.posterior.is_some());
    assert!(target_atom.value.is_some());
}

#[test]
fn validation_without_class_prior_uses_finite_atom_baselines() {
    let result = Study::series(series_from_law(800, false))
        .graph(cpdag())
        .query(pulse_query())
        .inference(bayes())
        .refute(RefuteSuite::Full)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(7))
        .unwrap();
    assert!(!result.estimate().as_effect().unwrap().ate.is_finite());
    assert!(!result.refutations.is_empty());
    assert!(result.refutations.iter().all(|report| report.original_ate.is_finite()));
    assert!(result.refutations.iter().all(|report| report.refuter.starts_with("completion.")));
    assert!(!result.predictive_checks.is_empty());
}

fn mixed_pag() -> TemporalPag {
    // t_{-1} -> y_0 confounded through z_{-1}; u_{-1} -> t_{-1} keeps the causal
    // edge visible, and w_{-1} <-> z_{-1} leaves a bidirected edge off the
    // treatment-outcome paths. Pulse adjustment on z_{-1} identifies while the
    // single completion is a genuine MAG with a bidirected edge.
    let mut g = TemporalPag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    let w1 = g.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    let u1 = g.add_lagged(VariableId::from_raw(4), Lag::from_raw(1)).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_directed(z1, t1).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(u1, t1).unwrap();
    g.insert_marked(MarkedEdge::bidirected(w1, z1)).unwrap();
    g
}

fn mixed_pag_series(n: usize) -> TimeSeriesData {
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut u = vec![0.0; n];
    for i in 0..n {
        z[i] = if i % 2 == 0 { 0.0 } else { 1.0 };
        w[i] = 0.5 * z[i] + 0.1 * ((i as f64) * 0.13).cos();
        u[i] = ((i as f64) * 0.29).sin();
        t[i] = 0.3 + 0.4 * z[i] + 0.2 * u[i];
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.5 * z[i - 1];
        }
    }
    TimeSeriesData::from_f64_columns(
        [
            ("t", t.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
            ("w", w.as_slice()),
            ("u", u.as_slice()),
        ],
        1,
    )
    .unwrap()
}

fn single_step_sequence_query() -> CausalQuery {
    let seq = InterventionSequence::new(vec![SequencedIntervention {
        intervention: Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
        temporal: TemporalPolicy::pulse(-1),
    }]);
    CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(1),
            interventions: Arc::from([Intervention::Sequence(seq)]),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    )
}

fn two_horizon_curve_query() -> CausalQuery {
    CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1, 2], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    )
}

#[test]
fn bidirected_completion_does_not_inherit_the_pulse_witness_for_a_schedule() {
    let graph = antecedent::AcceptedGraph::temporal_pag(mixed_pag());
    let antecedent::Identification::TemporalEnvelope { envelope: pulse, .. } =
        identify(&graph, &pulse_query()).unwrap()
    else {
        panic!("temporal class pulse identification returns an envelope")
    };
    assert!(
        pulse.envelope.cases.iter().any(|case| {
            case.graph.has_bidirected()
                && case.result.status != IdentificationStatus::GraphDependent
                && !case.result.estimands.is_empty()
        }),
        "the fixture must have a bidirected completion whose pulse witness identifies"
    );
    let antecedent::Identification::TemporalEnvelope { envelope: sequence, .. } =
        identify(&graph, &single_step_sequence_query()).unwrap()
    else {
        panic!("temporal class sequence identification returns an envelope")
    };
    assert_eq!(sequence.envelope.cases.len(), pulse.envelope.cases.len());
    for case in &sequence.envelope.cases {
        if !case.graph.has_bidirected() {
            continue;
        }
        assert_eq!(case.result.status, IdentificationStatus::GraphDependent);
        assert!(case.result.estimands.is_empty(), "no schedule certificate was ever computed");
        assert!(case.result.diagnostics.iter().any(|d| {
            d.code.as_ref() == "identify.temporal_class.bidirected_completion_uncertified"
        }));
    }
    let err = Study::series(mixed_pag_series(400))
        .graph(mixed_pag())
        .query(single_step_sequence_query())
        .inference(bayes())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(23))
        .unwrap_err();
    assert!(err.to_string().contains("no evaluable directed completion"), "{err}");
}

#[test]
fn class_curve_ordered_and_pair_priors_bind_the_same_completions() {
    let keys = identify(&antecedent::AcceptedGraph::from(cpdag()), &two_horizon_curve_query())
        .unwrap()
        .completion_keys();
    assert_eq!(keys.len(), 2);
    let run = |prior: ClassPrior| {
        Study::series(series_from_law(800, false))
            .graph(cpdag())
            .query(two_horizon_curve_query())
            .inference(bayes())
            .class_prior(prior)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(17))
            .unwrap()
    };
    let ordered = run(ClassPrior::from_ordered([0.2, 0.8]).unwrap());
    let paired = run(ClassPrior::from_pairs([(keys[0], 0.2), (keys[1], 0.8)]).unwrap());
    assert!(
        ordered.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
        "Study::run prepares the sealed class response plan and executes from its retained \
         per-horizon completion proofs"
    );
    let surface = |result: &antecedent::StudyResult| {
        let structural = result.structural_response.as_ref().unwrap();
        let Some(antecedent_core::ResponseValue::Surface { mean, .. }) =
            &structural.conditional_on_identified
        else {
            panic!("class-prior curve missing")
        };
        mean.to_vec()
    };
    assert_eq!(surface(&ordered), surface(&paired));
    let weights = |result: &antecedent::StudyResult| {
        result
            .structural_response
            .as_ref()
            .unwrap()
            .atoms
            .iter()
            .map(|a| a.weight)
            .collect::<Vec<_>>()
    };
    assert_eq!(weights(&ordered), weights(&paired));
    let w = weights(&ordered);
    assert_eq!(w.len(), 4);
    for pair in w.chunks(2) {
        assert!(
            (pair[0] - 0.2).abs() < 1e-12 && (pair[1] - 0.8).abs() < 1e-12,
            "atom weights {w:?} are not the supplied (0.2, 0.8) per horizon"
        );
    }
}

#[test]
fn frequentist_class_curve_replicates_ride_the_atoms() {
    let result = Study::series(series_from_law(400, false))
        .graph(cpdag())
        .query(two_horizon_curve_query())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(12)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(29))
        .unwrap();
    let response = result.response().expect("class curve");
    assert!(matches!(response.uncertainty, ResponseUncertainty::None));
    let structural = result.structural_response.as_ref().unwrap();
    assert_eq!(structural.atoms.len(), 4);
    for atom in &structural.atoms {
        let atom_response = atom.response.as_ref().expect("atom curve retained");
        assert!(
            !matches!(atom_response.uncertainty, ResponseUncertainty::None),
            "requested replicates must produce a band on every completion atom"
        );
    }
}

#[test]
fn frequentist_multi_step_class_mixture_declares_its_missing_se() {
    let pin = pin();
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let mut multi =
        TemporalEffectQuery::sustained(VariableId::from_raw(0), VariableId::from_raw(1), 0, 1.0);
    multi.policy = TemporalPolicy::sustained(-2, -1);
    multi.horizon_steps = 1;
    let result = Study::series(series_from_law(n, true))
        .graph(two_lag_cpdag())
        .query(CausalQuery::TemporalEffect(multi))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(3))
        .unwrap();
    let full = pin["multi_step"]["full_window_effect"].as_f64().unwrap();
    let tol = pin["multi_step"]["absolute_tolerance"].as_f64().unwrap();
    assert!(
        (result.estimate().as_effect().unwrap().ate - full).abs() < tol,
        "{}",
        result.estimate().as_effect().unwrap().ate
    );
    assert!(
        result.estimate().as_effect().unwrap().se_analytic().is_nan(),
        "two atoms share observations; no mixture SE"
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "estimate.envelope.se_omits_between_atom_variance"),
        "the missing mixture SE must be declared, as on the Pulse envelope"
    );
    assert!(!result.estimate().as_effect().unwrap().provenance.assumptions.entries.is_empty());
}

fn oriented_dag() -> antecedent_graph::TemporalDag {
    let mut g = antecedent_graph::TemporalDag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    g.insert_directed(z1, t1).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g
}

#[test]
fn bayesian_temporal_pulse_reports_one_estimator_id_on_dag_and_class() {
    let estimator = |result: &antecedent::StudyResult| {
        result.logical_plan.estimator.as_deref().map(str::to_owned)
    };
    let dag_bayes = Study::series(series_from_law(400, false))
        .graph(oriented_dag())
        .query(pulse_query())
        .inference(bayes())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(41))
        .unwrap();
    assert_eq!(estimator(&dag_bayes).as_deref(), Some("bayesian.temporal.gcomp"));
    assert!(dag_bayes.posterior.is_some());
    let dag_freq = Study::series(series_from_law(400, false))
        .graph(oriented_dag())
        .query(pulse_query())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(41))
        .unwrap();
    assert_eq!(estimator(&dag_freq).as_deref(), Some("temporal.linear.adjustment"));
    for prior in [None, Some(ClassPrior::from_ordered([0.5, 0.5]).unwrap())] {
        let mut builder = Study::series(series_from_law(400, false))
            .graph(cpdag())
            .query(pulse_query())
            .inference(bayes())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0);
        if let Some(prior) = prior {
            builder = builder.class_prior(prior);
        }
        let class = builder.build().unwrap().run(&ExecutionContext::for_tests(41)).unwrap();
        assert_eq!(
            estimator(&class).as_deref(),
            Some("bayesian.temporal.gcomp"),
            "a Bayesian fit must not report the Frequentist estimator whether or not a class \
             prior supports a mixture"
        );
    }
    let class_freq = Study::series(series_from_law(400, false))
        .graph(cpdag())
        .query(pulse_query())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(41))
        .unwrap();
    assert_eq!(estimator(&class_freq).as_deref(), Some("temporal.linear.adjustment"));
    assert_eq!(
        "bayesian.temporal.gcomp".parse::<antecedent::EstimatorId>().unwrap(),
        antecedent::EstimatorId::BayesianTemporalGcomp
    );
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

fn curve_query() -> CausalQuery {
    CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    )
}

#[test]
fn class_curve_prior_withholds_conditional_when_unidentified_mass() {
    let graph = antecedent::AcceptedGraph::temporal_pag(mixed_id_pag());
    let antecedent::Identification::TemporalEnvelope { envelope, .. } =
        identify(&graph, &pulse_query()).unwrap()
    else {
        panic!("mixed-ID TemporalPag Pulse returns an envelope");
    };
    let identified = envelope
        .envelope
        .cases
        .iter()
        .filter(|case| {
            case.result.status != IdentificationStatus::NotIdentified
                && case.result.status != IdentificationStatus::GraphDependent
                && !case.result.estimands.is_empty()
        })
        .count();
    let unidentified = envelope.envelope.cases.len() - identified;
    assert!(identified >= 1 && unidentified >= 1);
    let n_cases = envelope.envelope.cases.len();
    let masses: Vec<f64> =
        (0..n_cases).map(|i| if i == 0 { 0.4 } else { 0.6 / (n_cases - 1) as f64 }).collect();
    let result = Study::series(mixed_id_series(400))
        .graph(mixed_id_pag())
        .query(curve_query())
        .inference(bayes())
        .class_prior(ClassPrior::from_ordered(masses).unwrap())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(19))
        .unwrap();
    let structural = result.structural_response.as_ref().expect("structural envelope");
    assert_eq!(
        structural.weight_basis,
        antecedent::result::StructuralWeightBasis::CallerSuppliedClassPrior
    );
    assert!(structural.identified_mass > 0.0, "{}", structural.identified_mass);
    assert!(structural.unidentified_mass > 0.0, "{}", structural.unidentified_mass);
    assert!(
        structural.conditional_on_identified.is_none(),
        "a ClassPrior must not publish a renormalized curve while unidentified mass remains"
    );
}

#[test]
fn temporal_class_bayesian_pulse_mixes_with_unidentified_mass() {
    let graph = antecedent::AcceptedGraph::temporal_pag(mixed_id_pag());
    let antecedent::Identification::TemporalEnvelope { envelope, .. } =
        identify(&graph, &pulse_query()).unwrap()
    else {
        panic!("mixed-ID TemporalPag Pulse returns an envelope");
    };
    let identified = envelope
        .envelope
        .cases
        .iter()
        .filter(|case| {
            case.result.status != IdentificationStatus::NotIdentified
                && case.result.status != IdentificationStatus::GraphDependent
                && !case.result.estimands.is_empty()
        })
        .count();
    let unidentified = envelope.envelope.cases.len() - identified;
    assert!(
        identified >= 1,
        "need an identified completion: {:?}",
        envelope.envelope.cases.iter().map(|c| c.result.status).collect::<Vec<_>>()
    );
    assert!(
        unidentified >= 1,
        "need unidentified mass: {:?}",
        envelope.envelope.cases.iter().map(|c| c.result.status).collect::<Vec<_>>()
    );
    assert!(envelope.envelope.identified_weight.0 > 0.0);
    assert!(envelope.envelope.unidentified_weight.0 > 0.0);

    let n_cases = envelope.envelope.cases.len();
    let masses: Vec<f64> =
        (0..n_cases).map(|i| if i == 0 { 0.4 } else { 0.6 / (n_cases - 1) as f64 }).collect();
    let prior = ClassPrior::from_ordered(masses).unwrap();
    let result = Study::series(mixed_id_series(400))
        .graph(mixed_id_pag())
        .query(pulse_query())
        .inference(bayes())
        .class_prior(prior)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(13))
        .unwrap();
    let structural = result.structural_response.as_ref().expect("structural envelope");
    assert_eq!(
        structural.weight_basis,
        antecedent::result::StructuralWeightBasis::CallerSuppliedClassPrior
    );
    assert!(structural.identified_mass > 0.0, "{}", structural.identified_mass);
    assert!(structural.unidentified_mass > 0.0, "{}", structural.unidentified_mass);
    assert!((structural.identified_mass + structural.unidentified_mass - 1.0).abs() < 1e-9);
    assert!(result.posterior.is_some());
    assert!(result.estimate().as_effect().unwrap().ate.is_finite());
    let mixed = result.posterior.as_ref().unwrap();
    assert!(mixed.unidentified_mass > 0.0, "unidentified mass must not be renormalized away");
    assert_eq!(
        result.certificate.as_ref().expect("certificate").graph_class,
        antecedent::GraphClass::TemporalPag
    );
}

#[test]
fn prepared_temporal_class_contract_binds_its_envelope() {
    use antecedent_contract::SlotAvailability;

    let data = series_from_law(400, false);
    let ctx = ExecutionContext::for_tests(7);
    let prepare = |max: Option<usize>| {
        let mut builder = Study::series(data.clone())
            .graph(cpdag())
            .query(pulse_query())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0);
        if let Some(max) = max {
            builder = builder.max_completions(max);
        }
        builder.build().unwrap().prepare(&ctx).unwrap()
    };
    let prepared = prepare(None);
    let contract = prepared.contract().unwrap();
    let product = contract.identities.identification_product.expect("class product");
    match &contract.reasoning.identification {
        SlotAvailability::Available(slot) => {
            assert_eq!(slot.weight_basis.as_deref(), Some("completion_enumeration"));
            assert!(slot.identified_mass > 0.0, "{slot:?}");
            assert!(
                (slot.identified_mass + slot.unidentified_mass + slot.incomplete_search_mass - 1.0)
                    .abs()
                    < 1e-12
            );
        }
        other => panic!("prepared class identification must be available: {other:?}"),
    }
    assert_eq!(
        prepared.capability().unwrap().readiness,
        Some(antecedent::OperationReadiness::Executable)
    );

    // A capped enumeration is a different envelope, so a different program.
    let capped = prepare(Some(1));
    let capped_contract = capped.contract().unwrap();
    let capped_product =
        capped_contract.identities.identification_product.expect("capped class product");
    assert_ne!(capped_product, product, "distinct envelopes must be distinct products");
    assert_ne!(capped_contract.identities.program, contract.identities.program);
    assert_eq!(capped_contract.identities.identification, contract.identities.identification);
    match &capped_contract.reasoning.identification {
        SlotAvailability::Available(slot) => {
            assert!(slot.search_capped);
            assert!(!slot.full_mass_scope);
        }
        other => panic!("capped class identification must be available: {other:?}"),
    }
}

#[test]
fn capped_audit_cannot_claim_class_wide_identification() {
    let data = series_from_law(400, false);
    let uncapped = identify(&antecedent::AcceptedGraph::from(cpdag()), &pulse_query()).unwrap();
    assert!(uncapped.completion_keys().len() >= 2, "fixture must have two completions");

    let mismatched = Study::series(data.clone())
        .graph(cpdag())
        .query(pulse_query())
        .inference(bayes())
        .class_prior(ClassPrior::from_ordered([0.5, 0.5]).unwrap())
        .max_completions(1)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(7))
        .unwrap_err();
    assert!(
        mismatched.to_string().contains("completions"),
        "a full-class prior must not fill truncated completions: {mismatched}"
    );

    let bayes_capped = Study::series(data.clone())
        .graph(cpdag())
        .query(pulse_query())
        .inference(bayes())
        .class_prior(ClassPrior::from_ordered([1.0]).unwrap())
        .max_completions(1)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(7))
        .unwrap();
    let structural = bayes_capped.structural_response.as_ref().expect("capped structural");
    assert!(structural.truncated_atoms > 0, "capped search must record truncated_atoms");
    assert!(!structural.full_mass_scope);
    assert_ne!(
        bayes_capped.identification.status,
        IdentificationStatus::NonparametricallyIdentified
    );
    assert!(
        bayes_capped.posterior.is_none(),
        "a class prior must not publish a full-class mixture under a search cap"
    );
    assert!(
        bayes_capped
            .diagnostics
            .iter()
            .any(|d| { d.code.as_ref() == "estimate.envelope.response_posterior_not_mixed" })
    );
    assert_eq!(
        bayes_capped.certificate.as_ref().expect("certificate").graph_class,
        antecedent::GraphClass::TemporalCpdag
    );

    let freq_capped = Study::series(data)
        .graph(cpdag())
        .query(pulse_query())
        .max_completions(1)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(7))
        .unwrap();
    let structural = freq_capped.structural_response.as_ref().expect("freq capped");
    assert!(structural.truncated_atoms > 0);
    assert!(!structural.full_mass_scope);
    assert_ne!(
        freq_capped.identification.status,
        IdentificationStatus::NonparametricallyIdentified
    );
    assert_eq!(
        freq_capped.certificate.as_ref().expect("certificate").graph_class,
        antecedent::GraphClass::TemporalCpdag
    );
}

fn oriented_xy_cpdag() -> TemporalCpdag {
    let mut g = TemporalCpdag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g
}

fn oriented_xyw_cpdag() -> TemporalCpdag {
    let mut g = oriented_xy_cpdag();
    let w0 = g.add_lagged(VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(w0, y0).unwrap();
    g
}

fn mediation_cpdag() -> TemporalCpdag {
    let mut g = TemporalCpdag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(t1, m0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_directed(m0, y0).unwrap();
    g
}

fn series_xy(n: usize) -> TimeSeriesData {
    let t: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.04).sin()).collect();
    let y: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { 0.9 * t[i - 1] }).collect();
    TimeSeriesData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

fn series_xyw(n: usize) -> TimeSeriesData {
    let t: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.04).sin()).collect();
    let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.11).cos()).collect();
    let y: Vec<f64> =
        (0..n).map(|i| if i == 0 { 0.0 } else { 0.2 * t[i - 1] + 0.35 * w[i] }).collect();
    TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
        1,
    )
    .unwrap()
}

fn series_tmy(n: usize) -> TimeSeriesData {
    let t: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.04).sin()).collect();
    // The mediator carries its own variation, so it is not collinear with the lagged treatment.
    let m: Vec<f64> = (0..n)
        .map(|i| if i == 0 { 0.0 } else { 0.6 * t[i - 1] + 0.3 * ((i as f64) * 0.11).cos() })
        .collect();
    let y: Vec<f64> =
        (0..n).map(|i| if i == 0 { 0.0 } else { 0.4 * t[i - 1] + 0.5 * m[i] }).collect();
    TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())],
        1,
    )
    .unwrap()
}

fn fit_oriented_pulse(n: usize, n_draws: usize, seed: u64) -> (antecedent::StudyResult, Vec<u8>) {
    let result = Study::series(series_xy(n))
        .graph(oriented_xy_cpdag())
        .query(pulse_query())
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(n_draws)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed))
        .unwrap();
    let bytes = antecedent::io::encode_causal_posterior_bytes(
        result
            .posterior
            .as_ref()
            .or_else(|| result.structural_response.as_ref()?.atoms[0].posterior.as_ref())
            .expect("source posterior"),
        "source",
    )
    .unwrap();
    (result, bytes)
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for mapped transfer onto temporal cpdag cells"
)]
fn mapped_transfer_onto_temporal_cpdag_cells() {
    let pin = transfer_pin();
    assert_eq!(
        pin["source_cells"]["same_design_pulse"].as_str(),
        Some("PulseEffect × TemporalCpdag × explicit × Bayesian × none")
    );
    assert_eq!(
        pin["target_cells"]["mapped_coefficient_sustained"].as_str(),
        Some("SustainedEffect × TemporalCpdag × explicit × Bayesian × none")
    );
    assert_eq!(
        pin["target_cells"]["mapped_coefficient_response_curve"].as_str(),
        Some("ResponseCurve × TemporalCpdag × explicit × Bayesian × none")
    );
    assert_eq!(
        pin["target_cells"]["mapped_effect_functional"].as_str(),
        Some("PulseEffect × TemporalCpdag × explicit × Bayesian × none")
    );
    assert_eq!(
        pin["target_cells"]["mapped_mediation"].as_str(),
        Some("TemporalMediationEffect × TemporalCpdag × explicit × Bayesian × none")
    );
    assert_eq!(pin["compatibility_filter"].as_str(), Some("PriorCatalog.filter_compatible"));

    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let n_draws = usize::try_from(pin["n_draws"].as_u64().unwrap()).unwrap();
    let seed = pin["seed"].as_u64().unwrap();
    let (_, bytes) = fit_oriented_pulse(n, n_draws, seed);

    let catalog =
        antecedent_io::PriorCatalog::from_sources(vec![antecedent_io::PriorSourceRef::with_bytes(
            antecedent_io::PriorSourceMeta::new(
                "class-source",
                antecedent_io::EstimandFingerprint::new("pulse", "t", "y"),
                "NonparametricallyIdentified",
            )
            .with_design(vec![
                antecedent_io::DesignVariableSummary::new(
                    "t",
                    antecedent_io::DesignVariableRole::Treatment,
                ),
                antecedent_io::DesignVariableSummary::new(
                    "y",
                    antecedent_io::DesignVariableRole::Outcome,
                ),
            ])
            .with_mapping(antecedent_io::PriorMapping::IdenticalCoefficientSubspace),
            bytes.clone(),
        )]);
    let target = antecedent_io::TargetDesign::new(
        antecedent_io::EstimandFingerprint::new("sustained", "t", "y"),
        ["t", "y"],
    );
    assert!(catalog.require_usable(&target).is_ok());

    let mut sustained =
        TemporalEffectQuery::sustained(VariableId::from_raw(0), VariableId::from_raw(1), -1, 1.0);
    sustained.policy = TemporalPolicy::sustained(-1, -1);
    sustained.horizon_steps = 1;
    let transferred = Study::series(series_xy(n))
        .graph(oriented_xy_cpdag())
        .query(CausalQuery::TemporalEffect(sustained))
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(n_draws).prior_from_artifact(
                bytes.clone(),
                Some(antecedent_io::PriorMapping::IdenticalCoefficientSubspace),
            ),
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed.wrapping_add(1)))
        .unwrap();
    assert_ne!(transferred.identification.status, IdentificationStatus::NotIdentified);
    assert_eq!(
        transferred.certificate.as_ref().expect("certificate").graph_class,
        antecedent::GraphClass::TemporalCpdag
    );

    let curve_query = CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    );
    let curve = Study::series(series_xy(n))
        .graph(oriented_xy_cpdag())
        .query(curve_query)
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(n_draws).prior_from_artifact(
                bytes.clone(),
                Some(antecedent_io::PriorMapping::IdenticalCoefficientSubspace),
            ),
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed.wrapping_add(2)))
        .unwrap();
    assert!(curve.response().is_some());
    assert_ne!(curve.identification.status, IdentificationStatus::NotIdentified);

    let mapped = Study::series(series_xyw(n))
        .graph(oriented_xyw_cpdag())
        .query(pulse_query())
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(n_draws).prior_from_artifact(
                bytes.clone(),
                Some(antecedent_io::PriorMapping::EffectFunctional {
                    source_quantity: "ate".into(),
                }),
            ),
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed.wrapping_add(3)));
    let result = mapped.expect("an effect-functional mapping onto a same-lag source executes");
    assert_eq!(result.identification.status, IdentificationStatus::NonparametricallyIdentified);
    assert_eq!(
        result.certificate.as_ref().expect("certificate").graph_class,
        antecedent::GraphClass::TemporalCpdag
    );
    assert!(
        result
            .structural_response
            .as_ref()
            .is_some_and(|s| !s.atoms.is_empty() && s.atoms.iter().all(|a| a.posterior.is_some())),
        "every completion atom of the transferred fit publishes its posterior"
    );

    let mediation = Study::series(series_tmy(n))
        .graph(mediation_cpdag())
        .query(CausalQuery::Mediation(
            MediationQuery::binary(
                VariableId::from_raw(0),
                VariableId::from_raw(2),
                [VariableId::from_raw(1)],
                MediationContrast::Mediated,
            )
            .with_horizons(vec![1])
            .unwrap(),
        ))
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(n_draws).prior_from_artifact(
                bytes,
                Some(antecedent_io::PriorMapping::EffectFunctional {
                    source_quantity: "ate".into(),
                }),
            ),
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed.wrapping_add(4)));
    let mediation = mediation.expect("a mediation transfer from a same-lag source executes");
    assert_eq!(mediation.identification.status, IdentificationStatus::PartiallyIdentified);
    assert_eq!(
        mediation.certificate.as_ref().expect("certificate").graph_class,
        antecedent::GraphClass::TemporalCpdag
    );
    assert!(mediation.mediation().is_some() || mediation.mediation_grid().is_some());
}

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

/// The Bayesian identified set contains the structural value: the same noisy law as the
/// Frequentist companion (`y_t = 1 + 2 t_{t-1} + 0.6 z_{t-1} + 0.3 e_t`), so at h = 1 the
/// level of `E[y | do(t@-1 := 1)]` is `1 + 2 + 0.6 mean(z)`. With a near-flat coefficient
/// prior each atom's posterior mean is its OLS g-computation, and the completion that
/// adjusts for `z` lands within a few posterior SDs of the truth, while the
/// `z`-as-mediator completion is biased up.
#[test]
fn temporal_class_bayesian_identified_set_contains_the_structural_level() {
    const N: usize = 300;
    let mut columns = vec![vec![0.0; N]; 4];
    let mut noise = common::calibration::gaussian(0x20_260A);
    for i in 0..N {
        let s = i as f64;
        columns[3][i] = (s * 0.29).sin();
        columns[2][i] = 0.4 * columns[3][i] + (s * 0.13).cos() + 0.3 * (s * 1.7).sin();
        columns[0][i] = 0.3 + 0.5 * columns[3][i] + 0.2 * columns[2][i] + 0.4 * (s * 2.3).cos();
        if i > 0 {
            columns[1][i] = 1.0 + 2.0 * columns[0][i - 1] + 0.6 * columns[2][i - 1] + 0.3 * noise();
        }
    }
    let mean_z = columns[2][..N - 1].iter().sum::<f64>() / (N - 1) as f64;
    let truth = 1.0 + 2.0 * 1.0 + 0.6 * mean_z;
    let series = |with_r: bool| {
        let names = ["t", "y", "z", "r"];
        let used = if with_r { 4 } else { 3 };
        TimeSeriesData::from_f64_columns(
            (0..used).map(|i| (names[i], columns[i].as_slice())).collect::<Vec<_>>(),
            1,
        )
        .unwrap()
    };
    let query = CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(1),
            interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
        })
        .with_temporal(
            TemporalResponseSpec::new(vec![1u32, 2], TemporalPolicy::pulse(-1), None).unwrap(),
        ),
    );
    let inference =
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400).prior_scale(1000.0));
    for (class, data) in [("cpdag", series(false)), ("pag", series(true))] {
        let builder = Study::series(data);
        let builder =
            if class == "cpdag" { builder.graph(cpdag()) } else { builder.graph(mixed_id_pag()) };
        let result = builder
            .query(query.clone())
            .inference(inference.clone())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(17))
            .unwrap();
        let envelope = result
            .structural_response
            .as_ref()
            .and_then(|s| s.identified_set.as_ref())
            .expect("identified set");
        // Cell 0 is horizon 1 (horizons 1 and 2 within the single dose).
        let (lower, upper) = (envelope.lower[0], envelope.upper[0]);
        assert!(
            lower - 0.2 <= truth && truth <= upper + 0.2,
            "{class}: identified set [{lower:.4}, {upper:.4}] misses the structural level {truth:.4}"
        );
        assert!(
            (lower - truth).abs() < 0.2,
            "{class}: the z-adjusting completion must estimate the level: {lower:.4} vs {truth:.4}"
        );
    }
}
