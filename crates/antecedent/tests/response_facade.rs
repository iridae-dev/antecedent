//! End-to-end continuous-response facade coverage.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "these tests call the direct discovery functions the compiled route is compared with"
)]

use std::sync::Arc;

use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention,
    ResponseFunctional, ResponseIdentification, ResponseQuery, ResponseUncertainty, ResponseValue,
    Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

/// Known-truth pin for `response.intervention_gcomp`: see
/// `assurance/verification/conformance/response/intervention_response/expected.json`. Same deterministic
/// generator as `intervention_response_runs_through_public_study_facade_with_its_own_strategy`
/// above (zero outcome noise), but checked against the fixture's analytically pinned
/// `true_response` rather than a hand-typed literal in the test body.
#[test]
fn intervention_response_conforms_to_known_truth_fixture() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/intervention_response/expected.json"
    ))
    .unwrap();
    let n = usize::try_from(fixture["generation"]["n"].as_u64().unwrap()).unwrap();
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> = (0..n).map(|i| z[i] + (i as f64 / 11.0).cos()).collect();
    let outcome: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i]).collect();
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let set_value = fixture["contract"]["intervention"]["value"].as_f64().unwrap();
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(
            VariableId::from_raw(0),
            Value::f64(set_value),
        )]),
    });

    // Exercise both the direct `Study::run` path and the prepared handle (which is
    // what the supported cell actually uses on the Python `PreparedAnalysis` surface),
    // on the explicit and the accepted structure axis, and pin every run against the
    // same fixture truth.
    let truth = fixture["contract"]["true_response"].as_f64().unwrap();
    let tolerance = fixture["tolerance"]["truth_absolute"].as_f64().unwrap();
    for accepted in [false, true] {
        let builder = Study::tabular(data.clone());
        let builder = if accepted {
            builder.graph(antecedent::AcceptedGraph::dag(graph.clone()))
        } else {
            builder.graph(graph.clone())
        };
        let study = builder
            .query(CausalQuery::Response(query.clone()))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        assert_eq!(
            study.structure_source().as_str(),
            if accepted { "accepted" } else { "explicit" }
        );
        let direct = study.run(&ExecutionContext::for_tests(52)).unwrap();
        let prepared = study.prepare(&ExecutionContext::for_tests(52)).unwrap();
        let via_prepared = prepared.estimate(&data, &ExecutionContext::for_tests(52)).unwrap();
        for (label, result) in [("direct", &direct), ("prepared", &via_prepared)] {
            assert_eq!(result.support_status().unwrap().as_str(), "supported");
            let response = result.response().unwrap();
            assert_eq!(response.provenance_id.as_ref(), "estimate.response.intervention_gcomp");
            let ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) =
                response.estimate
            else {
                panic!("{label}: expected scalar intervention response");
            };
            assert!(
                (value - truth).abs() <= tolerance,
                "{label} accepted={accepted}: value={value} truth={truth} tolerance={tolerance}"
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
        }
    }
}

/// Independent check previously cited by the claim of matrix
/// `InterventionResponse/Dag/accepted/Bayesian/none`, matrix
/// `InterventionResponse/Dag/explicit/Bayesian/none`, matrix
/// `ResponseCurve/Dag/accepted/Bayesian/none`, matrix
/// `ResponseCurve/Dag/accepted/Frequentist/none`, matrix
/// `ResponseCurve/Dag/explicit/Bayesian/none`, matrix
/// `ResponseCurve/Dag/explicit/Frequentist/none`; kept a scientific row after the per-unit citation
/// fields were removed.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for two point curve contrast conforms to average effect under shared linear contract"
)]
fn two_point_curve_contrast_conforms_to_average_effect_under_shared_linear_contract() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/two_point_curve_average_effect/expected.json"
    ))
    .unwrap();
    let n = usize::try_from(fixture["generation"]["n"].as_u64().unwrap()).unwrap();
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> =
        (0..n).map(|i| 0.6 * z[i] + (i as f64 / 11.0).cos() + (i % 7) as f64 * 0.03).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i] + (i as f64 / 13.0).sin() * 0.02)
        .collect();
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let control = fixture["contract"]["control_level"].as_f64().unwrap();
    let active = fixture["contract"]["active_level"].as_f64().unwrap();
    let curve_query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![control, active].into()),
        ),
    });

    let bayes_pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/response_surfaces/expected.json"
    ))
    .unwrap();
    for accepted in [false, true] {
        for intervention in [false, true] {
            let query = if intervention {
                ResponseQuery::new(ResponseFunctional::InterventionResponse {
                    outcome: VariableId::from_raw(1),
                    interventions: Arc::from([Intervention::set(
                        VariableId::from_raw(0),
                        Value::f64(active),
                    )]),
                })
            } else {
                curve_query.clone()
            };
            let builder = Study::tabular(data.clone());
            let builder = if accepted {
                builder.graph(antecedent::AcceptedGraph::dag(graph.clone()))
            } else {
                builder.graph(graph.clone())
            };
            let study = builder
                .query(query)
                .inference(antecedent::InferenceMode::Bayesian(
                    antecedent::BayesianConfig::conjugate().n_draws(4096),
                ))
                .refute(RefuteSuite::None)
                .build()
                .unwrap();
            let result = study
                .prepare(&ExecutionContext::for_tests(51))
                .unwrap()
                .estimate(&data, &ExecutionContext::for_tests(51))
                .unwrap();
            let response = result.response().cloned().unwrap();
            assert_eq!(response.provenance_id.as_ref(), "estimate.response.bayesian");
            let values = match response.estimate {
                ResponseIdentification::PointIdentified(ResponseValue::Surface {
                    mean, ..
                }) => mean.to_vec(),
                ResponseIdentification::PointIdentified(ResponseValue::Scalar(mean)) => vec![mean],
                _ => panic!("response shape"),
            };
            let truth = if intervention { vec![2.0] } else { vec![0.0, 2.0] };
            for (value, truth) in values.iter().zip(truth) {
                assert!((value - truth).abs() < bayes_pin["static_tolerance"].as_f64().unwrap());
            }
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            assert!(!matches!(response.uncertainty, ResponseUncertainty::None));
        }
    }
    let average = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(AverageEffectQuery::with_levels(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            control,
            active,
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(51))
        .unwrap();
    let average_effect = average.effect();
    let contrast_tolerance = fixture["tolerance"]["contrast_absolute"].as_f64().unwrap();
    let truth_tolerance = fixture["tolerance"]["truth_absolute"].as_f64().unwrap();
    let truth = fixture["contract"]["true_contrast"].as_f64().unwrap();
    assert!((average_effect - truth).abs() <= truth_tolerance);
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = average.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
    // Frequentist curve on the explicit and the accepted structure axis, through the
    // prepared handle: both must reproduce the shared linear contract.
    for accepted in [false, true] {
        let builder = Study::tabular(data.clone());
        let builder = if accepted {
            builder.graph(antecedent::AcceptedGraph::dag(graph.clone()))
        } else {
            builder.graph(graph.clone())
        };
        let study = builder
            .query(CausalQuery::Response(curve_query.clone()))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        assert_eq!(
            study.structure_source().as_str(),
            if accepted { "accepted" } else { "explicit" }
        );
        let ctx = ExecutionContext::for_tests(51);
        let fresh = study.clone().run(&ctx).unwrap();
        let click = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
        for curve in [&fresh, &click] {
            assert_eq!(curve.support_status().unwrap().as_str(), "supported");
            let ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) =
                &curve.response().unwrap().estimate
            else {
                panic!("expected a point-identified two-point response");
            };
            let curve_contrast = mean[1] - mean[0];
            assert!(
                (curve_contrast - average_effect).abs() <= contrast_tolerance,
                "accepted={accepted}: curve contrast {curve_contrast} and AverageEffect {average_effect} exceed the documented tolerance {contrast_tolerance}"
            );
            assert!(
                (curve_contrast - truth).abs() <= truth_tolerance,
                "accepted={accepted}: curve contrast {curve_contrast} vs truth {truth}"
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = curve.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
        }
    }
}

/// Frozen continuous-treatment law of `known_truth_mixtures.static_response`:
/// every treatment level carries four rows `Z = slope·T ± offset`,
/// `Y = 1 + 2T + 1.5Z ± noise`, so within-level deviations cancel exactly and
/// both atoms' regressions are exact.
fn known_truth_response_data(pin: &serde_json::Value) -> TabularData {
    let levels = usize::try_from(pin["treatment_levels"].as_u64().unwrap()).unwrap();
    let span = pin["treatment_span"].as_f64().unwrap();
    let slope = pin["z_slope"].as_f64().unwrap();
    let offset = pin["z_offset"].as_f64().unwrap();
    let noise = pin["outcome_noise"].as_f64().unwrap();
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..levels {
        let tv = -span + 2.0 * span * k as f64 / (levels - 1) as f64;
        for (z_sign, e_sign) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let zv = slope * tv + z_sign * offset;
            t.push(tv);
            z.push(zv);
            y.push(1.0 + 2.0 * tv + 1.5 * zv + e_sign * noise);
        }
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

fn known_truth_mixture_posterior(weights: &[f64]) -> antecedent_discovery::GraphPosterior {
    use antecedent_discovery::adjacency_mask::set_edge;
    let direct = set_edge(0, 3, 0, 1, true);
    let adjusted = set_edge(set_edge(set_edge(0, 3, 0, 1, true), 3, 2, 0, true), 3, 2, 1, true);
    let unidentified = set_edge(0, 3, 1, 0, true);
    antecedent_discovery::GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        vec![direct, adjusted, unidentified],
        vec![0.0; 9],
        vec![0.0; 9],
        antecedent_discovery::SamplingSummary {
            ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("known_truth_mixtures"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn response_values(value: &ResponseValue) -> Vec<f64> {
    match value {
        ResponseValue::Scalar(v) => vec![*v],
        ResponseValue::Surface { mean, .. } => mean.to_vec(),
        other => panic!("expected a scalar or surface response, got {other:?}"),
    }
}

/// D-2: numeric known-truth pin of the static graph-posterior response atoms and
/// identified set for `InterventionResponse` and `ResponseCurve`, Frequentist and
/// Bayesian. The two identified atoms name different estimands, so no mean and no
/// aggregate interval is published; these cells carry numeric pins, not coverage.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for graph posterior response known truth conditional on identified"
)]
fn graph_posterior_response_known_truth_conditional_on_identified() {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap();
    let pin = &expected["static_response"];
    let floats = |key: &str| -> Vec<f64> {
        pin[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let weights = floats("posterior_weights");
    let grid = floats("treatment_grid");
    let atom_curves =
        [floats("identified_atom_curve_direct"), floats("identified_atom_curve_adjusted")];
    let expected_curve = floats("expected_conditional_on_identified_curve");
    let identified_mass = weights[0] + weights[1];
    for (g, value) in expected_curve.iter().enumerate() {
        let recomputed =
            (weights[0] * atom_curves[0][g] + weights[1] * atom_curves[1][g]) / identified_mass;
        assert!((recomputed - value).abs() < 1e-12, "fixture arithmetic at grid point {g}");
    }
    let data = known_truth_response_data(pin);
    let t = VariableId::from_raw(0);
    let y = VariableId::from_raw(1);
    let curve = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: y,
        treatment: ContinuousDomain::new(t, GridSpec::Values(grid.clone().into())),
    });
    let active = pin["intervention_level"].as_f64().unwrap();
    let level_index = grid.iter().position(|&v| (v - active).abs() < 1e-12).unwrap();
    let level = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: y,
        interventions: Arc::from([Intervention::set(t, Value::f64(active))]),
    });
    let draws = usize::try_from(pin["bayesian_n_draws"].as_u64().unwrap()).unwrap();
    for (mode, inference, tolerance) in [
        (
            "frequentist",
            InferenceMode::Frequentist,
            pin["frequentist_abs_tolerance"].as_f64().unwrap(),
        ),
        (
            "bayesian",
            InferenceMode::Bayesian(
                BayesianConfig::conjugate()
                    .n_draws(draws)
                    .prior_scale(pin["bayesian_prior_scale"].as_f64().unwrap()),
            ),
            pin["bayesian_abs_tolerance"].as_f64().unwrap(),
        ),
    ] {
        for (label, query, expected_values) in [
            ("ResponseCurve", curve.clone(), expected_curve.clone()),
            ("InterventionResponse", level.clone(), vec![expected_curve[level_index]]),
        ] {
            let result = Study::tabular(data.clone())
                .graph_posterior(known_truth_mixture_posterior(&weights))
                .query(CausalQuery::Response(query))
                .inference(inference.clone())
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ExecutionContext::for_tests(pin["seed"].as_u64().unwrap()))
                .unwrap();
            let structural = result.structural_response.as_ref().expect("structural response");
            assert!(
                (structural.unidentified_mass
                    - pin["expected_unidentified_mass"].as_f64().unwrap())
                .abs()
                    < 1e-12,
                "{mode} {label}: unidentified mass must stay out of the mean"
            );
            // The direct and the Z-adjusted atom name different estimands, so no mean is
            // formed: the atoms keep their own values and the identified set is their range.
            assert!(
                structural.conditional_on_identified.is_none(),
                "{mode} {label}: a mean across different estimands is withheld"
            );
            let atom_values: Vec<Vec<f64>> = structural
                .atoms
                .iter()
                .filter_map(|atom| atom.value.as_ref().map(response_values))
                .collect();
            assert_eq!(atom_values.len(), 2, "{mode} {label}: two identified atoms");
            for (atom, pinned) in atom_values.iter().zip(&atom_curves) {
                let pinned: Vec<f64> = if label == "ResponseCurve" {
                    pinned.clone()
                } else {
                    vec![pinned[level_index]]
                };
                for (a, b) in atom.iter().zip(&pinned) {
                    assert!((a - b).abs() < tolerance, "{mode} {label} atom value {a} vs {b}");
                }
            }
            let set = structural.identified_set.as_ref().expect("identified set");
            assert_eq!(set.lower.len(), expected_values.len(), "{mode} {label}");
            let range = |g: usize| {
                let (a, b) = if label == "ResponseCurve" {
                    (atom_curves[0][g], atom_curves[1][g])
                } else {
                    (atom_curves[0][level_index], atom_curves[1][level_index])
                };
                (a.min(b), a.max(b))
            };
            for g in 0..expected_values.len() {
                let (lo, hi) = range(g);
                assert!(
                    (set.lower[g] - lo).abs() < tolerance && (set.upper[g] - hi).abs() < tolerance,
                    "{mode} {label} identified_set[{g}]=[{}, {}], pinned [{lo}, {hi}]",
                    set.lower[g],
                    set.upper[g]
                );
            }
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            assert!(
                matches!(result.response().unwrap().uncertainty, ResponseUncertainty::None),
                "{mode} {label}: no aggregate uncertainty without an aggregate"
            );
            assert!(
                result.diagnostics.iter().any(|diagnostic| diagnostic.code.as_ref()
                    == "estimate.response.graph_posterior.no_uncertainty_method"),
                "{mode} {label}: the withheld aggregate is disclosed"
            );
        }
    }
    // Frequentist InterventionResponse cheap/full: plugin-level refuters run on each
    // atom's own level, retained per atom.
    for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
        let result = Study::tabular(data.clone())
            .graph_posterior(known_truth_mixture_posterior(&weights))
            .query(CausalQuery::Response(level.clone()))
            .inference(InferenceMode::Frequentist)
            .refute(suite)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(pin["seed"].as_u64().unwrap()))
            .unwrap();
        assert!(!result.refutations.is_empty(), "{suite:?} must run plugin-level refuters");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "refute.response.graph_posterior.per_atom")
        );
    }
}

/// `y = 3 + 2a - 1.5b + 0.5z + 0.1 cos(0.31 i)` with `a`, `b` balanced on `{-1, 0, 1}`.
fn joint_additive_rows() -> TabularData {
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

fn joint_two_world_target() -> antecedent_core::ScientificTarget {
    use antecedent_core::{
        AssumptionSet, Conditioning, GraphFamily, InferenceSelection, InterventionContrast,
        InterventionWorld, ModelAssumptions, ObservationUnit, OutcomeQuantity, QuantityUnits,
        ScientificTarget, ScientificWorldId, TargetForm, TargetPopulation, TimeFrame, WorldAction,
        WorldBinding, WorldCollection,
    };
    let v = VariableId::from_raw;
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

/// The fitted mean is additive, so the contrast of (a, b) = (1, 1) against (0, 0) is
/// 2 - 1.5 = 0.5 whatever covariates it conditions on; the bounded cosine term leaves the
/// least-squares slopes within 0.03 of the generating ones. The contrast's variance is the
/// difference of the two world means under their shared covariance.
#[test]
fn joint_world_contrast_of_an_additive_law_is_the_planted_slope_difference() {
    antecedent::evidence_unit!("capability", "static_response.joint_linear_response_worlds");
    let ctx = ExecutionContext::for_tests(19);
    let data = joint_additive_rows();
    let graph = Dag::from_named_edges(
        antecedent_data::TableView::schema(&data),
        &[("a", "y"), ("b", "y"), ("z", "y")],
    )
    .expect("graph");
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(2),
        interventions: Arc::from([
            Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
            Intervention::set(VariableId::from_raw(1), Value::f64(1.0)),
        ]),
    });
    let prepared = Study::tabular(data)
        .graph(graph)
        .query(query)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let result = prepared
        .compile_joint_response(&joint_two_world_target(), &ctx)
        .unwrap()
        .execute(&ctx)
        .unwrap();
    let evaluation = result.evaluation();
    let contrast = evaluation.contrast.expect("a contrast");
    let covariance = &evaluation.covariance;
    let shared = covariance.get(0, 0) + covariance.get(1, 1) - 2.0 * covariance.get(0, 1);
    assert!((contrast.value - 0.5).abs() < 0.03, "{}", contrast.value);
    assert!(contrast.se > 0.0);
    assert!((contrast.se.powi(2) - shared).abs() < 1e-12, "{} vs {shared}", contrast.se);
}
