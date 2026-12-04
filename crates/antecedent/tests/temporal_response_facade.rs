//! End-to-end temporal-response facade conformance.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, CausalSchemaBuilder, ContinuousDomain, ExecutionContext, GridSpec, Intervention,
    InterventionSequence, Lag, MeasurementSpec, ResponseFunctional, ResponseIdentification,
    ResponseQuery, ResponseValue, RoleHint, SequencedIntervention, SmallRoleSet, SupportStatus,
    TemporalEffectQuery, TemporalPolicy, TemporalResponseSpec, Value, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{TemporalDag, ensure_lagged};

fn fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/temporal_dose_horizon/expected.json"
    ))
    .unwrap()
}

fn temporal_fixture_series() -> (TimeSeriesData, TemporalDag) {
    let fixture = fixture();
    let n = usize::try_from(fixture["generation"]["n"].as_u64().unwrap()).unwrap();
    let t: Vec<f64> = (0..n)
        .map(|i| match i % 4 {
            0 | 2 => 0.0,
            1 => 1.0,
            3 => -1.0,
            _ => unreachable!(),
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 2.0 * i.checked_sub(1).map_or(0.0, |j| t[j])
                + 3.0 * i.checked_sub(2).map_or(0.0, |j| t[j])
        })
        .collect();

    let mut builder = CausalSchemaBuilder::new();
    builder
        .add_variable(
            "t",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    builder
        .add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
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
    ];
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    let series = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();

    let mut graph = TemporalDag::empty();
    let t1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let t2 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(2)).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_directed(t2, y0).unwrap();
    (series, graph)
}

fn temporal_spec(fixture: &serde_json::Value) -> TemporalResponseSpec {
    let horizons: Vec<u32> = fixture["contract"]["horizons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| u32::try_from(value.as_u64().unwrap()).unwrap())
        .collect();
    let at = i32::try_from(fixture["contract"]["policy"]["at"].as_i64().unwrap()).unwrap();
    TemporalResponseSpec::new(horizons, TemporalPolicy::pulse(at), None).unwrap()
}

fn assert_surface(
    result: &antecedent::result::StudyResult,
    expected: &[f64],
    atol: f64,
    expected_provenance: &str,
) {
    let response = result.response().expect("temporal response payload");
    assert_eq!(response.provenance_id.as_ref(), expected_provenance);
    let ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) =
        &response.estimate
    else {
        panic!("expected point-identified temporal response surface");
    };
    assert_eq!(mean.len(), expected.len());
    for (index, (&actual, &truth)) in mean.iter().zip(expected).enumerate() {
        assert!(
            (actual - truth).abs() <= atol,
            "surface[{index}]={actual}, truth={truth}, atol={atol}"
        );
    }
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
}

/// Independent check previously cited by the claim of matrix
/// `ResponseCurve/TemporalDag/accepted/Frequentist/none`, matrix
/// `ResponseCurve/TemporalDag/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn temporal_dose_horizon_surface_matches_fixture_and_prepared_path() {
    let fixture = fixture();
    let (series, graph) = temporal_fixture_series();
    let doses: Vec<f64> = fixture["contract"]["dose_grid"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect();
    let expected: Vec<f64> = fixture["contract"]["surface"]["mean"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect();
    let atol = fixture["tolerance"]["atol"].as_f64().unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from(doses)),
        ),
    })
    .with_temporal(temporal_spec(&fixture));
    // The accepted-structure axis runs the same temporal backdoor and g-computation
    // path as the explicit TemporalDag; both must reproduce the fixture surface.
    for accepted in [false, true] {
        let builder = Study::series(series.clone());
        let builder = if accepted {
            builder.graph(antecedent::AcceptedGraph::temporal_dag(graph.clone()))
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
        let ctx = ExecutionContext::for_tests(21);

        let direct = study.run(&ctx).unwrap();
        let prepared = study.prepare(&ctx).unwrap();
        let click = prepared.estimate_series(&series, &ctx).unwrap();

        assert_surface(&direct, &expected, atol, "estimate.temporal_response.gcomp");
        assert_surface(&click, &expected, atol, "estimate.temporal_response.gcomp");
        let expected_grid: Vec<f64> = fixture["contract"]["surface"]["grid_pairs"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|pair| pair.as_array().unwrap().iter().map(|value| value.as_f64().unwrap()))
            .collect();
        let ResponseIdentification::PointIdentified(ResponseValue::Surface {
            grid, dimension, ..
        }) = &direct.response().unwrap().estimate
        else {
            unreachable!()
        };
        assert_eq!(*dimension, 2);
        assert_eq!(grid.as_ref(), expected_grid.as_slice());
        let support = &direct.response().unwrap().support;
        assert_eq!(support.status, SupportStatus::Supported);
        let expected_cells: Vec<SupportStatus> = fixture["contract"]["support"]["point_status"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| match value.as_str().unwrap() {
                "supported" => SupportStatus::Supported,
                "weak_overlap" => SupportStatus::WeakOverlap,
                "extrapolative" => SupportStatus::Extrapolative,
                "outside_empirical_support" => SupportStatus::OutsideEmpiricalSupport,
                other => panic!("unknown fixture support cell {other}"),
            })
            .collect();
        assert_eq!(
            support.point_status.as_ref().map(AsRef::as_ref),
            Some(expected_cells.as_slice())
        );
        assert!(
            direct.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
            "Study::run prepares the sealed temporal plan before execution"
        );
        assert!(
            click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
            "prepared estimate_series must reuse identification"
        );

        let surface = direct.response().unwrap();
        let ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) =
            &surface.estimate
        else {
            unreachable!()
        };
        let projection = mean[2] - mean[0];
        let expected_projection =
            fixture["contract"]["pulse_effect_projection"]["contrast"].as_f64().unwrap();
        assert!((projection - expected_projection).abs() <= atol);
    }
}

/// Independent check previously cited by the claim of matrix
/// `InterventionResponse/TemporalDag/accepted/Frequentist/none`, matrix
/// `InterventionResponse/TemporalDag/explicit/Frequentist/none`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn temporal_intervention_path_matches_fixture() {
    let fixture = fixture();
    let (series, graph) = temporal_fixture_series();
    let expected: Vec<f64> = fixture["contract"]["intervention_paths"]["set_1"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect();
    let atol = fixture["tolerance"]["atol"].as_f64().unwrap();
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
    })
    .with_temporal(temporal_spec(&fixture));
    // Explicit and accepted TemporalDag share the intervention g-computation path;
    // both the fresh run and the prepared click must reproduce the fixture path.
    for accepted in [false, true] {
        let builder = Study::series(series.clone());
        let builder = if accepted {
            builder.graph(antecedent::AcceptedGraph::temporal_dag(graph.clone()))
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
        let ctx = ExecutionContext::for_tests(22);
        let fresh = study.run(&ctx).unwrap();
        let click = study.prepare(&ctx).unwrap().estimate_series(&series, &ctx).unwrap();
        for result in [&fresh, &click] {
            assert_eq!(result.support_status().unwrap().as_str(), "supported");
            assert_surface(
                result,
                &expected,
                atol,
                "estimate.temporal_response.intervention_gcomp",
            );
        }
        assert!(click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    }
}

// ---- GAP3: fixture keys that exist but were never read ----

// ---- GAP2: multi-step Sequence is a sequential overlay, never last-step collapse ----

fn sequence_steps(variable: VariableId, values: &[f64]) -> Intervention {
    Intervention::Sequence(InterventionSequence::new(
        values
            .iter()
            .map(|&value| SequencedIntervention {
                intervention: Intervention::set(variable, Value::f64(value)),
                temporal: TemporalPolicy::pulse(0),
            })
            .collect::<Vec<_>>(),
    ))
}

/// Independent check previously cited by the claim of matrix
/// `InterventionResponse/TemporalDag/accepted/Bayesian/none`, matrix
/// `InterventionResponse/TemporalDag/explicit/Bayesian/none`, matrix
/// `ResponseCurve/TemporalDag/accepted/Bayesian/none`, matrix
/// `ResponseCurve/TemporalDag/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for bayesian temporal response and sustained window known truth"
)]
fn bayesian_temporal_response_and_sustained_window_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/response_surfaces/expected.json"
    ))
    .unwrap();
    let (series, graph) = temporal_fixture_series();
    let ctx = ExecutionContext::for_tests(31);
    for accepted in [false, true] {
        for intervention in [false, true] {
            let functional = if intervention {
                ResponseFunctional::InterventionResponse {
                    outcome: VariableId::from_raw(1),
                    interventions: Arc::from([Intervention::set(
                        VariableId::from_raw(0),
                        Value::f64(1.0),
                    )]),
                }
            } else {
                ResponseFunctional::MeanCurve {
                    outcome: VariableId::from_raw(1),
                    treatment: ContinuousDomain::new(
                        VariableId::from_raw(0),
                        GridSpec::Values(Arc::from([0.0, 1.0])),
                    ),
                }
            };
            let query = ResponseQuery::new(functional).with_temporal(temporal_spec(&fixture()));
            let builder = Study::series(series.clone());
            let builder = if accepted {
                builder.graph(antecedent::AcceptedGraph::temporal_dag(graph.clone()))
            } else {
                builder.graph(graph.clone())
            };
            let result = builder
                .query(query)
                .inference(antecedent::InferenceMode::Bayesian(
                    antecedent::BayesianConfig::conjugate().n_draws(4096),
                ))
                .refute(RefuteSuite::None)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate_series(&series, &ctx)
                .unwrap();
            let expected: Vec<_> = pin["temporal_mean"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            assert_surface(
                &result,
                if intervention { &expected[2..] } else { &expected },
                pin["temporal_tolerance"].as_f64().unwrap(),
                "estimate.response.temporal.bayesian",
            );
        }
        for bayesian in [false, true] {
            let query =
                TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                    .with_policy(TemporalPolicy::sustained(-2, -1));
            let builder = Study::series(series.clone());
            let builder = if accepted {
                builder.graph(antecedent::AcceptedGraph::temporal_dag(graph.clone()))
            } else {
                builder.graph(graph.clone())
            };
            let builder = if bayesian {
                builder.inference(antecedent::InferenceMode::Bayesian(
                    antecedent::BayesianConfig::conjugate().n_draws(2048),
                ))
            } else {
                builder
            };
            let result = builder
                .query(query)
                .refute(RefuteSuite::None)
                .bootstrap_replicates(20)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate_series(&series, &ctx)
                .unwrap();
            // The series is noiseless, so the Frequentist least-squares window effect is exact;
            // only the posterior mean takes the fixture's declared band.
            let window_tolerance =
                if bayesian { pin["window_tolerance"].as_f64().unwrap() } else { 1e-8 };
            assert!(
                (result.estimate().as_effect().unwrap().ate
                    - pin["window_effect"].as_f64().unwrap())
                .abs()
                    < window_tolerance
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            assert_eq!(result.posterior.is_some(), bayesian);
        }
        let seq_query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(1),
            interventions: Arc::from([sequence_steps(VariableId::from_raw(0), &[1.0, 1.0])]),
        })
        .with_temporal(temporal_spec(&fixture()));
        let builder = Study::series(series.clone());
        let builder = if accepted {
            builder.graph(antecedent::AcceptedGraph::temporal_dag(graph.clone()))
        } else {
            builder.graph(graph.clone())
        };
        let seq_result = builder
            .query(seq_query)
            .inference(antecedent::InferenceMode::Bayesian(
                antecedent::BayesianConfig::conjugate().n_draws(4096),
            ))
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap()
            .estimate_series(&series, &ctx)
            .unwrap();
        let two_step: Vec<f64> =
            fixture()["contract"]["intervention_paths"]["sequence_two_step_set_1"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap())
                .collect();
        assert_surface(
            &seq_result,
            &two_step,
            pin["temporal_tolerance"].as_f64().unwrap(),
            "estimate.temporal_response.intervention_gcomp",
        );
        assert!(
            seq_result.posterior.is_none(),
            "a scalar last-horizon posterior must not masquerade as the multi-horizon surface"
        );
        assert!(
            seq_result.diagnostics.iter().any(|d| {
                d.code.as_ref() == "estimate.temporal.sequence_posterior_not_attached"
            })
        );
        assert!(
            seq_result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "estimate.temporal.sequence_overlay")
        );
        assert_ne!(seq_result.estimand.method.as_ref(), "bayesian.gcomp");
    }
}

// The Sequence-overlay multi-horizon posterior-retention fix (every horizon's
// posterior notes now reach `posterior_note_diagnostics`, not just the last
// one's) is pinned by a lower-level unit test in
// `crates/antecedent/src/analysis/execute/temporal_path.rs`
// (`multi_horizon_posterior_notes_all_reach_result_diagnostics`): the Sequence
// overlay path currently always fits its per-horizon mechanisms with an iid
// likelihood (`SequentialEval::Level` in `temporal_sequential.rs`), so no
// tempering note is ever produced for this facade entry point today and a
// full end-to-end reproduction is not currently reachable through it.
