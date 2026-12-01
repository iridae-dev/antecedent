//! Engineering tests of the surface `staged_attribution_transport_interference.rs` covers. `staged_attribution_transport_interference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{
    BayesianConfig, CellStatus, InferenceMode, InterferenceSpec, RefuteSuite, Study,
    TransportTrialSpec,
};
use antecedent_core::{
    AssignmentDesign, CausalQuery, ExposureLevel, ExposureMapping, IdentificationStatus,
    InterferenceFunctional, InterferenceQuery, ResponseFunctional, ResponseQuery, TransportQuery,
    VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_graph::{Admg, Dag, DenseNodeId};

fn ctx() -> antecedent_core::ExecutionContext {
    antecedent_core::ExecutionContext::for_tests(13)
}

/// Prepare an interference study on two units with the conformance network.
fn two_unit_interference(y: &[f64]) -> (TabularData, antecedent::PreparedStudy) {
    let units = TabularData::from_f64_columns([("y", y)]).unwrap();
    let network = NetworkData::try_new(
        units.clone(),
        [NetworkEdge::new(0, 1, 1.0), NetworkEdge::new(1, 0, 1.0)],
    )
    .unwrap();
    let query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 1.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    );
    let study = Study::tabular(units.clone())
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query))
        .interference(InterferenceSpec { network, assignment: Arc::from([true, false]) })
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    (units, study.prepare(&ctx()).unwrap())
}

/// The fixed network and realized assignment freeze at prepare; the outcomes
/// are the data. An estimate or refresh click on new outcomes executes on
/// those outcomes, and the refreshed data snapshot names what it executed.
#[test]
fn interference_click_executes_on_the_clicked_outcomes() {
    let (_, prepared) = two_unit_interference(&[1.0, 4.0]);
    let (moved, fresh) = two_unit_interference(&[2.0, 4.0]);
    let expected = fresh.estimate_retained(&ctx()).unwrap();
    let expected = expected.interference().expect("interference estimate").contrast;
    // Unit 0 is exposed to (1, 0) and unit 1 to (0, 1), each with probability 1/4:
    // HT = 2/(2·0.25) − 4/(2·0.25) = −4.
    assert!((expected.horvitz_thompson + 4.0).abs() < 1e-12);

    let clicked = prepared.estimate(&moved, &ctx()).unwrap();
    assert_eq!(clicked.interference().expect("interference estimate").contrast, expected);

    let mut refreshed = prepared.clone();
    let result = rebind_estimate(&mut refreshed, moved, &ctx()).unwrap();
    assert_eq!(result.interference().expect("interference estimate").contrast, expected);
    let again = refreshed.estimate_retained(&ctx()).unwrap();
    assert_eq!(again.interference().expect("interference estimate").contrast, expected);
    assert_eq!(
        refreshed.contract().unwrap().identities.data_snapshot,
        fresh.contract().unwrap().identities.data_snapshot,
        "the refreshed snapshot names the refreshed outcomes under the frozen network"
    );
}

/// The calibration match key of the prepared execution (the one a Python
/// `analyze` result carries) is the key the coverage harness binds a
/// `Study::run` replicate to, so a record measured by the harness binds to the
/// study's claims.
#[test]
fn design_cells_bind_calibration_under_the_harness_key() {
    let (units, prepared) = two_unit_interference(&[1.0, 4.0]);
    let network = NetworkData::try_new(
        units.clone(),
        [NetworkEdge::new(0, 1, 1.0), NetworkEdge::new(1, 0, 1.0)],
    )
    .unwrap();
    let study = Study::tabular(units)
        .graph(Dag::with_variables(1))
        .query(prepared.query().clone())
        .interference(InterferenceSpec { network, assignment: Arc::from([true, false]) })
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let keys = |bases: Vec<antecedent_io::calibration::CalibrationBasisWire>| {
        bases.into_iter().map(|basis| basis.key).collect::<Vec<_>>()
    };
    let harness_result = study.run(&ctx()).unwrap();
    let executed_result = prepared.estimate_retained(&ctx()).unwrap();
    let one_shot_stamp = harness_result.executed_contract().expect("one-shot execution stamp");
    let prepared_stamp = executed_result.executed_contract().expect("prepared execution stamp");
    assert_eq!(one_shot_stamp, prepared_stamp);
    assert_eq!(one_shot_stamp.refute, RefuteSuite::None);
    let harness = keys(harness_result.calibration_bases(&study.inspect().unwrap()).unwrap());
    let executed = keys(executed_result.calibration_bases(&prepared.contract().unwrap()).unwrap());
    assert_eq!(executed, harness);
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    assert!(matches!(study.run(&cancelled), Err(antecedent::CausalError::Cancelled { .. })));
    let primary = &executed[0];
    assert_eq!(
        (
            primary.query.as_str(),
            primary.graph_class.as_str(),
            primary.structure.as_str(),
            primary.modality.as_str(),
            primary.inference.as_str(),
            primary.estimator.as_str(),
            primary.interval_method.as_str(),
            primary.dependence.as_str(),
            primary.identification.as_str(),
        ),
        (
            "InterferenceQuery",
            "Dag",
            "fixed",
            "tabular",
            "Frequentist",
            "interference.ht_hajek",
            "analytic_se",
            "iid",
            "point"
        )
    );
}

/// A construction refusal carries `reason=<code>: <message>`.
fn refused_with(error: &antecedent::CausalError) -> Option<String> {
    error.reason_code().map(str::to_string)
}

/// The supported interference cell runs Bernoulli and complete randomization under every
/// built-in exposure mapping; a cluster assignment outside its total-effect construction
/// (any mapping but `NeighborFraction`) is refused, not executed under the cell's support.
#[test]
fn interference_outside_the_supported_construction_is_refused() {
    let units = TabularData::from_f64_columns([("y", &[1.0, 4.0, 2.0, 3.0][..])]).unwrap();
    let network = NetworkData::try_new(units.clone(), []).unwrap();
    let contrast = InterferenceFunctional::ExposureContrast {
        outcome: VariableId::from_raw(0),
        from: ExposureLevel { own: 0.0, neighbors: 0.0 },
        to: ExposureLevel { own: 1.0, neighbors: 0.0 },
    };
    // Clusters {0, 2} and {1, 3}: the realized assignment is constant within each.
    let clusters = || AssignmentDesign::ClusterRandomization {
        clusters: Arc::from([0_u32, 1, 0, 1]),
        treated_clusters: 1,
    };
    for query in [
        InterferenceQuery::new(clusters(), ExposureMapping::NeighborCount, contrast.clone()),
        InterferenceQuery::new(clusters(), ExposureMapping::OwnTreatment, contrast),
    ] {
        let error = Study::tabular(units.clone())
            .graph(Dag::with_variables(1))
            .query(CausalQuery::Interference(query))
            .interference(InterferenceSpec {
                network: network.clone(),
                assignment: Arc::from([false, true, false, true]),
            })
            .refute(RefuteSuite::None)
            .build()
            .expect_err("an unsupported interference construction must refuse");
        assert_eq!(refused_with(&error).as_deref(), Some("construction_not_supported"), "{error}");
    }
}

/// The supported transport cell transports a mean `ResponseCurve`; a derivative
/// would be labelled with a binary IPW contrast it is not, so it is refused.
#[test]
fn transport_outside_the_supported_construction_is_refused() {
    let data = TabularData::from_f64_columns([
        ("a", &[1.0, 0.0, 0.0, 0.0][..]),
        ("y", &[3.0, 1.0, 0.0, 0.0][..]),
        ("trial", &[1.0, 1.0, 0.0, 0.0][..]),
        ("s", &[0.5, 0.5, 0.5, 0.5][..]),
        ("e", &[0.5, 0.5, 0.5, 0.5][..]),
    ])
    .unwrap();
    let mut admg = Admg::with_variables(5);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let response = ResponseQuery::new(ResponseFunctional::PointDerivative {
        outcome: VariableId::from_raw(1),
        treatment: VariableId::from_raw(0),
        at: 0.5,
        order: 1,
        scale: antecedent_core::DerivativeScale::Identity,
    });
    let error = Study::tabular(data)
        .graph(admg)
        .query(CausalQuery::Transport(TransportQuery::new(
            response,
            "trial",
            "target",
            [VariableId::from_raw(0)],
        )))
        .selection_targets(Arc::from([]))
        .transport_trial(TransportTrialSpec {
            trial: VariableId::from_raw(2),
            selection_probability: VariableId::from_raw(3),
            treatment_probability: VariableId::from_raw(4),
        })
        .refute(RefuteSuite::None)
        .build()
        .expect_err("a transported derivative is not the supported construction");
    assert_eq!(refused_with(&error).as_deref(), Some("construction_not_supported"), "{error}");
}

/// The exposure contrast is identified by the known assignment mechanism and the exposure
/// mapping, not by an edge of the structure: stated under an ADMG, a CPDAG, a PAG or an
/// accepted structure it is the same contrast with the same sampling interval and posterior,
/// and the cell executes unsupported (no evidence row names it).
#[test]
fn interference_is_stated_under_every_static_structure_class_with_the_design_identification() {
    use antecedent::AcceptedGraph;
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/randomized_interference/expected.json"
    ))
    .unwrap();
    let outcomes: Vec<f64> =
        pin["outcomes"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let assignment: Vec<bool> =
        pin["assignment"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let units = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    let query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 1.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    );
    let spec = || InterferenceSpec {
        network: NetworkData::try_new(
            units.clone(),
            [NetworkEdge::new(0, 1, 1.0), NetworkEdge::new(1, 0, 1.0)],
        )
        .unwrap(),
        assignment: Arc::from(assignment.clone()),
    };
    let graphs: Vec<(&str, AcceptedGraph)> = vec![
        ("Dag", AcceptedGraph::from(Dag::with_variables(1))),
        ("Admg", AcceptedGraph::from(Admg::with_variables(1))),
        ("Cpdag", AcceptedGraph::from(antecedent_graph::Cpdag::with_variables(1))),
        ("Pag", AcceptedGraph::from(antecedent_graph::Pag::with_variables(1))),
    ];
    let atol = pin["tolerance"]["atol"].as_f64().unwrap();
    let expected = &pin["expected"];
    for (class, graph) in graphs {
        // A supplied `Dag` is the explicit structure the evidence rows name; the other
        // classes (and an accepted `Dag`) execute unsupported.
        let builder = Study::tabular(units.clone());
        let builder = if class == "Dag" {
            builder.graph(Dag::with_variables(1))
        } else {
            builder.graph(graph)
        };
        let study = builder
            .query(CausalQuery::Interference(query.clone()))
            .interference(spec())
            .refute(RefuteSuite::None)
            .build()
            .unwrap_or_else(|e| panic!("{class}: {e}"));
        let result = study.run(&ctx()).unwrap_or_else(|e| panic!("{class}: {e}"));
        let estimated = result.interference().expect("interference estimate");
        assert!(
            (estimated.contrast.horvitz_thompson
                - expected["horvitz_thompson_contrast"].as_f64().unwrap())
            .abs()
                <= atol,
            "{class}"
        );
        assert!(
            (estimated.contrast.hajek - expected["hajek_contrast"].as_f64().unwrap()).abs() <= atol,
            "{class}"
        );
        assert_eq!(result.estimand.method.as_ref(), "interference.design", "{class}");
        assert_eq!(result.identification.status, IdentificationStatus::NonparametricallyIdentified);
        // Every structure class has a supported cell: the structure binds only the unit schema.
        assert_eq!(study.support_status(), Some(CellStatus::Supported), "{class}");
        assert_eq!(result.support_status(), Some(CellStatus::Supported), "{class}");
        // The prepared handle seals the checked operation against the structure.
        let prepared = study.prepare(&ctx()).unwrap_or_else(|e| panic!("{class}: {e}"));
        let again = prepared.estimate(&units, &ctx()).unwrap();
        assert!((again.effect() - result.effect()).abs() < 1e-12, "{class}");
    }
    // A structure whose width is not the unit table's is refused, whatever its class.
    let wide = Study::tabular(units.clone())
        .graph(AcceptedGraph::from(Admg::with_variables(3)))
        .query(CausalQuery::Interference(query))
        .interference(spec())
        .refute(RefuteSuite::None)
        .build();
    let refused = match wide {
        Err(_) => true,
        Ok(study) => study.prepare(&ctx()).is_err(),
    };
    assert!(refused, "a three-variable structure over a one-column unit table must refuse");
}

/// Cheap and full validation of an exposure contrast check the realized assignment against the
/// declared design, report the smallest exposure probability and (full) test that
/// re-randomized contrasts are unbiased around zero under the sharp null.
#[test]
fn interference_validation_checks_the_assignment_the_overlap_and_the_randomization() {
    let n = 60_usize;
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut uniform = move || {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let assignment: Vec<bool> = (0..n).map(|_| uniform() < 0.5).collect();
    let outcomes: Vec<f64> = (0..n).map(|unit| (unit % 7) as f64 + uniform()).collect();
    let units = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    let mut edges = Vec::new();
    for unit in 0..n as u64 {
        let next = (unit + 1) % n as u64;
        edges.push(NetworkEdge::new(unit, next, 1.0));
        edges.push(NetworkEdge::new(next, unit, 1.0));
    }
    let query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 1.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    );
    let treated = assignment.iter().filter(|&&z| z).count() as f64;
    let z = (treated - n as f64 * 0.5) / (n as f64 * 0.25).sqrt();
    for (suite, names) in [
        (RefuteSuite::None, vec![]),
        (
            RefuteSuite::Cheap,
            vec!["interference.assignment_calibration", "interference.exposure_overlap"],
        ),
        (
            RefuteSuite::Full,
            vec![
                "interference.assignment_calibration",
                "interference.exposure_overlap",
                "interference.randomization_unbiasedness",
            ],
        ),
    ] {
        for bayesian in [false, true] {
            if bayesian && suite == RefuteSuite::Full {
                // The model-based posterior has no design-based contrast to re-randomize.
            }
            let mut builder = Study::tabular(units.clone())
                .graph(Dag::with_variables(1))
                .query(CausalQuery::Interference(query.clone()))
                .interference(InterferenceSpec {
                    network: NetworkData::try_new(units.clone(), edges.clone()).unwrap(),
                    assignment: Arc::from(assignment.clone()),
                })
                .refute(suite);
            if bayesian {
                builder = builder
                    .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200)));
            }
            let result = builder.build().unwrap().run(&ctx()).unwrap();
            let got: Vec<&str> = result.refutations.iter().map(|r| r.refuter.as_ref()).collect();
            let expected: Vec<&str> = if bayesian {
                // Only the design checks apply to the model-based posterior.
                names
                    .iter()
                    .copied()
                    .filter(|n| *n == "interference.assignment_calibration")
                    .collect()
            } else {
                names.clone()
            };
            assert_eq!(got, expected, "bayesian={bayesian} {suite:?}");
            if let Some(calibration) = result.refutations.first() {
                assert!((calibration.original_ate - treated).abs() < 1e-12);
                assert!((calibration.refuted_ate - n as f64 * 0.5).abs() < 1e-12);
                assert_eq!(calibration.passed, z.abs() < 1.959_964, "z = {z}");
            }
            if !bayesian && suite != RefuteSuite::None {
                // P(own 0, one treated neighbour) = 1/4 and P(own 1, no treated neighbour) = 1/8.
                let overlap = &result.refutations[1];
                assert!((overlap.original_ate - 0.125).abs() < 0.02, "{}", overlap.original_ate);
            }
            if !bayesian && suite == RefuteSuite::Full {
                let test = &result.refutations[2];
                assert!(test.replicates >= 100, "{}", test.replicates);
                assert!(test.informative);
                assert!((0.0..=1.0).contains(&test.comparison));
            }
        }
    }
}

/// Bind `data` on a new branch, materialize and estimate it, then adopt the branch as the handle.
/// A failure leaves the handle unchanged, as the immutable lifecycle does.
fn rebind_estimate(
    prepared: &mut antecedent::PreparedStudy,
    data: antecedent_data::TabularData,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent::StudyResult, antecedent::CausalError> {
    let branch = prepared.rebind_data(data, ctx)?.materialize(ctx)?;
    let result = branch.estimate_retained(ctx)?;
    *prepared = branch;
    Ok(result)
}
