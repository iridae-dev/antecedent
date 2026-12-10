//! Public lifecycle evidence for the two supported explicit-DAG interference routes.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::RetainedOperation;
use antecedent::{
    BayesianConfig, EstimatorId, IdentifierId, InferenceMode, InterferenceSpec, RefuteSuite,
    StructureSource, Study,
};
use antecedent_core::{
    AssignmentDesign, CausalQuery, ExecutionContext, ExposureLevel, ExposureMapping,
    InterferenceFunctional, InterferenceQuery, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TableView, TabularData};
use antecedent_graph::Dag;
use antecedent_io::replay_analysis_result;

fn query() -> InterferenceQuery {
    InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 1.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    )
}

fn cluster_query() -> InterferenceQuery {
    InterferenceQuery::new(
        AssignmentDesign::ClusterRandomization {
            clusters: Arc::from([0, 0, 1, 1, 2, 2, 3, 3]),
            treated_clusters: 2,
        },
        ExposureMapping::NeighborFraction,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 0.0 },
            to: ExposureLevel { own: 1.0, neighbors: 1.0 },
        },
    )
}

#[test]
fn cluster_partial_interference_total_effect_passes_public_prepare_estimate_artifact_flow() {
    let data =
        TabularData::from_f64_columns([("y", &[4.0, 4.0, 6.0, 6.0, 1.0, 1.0, 3.0, 3.0][..])])
            .unwrap();
    let edges = (0..4)
        .flat_map(|cluster| {
            let first = cluster * 2;
            [
                NetworkEdge::new(
                    u64::try_from(first).expect("row id"),
                    u64::try_from(first + 1).expect("row id"),
                    1.0,
                ),
                NetworkEdge::new(
                    u64::try_from(first + 1).expect("row id"),
                    u64::try_from(first).expect("row id"),
                    1.0,
                ),
            ]
        })
        .collect::<Vec<_>>();
    let network = NetworkData::try_new(data.clone(), edges).unwrap();
    let study = Study::tabular(data.clone())
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(cluster_query()))
        .interference(InterferenceSpec {
            network,
            assignment: Arc::from([true, true, true, true, false, false, false, false]),
        })
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let ctx = ExecutionContext::for_tests(6194);
    let direct = study.run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let RetainedOperation::Interference(info) = prepared.retained_operation() else {
        panic!("prepared cluster interference operation")
    };
    assert_eq!(info.query, cluster_query());
    assert_eq!(info.estimator, EstimatorId::InterferenceClusterNeyman);
    let result = prepared.estimate(&data, &ctx).unwrap();
    assert!(
        (direct.estimate().as_effect().unwrap().ate - result.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    assert_eq!(direct.support_status(), result.support_status());
    assert_eq!(result.support_status(), None);
    assert!((result.estimate().as_effect().unwrap().ate - 3.0).abs() < 1e-12);
    assert!((result.estimate().as_effect().unwrap().se_analytic() - 2.0_f64.sqrt()).abs() < 1e-12);
    assert!(result.estimate().as_effect().unwrap().family.simultaneous_interval.is_none());
    antecedent_test_support::assert_bits_eq(
        result.interference().unwrap().minimum_exposure_probability,
        0.5,
    );
    let artifact =
        prepared.encode_contracted_result(&result, "cluster-total-effect", &ctx).unwrap();
    let consumed = replay_analysis_result(&artifact).unwrap();
    assert!(
        consumed
            .acceptance
            .unresolved
            .iter()
            .any(|item| item.as_ref() == "dependencies.checked_interference_operation")
    );
}

fn design_fixture() -> (TabularData, Vec<bool>, Vec<NetworkEdge>, serde_json::Value) {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/randomized_interference/expected.json"
    ))
    .unwrap();
    let outcomes = fixture["outcomes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect::<Vec<_>>();
    let assignment = fixture["assignment"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_bool().unwrap())
        .collect::<Vec<_>>();
    let edges = fixture["directed_edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|edge| {
            NetworkEdge::new(
                edge[0].as_u64().expect("edge endpoint"),
                edge[1].as_u64().expect("edge endpoint"),
                edge[2].as_f64().unwrap(),
            )
        })
        .collect();
    (
        TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap(),
        assignment,
        edges,
        fixture,
    )
}

fn bayesian_fixture() -> (TabularData, Vec<bool>, Vec<NetworkEdge>, serde_json::Value) {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/bayesian_interference/expected.json"
    ))
    .unwrap();
    let outcomes = fixture["outcomes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect::<Vec<_>>();
    let assignment = fixture["assignment"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_bool().unwrap())
        .collect::<Vec<_>>();
    let edges = fixture["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|edge| {
            NetworkEdge::new(
                edge[0].as_u64().expect("edge endpoint"),
                edge[1].as_u64().expect("edge endpoint"),
                1.0,
            )
        })
        .collect();
    (
        TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap(),
        assignment,
        edges,
        fixture,
    )
}

fn build(
    data: TabularData,
    assignment: Vec<bool>,
    edges: Vec<NetworkEdge>,
    bayesian: bool,
) -> Study {
    let network = NetworkData::try_new(data.clone(), edges).unwrap();
    let study = Study::tabular(data)
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query()))
        .interference(InterferenceSpec { network, assignment: Arc::from(assignment) })
        .refute(RefuteSuite::None);
    let study = if bayesian {
        study.inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(20_000)))
    } else {
        study
    };
    study.build().unwrap()
}

fn shifted_outcomes(data: &TabularData, delta: f64) -> TabularData {
    let outcome = data.float64_values(VariableId::from_raw(0)).unwrap();
    let shifted = outcome.iter().map(|value| value + delta).collect::<Vec<_>>();
    TabularData::from_f64_columns([("y", shifted.as_slice())]).unwrap()
}

fn wrong_unit_count() -> TabularData {
    TabularData::from_f64_columns([("y", &[1.0, 2.0, 3.0][..])]).unwrap()
}

#[test]
fn bernoulli_neighbor_count_design_route_is_sealed_refreshable_and_artifact_scoped() {
    let (data, assignment, edges, fixture) = design_fixture();
    let builder = build(data.clone(), assignment, edges, false);
    let context = ExecutionContext::for_tests(6192);
    let mut prepared = builder.prepare(&context).unwrap();
    drop(builder);

    let RetainedOperation::Interference(plan) = prepared.retained_operation() else {
        panic!("prepared design-based interference operation")
    };
    assert_eq!(prepared.structure_source(), StructureSource::Explicit);
    assert_eq!(plan.query, query());
    assert_eq!(plan.identifier, IdentifierId::InterferenceDesign);
    assert_eq!(plan.estimator, EstimatorId::InterferenceHtHajek);
    assert_eq!(plan.unit_count, 2);
    assert_eq!(plan.network_edge_count, 2);

    let result = prepared.estimate(&data, &context).unwrap();
    assert_eq!(result.support_status(), Some(antecedent::CellStatus::Supported));
    let estimated = result.interference().expect("design-based contrast");
    let truth = &fixture["expected"];
    let tolerance = fixture["tolerance"]["atol"].as_f64().unwrap();
    assert!(
        (estimated.contrast.horvitz_thompson
            - truth["horvitz_thompson_contrast"].as_f64().unwrap())
        .abs()
            <= tolerance
    );
    assert!(
        (estimated.contrast.hajek - truth["hajek_contrast"].as_f64().unwrap()).abs() <= tolerance
    );
    assert!(
        (estimated.contrast.conservative_variance
            - truth["conservative_variance"].as_f64().unwrap())
        .abs()
            <= tolerance
    );

    let artifact = prepared
        .encode_contracted_result(&result, "checked-interference-design", &context)
        .unwrap();
    let consumed = replay_analysis_result(&artifact).unwrap();
    assert!(consumed.acceptance.unresolved.iter().any(|dependency| {
        dependency.as_ref() == "dependencies.checked_interference_operation"
    }));
    assert!(!consumed.acceptance.accepts_as_replayed_program());

    let shifted = shifted_outcomes(&data, 0.5);
    let refreshed = rebind_estimate(&mut prepared, shifted, &context).unwrap();
    assert!(
        (refreshed.interference().unwrap().contrast.horvitz_thompson
            - estimated.contrast.horvitz_thompson)
            .abs()
            <= tolerance
    );
    let RetainedOperation::Interference(retained) = prepared.retained_operation() else {
        panic!("refreshed interference operation")
    };
    assert_eq!(retained.network_edge_count, 2);
    let refreshed_artifact = prepared
        .encode_contracted_result(&refreshed, "checked-interference-design-refresh", &context)
        .unwrap();
    assert!(
        replay_analysis_result(&refreshed_artifact)
            .unwrap()
            .acceptance
            .unresolved
            .iter()
            .any(|dependency| dependency.as_ref() == "dependencies.checked_interference_operation")
    );
    let refused = rebind_estimate(&mut prepared, wrong_unit_count(), &context).unwrap_err();
    assert_eq!(
        refused.detail(),
        Some(antecedent_core::reason_details::interference_design::ROW_COUNTS_MISMATCH),
        "{refused}"
    );
}

#[test]
fn a_replacement_for_other_units_of_the_same_count_is_refused_by_the_network_identity() {
    let (data, assignment, edges, _) = design_fixture();
    let units = antecedent_data::UnitKey::from_row_labels(["north", "south"]).unwrap();
    let keyed = data.clone().with_unit_key(units.clone()).unwrap();
    let builder = build(keyed.clone(), assignment, edges, false);
    let context = ExecutionContext::for_tests(6193);
    let mut prepared = builder.prepare(&context).unwrap();

    let same_units = shifted_outcomes(&data, 0.5).with_unit_key(units).unwrap();
    rebind_estimate(&mut prepared, same_units, &context).unwrap();

    let swapped = antecedent_data::UnitKey::from_row_labels(["south", "north"]).unwrap();
    let other_order = shifted_outcomes(&data, 0.5).with_unit_key(swapped).unwrap();
    let refused = rebind_estimate(&mut prepared, other_order, &context).unwrap_err();
    assert_eq!(
        refused.detail(),
        Some(antecedent_core::reason_details::interference_design::UNITS_CHANGED),
        "{refused}"
    );

    let renamed = antecedent_data::UnitKey::from_row_labels(["east", "west"]).unwrap();
    let other_units = shifted_outcomes(&data, 0.5).with_unit_key(renamed).unwrap();
    let refused = rebind_estimate(&mut prepared, other_units, &context).unwrap_err();
    assert_eq!(
        refused.detail(),
        Some(antecedent_core::reason_details::interference_design::UNITS_CHANGED),
        "{refused}"
    );

    rebind_estimate(&mut prepared, shifted_outcomes(&data, 1.0), &context)
        .expect("an unkeyed replacement inherits the declared units");
}

#[test]
fn conjugate_gaussian_interference_route_is_sealed_refreshable_and_artifact_scoped() {
    let (data, assignment, edges, fixture) = bayesian_fixture();
    let builder = build(data.clone(), assignment, edges, true);
    let context = ExecutionContext::for_tests(6193);
    let mut prepared = builder.prepare(&context).unwrap();
    drop(builder);

    let RetainedOperation::Interference(plan) = prepared.retained_operation() else {
        panic!("prepared Bayesian interference operation")
    };
    assert_eq!(prepared.structure_source(), StructureSource::Explicit);
    assert_eq!(plan.query, query());
    assert_eq!(plan.identifier, IdentifierId::InterferenceDesign);
    assert_eq!(plan.estimator, EstimatorId::InterferenceBayesianGaussian);
    assert_eq!(plan.unit_count, 4);
    assert_eq!(plan.network_edge_count, 4);

    let result = prepared.estimate(&data, &context).unwrap();
    assert_eq!(result.support_status(), Some(antecedent::CellStatus::Supported));
    assert_eq!(
        result.identification.status,
        antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions
    );
    let truth = fixture["expected_contrast"].as_f64().unwrap();
    let tolerance = fixture["tolerance"].as_f64().unwrap();
    assert!((result.estimate().as_effect().unwrap().ate - truth).abs() < tolerance);
    assert_eq!(result.posterior.as_ref().unwrap().draws.n_draws, 20_000);
    assert!(result.posterior.as_ref().unwrap().assumptions.entries.iter().any(|record| {
        matches!(&record.assumption, antecedent_core::Assumption::ParametricRestriction(item)
            if item.id.as_ref() == "interference.fixed_network_gaussian_potential_outcomes")
    }));

    let artifact = prepared
        .encode_contracted_result(&result, "checked-interference-bayesian", &context)
        .unwrap();
    let consumed = replay_analysis_result(&artifact).unwrap();
    assert!(consumed.acceptance.unresolved.iter().any(|dependency| {
        dependency.as_ref() == "dependencies.checked_interference_operation"
    }));
    assert!(!consumed.acceptance.accepts_as_replayed_program());

    let refreshed = rebind_estimate(&mut prepared, shifted_outcomes(&data, 0.5), &context).unwrap();
    assert!(
        (refreshed.estimate().as_effect().unwrap().ate
            - result.estimate().as_effect().unwrap().ate)
            .abs()
            < tolerance
    );
    let RetainedOperation::Interference(retained) = prepared.retained_operation() else {
        panic!("refreshed interference operation")
    };
    assert_eq!(retained.unit_count, 4);
    let refreshed_artifact = prepared
        .encode_contracted_result(&refreshed, "checked-interference-bayesian-refresh", &context)
        .unwrap();
    assert!(
        replay_analysis_result(&refreshed_artifact)
            .unwrap()
            .acceptance
            .unresolved
            .iter()
            .any(|dependency| dependency.as_ref() == "dependencies.checked_interference_operation")
    );
    let refused = rebind_estimate(&mut prepared, wrong_unit_count(), &context).unwrap_err();
    assert_eq!(
        refused.detail(),
        Some(antecedent_core::reason_details::interference_design::ROW_COUNTS_MISMATCH),
        "{refused}"
    );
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

#[test]
fn full_study_admits_initial_and_refutation_probability_work_as_one_procedure() {
    use antecedent::CausalError;
    use antecedent_stats::interference::ExposureProbabilityMethod;

    let outcomes = vec![1.0; 21];
    let data = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    let mut query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 0.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    );
    query.probability_draws = 100;
    let build_study = |assignment: Vec<bool>| {
        let network = NetworkData::try_new(data.clone(), []).unwrap();
        Study::tabular(data.clone())
            .graph(Dag::with_variables(1))
            .query(CausalQuery::Interference(query.clone()))
            .interference(InterferenceSpec { network, assignment: Arc::from(assignment) })
            .refute(RefuteSuite::Full)
            .rerandomization_replicates(2)
            .build()
            .unwrap()
    };
    let base = ExecutionContext::for_tests(7);
    // Every unit's exposure law is exact: no neighbours, one operation per unit and level. Two
    // levels for the initial estimate and two for the refutation's exact check, which re-draws
    // nothing; the Monte Carlo draws are not priced because they do not run.
    let aggregate = 21 * 4;
    let low = base.with_exposure_probability_work_limit(aggregate - 1);
    let exact = base.with_exposure_probability_work_limit(aggregate);
    let assignment = (0..21).map(|i| i % 2 == 0).collect();
    let study = build_study(assignment);
    let prepared = study.prepare(&base).unwrap();
    assert!(matches!(prepared.estimate(&data, &low), Err(CausalError::Resource { .. })));
    let result = prepared.estimate(&data, &exact).unwrap();
    let estimate = result.interference().unwrap();
    // The exposure law of every unit is exact, and its cost is what was admitted.
    assert_eq!(estimate.from_probability_method, ExposureProbabilityMethod::Exact);
    assert_eq!(estimate.to_probability_method, ExposureProbabilityMethod::Exact);
    // With exact probabilities the re-randomization mean is computed, not re-drawn.
    let unbiased = result
        .refutations
        .iter()
        .find(|r| r.refuter.as_ref() == "interference.randomization_unbiasedness")
        .unwrap();
    assert_eq!(unbiased.replicates, 1);
    assert!(unbiased.passed && unbiased.original_ate.abs() < 1e-12, "{unbiased:?}");

    // With no treated unit the point estimator cannot evaluate the active
    // exposure. A low ceiling must refuse first; the admitted run reaches
    // that distinct point-estimation error.
    let absent = build_study(vec![false; 21]);
    let absent = absent.prepare(&base).unwrap();
    assert!(matches!(absent.estimate(&data, &low), Err(CausalError::Resource { .. })));
    let point_error = absent.estimate(&data, &exact).unwrap_err();
    assert!(!matches!(point_error, CausalError::Resource { .. }), "{point_error}");
    // The stats backend carries its code and detail id only in its text.
    let lead = format!(
        "{}invalid_argument: {}: ",
        antecedent_core::reason_code::PREFIX,
        antecedent_core::reason_details::interference_exposure::EXPOSURE_ABSENT
    );
    assert!(point_error.to_string().contains(&lead), "{point_error}");

    // The re-randomization count is the check's own, and a mean test needs two.
    let network = NetworkData::try_new(data.clone(), []).unwrap();
    let refused = Study::tabular(data.clone())
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query.clone()))
        .interference(InterferenceSpec {
            network,
            assignment: Arc::from((0..21).map(|i| i % 2 == 0).collect::<Vec<_>>()),
        })
        .refute(RefuteSuite::Full)
        .rerandomization_replicates(1)
        .build()
        .unwrap_err();
    assert_eq!(refused.reason_code(), Some("invalid_argument"), "{refused}");
    assert_eq!(
        refused.detail(),
        Some(antecedent_core::reason_details::rerandomization::REPLICATES_BELOW_TWO),
        "{refused}"
    );
}
