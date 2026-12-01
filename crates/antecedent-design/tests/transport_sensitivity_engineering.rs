//! Engineering tests of the surface `transport_sensitivity.rs` covers. `transport_sensitivity.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_design::sensitivity_decision::{NoRobustReason, SensitivityOutcome};
use antecedent_design::transport_sensitivity::{
    REFERENCE_ACTION_ID, TRANSPORTED_ACTION_ID, TransportPremise, TransportRoute,
    TransportSensitivityRefusal, TransportSensitivitySpec, ViolationFamily,
    transport_assumption_range,
};

fn quantity(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: population.into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn spec(route: TransportRoute, value: f64, family: ViolationFamily) -> TransportSensitivitySpec {
    TransportSensitivitySpec {
        route,
        quantity: quantity("effect", "target"),
        point_value: value,
        family,
        grid_points: 3,
        source_population: "source".into(),
        target_population: "target".into(),
        query_binding: "derivation:1".into(),
        provider_snapshot: "snapshot:1".into(),
        causal_contract_id: "contract:1".into(),
    }
}

#[test]
fn additive_range_is_the_closed_form_band_and_labelled_an_assumption_range() {
    let range = transport_assumption_range(&spec(
        TransportRoute::CohortDecision,
        3.0,
        ViolationFamily::AdditiveShift { bound: 2.0 },
    ))
    .unwrap();
    assert_eq!(range.grid(), &[0.0, 1.0, 2.0]);
    assert_eq!(range.lower(), &[3.0, 2.0, 1.0]);
    assert_eq!(range.upper(), &[3.0, 4.0, 5.0]);
    assert_eq!(range.range_at_bound(), (1.0, 5.0));
    assert_eq!(range.premise(), TransportPremise::SelectionDiagramInvariance);
    assert_eq!(range.coordinate().units, "mmHg");
    let statement = range.statement();
    assert!(statement.contains("not a probability"));
    assert!(statement.contains("not a confidence or credible interval"));
}

#[test]
fn artifact_keeps_the_acting_decision_when_the_range_never_reaches_the_reference() {
    let range = transport_assumption_range(&spec(
        TransportRoute::PolicyTransport,
        3.0,
        ViolationFamily::AdditiveShift { bound: 2.0 },
    ))
    .unwrap();
    let artifact = range.to_artifact(&quantity("status_quo", "target"), 0.0).unwrap();
    assert_eq!(
        artifact.outcome(),
        Some(&SensitivityOutcome::InvariantAction { action: TRANSPORTED_ACTION_ID.into() })
    );
    assert_eq!(artifact.grid(), &[0.0, 1.0, 2.0]);
    assert!((artifact.coordinate().maximum - 2.0).abs() < 1e-12);
}

#[test]
fn artifact_reports_no_robust_action_where_the_range_straddles_the_reference() {
    let range = transport_assumption_range(&spec(
        TransportRoute::TemporalPolicyTransport,
        1.0,
        ViolationFamily::AdditiveShift { bound: 2.0 },
    ))
    .unwrap();
    let artifact = range.to_artifact(&quantity("status_quo", "target"), 0.0).unwrap();
    match artifact.outcome() {
        Some(SensitivityOutcome::NoRobustAction {
            reason: NoRobustReason::MixedWithinRange { coordinates },
            ..
        }) => assert_eq!(coordinates, &vec![1.0, 2.0]),
        other => panic!("unexpected outcome {other:?}"),
    }
    assert_ne!(TRANSPORTED_ACTION_ID, REFERENCE_ACTION_ID);
}

#[test]
fn identity_changes_with_value_bound_route_and_target_at_unchanged_shape() {
    let base =
        || spec(TransportRoute::CohortDecision, 3.0, ViolationFamily::AdditiveShift { bound: 2.0 });
    let id = transport_assumption_range(&base()).unwrap().identity();
    assert_eq!(id, transport_assumption_range(&base()).unwrap().identity());
    let mut value = base();
    value.point_value = 3.5;
    let mut bound = base();
    bound.family = ViolationFamily::AdditiveShift { bound: 2.5 };
    let mut route = base();
    route.route = TransportRoute::SynthesisTransport;
    let mut snapshot = base();
    snapshot.provider_snapshot = "snapshot:2".into();
    for changed in [value, bound, route, snapshot] {
        assert_ne!(transport_assumption_range(&changed).unwrap().identity(), id);
    }
}

#[test]
fn every_scalar_route_states_a_range_and_the_structural_route_refuses_with_a_remedy() {
    for route in TransportRoute::ALL {
        let result = transport_assumption_range(&spec(
            route,
            2.0,
            ViolationFamily::AdditiveShift { bound: 1.0 },
        ));
        if route == TransportRoute::DiscoveredStructure {
            let refusal = result.unwrap_err();
            assert_eq!(refusal, TransportSensitivityRefusal::NoScalarFamily { route });
            assert_eq!(refusal.reason_code(), antecedent_core::reason_code!("route_not_supported"));
            assert_eq!(
                refusal.detail(),
                antecedent_core::reason_details::transport_sensitivity::NO_SCALAR_FAMILY
            );
            assert!(refusal.remedy().contains("transported effect"));
        } else {
            let range = result.unwrap();
            assert_eq!(range.route(), route);
            assert_eq!(range.range_at_bound(), (1.0, 3.0));
        }
    }
}

#[test]
fn malformed_requests_are_refused_with_typed_details() {
    let base =
        || spec(TransportRoute::CohortDecision, 3.0, ViolationFamily::AdditiveShift { bound: 2.0 });
    let refused = |s: TransportSensitivitySpec| transport_assumption_range(&s).unwrap_err();

    let mut s = base();
    s.point_value = f64::NAN;
    assert_eq!(refused(s), TransportSensitivityRefusal::NonFinitePoint);

    for bound in [0.0, -1.0, f64::INFINITY] {
        let mut s = base();
        s.family = ViolationFamily::AdditiveShift { bound };
        assert_eq!(refused(s), TransportSensitivityRefusal::InvalidBound);
    }
    for points in [0, 1, 1_000_000] {
        let mut s = base();
        s.grid_points = points;
        assert_eq!(refused(s), TransportSensitivityRefusal::InvalidGrid { points });
    }
    let mut s = base();
    s.point_value = 0.0;
    s.family = ViolationFamily::ProportionalShift { bound: 0.1 };
    assert_eq!(refused(s), TransportSensitivityRefusal::ProportionalAtZero);

    let mut s = base();
    s.target_population = "source".into();
    s.quantity = quantity("effect", "source");
    assert_eq!(refused(s), TransportSensitivityRefusal::NotTransported);

    let mut s = base();
    s.quantity = quantity("effect", "elsewhere");
    let refusal = refused(s);
    assert_eq!(refusal.reason_code(), antecedent_core::reason_code!("quantity_semantics_mismatch"));
    assert_eq!(
        refusal.detail(),
        antecedent_core::reason_details::transport_sensitivity::QUANTITY_NOT_IN_TARGET
    );

    let mut s = base();
    s.query_binding = "  ".into();
    assert_eq!(refused(s), TransportSensitivityRefusal::BlankIdentity("query_binding"));
}

#[test]
fn artifact_refuses_a_reference_in_another_population_and_a_non_finite_reference() {
    let range = transport_assumption_range(&spec(
        TransportRoute::CohortDecision,
        3.0,
        ViolationFamily::AdditiveShift { bound: 2.0 },
    ))
    .unwrap();
    let refusal = range.to_artifact(&quantity("status_quo", "elsewhere"), 0.0).unwrap_err();
    assert!(matches!(refusal, TransportSensitivityRefusal::Surface { .. }));
    assert_eq!(
        refusal.detail(),
        antecedent_core::reason_details::transport_sensitivity::SURFACE_REFUSED
    );
    assert_eq!(
        range.to_artifact(&quantity("status_quo", "target"), f64::NAN).unwrap_err(),
        TransportSensitivityRefusal::NonFinitePoint
    );
    // the reference may not reuse the transported quantity's id
    assert_eq!(
        range.to_artifact(&quantity("effect", "target"), 0.0).err().unwrap().to_string(),
        "transport_sensitivity.surface_refused: sensitivity_decision_composition.invalid_surface: two surface quantities share a variable id"
    );
}
