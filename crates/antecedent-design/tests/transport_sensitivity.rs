//! Assumption ranges for a violated transport premise.
//!
//! Hand-derived oracles: a point value `v` with an additive shift bound `b` on a grid of
//! three points `{0, b/2, b}` has range `[v - s, v + s]` at shift `s`; a proportional
//! shift has `[v - s |v|, v + s |v|]`. The decision against a reference `r` is
//! classified by the existing sensitivity surface:
//!
//! * `v = 3`, `r = 0`, `b = 2`: the range `[3 - s, 3 + s]` stays above 0 for `s <= 2`,
//!   so acting on the transported quantity is the invariant action;
//! * `v = 1`, `r = 0`, `b = 2`: at `s = 1` the lower end equals `r` (a tie in one
//!   scenario, a lead in the other) and at `s = 2` the lower end is below it, so the
//!   best action depends on where in the range the quantity lies at shifts 1 and 2.

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_design::transport_sensitivity::{
    TransportPremise, TransportRoute, TransportSensitivitySpec, ViolationFamily,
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
fn proportional_range_scales_with_the_magnitude_of_a_negative_point_value() {
    let range = transport_assumption_range(&spec(
        TransportRoute::MeasurementTransport,
        -4.0,
        ViolationFamily::ProportionalShift { bound: 0.5 },
    ))
    .unwrap();
    assert_eq!(range.grid(), &[0.0, 0.25, 0.5]);
    assert_eq!(range.lower(), &[-4.0, -5.0, -6.0]);
    assert_eq!(range.upper(), &[-4.0, -3.0, -2.0]);
    assert_eq!(range.coordinate().units, "fraction");
    assert_eq!(range.premise(), TransportPremise::MeasurementInvariance);
}

#[test]
fn reference_is_reached_at_the_closed_form_shift_or_not_at_all() {
    let additive = transport_assumption_range(&spec(
        TransportRoute::MechanismTransport,
        3.0,
        ViolationFamily::AdditiveShift { bound: 2.0 },
    ))
    .unwrap();
    assert_eq!(additive.reference_reached_at(1.5), Some(1.5));
    assert_eq!(additive.reference_reached_at(5.0), Some(2.0));
    assert_eq!(additive.reference_reached_at(0.0), None);
    let proportional = transport_assumption_range(&spec(
        TransportRoute::MechanismTransport,
        4.0,
        ViolationFamily::ProportionalShift { bound: 0.5 },
    ))
    .unwrap();
    assert_eq!(proportional.reference_reached_at(3.0), Some(0.25));
    assert_eq!(proportional.reference_reached_at(1.0), None);
}

