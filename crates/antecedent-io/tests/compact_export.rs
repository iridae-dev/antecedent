//! Compact runtime export: hand-computed point/SE values, support and mask
//! refusals, tamper and reseal refusals, bounded decode and canonical identity.

use antecedent_io::compact_export::{
    CompactExport, ExportInput, ExportQuery, ExportSpec, InputSupport, TermSpec,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;

fn quantity(id: &str, role: &str, units: &str) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: units.into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn dose_input() -> ExportInput {
    ExportInput {
        quantity: quantity("x", "treatment", "mg"),
        support: InputSupport::Range { lo: 0.0, hi: 10.0 },
    }
}

fn linear(q: &str) -> TermSpec {
    TermSpec::Linear { quantity: q.into() }
}

/// y = 1 + 2 x - 0.5 x^2 on x in [0, 10].
fn quadratic_spec() -> ExportSpec {
    ExportSpec {
        response: quantity("y", "outcome", "mmHg"),
        inputs: vec![dose_input()],
        terms: vec![
            TermSpec::Intercept,
            linear("x"),
            TermSpec::Power { quantity: "x".into(), degree: 2 },
        ],
        coefficients: vec![1.0, 2.0, -0.5],
        covariance: vec![0.04, 0.0, -0.002, 0.0, 0.01, 0.0, -0.002, 0.0, 0.0004],
        mask: vec![],
    }
}

fn approx(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

fn x_query(x: f64) -> ExportQuery {
    ExportQuery::new().with_number("x", x)
}

#[test]
fn compact_quadratic_point_and_se_match_hand_values() {
    let export = CompactExport::build(quadratic_spec()).unwrap();
    // x = 2: phi = (1, 2, 4); b'phi = 1 + 4 - 2 = 3.
    // phi'V phi = 0.04 + 0.01*4 + 0.0004*16 + 2*(-0.002)*4 = 0.0704 = 0.0064 * 11.
    let at_two = export.evaluate(&x_query(2.0)).unwrap();
    approx(at_two.point, 3.0);
    approx(at_two.model_based_se, 0.08 * 11f64.sqrt());
    // x = 0: phi = (1, 0, 0); point 1, se sqrt(0.04) = 0.2.
    let at_zero = export.evaluate(&x_query(0.0)).unwrap();
    approx(at_zero.point, 1.0);
    approx(at_zero.model_based_se, 0.2);
    // x = 10 (closed support bound): phi = (1, 10, 100); point 1 + 20 - 50 = -29;
    // phi'V phi = 0.04 + 1 + 4 - 0.4 = 4.64, sqrt = 2.154065922853802.
    let at_ten = export.evaluate(&x_query(10.0)).unwrap();
    approx(at_ten.point, -29.0);
    assert!((at_ten.model_based_se - 2.154_065_922_853_802).abs() < 1e-9);
}

// Exact rational reference: `oracle_data/compact_export_reference.py` evaluates f(x) = b'phi(x)
// and se = sqrt(phi'V phi) in exact arithmetic (the root at 50 digits) for a quartic power basis
// and for a quadratic with one-hot levels, both with dense positive-semidefinite covariances.

