//! Native linear conditional-effect fit and its cohort-mean interval: closed-form
//! oracles, exact recovery on noiseless data, and the declared-export and shifted-cohort
//! refusals. No coverage is measured here; see `cohort_linear_effect_calibration.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::float_cmp,
    reason = "bounded indices and exact enumerated comparisons in a calibration fixture"
)]

use antecedent_core::ExecutionContext;
use antecedent_estimate::cohort_linear_effect::{
    NativeCohortFit, native_cohort_interval,
    native_cohort_interval_for,
};
use antecedent_io_core::cohort_decision::{
    CATE_FUNCTIONAL_ID, CohortBinding, CohortColumn,
    ContrastDeclaration,
};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;

fn wire(id: &str, role: &str, functional: &str, regime: &str) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: "unit".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn response() -> ScientificQuantityWire {
    wire("y", "outcome", CATE_FUNCTIONAL_ID, &ContrastDeclaration::regime_of("t", 1.0, 0.0))
}

fn native_of(x: &[f64], t: &[f64], y: &[f64]) -> NativeCohortFit {
    NativeCohortFit::fit(y, t, &[x], &response(), &[wire("x", "covariate", "mean", "observed")])
        .unwrap()
}

fn cohort_of(x: &[f64], population: &str) -> CohortBinding {
    CohortBinding::new(
        "cohort",
        population,
        (0..x.len()).map(|i| format!("r{i}")).collect(),
        vec!["x".into()],
        vec![CohortColumn::Numeric(x.to_vec())],
        CohortBinding::uniform_weights(x.len()).unwrap(),
    )
    .unwrap()
}

// -- exact multiprecision reference --------------------------------------------------------------
// `oracle_data/cohort_linear_effect_reference.py` refits each design by OLS with the HC3 sandwich
// in 50-digit arithmetic (on the uncentred basis), forms the cohort-mean contrast and its standard
// error, inverts the Student-t distribution function from the incomplete beta function, and
// freezes the binary64 roundings.

fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!("oracle_data/cohort_linear_effect_reference.json")).unwrap()
}

fn column(v: &serde_json::Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn rel_close(got: f64, want: f64, rel: f64, what: &str) {
    let tol = rel * want.abs().max(1e-300);
    assert!((got - want).abs() <= tol, "{what}: got {got} want {want} tol {tol}");
}

#[test]
fn the_cohort_mean_interval_equals_the_reference_point_standard_error_and_bands() {
    let fx = reference();
    let case = &fx["fits"][1];
    let (x, t, y) =
        (column(&case["features"][0]), column(&case["treatment"]), column(&case["outcome"]));
    let native = native_of(&x, &t, &y);
    let interval = &fx["interval"];
    let cohort = column(&interval["cohort"]);
    let (source, first) = native_cohort_interval_for(
        &native,
        &cohort_of(&cohort, "target"),
        "unit",
        0.95,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    rel_close(source.mean_contrast(), interval["point"].as_f64().unwrap(), 1e-9, "cohort point");
    rel_close(
        first.standard_error,
        interval["se"].as_f64().unwrap(),
        1e-8,
        "cohort standard error",
    );
    assert_eq!({ first.degrees_of_freedom }, interval["df"].as_u64().unwrap());
    for band in interval["levels"].as_array().unwrap() {
        let level = band["level"].as_f64().unwrap();
        let got = native_cohort_interval(&native, &source, level).unwrap();
        rel_close(got.critical_value, band["critical"].as_f64().unwrap(), 1e-9, "critical");
        rel_close(got.lower, band["lower"].as_f64().unwrap(), 1e-8, "lower");
        rel_close(got.upper, band["upper"].as_f64().unwrap(), 1e-8, "upper");
    }
}
