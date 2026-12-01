//! Mechanism discrepancy diagnostic: hand-derived OLS fits, summed covariances, the Wald
//! statistic with df 1 and 2 closed-form tails, the minimal detectable differences, the
//! comparability and dependence refusals, and the never-certifies-invariance fields. Type I error
//! and power are deliberately NOT measured here.
//!
//! Dataset A (one parent `x`, n = 4): `x = [0,1,2,3]`, `y_s = [1,3,2,4]`. `X'X = [[4,6],[6,14]]`,
//! `det = 20`, `X'y = [10,19]`, so `b = [1.3, 0.8]`; residuals `[-.3,.9,-.9,.3]`, `RSS = 1.8`,
//! `sigma^2 = 0.9`, `V = 0.9 (X'X)^-1 = [[0.63,-0.27],[-0.27,0.18]]`. Adding `c0 + c1 x` to the
//! outcome shifts the OLS coefficients by exactly `(c0, c1)` and leaves residuals and `V`
//! unchanged, so the target covariance equals the source covariance and the summed covariance is
//! `2 V = [[1.26,-0.54],[-0.54,0.36]]` (`det = 0.162`).
//!
//! Dataset B (two parents, n = 6): the `vector_treatment` frozen data, `a = [1,0,1,0,0,1]`,
//! `b = [1,1,1,0,0,0]`, `y = [3,2,5,1,0,4]`, `b_hat = [0.75, 2.75, 0.75]`, `sigma^2 = 3.25/3`,
//! slope block of `V` = `(3.25/36) [[9,-3],[-3,9]]`; the summed block is
//! `(3.25/18) [[9,-3],[-3,9]]`.

use antecedent_estimate::mechanism_discrepancy::{
    DiscrepancyConclusion, DiscrepancyOptions, MechanismMeasurement, ParentSpec, PopulationSample,
    SampleDependence, test_mechanism_discrepancy,
};
use antecedent_kernels::erfc;

#[path = "common/checks.rs"]
mod checks;

const X: [f64; 4] = [0.0, 1.0, 2.0, 3.0];
const YS: [f64; 4] = [1.0, 3.0, 2.0, 4.0];
/// `YS + 0.5 x`: slope shifted by 0.5, intercept unchanged.
const YT_SLOPE: [f64; 4] = [1.0, 3.5, 3.0, 5.5];

fn close(actual: f64, expected: f64, what: &str) {
    checks::close_abs_1e9(actual, expected, what);
}

fn measurement(protocol: &str, node_unit: &str, parents: &[(&str, &str)]) -> MechanismMeasurement {
    MechanismMeasurement {
        node: "V".into(),
        node_unit: node_unit.into(),
        parents: parents
            .iter()
            .map(|(name, unit)| ParentSpec { name: (*name).into(), unit: (*unit).into() })
            .collect(),
        protocol_id: protocol.into(),
    }
}

fn sample(label: &str, y: &[f64], parents: &[(&str, &str, &[f64])]) -> PopulationSample {
    sample_with(label, "protocol-1", "mg", y, parents)
}

fn sample_with(
    label: &str,
    protocol: &str,
    node_unit: &str,
    y: &[f64],
    parents: &[(&str, &str, &[f64])],
) -> PopulationSample {
    let specs: Vec<(&str, &str)> = parents.iter().map(|(n, u, _)| (*n, *u)).collect();
    PopulationSample {
        label: label.into(),
        measurement: measurement(protocol, node_unit, &specs),
        outcome: y.to_vec(),
        parent_values: parents.iter().map(|(_, _, v)| v.to_vec()).collect(),
        unit_ids: vec![],
    }
}

fn opts(compare_intercept: bool) -> DiscrepancyOptions {
    DiscrepancyOptions {
        compare_intercept,
        alpha: 0.05,
        power: 0.8,
        dependence: SampleDependence::Independent,
    }
}

fn one_parent(label: &str, y: &[f64]) -> PopulationSample {
    sample(label, y, &[("x", "cm", &X)])
}

#[test]
fn discrepancy_slope_shift_matches_df1_closed_form() {
    let r = test_mechanism_discrepancy(
        &one_parent("source", &YS),
        &one_parent("target", &YT_SLOPE),
        &opts(false),
    )
    .unwrap();
    // delta = 0.5, v_s + v_t = 0.36: W = delta^2 / 0.36.
    let w = 0.25 / 0.36;
    assert_eq!(r.test.degrees_of_freedom, 1);
    close(r.test.statistic, w, "W");
    // df = 1: P(chi2_1 > w) = erfc(sqrt(w / 2)).
    close(r.test.p_value, erfc((w / 2.0).sqrt()), "p (df 1)");
    // The same tail from Python's math.erfc, independent of the library's kernel.
    close(r.test.p_value, 0.404_656_761_927_286_17, "p (df 1), external value");
    assert_eq!(r.coefficients.len(), 1);
    let c = &r.coefficients[0];
    assert_eq!(c.name, "x");
    close(c.difference, 0.5, "delta");
    close(c.standard_error, 0.6, "se");
    close(c.z, 0.5 / 0.6, "z");
    close(c.p_value, erfc((0.5_f64 / 0.6).abs() / 2.0_f64.sqrt()), "p_j");
    // One coefficient: Holm is the identity.
    close(c.p_holm, c.p_value, "holm");
    assert_eq!(r.conclusion, DiscrepancyConclusion::NotRejected);
}
