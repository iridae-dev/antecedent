//! Engineering tests of the surface `policy_value_reference.rs` covers. `policy_value_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::policy_value::{
    evaluate_uplift_bins, uplift_by_score_bin,
};
use serde_json::Value;

fn cases(kind: &str) -> Vec<Value> {
    serde_json::from_str::<Value>(include_str!("oracle_data/policy_value_reference.json")).unwrap()
        ["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == kind)
        .cloned()
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn bools(v: &Value) -> Vec<bool> {
    v.as_array().unwrap().iter().map(|x| x.as_bool().unwrap()).collect()
}

fn idx(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| usize::try_from(x.as_u64().unwrap()).unwrap()).collect()
}

fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-10 * want.abs().max(1.0), "{what}: got {got} want {want}");
}

#[test]
fn uplift_bins_match_the_exact_scores_and_a_singleton_bin_is_handled_as_documented() {
    for case in cases("uplift") {
        let (y, t, e) = (floats(&case["y"]), bools(&case["t"]), floats(&case["e"]));
        let bins = idx(&case["bins"]);
        let want = case["bins_expected"].as_array().unwrap();
        let point = uplift_by_score_bin(&y, &t, &bins, &e, 3).unwrap();
        let interval_form = evaluate_uplift_bins(&y, &t, &e, &bins, 3).unwrap();
        for (b, w) in want.iter().enumerate() {
            close(point[b].effect, w["effect"].as_f64().unwrap(), "uplift effect");
            close(point[b].standard_error, w["se"].as_f64().unwrap(), "uplift se");
            close(interval_form[b].effect, w["effect"].as_f64().unwrap(), "uplift effect");
            close(interval_form[b].standard_error, w["se"].as_f64().unwrap(), "uplift se");
            assert!(interval_form[b].interval_95.is_none());
        }
    }
    for case in cases("uplift_singleton") {
        let (y, t, e) = (floats(&case["y"]), bools(&case["t"]), floats(&case["e"]));
        let bins = idx(&case["bins"]);
        let point = uplift_by_score_bin(&y, &t, &bins, &e, 2).unwrap();
        close(point[0].effect, case["first_effect"].as_f64().unwrap(), "first bin");
        close(point[0].standard_error, case["first_se"].as_f64().unwrap(), "first se");
        close(point[1].effect, case["second_effect"].as_f64().unwrap(), "singleton effect");
        assert!(
            point[1].standard_error.is_nan(),
            "a singleton bin has no residual degrees of freedom, so its error is undefined"
        );
        assert!(evaluate_uplift_bins(&y, &t, &e, &bins, 2).is_err());
    }
}

