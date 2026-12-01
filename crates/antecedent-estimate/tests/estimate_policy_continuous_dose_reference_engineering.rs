//! Engineering tests of the surface `estimate_policy_continuous_dose_reference.rs` covers. `estimate_policy_continuous_dose_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::continuous_dose::{
    DoseRows, DoseRules, DoseWindow, conditional_dose_response, fixed_dose_policy_value,
};

/// Six rows in two groups with a window that holds all three rows of each group.
fn two_group_rows() -> (Vec<String>, [f64; 6], [f64; 6], [f64; 6]) {
    (
        ["a", "a", "a", "b", "b", "b"].map(String::from).to_vec(),
        [0.0, 0.1, 0.2, 0.0, 0.1, 0.2],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [1.0; 6],
    )
}

#[test]
fn a_rule_that_misnames_a_group_or_a_window_with_too_little_support_is_refused() {
    let groups: Vec<String> = ["a", "a", "a", "b", "b", "b"].map(String::from).to_vec();
    let dose = [0.0, 0.1, 0.2, 0.0, 0.1, 0.2];
    let outcome = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let density = [1.0; 6];
    let rows = DoseRows { outcome: &outcome, dose: &dose, groups: &groups, density: &density };
    let window = DoseWindow { bandwidth: 0.5, min_local_support: 2, density_known: true };
    let full = [("a".to_owned(), 0.1), ("b".to_owned(), 0.1)];
    assert!(
        fixed_dose_policy_value(&rows, &DoseRules { policy: &full, reference: &full }, &window)
            .is_ok()
    );
    let missing = [("a".to_owned(), 0.1)];
    let duplicated = [("a".to_owned(), 0.1), ("a".to_owned(), 0.2), ("b".to_owned(), 0.1)];
    let unknown = [("a".to_owned(), 0.1), ("b".to_owned(), 0.1), ("c".to_owned(), 0.1)];
    let nonfinite = [("a".to_owned(), f64::NAN), ("b".to_owned(), 0.1)];
    for bad in [&missing[..], &duplicated[..], &unknown[..], &nonfinite[..]] {
        assert!(
            fixed_dose_policy_value(&rows, &DoseRules { policy: bad, reference: &full }, &window)
                .is_err()
        );
        assert!(
            fixed_dose_policy_value(&rows, &DoseRules { policy: &full, reference: bad }, &window)
                .is_err()
        );
    }
    // A target dose with fewer than two rows in the open window is a support failure, and a row
    // exactly on the window edge is outside it.
    let far = [("a".to_owned(), 5.0), ("b".to_owned(), 0.1)];
    assert!(
        fixed_dose_policy_value(&rows, &DoseRules { policy: &far, reference: &full }, &window)
            .is_err()
    );
    let edge = [("a".to_owned(), 0.6), ("b".to_owned(), 0.1)];
    assert!(
        fixed_dose_policy_value(&rows, &DoseRules { policy: &edge, reference: &full }, &window)
            .is_err()
    );
    assert!(conditional_dose_response(&outcome, &dose, &groups, &density, &[0.6], 0.5, 3).is_err());
}

#[test]
fn a_target_dose_with_too_little_local_support_is_refused_and_the_window_edge_is_outside() {
    let (groups, dose, outcome, density) = two_group_rows();
    let rows = DoseRows { outcome: &outcome, dose: &dose, groups: &groups, density: &density };
    let window = DoseWindow { bandwidth: 0.5, min_local_support: 2, density_known: true };
    let full = [("a".to_owned(), 0.1), ("b".to_owned(), 0.1)];
    // A target dose with fewer than two rows in the open window is a support failure, and a row
    // exactly on the window edge is outside it.
    let far = [("a".to_owned(), 5.0), ("b".to_owned(), 0.1)];
    assert!(
        fixed_dose_policy_value(&rows, &DoseRules { policy: &far, reference: &full }, &window)
            .is_err(),
        "a far target dose has no local support"
    );
    let edge = [("a".to_owned(), 0.6), ("b".to_owned(), 0.1)];
    assert!(
        fixed_dose_policy_value(&rows, &DoseRules { policy: &edge, reference: &full }, &window)
            .is_err(),
        "a row on the window edge is outside the open window"
    );
    assert!(conditional_dose_response(&outcome, &dose, &groups, &density, &[0.6], 0.5, 3).is_err());
}
