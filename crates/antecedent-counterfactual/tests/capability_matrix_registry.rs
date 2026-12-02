//! The capability matrix in code is well formed: every row names its theorem, ids are unique,
//! and a refusal row carries a code and a remedy while an executed row carries neither.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_counterfactual::selective::rows;

#[test]
fn the_matrix_rows_are_well_formed() {
    let code = rows();
    assert!(!code.is_empty());
    let ids: BTreeSet<&str> = code.iter().map(|row| row.id).collect();
    assert_eq!(ids.len(), code.len(), "row ids are unique");
    for row in code {
        assert!(!row.theorem.is_empty(), "{}", row.id);
        assert_eq!(!row.remedy.is_empty(), row.refusal_code.is_some(), "{}", row.id);
    }
}
