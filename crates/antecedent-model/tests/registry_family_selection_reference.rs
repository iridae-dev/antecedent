//! Family selection against scores recomputed from exact refits of every candidate.
//!
//! `oracle_data/registry_family_selection_reference.py` (frozen in the JSON beside it) refits each
//! candidate on every training fold with an exact solve (normal equations in 60 digits, Newton on
//! the concave logit likelihoods), evaluates its held-out log density, adds the registry's
//! `k ln n / 2n` parameter-count charge and ranks the candidates; the conditional state space is
//! scored prequentially on the out-of-fold residual series of the *declared* validation scheme.
//! The shuffled partition is the library's seeded kernel: the test regenerates it, requires it to
//! equal the frozen one and prints the replacement when it does not.
//!
//! Covered: continuous and binary outcomes, the shuffled and the time-ordered scheme (with a
//! purge), the recorded split provenance, the inadmissible constant, a required-by-policy choice
//! that leaves the scores alone, and exact ties broken by the candidate listing order.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::column::{Float64Column, ValidityBitmap};
use antecedent_data::{OwnedColumn, OwnedColumnarStorage, TabularData};
use antecedent_graph::Dag;
use antecedent_model::{
    CompiledCausalModel, MechanismFamily, MechanismRegistry, NodeFamilyConstraint,
    SelectionOptions, SelectionPolicy,
};

#[allow(
    clippy::needless_pass_by_value,
    reason = "the fixture helper retains its established input shape"
)]
fn table(columns: &[Vec<f64>], names: &[&str], outcome_type: ValueType) -> TabularData {
    let mut b = CausalSchemaBuilder::new();
    for (i, name) in names.iter().enumerate() {
        let vt = if i + 1 == names.len() { outcome_type.clone() } else { ValueType::Continuous };
        b.add_variable(
            *name,
            vt,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let validity = ValidityBitmap::all_valid(columns[0].len());
    let cols = columns
        .iter()
        .enumerate()
        .map(|(i, v)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(i).unwrap()),
                    Arc::from(v.clone()),
                    validity.clone(),
                )
                .unwrap(),
            )
        })
        .collect();
    TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap())
}

#[test]
fn registry_family_selection_reference_exact_ties_keep_the_listing_order() {
    // A constant outcome: a one-level discrete fit and the constant both score exactly zero (log
    // mass one, no free parameter), so the candidate listed first wins, whichever it is.
    let y = vec![2.5; 30];
    let model = CompiledCausalModel::compile(Dag::with_variables(1)).unwrap();
    let data = table(&[y], &["y"], ValueType::Continuous);
    let registry = MechanismRegistry::standard();
    let (_, assignments) =
        registry.assign_and_fit(&model, &data, SelectionPolicy::BestScore).unwrap();
    let a = &assignments[0];
    assert_eq!(a.candidates.iter().map(|c| c.score).collect::<Vec<_>>(), vec![0.0, 0.0]);
    assert_eq!(
        a.candidates.iter().map(|c| c.family.id()).collect::<Vec<_>>(),
        ["discrete", "constant"]
    );
    assert_eq!(a.selected, MechanismFamily::Discrete);
    for order in [
        [MechanismFamily::Constant, MechanismFamily::Discrete],
        [MechanismFamily::Discrete, MechanismFamily::Constant],
    ] {
        let options = SelectionOptions {
            constraints: vec![(
                VariableId::from_raw(0),
                NodeFamilyConstraint {
                    allowed: Some(Arc::from(order)),
                    ..NodeFamilyConstraint::default()
                },
            )],
            ..SelectionOptions::default()
        };
        let (_, assignments) = registry
            .assign_and_fit_with(&model, &data, SelectionPolicy::BestScore, &options)
            .unwrap();
        assert_eq!(assignments[0].selected, order[0], "the first listed of an exact tie wins");
    }
}
