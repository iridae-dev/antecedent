//! Fixed mechanism selection.
//!
//! A constant column of 2.5 has log mass one and no free parameter under both
//! the discrete family and the constant family, so both scores are zero. The
//! registry lists discrete first, and an exact tie keeps that listing order.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent::gcm::MechanismFamily;
use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_graph::Dag;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;
const ROWS: usize = 30;

fn constant_column() -> TabularData {
    let mut builder = CausalSchemaBuilder::new();
    builder
        .add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    let validity = ValidityBitmap::all_valid(ROWS);
    let column = OwnedColumn::Float64(
        Float64Column::new(VariableId::from_raw(0), Arc::from(vec![2.5; ROWS]), validity).unwrap(),
    );
    TabularData::new(
        OwnedColumnarStorage::try_new(builder.build().unwrap(), vec![column], None, None).unwrap(),
    )
}

#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
#[doc = "antecedent-measurement-group 2024 once"]
#[doc = "antecedent-measurement-assay capability:structural.gcm_mechanism_selection gcm.model.mechanism_selection.selection_record cov.mechanism_selection.not_applicable.frequentist.none.l95.constant_tie_matches_the_fixture.v2_validation_not_applicable.exact_tie"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn constant_tie_matches_the_fixture() {
    let test = "constant_tie_matches_the_fixture";
    let unit = "structural.gcm_mechanism_selection";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "constant_column", interval: "none" },
        LEVEL,
    )
    .labelled("exact_tie")
    .measures("capability", unit)
    .for_product("gcm.model.mechanism_selection.selection_record");
    let construction = Construction {
        query: "MechanismSelection".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: u64::try_from(ROWS).unwrap(),
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let data = constant_column();
    for returned in map_replicates(1, |_| -> Vec<f64> {
        let ctx = ExecutionContext::for_tests(1);
        let fitted =
            Study::compile_gcm_mechanism_selection(Dag::with_variables(1), &data, None, &ctx)
                .unwrap()
                .fit(&ctx)
                .unwrap();
        let assignment = &fitted.assignments[0];
        let flag =
            |family: MechanismFamily, want: MechanismFamily| if family == want { 1.0 } else { 0.0 };
        vec![
            flag(assignment.selected, MechanismFamily::Discrete),
            assignment.candidates[0].score,
            assignment.candidates[1].score,
            flag(assignment.candidates[0].family, MechanismFamily::Discrete),
            flag(assignment.candidates[1].family, MechanismFamily::Constant),
        ]
    }) {
        let expected = [1.0, 0.0, 0.0, 1.0, 1.0];
        let matched = returned.len() == expected.len()
            && returned.iter().zip(expected).all(|(got, want)| got == &want);
        assert!(matched, "exact tie: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("the_first_listed_family_of_the_zero_score_tie");
}
