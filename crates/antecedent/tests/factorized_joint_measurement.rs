//! Factorized joint-cell means against a counted table.
//!
//! Four cells occur 200, 100, 150 and 50 times, and the outcome equals the cell
//! index. With no covariate the chain-rule propensities are those frequencies,
//! and the cross-fitted cell means are the cell indices.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::{
    ConstituentRole, DerivedTreatmentDeclaration, InterventionMeaning, SourceColumn,
    TemporalPosition, Transformation, estimate_derived_joint_cells,
};
use antecedent_core::ExecutionContext;
use antecedent_data::TabularData;
use antecedent_estimate::{CellStatus, FactorizedJointConfig, RidgeTuning, orderings_for};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const COUNTS: [usize; 4] = [200, 100, 150, 50];

fn table() -> TabularData {
    let n: usize = COUNTS.iter().sum();
    let mut t0 = Vec::with_capacity(n);
    let mut t1 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for (cell, &count) in COUNTS.iter().enumerate() {
        for _ in 0..count {
            t0.push(f64::from(u8::try_from(cell & 1).unwrap()));
            t1.push(f64::from(u8::try_from(cell >> 1).unwrap()));
            y.push(cell as f64);
        }
    }
    let columns: Vec<(&str, &[f64])> = vec![("t0", &t0), ("t1", &t1), ("y", &y)];
    TabularData::from_f64_columns(columns).unwrap()
}

fn declaration() -> DerivedTreatmentDeclaration {
    DerivedTreatmentDeclaration {
        name: "t0_and_t1".into(),
        sources: vec![
            SourceColumn {
                name: "t0".into(),
                role: ConstituentRole::TreatmentConstruction,
                when: TemporalPosition::AtTreatment,
            },
            SourceColumn {
                name: "t1".into(),
                role: ConstituentRole::TreatmentConstruction,
                when: TemporalPosition::AtTreatment,
            },
        ],
        transformation: Transformation::JointCell,
        legal_values: vec![0.0, 1.0, 2.0, 3.0],
        intervention: InterventionMeaning::JointComponents,
        exclusions: Vec::new(),
    }
}

#[doc = "antecedent-measurement-group 2106 once"]
#[doc = "antecedent-measurement-assay capability:design_based.factorized_joint_cells estimate.factorized_joint_cells.point.1 cov.factorized_joint.not_applicable.frequentist.none.l95.joint_cells_match_the_counted_means.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_cells_match_the_counted_means() {
    let unit = "design_based.factorized_joint_cells";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "joint_cells_match_the_counted_means",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("estimate.factorized_joint_cells.point.1");
    let ctx = ExecutionContext::for_tests(3);
    let mut config = FactorizedJointConfig::new(RidgeTuning::default());
    config.seed = 7;
    let (_, fit) = estimate_derived_joint_cells(
        &table(),
        &declaration(),
        "y",
        &[],
        &orderings_for(2, &[0, 1], false).expect("ordering"),
        &config,
        &ctx,
    )
    .expect("fit");
    let mut values = Vec::new();
    let mut matched = fit.cells.len() == 4;
    for (cell, report) in fit.cells.iter().enumerate() {
        let CellStatus::Supported(estimate) = &report.status else {
            panic!("cell {cell} unsupported");
        };
        matched &= (estimate.estimate - cell as f64).abs() < 1e-6;
        values.push(estimate.estimate);
    }
    let n = COUNTS.iter().sum::<usize>();
    for (column_index, column) in fit.scores.columns.iter().enumerate() {
        let oracle = COUNTS[column.arm as usize] as f64 / n as f64;
        let block = &fit.scores.propensities[column_index * n..(column_index + 1) * n];
        let worst =
            block.iter().fold(0.0_f64, |worst, propensity| worst.max((propensity - oracle).abs()));
        matched &= worst < 1e-5;
        values.push(block[0]);
    }
    assert!(matched, "{values:?}");
    tally.bind_validation(
        &Construction {
            query: "FactorizedJoint".into(),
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
        },
        ScopeFacts {
            row_count: COUNTS.iter().sum::<usize>() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
