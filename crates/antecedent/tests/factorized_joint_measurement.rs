//! Factorized joint-cell means against a counted table.
//!
//! Four cells occur 200, 100, 150 and 50 times, and the outcome equals the cell
//! index. With no covariate the chain-rule propensities are those frequencies,
//! and the cross-fitted cell means are the cell indices.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::{
    ConstituentRole, DerivedTreatmentDeclaration, InterventionMeaning, SourceColumn,
    TemporalPosition, Transformation, estimate_derived_joint_cells,
};
use antecedent_core::ExecutionContext;
use antecedent_data::TabularData;
use antecedent_estimate::{CellStatus, FactorizedJointConfig, RidgeTuning, orderings_for};

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_seed,
    map_replicates, n_sim, stream_seed, uniform,
};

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

// ---------------------------------------------------------------------------------------------
// Repeated sampling: point accuracy of the cell means under random draws.
//
// Design: `z ~ Bernoulli(1/2)`; given `z`, the joint cell (`t0 = cell & 1`, `t1 = cell >> 1`)
// is drawn from `LAW[z]`; `Y = 0.4 cell + 1{cell = 3} + 0.5 z + 0.3 N(0, 1)`, adjusted for `z`.
// The exact value of cell `c` is `E[Y^{do(c)}] = 0.4 c + 1{c = 3} + 0.5 E[z] = 0.4 c + 1{c = 3}
// + 0.25`. For the cross-fitted augmented estimator with correct nuisances the large-sample
// variance of `sqrt(n) (estimate - truth)` is the efficient value
// `V_c = E_z[ 0.3^2 / e_c(z) ] + Var_z( m_c(z) )`, where `e_c(z) = LAW[z][c]` is the cell's
// probability given `z` and `m_c(z) = const + 0.5 z` so `Var_z(m_c) = 0.25 * 0.25`:
//   cell 0: e = (0.4, 0.1):  0.5 (0.225 + 0.9)    + 0.0625 = 0.625
//   cell 1: e = (0.2, 0.3):  0.5 (0.45 + 0.3)     + 0.0625 = 0.4375
//   cell 2: e = (0.2, 0.2):  0.5 (0.45 + 0.45)    + 0.0625 = 0.5125
//   cell 3: e = (0.2, 0.4):  0.5 (0.45 + 0.225)   + 0.0625 = 0.4
// A replicate succeeds when every cell mean is within three design standard errors
// `sqrt(V_c / n)` of its exact value, the rule whose pass probability for a correct
// estimator is about 0.997 per cell against the 0.95 the record gates.
// ---------------------------------------------------------------------------------------------

const LAW: [[f64; 4]; 2] = [[0.4, 0.2, 0.2, 0.2], [0.1, 0.3, 0.2, 0.4]];
const CELL_VARIANCE: [f64; 4] = [0.625, 0.4375, 0.5125, 0.4];
const SAMPLED_ROWS: usize = 4000;
const SAMPLED_DGP: &str = "binary_confounder_four_joint_cells_linear_outcome_gaussian_noise";

fn cell_truth(cell: usize) -> f64 {
    0.4 * cell as f64 + f64::from(u8::from(cell == 3)) + 0.25
}

fn sampled_table(n: usize, seed: u64) -> TabularData {
    let mut next = uniform(seed, 0xF1C7);
    let mut noise = gaussian(stream_seed(seed, 0xE15E));
    let (mut z, mut t0, mut t1, mut y) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let confounder = usize::from(next() < 0.5);
        let draw = next();
        let mut cumulative = 0.0;
        let mut cell = 3;
        for (candidate, probability) in LAW[confounder].iter().enumerate() {
            cumulative += probability;
            if draw < cumulative {
                cell = candidate;
                break;
            }
        }
        z.push(confounder as f64);
        t0.push((cell & 1) as f64);
        t1.push((cell >> 1) as f64);
        y.push(
            0.4 * cell as f64
                + f64::from(u8::from(cell == 3))
                + 0.5 * confounder as f64
                + 0.3 * noise(),
        );
    }
    let columns: Vec<(&str, &[f64])> = vec![("t0", &t0), ("t1", &t1), ("y", &y), ("z", &z)];
    TabularData::from_f64_columns(columns).unwrap()
}

fn joint_point_construction() -> Construction {
    Construction {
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
        unit: Some("capability\tdesign_based.factorized_joint_cells".into()),
    }
}

fn measure_sampled_cells(test: &'static str, learner: Option<antecedent_estimate::LearnerSpec>) {
    let n = grid_n(SAMPLED_ROWS);
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: SAMPLED_DGP, interval: "none" }, LEVEL)
            .labelled("closed_form")
            .measures("capability", "design_based.factorized_joint_cells")
            .for_product("estimate.factorized_joint_cells.point.1");
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0xF1C7_0000, rep));
        let ctx = ExecutionContext::for_tests(seed);
        let mut config = FactorizedJointConfig::new(RidgeTuning::default());
        config.seed = 7;
        config.learner = learner;
        let (_, fit) = estimate_derived_joint_cells(
            &sampled_table(n, seed),
            &declaration(),
            "y",
            &["z".to_owned()],
            &orderings_for(2, &[0, 1], false).ok()?,
            &config,
            &ctx,
        )
        .ok()?;
        let mut estimates = Vec::with_capacity(4);
        for report in &fit.cells {
            let CellStatus::Supported(estimate) = &report.status else { return None };
            estimates.push(estimate.estimate);
        }
        Some(estimates)
    });
    for run in runs {
        let Some(estimates) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &joint_point_construction(),
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        let success = estimates.len() == 4
            && estimates.iter().enumerate().all(|(cell, estimate)| {
                (estimate - cell_truth(cell)).abs() <= 3.0 * (CELL_VARIANCE[cell] / n as f64).sqrt()
            });
        tally.record_performance(&estimates, success);
    }
    tally.assert_performance("cell_means_within_three_design_standard_errors");
}

#[doc = "antecedent-measurement-group 2583 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.factorized_joint_cells estimate.factorized_joint_cells.point.1 cov.factorized_joint.not_applicable.frequentist.none.l95.joint_cell_means_recover_the_known_values_under_random_draws.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_cell_means_recover_the_known_values_under_random_draws() {
    measure_sampled_cells("joint_cell_means_recover_the_known_values_under_random_draws", None);
}

/// The same design with the declared random-forest nuisance, whose engineering test claimed only
/// a loose band; here it is held to the same three-design-standard-error rule.
#[cfg(feature = "ml-forest")]
#[doc = "antecedent-measurement-group 2584 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.factorized_joint_cells estimate.factorized_joint_cells.point.1 cov.factorized_joint.not_applicable.frequentist.none.l95.joint_cell_means_recover_the_known_values_with_a_forest_learner.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_cell_means_recover_the_known_values_with_a_forest_learner() {
    let learner = antecedent_estimate::declared_joint_nuisance("random_forest").unwrap();
    measure_sampled_cells(
        "joint_cell_means_recover_the_known_values_with_a_forest_learner",
        learner,
    );
}
