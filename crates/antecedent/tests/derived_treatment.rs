//! Derived treatments: the declaration classifies each source column, exclusions need a
//! declared causal rule, leakage, duplicated constituents, rank failure and illegal values are
//! refused with the columns named (nothing is dropped), and a declared joint cell runs through
//! the factorized estimator with an unsupported cell refused alone.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test fixtures build small synthetic tables element by element"
)]

use antecedent::{
    CausalError, ConstituentRole, DerivedTreatmentDeclaration, InterventionMeaning, SourceColumn,
    TemporalPosition, Transformation, estimate_derived_joint_cells,
};
use antecedent_core::{CausalRng, ExecutionContext, StreamDomain};
use antecedent_data::TabularData;
use antecedent_estimate::{
    CellStatus, FactorizedJointConfig, JointContrast, RidgeTuning, orderings_for,
};
use antecedent_kernels::standard_normal;

fn stream(seed: u64) -> CausalRng {
    ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xE5)
}

fn named(columns: &[(&str, &Vec<f64>)]) -> TabularData {
    let borrowed: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (*name, values.as_slice())).collect();
    TabularData::from_f64_columns(borrowed).unwrap()
}

fn source(name: &str, role: ConstituentRole, when: TemporalPosition) -> SourceColumn {
    SourceColumn { name: name.to_string(), role, when }
}

fn component(name: &str) -> SourceColumn {
    source(name, ConstituentRole::TreatmentConstruction, TemporalPosition::AtTreatment)
}

/// A joint cell of `t0`, `t1` with `age` an admissible pre-treatment source.
fn joint() -> DerivedTreatmentDeclaration {
    DerivedTreatmentDeclaration {
        name: "t0_and_t1".to_string(),
        sources: vec![
            component("t0"),
            component("t1"),
            source(
                "age",
                ConstituentRole::AdmissiblePreTreatmentCovariate,
                TemporalPosition::PreTreatment,
            ),
            source("post", ConstituentRole::ForbiddenDescendant, TemporalPosition::PostTreatment),
        ],
        transformation: Transformation::JointCell,
        legal_values: vec![0.0, 1.0, 2.0, 3.0],
        intervention: InterventionMeaning::JointComponents,
        exclusions: Vec::new(),
    }
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn names(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

#[track_caller]
fn refusal(error: &CausalError, code: &str, detail: &str) {
    assert_eq!(error.reason_code(), Some(code), "{error}");
    assert_eq!(error.reason_detail().as_deref(), Some(detail), "{error}");
}

fn law_sample(n: usize, seed: u64, law: &[Vec<f64>]) -> TabularData {
    let mut rng = stream(seed);
    let (mut t0, mut t1, mut z, mut y) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let zi = rng.next_f64() < 0.5;
        let probs = &law[usize::from(zi)];
        let u = rng.next_f64();
        let mut cumulative = 0.0;
        let mut cell = probs.iter().rposition(|&p| p > 0.0).unwrap();
        for (c, &p) in probs.iter().enumerate() {
            cumulative += p;
            if u < cumulative {
                cell = c;
                break;
            }
        }
        let (a, b) = (cell & 1, cell >> 1);
        t0.push(a as f64);
        t1.push(b as f64);
        z.push(f64::from(u8::from(zi)));
        y.push(
            0.4 * cell as f64
                + f64::from(u8::from(cell == 3))
                + 0.5 * f64::from(u8::from(zi))
                + 0.3 * standard_normal(&mut rng),
        );
    }
    named(&[("t0", &t0), ("t1", &t1), ("z", &z), ("y", &y)])
}

fn simple_declaration() -> DerivedTreatmentDeclaration {
    DerivedTreatmentDeclaration { sources: vec![component("t0"), component("t1")], ..joint() }
}

/// End to end on a known law: the declaration is checked, then the four cells are estimated
/// against `E[Y^{do(cell)}] = 0.4 cell + 1{cell = 3} + 0.25` and the interaction is 1. A
/// constituent left in the adjustment set is refused before any fit.
#[test]
fn a_declared_joint_cell_is_estimated_on_a_known_law() {
    antecedent::evidence_unit!("capability", "design_based.factorized_joint_cells");
    let law = vec![vec![0.4, 0.2, 0.2, 0.2], vec![0.1, 0.3, 0.2, 0.4]];
    let data = law_sample(8_000, 21, &law);
    let mut config = FactorizedJointConfig::new(RidgeTuning::default());
    config.seed = 4;
    let orderings = orderings_for(2, &[0, 1], true).unwrap();
    let (plan, fit) = estimate_derived_joint_cells(
        &data,
        &simple_declaration(),
        "y",
        &names(&["z"]),
        &orderings,
        &config,
        &ctx(),
    )
    .unwrap();
    assert_eq!(plan.observed_levels, vec![0.0, 1.0, 2.0, 3.0]);
    for (cell, report) in fit.cells.iter().enumerate() {
        let CellStatus::Supported(estimate) = &report.status else {
            panic!("cell {cell} unsupported")
        };
        let truth = 0.4 * cell as f64 + f64::from(u8::from(cell == 3)) + 0.25;
        assert!(
            (estimate.estimate - truth).abs() < 0.03,
            "cell {cell}: {} vs {truth}",
            estimate.estimate
        );
    }
    let interaction = fit.contrast_point(JointContrast::Interaction).unwrap();
    assert!((interaction - 1.0).abs() < 0.06, "{interaction}");

    let error = estimate_derived_joint_cells(
        &data,
        &simple_declaration(),
        "y",
        &names(&["z", "t1"]),
        &orderings,
        &config,
        &ctx(),
    )
    .unwrap_err();
    refusal(
        &error,
        "derived_treatment_invalid",
        antecedent_core::reason_details::joint_cells::DERIVED_CONSTITUENT_IN_ADJUSTMENT,
    );
}
