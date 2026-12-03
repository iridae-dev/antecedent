//! Cohort decision sources checked through the facade against the hand-calculated cohort
//! means the kernel checks use.
//!
//! Oracle. A DR-learner is fitted on a noiseless table: `Y(0) = 1 + z`,
//! `Y(1) = 3 + 1.5 z`, every (treatment, z) cell 40 times, so the linear final stage recovers
//! `tau(z) = 2 + 0.5 z` whatever the nuisance fits are (the map the kernel check builds by
//! hand). The cohort `z = (-1, 0.5, 1)` with weights `(0.2, 0.3, 0.5)` has row contrasts
//! `(1.5, 2.25, 2.5)` and weighted mean `0.2 * 1.5 + 0.3 * 2.25 + 0.5 * 2.5 = 2.225`. The
//! published value comes from a fitted model, so it is compared at `1e-8` instead of the
//! kernel's `1e-12` on a hand-built map.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::cohort_decision::{
    CohortBinding, CohortColumn, CohortOptions, CovariateShiftDeclaration, FittedEffectModel,
};
use antecedent::{RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, SupportStatus, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::DrLearner;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_learn::{LearnerSpec, LinearSpec};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(97)
}

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-8, "actual={actual}, expected={expected}");
}

/// Whether this build publishes the capability `unit`: a development build runs every
/// admitted route, a release build only a unit whose records are current.
fn publishes(unit: &str) -> bool {
    cfg!(feature = "development")
        || antecedent_io_core::unit_support::capability_status(unit)
            .is_some_and(|(admitted, missing)| admitted && missing.is_empty())
}

/// The retained model of an exported DR-learner fit of `tau(z) = 2 + 0.5 z`.
fn fitted_model() -> FittedEffectModel {
    let (mut t, mut z, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..40 {
        for treatment in [0.0, 1.0] {
            for confounder in [-1.0, 1.0] {
                t.push(treatment);
                z.push(confounder);
                y.push(1.0 + confounder + treatment * (2.0 + 0.5 * confounder));
            }
        }
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let study = Study::tabular(data.clone())
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(
            DrLearner::new().with_outcome(LearnerSpec::Linear(LinearSpec::default())).with_folds(4),
        )
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = study.prepare(&ctx()).unwrap();
    let result = prepared.estimate(&data, &ctx()).unwrap();
    let bytes =
        prepared.encode_contracted_result_with_source(&result, &data, "dr-fit", &ctx()).unwrap();
    FittedEffectModel::load(&bytes).unwrap()
}

fn cohort_of(population: &str) -> CohortBinding {
    CohortBinding::new(
        "clinic-2026-q1",
        population,
        (0..3).map(|i| format!("patient-{i}")).collect(),
        vec!["z".into()],
        vec![CohortColumn::Numeric(vec![-1.0, 0.5, 1.0])],
        vec![0.2, 0.3, 0.5],
    )
    .unwrap()
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_cohort_mean_is_the_hand_weighted_mean() {
    const UNIT: &str = "structural.cohort_mean_contrast";
    antecedent::evidence_unit!("capability", UNIT);
    let model = fitted_model();
    let source = match model.decision_source(
        &cohort_of("target"),
        "mmHg",
        &CohortOptions::default(),
        &ctx(),
    ) {
        Ok(source) => source,
        Err(refusal) => {
            assert!(!publishes(UNIT), "{UNIT} refused although it publishes: {refusal:?}");
            return;
        }
    };
    close(source.mean_contrast(), 2.225);
    for (got, want) in source.row_contrasts().iter().zip([1.5, 2.25, 2.5]) {
        close(*got, want);
    }
    assert!(source.is_native());
    assert_eq!(source.support_status(), SupportStatus::Supported);
    assert_eq!(source.support().rows_checked, 3);
    assert_eq!(source.support().rows_outside, 0);
    assert!(source.uncalibrated_standard_error().is_none());
    let quantity = source.quantity();
    assert_eq!(quantity.units, "mmHg");
    assert_eq!(quantity.population_id, "target");
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_cohort_of_another_population_is_published_only_under_a_declared_shift() {
    const UNIT: &str = "structural.cohort_declared_shift";
    antecedent::evidence_unit!("capability", UNIT);
    let model = fitted_model();
    let other = cohort_of("clinic_b");
    // Without a declaration the unmet premise is named.
    let refusal =
        model.decision_source(&other, "mmHg", &CohortOptions::default(), &ctx()).unwrap_err();
    if publishes("structural.cohort_mean_contrast") {
        assert_eq!(refusal.code, "transport_missing_evidence");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::cohort_decision::SHIFT_DECLARATION_REQUIRED
        );
    }
    // With the declaration the same prediction is issued under an assumption label.
    let options = CohortOptions {
        shift: Some(CovariateShiftDeclaration::new("target", "clinic_b", &["z"])),
        expected_contrast_regime: None,
    };
    let source = match model.decision_source(&other, "mmHg", &options, &ctx()) {
        Ok(source) => source,
        Err(refusal) => {
            assert!(!publishes(UNIT), "{UNIT} refused although it publishes: {refusal:?}");
            return;
        }
    };
    close(source.mean_contrast(), 2.225);
    for (got, want) in source.row_contrasts().iter().zip([1.5, 2.25, 2.5]) {
        close(*got, want);
    }
    assert_eq!(source.support_status(), SupportStatus::Extrapolative);
    assert_eq!(source.quantity().population_id, "clinic_b");
    assert_eq!(source.support().rows_outside, 0);
    // A declaration naming other modifiers is not certified.
    let mismatched = CohortOptions {
        shift: Some(CovariateShiftDeclaration::new("target", "clinic_b", &["z", "age"])),
        expected_contrast_regime: None,
    };
    let error = model.decision_source(&other, "mmHg", &mismatched, &ctx()).unwrap_err();
    assert_eq!(error.code, "transport_not_certified");
    assert_eq!(
        error.detail,
        antecedent_core::reason_details::cohort_decision::SHIFT_DECLARATION_MISMATCH
    );
}
