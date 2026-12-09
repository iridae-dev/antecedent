//! Engineering tests of the surface `measured_exposure_known_truth.rs` covers. `measured_exposure_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "integration test with planted truths and a hand-written reference"
)]

mod common;

use antecedent::StudyBuilder;
use antecedent::measured_exposure::{
    MeasuredExposureError, PreparedMeasuredExposure, consume_exposure_draws, export_exposure_draws,
};
use antecedent_core::ExecutionContext;
use common::measured_exposure_dgp::{Planted, Scenario, plant, request};

const DRAWS: usize = 16;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x4D45_0001)
}

/// Run `body` on a thread with the stack a prepared study result needs in a debug build.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

fn prepared(planted: &Planted, seed: u64) -> PreparedMeasuredExposure {
    StudyBuilder::measured_exposure(
        &planted.declaration,
        planted.columns.clone(),
        request(DRAWS, seed),
        &ctx(),
    )
    .unwrap()
}

#[test]
fn the_exposure_draws_export_as_a_posterior_artifact_and_read_back() {
    on_large_stack(|| {
        let planted = plant(Scenario::Shared, 400, 91);
        let study = prepared(&planted, 5);
        let draws = study.draws();
        assert_eq!(draws.draw_count, DRAWS);
        assert!(draws.draws.iter().all(|&v| v == 0.0 || v.to_bits() == 1.0_f64.to_bits()));
        assert!(draws.probability.iter().all(|p| (0.0..=1.0).contains(p)));
        let bytes = study.export_draws().unwrap();
        let back = consume_exposure_draws(&bytes, "x", Some(&draws.declaration_identity)).unwrap();
        assert_eq!(back.draws, draws.draws);
        assert_eq!(back.declaration_identity, draws.declaration_identity);
        assert_eq!(back.data_identity, draws.data_identity);
        assert!(consume_exposure_draws(&bytes, "other", None).is_err());
        assert!(consume_exposure_draws(&bytes, "x", Some(&"0".repeat(64))).is_err());
        assert_eq!(export_exposure_draws("x", &back).unwrap(), bytes);
        // The completed table carries the draw in place of the recorded column.
        assert_eq!(antecedent::data::TableView::row_count(&study.completed_table(2).unwrap()), 400);
        // The same seed reproduces the draws; another seed does not.
        assert_eq!(prepared(&planted, 5).draws().draws, draws.draws);
        assert_ne!(prepared(&planted, 6).draws().draws, draws.draws);
    });
}

#[test]
fn an_unidentified_error_declaration_refuses_before_any_draw() {
    use antecedent::estimate::measurement::{
        ExposureErrorDeclaration, ExposureMeasurement, RatePair,
    };
    let planted = plant(Scenario::Shared, 200, 101);
    let ExposureMeasurement::Misclassified { recorded, .. } = &planted.declaration else {
        unreachable!("the shared scenario is a misclassification");
    };
    let weak = ExposureMeasurement::Misclassified {
        recorded: recorded.clone(),
        error: ExposureErrorDeclaration::Shared(RatePair::declared(0.55, 0.5, 0.0, 0.0).unwrap()),
        min_youden: 0.1,
    };
    let error =
        StudyBuilder::measured_exposure(&weak, planted.columns.clone(), request(4, 1), &ctx())
            .unwrap_err();
    let MeasuredExposureError::Measurement(refusal) = &error else {
        panic!("expected a measurement refusal: {error:?}");
    };
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::measurement_model::YOUDEN_TOO_SMALL
    );
}

#[test]
fn an_outcome_specific_error_needs_a_binary_outcome() {
    use antecedent::estimate::measurement::{
        ExposureErrorDeclaration, ExposureMeasurement, RatePair,
    };
    let planted = plant(Scenario::Shared, 200, 111);
    let ExposureMeasurement::Misclassified { recorded, .. } = &planted.declaration else {
        unreachable!("the shared scenario is a misclassification");
    };
    let declaration = ExposureMeasurement::Misclassified {
        recorded: recorded.clone(),
        error: ExposureErrorDeclaration::ByOutcome {
            cases: RatePair::declared(0.9, 0.8, 0.0, 0.0).unwrap(),
            controls: RatePair::declared(0.7, 0.95, 0.0, 0.0).unwrap(),
        },
        min_youden: 0.1,
    };
    let error = StudyBuilder::measured_exposure(
        &declaration,
        planted.columns.clone(),
        request(4, 1),
        &ctx(),
    )
    .unwrap_err();
    let MeasuredExposureError::Measurement(refusal) = &error else {
        panic!("expected a measurement refusal: {error:?}");
    };
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::measurement_model::BINARY_OUTCOME_CONTINUOUS_ERROR
    );
}
