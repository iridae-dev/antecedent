//! A sampling design declared once on the study is held by every estimator that resamples.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{CausalError, EstimatorId, RefuteSuite, Study};
use antecedent_core::{
    AttemptedRule, DeclaredSamplingDesign, ExecutionContext, ResamplingRule, SamplingDesignError,
};
use antecedent_data::{DataError, TableView};
use antecedent_estimate::{AnalyticSeKind, LinearAdjustmentAte};

#[path = "fixtures_common/mod.rs"]
mod common;

use common::fixtures::confounded_scm;

const ROWS: usize = 240;

/// The point estimate and bootstrap accounting of a study result.
fn point_and_bootstrap(result: &antecedent::StudyResult) -> (f64, Option<f64>, Option<u32>) {
    let effect = result.estimate().as_effect().expect("an average effect");
    let bootstrap = &effect.uncertainty.bootstrap;
    (effect.ate, bootstrap.se, bootstrap.replicates_ok)
}

/// The undeclared, non-resampling run of the confounded fixture: the reference point estimate
/// a declared design must leave unchanged (a design only governs resampling).
fn undeclared_point_estimate() -> f64 {
    let ctx = ExecutionContext::for_tests(11);
    let (data, dag, query) = confounded_scm(ROWS, 11);
    let result = Study::tabular(data)
        .graph(dag)
        .query(query)
        .estimator(EstimatorId::LinearAdjustmentAte)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .and_then(|study| study.run(&ctx))
        .unwrap();
    point_and_bootstrap(&result).0
}

/// The typed sampling-design refusal a study error carries, if it is one.
fn design_refusal(error: &CausalError) -> Option<SamplingDesignError> {
    match error {
        CausalError::Data(DataError::SamplingDesign(refusal))
        | CausalError::Estimate(antecedent_estimate::EstimationError::Data(
            DataError::SamplingDesign(refusal),
        )) => Some(*refusal),
        _ => None,
    }
}

fn is_design_refusal(error: &CausalError) -> bool {
    design_refusal(error).is_some()
}

/// Assert the refusal is a failed attempt of `design` at the resampling rule `attempted`.
fn assert_failed_resampling(
    error: &CausalError,
    design: DeclaredSamplingDesign,
    attempted: ResamplingRule,
) {
    let refusal = design_refusal(error).expect("a sampling-design refusal");
    assert!(
        matches!(
            refusal,
            SamplingDesignError::FailedAttempt {
                design: refused_design,
                attempted: AttemptedRule::Resampling(rule),
                ..
            } if refused_design == design && rule == attempted
        ),
        "{refusal:?}"
    );
}

#[test]
fn a_row_bootstrap_is_refused_under_a_declared_trajectory_design() {
    let ctx = ExecutionContext::for_tests(11);
    let (data, dag, query) = confounded_scm(ROWS, 11);
    let outcome = Study::tabular(data)
        .graph(dag)
        .query(query)
        .estimator(EstimatorId::LinearAdjustmentAte)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(20)
        .sampling_design(DeclaredSamplingDesign::IndependentSubjectTrajectories)
        .build()
        .and_then(|study| study.run(&ctx));
    let error = outcome.expect_err("a row bootstrap must not run under a trajectory design");
    assert!(is_design_refusal(&error), "unexpected refusal: {error:?}");
    assert_failed_resampling(
        &error,
        DeclaredSamplingDesign::IndependentSubjectTrajectories,
        ResamplingRule::RowIid,
    );
}

#[test]
fn a_request_without_resampling_is_accepted_under_the_declared_design() {
    let ctx = ExecutionContext::for_tests(11);
    let (data, dag, query) = confounded_scm(ROWS, 11);
    let result = Study::tabular(data)
        .graph(dag)
        .query(query)
        .estimator(EstimatorId::LinearAdjustmentAte)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .sampling_design(DeclaredSamplingDesign::IndependentSubjectTrajectories)
        .build()
        .and_then(|study| study.run(&ctx));
    let result = result.unwrap_or_else(|e| panic!("{e:?}"));
    let (ate, se, replicates) = point_and_bootstrap(&result);
    assert!((ate - undeclared_point_estimate()).abs() < 1e-12, "the design moved the estimate");
    // Nothing was resampled, so there is no bootstrap error to publish.
    assert_eq!(se, None);
    assert!(replicates.is_none_or(|ok| ok == 0), "{replicates:?}");
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn a_whole_cluster_bootstrap_is_accepted_under_a_clustered_panel() {
    let ctx = ExecutionContext::for_tests(11);
    let (data, dag, query) = confounded_scm(ROWS, 11);
    let labels: Vec<u32> = (0..data.row_count()).map(|row| (row / 4) as u32).collect();
    let estimator =
        LinearAdjustmentAte::new().with_cluster_ids(labels).with_bootstrap_replicates(20);
    let result = Study::tabular(data)
        .graph(dag)
        .query(query)
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .sampling_design(DeclaredSamplingDesign::ClusteredPanel)
        .build()
        .and_then(|study| study.run(&ctx));
    let result = result.unwrap_or_else(|e| panic!("{e:?}"));
    let (ate, se, replicates) = point_and_bootstrap(&result);
    assert!((ate - undeclared_point_estimate()).abs() < 1e-12, "the design moved the estimate");
    // The accepted whole-cluster draw actually ran: a positive, finite spread from replicates.
    assert!(se.is_some_and(|se| se.is_finite() && se > 0.0), "{se:?}");
    assert_eq!(replicates, Some(20), "every requested whole-cluster replicate ran");
}

#[test]
fn an_estimator_that_declares_another_design_conflicts_with_the_study() {
    let (data, dag, query) = confounded_scm(ROWS, 11);
    let estimator = LinearAdjustmentAte::new()
        .with_bootstrap_replicates(0)
        .with_sampling_design(DeclaredSamplingDesign::ClusteredPanel);
    let error = Study::tabular(data)
        .graph(dag)
        .query(query)
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .sampling_design(DeclaredSamplingDesign::DependentTimeSeries)
        .build()
        .expect_err("two different designs for one study");
    assert!(
        matches!(error, CausalError::Conflict { what: "sampling_design", .. }),
        "unexpected error: {error:?}"
    );
}

fn run_with_labels(
    design: DeclaredSamplingDesign,
    labels: Option<Vec<u32>>,
) -> Result<antecedent::StudyResult, CausalError> {
    let ctx = ExecutionContext::for_tests(11);
    let (data, dag, query) = confounded_scm(ROWS, 11);
    let mut estimator = LinearAdjustmentAte::new().with_bootstrap_replicates(20);
    if let Some(labels) = labels {
        estimator = estimator.with_cluster_ids(labels);
    }
    Study::tabular(data)
        .graph(dag)
        .query(query)
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .sampling_design(design)
        .build()
        .and_then(|study| study.run(&ctx))
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn labels_of(size: usize) -> Vec<u32> {
    (0..ROWS).map(|row| (row / size) as u32).collect()
}

#[test]
fn subject_labels_let_a_trajectory_design_resample_whole_subjects() {
    let result =
        run_with_labels(DeclaredSamplingDesign::IndependentSubjectTrajectories, Some(labels_of(6)))
            .unwrap_or_else(|e| panic!("{e:?}"));
    let (ate, se, replicates) = point_and_bootstrap(&result);
    assert!((ate - undeclared_point_estimate()).abs() < 1e-12, "the design moved the estimate");
    assert!(se.is_some_and(|se| se.is_finite() && se > 0.0), "{se:?}");
    assert_eq!(replicates, Some(20), "every requested whole-cluster replicate ran");
}

#[test]
fn a_panel_without_cluster_labels_refuses_the_row_bootstrap() {
    let error = run_with_labels(DeclaredSamplingDesign::ClusteredPanel, None)
        .expect_err("a panel needs its clusters to resample");
    assert!(is_design_refusal(&error), "unexpected refusal: {error:?}");
    assert_failed_resampling(
        &error,
        DeclaredSamplingDesign::ClusteredPanel,
        ResamplingRule::RowIid,
    );
}

#[test]
fn a_dependent_series_refuses_a_whole_cluster_draw() {
    let error = run_with_labels(DeclaredSamplingDesign::DependentTimeSeries, Some(labels_of(4)))
        .expect_err("a series is resampled in contiguous blocks, not by cluster");
    assert!(is_design_refusal(&error), "unexpected refusal: {error:?}");
    assert_failed_resampling(
        &error,
        DeclaredSamplingDesign::DependentTimeSeries,
        ResamplingRule::WholeCluster,
    );
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]
fn the_same_design_on_the_estimator_and_the_study_is_not_a_conflict() {
    let (data, dag, query) = confounded_scm(ROWS, 11);
    // With the bootstrap off the declared panel is read by the cluster standard error.
    let labels: Vec<u32> = (0..data.row_count()).map(|row| (row / 4) as u32).collect();
    let estimator = LinearAdjustmentAte::new()
        .with_bootstrap_replicates(0)
        .with_se_kind(AnalyticSeKind::Cluster)
        .with_cluster_ids(labels)
        .with_sampling_design(DeclaredSamplingDesign::ClusteredPanel);
    let built = Study::tabular(data)
        .graph(dag)
        .query(query)
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .sampling_design(DeclaredSamplingDesign::ClusteredPanel)
        .build()
        .unwrap_or_else(|e| panic!("agreeing declarations must build: {e:?}"));
    // The agreed study is also runnable and leaves the point estimate where it is undeclared.
    let result = built.run(&ExecutionContext::for_tests(11)).unwrap();
    assert!((point_and_bootstrap(&result).0 - undeclared_point_estimate()).abs() < 1e-12);
}
