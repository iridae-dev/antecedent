//! Learner factories declared on a study reach the same factory fit as the direct kernel call.
//!
//! `StudyBuilder::learner_factories` declares the outcome-regression and propensity factories of
//! a study. The compiled static average-effect route over a DAG then prepares the study's
//! configured cross-fitted estimator on the identified estimand and calls its
//! `fit_with_factories` with the caller's execution context. Each twin test fits the estimator
//! directly (prepare, then `fit_with_factories`, on the estimand and the identification
//! assumptions the compiled study derived) and compares the point estimate, the analytic
//! standard error, its kind, the analysed rows, the fold assignment, the learner provenance and
//! the per-row effects with the compiled result, bit for bit. The cross-fit twin checks that the
//! compiled AIPW score table carries exactly the out-of-fold propensities the nuisance cross-fit
//! returns on the compiled fold plan. The known-truth test checks the compiled factory fit
//! against the planted effect of the fixture, and the refusal tests check that a declaration
//! the factory route would not serve is refused at build. The calibration test checks that a
//! factory fit's calibration key carries the declared learners, so coverage measured with the
//! built-in learners never annotates it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

use std::sync::Arc;

use antecedent::analysis::declared_learners::LearnerFactories;
use antecedent::estimate::external_learner::{
    DesignView, IsolatedFactory, LearnerFactory, PredictionTask, cross_fit_aipw_with_factories,
};
use antecedent::{RefuteSuite, Study, StudyResult};
use antecedent_core::{AssumptionSet, AverageEffectQuery, ExecutionContext};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::{
    AipwAte, CausalForest, DmlAte, DmlScore, DrLearner, EffectEstimate, LearnerSpec, LinearSpec,
    LogisticSpec, PropensityWeighting,
};
use antecedent_graph::Dag;

#[path = "fixtures_common/mod.rs"]
mod common;

use common::fixtures::confounded_scm;

const FACTORY_IDENTITY: &str = "outcome=linear;treatment=logistic";

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(73)
}

struct Fixture {
    data: TabularData,
    dag: Dag,
    query: AverageEffectQuery,
}

fn fixture() -> Fixture {
    let (data, dag, query) = confounded_scm(400, 21);
    Fixture { data, dag, query }
}

fn factories() -> LearnerFactories {
    factories_named(FACTORY_IDENTITY)
}

/// The linear outcome and logistic propensity factories under `identity`.
fn factories_named(identity: &str) -> LearnerFactories {
    let outcome: Arc<dyn LearnerFactory> = Arc::from(
        antecedent_learn::resolve_for(
            LearnerSpec::Linear(LinearSpec::default()),
            PredictionTask::Regression,
        )
        .unwrap(),
    );
    let treatment: Arc<dyn LearnerFactory> = Arc::from(
        antecedent_learn::resolve_for(
            LearnerSpec::Logistic(LogisticSpec::default()),
            PredictionTask::BinaryProbability,
        )
        .unwrap(),
    );
    LearnerFactories::new(outcome, treatment, identity).unwrap()
}

fn run(fixture: &Fixture, spec: impl Into<antecedent::EstimatorSpec>) -> StudyResult {
    run_with(fixture, spec, factories())
}

fn run_with(
    fixture: &Fixture,
    spec: impl Into<antecedent::EstimatorSpec>,
    factories: LearnerFactories,
) -> StudyResult {
    Study::tabular(fixture.data.clone())
        .graph(fixture.dag.clone())
        .query(fixture.query.clone())
        .estimator(spec)
        .learner_factories(factories)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ctx())
        .unwrap()
}

/// The identification assumptions of the compiled study: the direct call receives exactly
/// these, and the estimator adds its own record of the unverified factories.
fn identification_assumptions(compiled: &StudyResult) -> AssumptionSet {
    compiled.identification.required_assumptions.clone()
}

fn bits(values: Option<&[f64]>) -> Option<Vec<u64>> {
    values.map(|values| values.iter().map(|v| v.to_bits()).collect())
}

fn assert_twin(label: &str, direct: &EffectEstimate, compiled: &StudyResult) {
    let compiled = compiled.estimate().as_effect().expect("an effect estimate");
    assert_eq!(direct.ate.to_bits(), compiled.ate.to_bits(), "{label}: point");
    assert_eq!(
        direct.se_analytic().to_bits(),
        compiled.se_analytic().to_bits(),
        "{label}: analytic standard error"
    );
    assert_eq!(
        direct.uncertainty.analytic.kind, compiled.uncertainty.analytic.kind,
        "{label}: standard-error kind"
    );
    assert_eq!(direct.provenance.n_obs, compiled.provenance.n_obs, "{label}: analysed rows");
    assert_eq!(
        direct.crossfit.fold_assignment, compiled.crossfit.fold_assignment,
        "{label}: fold assignment"
    );
    assert_eq!(
        direct.crossfit.learner_provenance, compiled.crossfit.learner_provenance,
        "{label}: learner provenance"
    );
    assert_eq!(
        bits(direct.heterogeneity.cate.as_deref()),
        bits(compiled.heterogeneity.cate.as_deref()),
        "{label}: per-row effects"
    );
    assert_eq!(
        bits(direct.heterogeneity.cate_se.as_deref()),
        bits(compiled.heterogeneity.cate_se.as_deref()),
        "{label}: per-row effect standard errors"
    );
    assert!(
        compiled.provenance.assumptions.entries.iter().any(|record| matches!(
            &record.assumption,
            antecedent_core::Assumption::Custom { id, .. } if &**id == "dml.caller_factory.unverified"
        )),
        "{label}: the compiled result records the unverified factories"
    );
}

/// One estimator's compiled factory fit against its direct `fit_with_factories` call.
macro_rules! assert_factory_twin {
    ($label:expr, $estimator:expr) => {{
        let fixture = fixture();
        let estimator = $estimator;
        let compiled = run(&fixture, estimator.clone());
        let prepared =
            estimator.prepare(&fixture.data, &compiled.estimand, &fixture.query).unwrap();
        let factories = factories();
        let direct = estimator
            .fit_with_factories(
                &prepared,
                &ctx(),
                identification_assumptions(&compiled),
                factories.outcome(),
                factories.treatment(),
            )
            .unwrap();
        assert_twin($label, &direct, &compiled);
    }};
}

#[test]
fn every_estimator_with_declared_factories_equals_the_factory_fit() {
    assert_factory_twin!("double machine learning", DmlAte::new());
    assert_factory_twin!(
        "partially linear double machine learning",
        DmlAte::new().with_score(DmlScore::PartiallyLinear)
    );
    assert_factory_twin!("aipw", AipwAte::new().with_bootstrap_replicates(0));
    assert_factory_twin!("dr learner", DrLearner::new());
    assert_factory_twin!("causal forest", CausalForest::new().with_n_trees(40));
}

/// The compiled factory fit carries the nuisance cross-fit of `cross_fit_aipw_with_factories`:
/// on the compiled fold plan the direct cross-fit returns exactly the out-of-fold propensities
/// and the learner provenance of the compiled score table.
#[test]
fn aipw_nuisance_cross_fit_equals_the_compiled_score_table() {
    let fixture = fixture();
    let estimator = DmlAte::new();
    let compiled = run(&fixture, estimator.clone());
    let effect = compiled.estimate().as_effect().unwrap();
    let table = effect.scores.table.as_ref().expect("the AIPW score table");
    let folds: Vec<u16> = effect
        .crossfit
        .fold_assignment
        .as_deref()
        .expect("the recorded fold plan")
        .iter()
        .map(|&fold| u16::try_from(fold).unwrap())
        .collect();
    let prepared = estimator.prepare(&fixture.data, &compiled.estimand, &fixture.query).unwrap();
    let design = DesignView::from_column_major(
        &prepared.design_matrix,
        prepared.nrows,
        prepared.design_ncols,
    )
    .unwrap();
    let factories = factories();
    let (_, _, propensity, record) = cross_fit_aipw_with_factories(
        &IsolatedFactory::new(factories.outcome()),
        &IsolatedFactory::new(factories.treatment()),
        design,
        design,
        &prepared.outcome,
        &prepared.treatment,
        (estimator.folds, folds),
        &ctx(),
        None,
    )
    .unwrap();
    let n = prepared.nrows;
    assert_eq!(table.n_rows, n);
    for (row, e) in propensity.iter().enumerate() {
        assert_eq!(table.propensities[n + row].to_bits(), e.to_bits(), "treated propensity {row}");
        assert_eq!(
            table.propensities[row].to_bits(),
            (1.0 - e).to_bits(),
            "control propensity {row}"
        );
    }
    assert_eq!(record.model_provenance, effect.crossfit.learner_provenance);
}

/// Caller-owned folds reach the compiled cross-fit: the compiled fold plan is the declared one,
/// and the compiled result retains the out-of-fold control and treated outcome predictions and
/// the propensity exactly as the direct cross-fit on those folds returns them.
#[test]
fn declared_fold_ids_reach_the_cross_fit_and_keep_the_arm_predictions() {
    let fixture = fixture();
    let ids: Vec<u32> =
        (0..fixture.data.row_count()).map(|row| u32::try_from(row % 4).unwrap()).collect();
    let estimator = DmlAte::new();
    let compiled =
        run_with(&fixture, estimator.clone(), factories().with_fold_assignment(ids.clone()));
    let effect = compiled.estimate().as_effect().unwrap();
    assert_eq!(effect.crossfit.folds, Some(4), "the fold count is the number the ids name");
    assert_eq!(effect.crossfit.fold_assignment.as_deref(), Some(ids.as_slice()));
    let (control, treated) = effect.crossfit.outcome_arm_predictions().expect("arm predictions");
    let raw_propensity = effect.crossfit.raw_propensity_predictions().expect("propensity");

    let prepared = estimator.prepare(&fixture.data, &compiled.estimand, &fixture.query).unwrap();
    let design = DesignView::from_column_major(
        &prepared.design_matrix,
        prepared.nrows,
        prepared.design_ncols,
    )
    .unwrap();
    let factories = factories();
    let folds: Vec<u16> = ids.iter().map(|&fold| u16::try_from(fold).unwrap()).collect();
    let (mu0, mu1, propensity, record) = cross_fit_aipw_with_factories(
        &IsolatedFactory::new(factories.outcome()),
        &IsolatedFactory::new(factories.treatment()),
        design,
        design,
        &prepared.outcome,
        &prepared.treatment,
        (4, folds.clone()),
        &ctx(),
        None,
    )
    .unwrap();
    assert_eq!(record.fold_assignment, folds);
    let as_bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(as_bits(control), as_bits(&mu0), "control-arm predictions");
    assert_eq!(as_bits(treated), as_bits(&mu1), "treated-arm predictions");
    assert_eq!(as_bits(raw_propensity), as_bits(&propensity), "propensity");

    // The declared assignment replaces the seeded plan.
    let seeded = run(&fixture, DmlAte::new().with_folds(4));
    assert_ne!(
        compiled.estimate().as_effect().unwrap().crossfit.fold_assignment,
        seeded.estimate().as_effect().unwrap().crossfit.fold_assignment
    );
}

/// A declared fold assignment is refused when it does not cover the source rows, leaves a fold
/// without an analysed row, or disagrees with the fold count the estimator declares.
#[test]
fn declared_fold_ids_are_validated_at_preparation() {
    let fixture = fixture();
    let n = fixture.data.row_count();
    let estimand = run(&fixture, DmlAte::new()).estimand.clone();
    let declare = |ids: Vec<u32>, folds: usize| {
        let mut problem = DmlAte::new().prepare(&fixture.data, &estimand, &fixture.query).unwrap();
        antecedent_estimate::declare_fold_assignment(&mut problem, &ids, folds, n)
    };
    let cyclic = |folds: usize, len: usize| -> Vec<u32> {
        (0..len).map(|row| u32::try_from(row % folds).unwrap()).collect()
    };
    assert!(declare(cyclic(3, n), 3).is_ok());
    assert!(declare(cyclic(3, n - 1), 3).is_err(), "length");
    let mut gap = cyclic(2, n);
    gap[0] = 2;
    for fold in gap.iter_mut().filter(|fold| **fold == 1) {
        *fold = 0;
    }
    assert!(declare(gap, 3).is_err(), "an empty fold");
    assert!(declare(cyclic(3, n), 5).is_err(), "a fold count the ids do not name");
    assert!(declare(vec![0; n], 1).is_err(), "one fold");
}

/// A fold assignment declared with the learners is admitted only for a configured `DmlAte` or
/// `DrLearner`.
#[test]
fn declared_fold_ids_are_admitted_for_the_dml_and_dr_learner_only() {
    let fixture = fixture();
    let n = fixture.data.row_count();
    let ids: Vec<u32> = (0..n).map(|row| u32::try_from(row % 3).unwrap()).collect();
    let build = |spec: antecedent::EstimatorSpec| {
        Study::tabular(fixture.data.clone())
            .graph(fixture.dag.clone())
            .query(fixture.query.clone())
            .estimator(spec)
            .learner_factories(factories().with_fold_assignment(ids.clone()))
            .refute(RefuteSuite::None)
            .build()
    };
    assert!(build(AipwAte::new().into()).is_err());
    assert!(build(CausalForest::new().into()).is_err());
    assert!(build(DmlAte::new().into()).is_ok());
    assert!(build(DrLearner::new().into()).is_ok());
}

/// Known truth: `y = 2t + z + 0.4e` with `t | z` logistic in `z`, so the declared linear outcome
/// and logistic propensity factories are correctly specified and the compiled AIPW estimate is
/// within four standard errors of the planted effect 2.
#[test]
fn declared_factories_recover_the_planted_effect() {
    let fixture = fixture();
    let compiled = run(&fixture, DmlAte::new());
    let effect = compiled.estimate().as_effect().unwrap();
    let se = effect.se_analytic();
    assert!(se.is_finite() && se > 0.0, "a finite standard error");
    assert!(
        (effect.ate - 2.0).abs() <= 4.0 * se,
        "estimate {} is more than four standard errors {} from the truth 2",
        effect.ate,
        se
    );
}

/// Two studies that differ only in the factories' declared identity have different inference
/// bindings, and a study without factories keeps the identity it had before the declaration.
#[test]
fn the_declared_identity_extends_the_inference_binding() {
    let fixture = fixture();
    let binding = |identity: Option<&str>| {
        let mut builder = Study::tabular(fixture.data.clone())
            .graph(fixture.dag.clone())
            .query(fixture.query.clone())
            .estimator(DmlAte::new())
            .refute(RefuteSuite::None);
        if let Some(identity) = identity {
            let base = factories();
            let declared = LearnerFactories::new(
                Arc::from(
                    antecedent_learn::resolve_for(
                        LearnerSpec::Linear(LinearSpec::default()),
                        PredictionTask::Regression,
                    )
                    .unwrap(),
                ),
                Arc::from(
                    antecedent_learn::resolve_for(
                        LearnerSpec::Logistic(LogisticSpec::default()),
                        PredictionTask::BinaryProbability,
                    )
                    .unwrap(),
                ),
                identity,
            )
            .unwrap();
            assert_eq!(base.identity(), FACTORY_IDENTITY);
            builder = builder.learner_factories(declared);
        }
        builder.build().unwrap().inspect().unwrap().identities.inference_binding
    };
    let first = binding(Some("first"));
    let second = binding(Some("second"));
    let built_in = binding(None);
    assert_ne!(first, second);
    assert_ne!(first, built_in);
}

/// The primary calibration basis of a prepared AIPW fit on `fixture`, with the factories
/// declared under `identity`, or with the built-in learners when `identity` is `None`.
fn aipw_basis(
    fixture: &Fixture,
    identity: Option<&str>,
) -> antecedent_io::calibration::CalibrationBasisWire {
    let mut builder = Study::tabular(fixture.data.clone())
        .graph(fixture.dag.clone())
        .query(fixture.query.clone())
        .estimator(AipwAte::new().with_bootstrap_replicates(0))
        .refute(RefuteSuite::None);
    if let Some(identity) = identity {
        builder = builder.learner_factories(factories_named(identity));
    }
    let prepared = builder.build().unwrap().prepare(&ctx()).unwrap();
    let result = prepared.estimate_retained(&ctx()).unwrap();
    let contract = prepared.contract_for_result(&result).unwrap();
    result.calibration_bases(&contract).unwrap().remove(0)
}

/// A fit with declared factories carries the same calibration key as the built-in learners'
/// fit, extended by a digest of the declared identity, so it never shares a key with the
/// built-in learners nor with other factories.
#[test]
fn declared_factories_never_read_coverage_measured_with_the_built_in_learners() {
    let (data, dag, query) = confounded_scm(1000, 21);
    let fixture = Fixture { data, dag, query };
    let built_in = aipw_basis(&fixture, None);
    assert_eq!(built_in.key.estimator, "aipw");
    let declared = aipw_basis(&fixture, Some(FACTORY_IDENTITY));
    let prefix = format!("{}+learners=caller_factory:", built_in.key.functional);
    assert!(declared.key.functional.starts_with(&prefix), "{}", declared.key.functional);
    // Only the learner label separates the two keys.
    let unlabelled = antecedent_io::calibration::CalibrationKeyWire {
        functional: built_in.key.functional.clone(),
        ..declared.key.clone()
    };
    assert_eq!(unlabelled, built_in.key);
    // Two declared identities are two constructions.
    let other = aipw_basis(&fixture, Some("another learner pair"));
    assert_ne!(other.key.functional, declared.key.functional);
}

#[test]
fn factories_that_the_route_would_not_serve_are_refused_at_build() {
    let fixture = fixture();
    let refused = [
        (
            "an estimator that does not cross-fit",
            Study::tabular(fixture.data.clone())
                .graph(fixture.dag.clone())
                .query(fixture.query.clone())
                .estimator(PropensityWeighting::new())
                .learner_factories(factories())
                .refute(RefuteSuite::None)
                .build()
                .unwrap_err(),
        ),
        (
            "refuters",
            Study::tabular(fixture.data.clone())
                .graph(fixture.dag.clone())
                .query(fixture.query.clone())
                .estimator(DmlAte::new())
                .learner_factories(factories())
                .refute(RefuteSuite::PlaceboAndRcc)
                .build()
                .unwrap_err(),
        ),
    ];
    for (case, error) in refused {
        assert_eq!(error.reason_code(), Some("option_not_applicable"), "{case}: {error}");
    }
}

#[test]
fn factories_with_mismatched_tasks_are_refused() {
    let regression: Arc<dyn LearnerFactory> = Arc::from(
        antecedent_learn::resolve_for(
            LearnerSpec::Linear(LinearSpec::default()),
            PredictionTask::Regression,
        )
        .unwrap(),
    );
    let refused =
        LearnerFactories::new(Arc::clone(&regression), regression, FACTORY_IDENTITY).unwrap_err();
    assert_eq!(refused.reason_code(), Some("invalid_argument"), "{refused}");
}
