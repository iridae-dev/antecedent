//! Entry points whose inputs carry a documented standing, identity or refusal rule: a power-prior
//! selection refuses an invalid grid, level, fold count or source; a derivative check refuses a
//! non-positive step; a mean-difference variance follows the declared dependence and refuses a
//! lag that is not shorter than the case count; a measurement model is carried to another
//! population only under a premise that names every parameter the correction uses; a sealed
//! propagation record applies its changes and binds them in its identity; a bridge image is
//! opened only under the digests it was stored with; a batch retarget family is refused when its
//! declaration does not describe the batch and its simultaneous band is refused for an invalid
//! level; a cohort source is refused for units, contrast, schema or support that do not match
//! its model; a partial-correlation test refuses what leaves the statistic undefined; the
//! cross-fitted AIPW nuisances refuse misaligned or non-binary inputs; and the predictive checks
//! take their family and seed from the estimator and context.
//!
//! Every case states its rule from the documentation of the entry it exercises and checks it on
//! constructed inputs; no expected value comes from an earlier output. A valid control
//! accompanies each refusal so a refusal is never read from an input that fails for another
//! reason.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated)]

use std::sync::Arc;

use antecedent::analysis::{predictive_assessment, transported_measurement};
use antecedent::estimate::external_learner::{
    DesignView, FittedPredictor, LearnError, LearnerCapabilities, LearnerFactory,
    LearnerProvenance, PredictionTask, TargetView, cross_fit_aipw_with_factories,
};
use antecedent::inference::{
    AlphaCriterion, AlphaSelectionOptions, BayesLikelihood, BetaHyperparameters, BetaSource,
    CiWorkspace, GammaHyperparameters, GammaSource, PartialCorrelation, SignificanceMethod,
    select_beta_power_prior, select_beta_prior, select_gamma_power_prior, select_gamma_prior,
};
use antecedent::{
    BatchRetargetReport, BatchRetargetRequest, BatchStudy, CompletedBatch, EstimatorId,
    PreparedBatch, RefuteSuite, RetargetClaim, RetargetContrast,
};
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, QuantityClass, SourceMappingDependence, TrialEffectPair, TrialLevelValidation,
    ValueKind,
};
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind, TableConstruction,
};
use antecedent_contract::{QuantityRole, ScientificQuantity, SharedFactorKind};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::reason_details::{batch_retarget, cohort_decision};
use antecedent_core::{
    AverageEffectQuery, ExecutionContext, IdentificationStatus, SemanticDigest, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::measurement::DataBinding;
use antecedent_estimate::measurement_transport::{
    ErrorParameter, InvarianceDeclaration, PopulationErrorStructure,
};
use antecedent_estimate::{
    BayesianBackendKind, BayesianGCompWorkspace, BayesianGComputationAte, PreparedBayesianProblem,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io_core::bridge_image_artifact::{BridgeImageRequest, StoredBridgeImage};
use antecedent_io_core::bridge_trial_interval::{TrialBridgeExperiment, TrialMeanStudy};
use antecedent_io_core::cohort_decision::{
    CATE_FUNCTIONAL_ID, CohortBinding, CohortColumn, CohortDecisionSource, CohortIntakeLimits,
    CohortOptions, ContrastDeclaration, RetainedEffectModel,
};
use antecedent_io_core::compact_export::{
    CompactExport, ExportInput, ExportSpec, InputSupport, TermSpec,
};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::{
    ChainChangeWire, ChainCoefficientWire, ChainOpWire, ChainSourceWire, ChainStageWire,
    PropagationChainRecordWire,
};
use antecedent_validate::target_native::{DerivativeCheckPoint, finite_difference_consistency};
use antecedent_validate::{PosteriorPredictiveCheck, PredictiveCheckKind, PriorPredictiveCheck};

fn ctx() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

/// Whether `result` is a refusal whose error text names `needle`.
fn refused_with<T, E: std::fmt::Display>(result: Result<T, E>, needle: &str) -> bool {
    match result {
        Ok(_) => false,
        Err(error) => error.to_string().contains(needle),
    }
}

/// The control input was admitted; its value.
fn admitted<T, E: std::fmt::Debug>(what: &str, result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: the control was refused: {error:?}"),
    }
}

// -- power-prior selection ---------------------------------------------------------------------

fn beta_source() -> BetaSource {
    BetaSource { base: BetaHyperparameters { alpha: 1.0, beta: 1.0 }, successes: 12, trials: 40 }
}

fn gamma_source() -> GammaSource {
    GammaSource {
        base: GammaHyperparameters { shape: 1.0, rate: 1.0 },
        total_count: 40,
        exposure: 10.0,
    }
}

fn trials() -> Vec<bool> {
    (0..30).map(|i| i % 5 < 2).collect()
}

fn counts() -> Vec<u64> {
    vec![3, 5, 4, 6, 2, 4, 5, 3, 4, 4]
}

fn empirical_bayes() -> AlphaSelectionOptions {
    AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes)
}

/// The Beta and Gamma selections refuse a grid that does not start at 0 and increase strictly
/// inside [0, 1], a credible level outside (0, 1), a negative discrepancy bound, fewer than two
/// cross-validation folds or more folds than target rows, fewer than two target observations
/// and an invalid source. Under valid inputs the chosen discount is a grid point, the reported
/// interval is the uniform interval without a declared bound and the bias-aware interval with
/// one, the uniform interval contains the estimate, and the returned prior is the power prior
/// `Beta(a + alpha k0, b + alpha (n0 - k0))` or `Gamma(a + alpha S0, b + alpha E0)` at that
/// discount.
#[test]
fn power_prior_selection_refuses_invalid_options_and_sources_and_returns_its_stated_prior() {
    let (beta, gamma) = (beta_source(), gamma_source());
    let (outcomes, observed) = (trials(), counts());

    let options = empirical_bayes();
    let report = admitted(
        "an empirical-Bayes Beta selection",
        select_beta_power_prior(beta, &outcomes, &options),
    );
    assert_eq!(report.sensitivity.len(), options.grid.len(), "one row per grid point");
    assert!(options.grid.contains(&report.selected_alpha), "the discount is a grid point");
    assert!(close(report.sensitivity[report.selected_index].alpha, report.selected_alpha));
    assert!(
        report.uniform_interval.0 <= report.estimate
            && report.estimate <= report.uniform_interval.1,
        "the uniform interval is widened to contain the estimate"
    );
    assert_eq!(report.interval, report.uniform_interval, "no bound declared");
    assert_eq!(report.interval_semantics(), "uniform");
    assert_eq!(report.discrepancy_bound, None);

    let mut bounded = empirical_bayes();
    bounded.discrepancy_bound = Some(0.1);
    let with_bound =
        admitted("a bounded Beta selection", select_beta_power_prior(beta, &outcomes, &bounded));
    assert_eq!(with_bound.discrepancy_bound, Some(0.1));
    assert_eq!(with_bound.interval_semantics(), "bias_aware");

    // The returned prior is the power prior of the source at the chosen discount.
    let (prior, selected) = admitted("a Beta prior", select_beta_prior(beta, &outcomes, &options));
    assert!(close(prior.alpha, 1.0 + selected.selected_alpha * 12.0));
    assert!(close(prior.beta, 1.0 + selected.selected_alpha * 28.0));
    assert!(close(selected.selected_alpha, report.selected_alpha), "the same selection");
    let (gamma_prior, gamma_selected) =
        admitted("a Gamma prior", select_gamma_prior(gamma, &observed, &options));
    assert!(close(gamma_prior.shape, 1.0 + gamma_selected.selected_alpha * 40.0));
    assert!(close(gamma_prior.rate, 1.0 + gamma_selected.selected_alpha * 10.0));
    let gamma_report =
        admitted("a Gamma selection", select_gamma_power_prior(gamma, &observed, &options));
    assert!(close(gamma_report.selected_alpha, gamma_selected.selected_alpha));

    // Options every selection refuses, each with the rule it breaks.
    let invalid: Vec<(AlphaSelectionOptions, &str)> = vec![
        (
            AlphaSelectionOptions { grid: vec![0.1, 0.5, 1.0], ..empirical_bayes() },
            "alpha grid must start at 0, the target-only fit",
        ),
        (
            AlphaSelectionOptions { grid: vec![0.0, 0.5, 0.5, 1.0], ..empirical_bayes() },
            "alpha grid must be strictly increasing and inside [0, 1]",
        ),
        (
            AlphaSelectionOptions { grid: vec![0.0, 0.5, 1.5], ..empirical_bayes() },
            "alpha grid must be strictly increasing and inside [0, 1]",
        ),
        (
            AlphaSelectionOptions { grid: Vec::new(), ..empirical_bayes() },
            "alpha grid must hold 1..=1000 points",
        ),
        (
            AlphaSelectionOptions { level: 0.0, ..empirical_bayes() },
            "credible level must be finite and in (0, 1)",
        ),
        (
            AlphaSelectionOptions { level: 1.0, ..empirical_bayes() },
            "credible level must be finite and in (0, 1)",
        ),
        (
            AlphaSelectionOptions { level: f64::NAN, ..empirical_bayes() },
            "credible level must be finite and in (0, 1)",
        ),
        // NaN is a distinct invalid bound. Check it first so disabling the guard does not
        // reach clamp with an inverted interval before this finite-domain comparison.
        (
            AlphaSelectionOptions { discrepancy_bound: Some(f64::NAN), ..empirical_bayes() },
            "discrepancy bound must be finite and >= 0",
        ),
        (
            AlphaSelectionOptions { discrepancy_bound: Some(-0.1), ..empirical_bayes() },
            "discrepancy bound must be finite and >= 0",
        ),
        (
            AlphaSelectionOptions::new(AlphaCriterion::CrossValidated { folds: 1 }),
            "cross-validation folds must be in 2..=rows",
        ),
    ];
    for (options, rule) in &invalid {
        assert_eq!(
            select_beta_power_prior(beta, &outcomes, options).err(),
            Some(antecedent_prob::ProbError::InvalidPrior { message: *rule }),
            "{rule}"
        );
        assert_eq!(
            select_beta_prior(beta, &outcomes, options).err(),
            Some(antecedent_prob::ProbError::InvalidPrior { message: *rule }),
            "{rule}"
        );
        assert_eq!(
            select_gamma_power_prior(gamma, &observed, options).err(),
            Some(antecedent_prob::ProbError::InvalidPrior { message: *rule }),
            "{rule}"
        );
        assert_eq!(
            select_gamma_prior(gamma, &observed, options).err(),
            Some(antecedent_prob::ProbError::InvalidPrior { message: *rule }),
            "{rule}"
        );
    }
    // Folds up to the number of target rows are admitted.
    let folds = AlphaSelectionOptions::new(AlphaCriterion::CrossValidated { folds: 5 });
    assert!(select_gamma_power_prior(gamma, &observed, &folds).is_ok());

    // Fewer than two target observations.
    assert!(refused_with(
        select_beta_power_prior(beta, &[true], &options),
        "at least two target trials"
    ));
    assert!(refused_with(select_beta_prior(beta, &[], &options), "at least two target trials"));
    assert!(refused_with(
        select_gamma_power_prior(gamma, &[3], &options),
        "at least two target observations"
    ));
    assert!(refused_with(
        select_gamma_prior(gamma, &[], &options),
        "at least two target observations"
    ));

    // An invalid source.
    let more_successes = BetaSource { successes: 41, ..beta };
    assert_eq!(
        select_beta_power_prior(more_successes, &outcomes, &options).err(),
        Some(antecedent_prob::ProbError::Shape {
            message: "source successes must not exceed trials"
        }),
        "source successes exceed trials"
    );
    let flat = BetaSource { base: BetaHyperparameters { alpha: 0.0, beta: 1.0 }, ..beta };
    assert!(select_beta_prior(flat, &outcomes, &options).is_err());
    let negative_exposure = GammaSource { exposure: -1.0, ..gamma };
    assert!(select_gamma_power_prior(negative_exposure, &observed, &options).is_err());
    assert!(select_gamma_prior(negative_exposure, &observed, &options).is_err());
}

// -- derivative consistency --------------------------------------------------------------------

/// A reported derivative that is the derivative of the response is consistent with its
/// Richardson-extrapolated central difference (every standardized discrepancy is at most one);
/// a reported derivative off by a fixed amount is not. A non-positive or non-finite step or
/// tolerance, no evaluation points and a non-finite response value are refused.
#[test]
fn a_derivative_check_flags_a_wrong_derivative_and_refuses_unusable_inputs() {
    let xs = [-1.0, -0.3, 0.0, 0.7, 1.4];
    let correct: Vec<DerivativeCheckPoint> =
        xs.iter().map(|&x| DerivativeCheckPoint { x, reported: x.cos() }).collect();
    let consistent = admitted(
        "a correct derivative",
        finite_difference_consistency(|x| Ok(x.sin()), &correct, 1e-2, 1e-6),
    );
    assert!(consistent.passed(), "{:?}", consistent.standardized);
    assert!(consistent.max_standardized() <= 1.0);
    for (point, reported) in consistent.points.iter().zip(&consistent.reported) {
        assert!(close(point.cos(), *reported), "the reported values are returned as given");
    }

    let wrong: Vec<DerivativeCheckPoint> =
        xs.iter().map(|&x| DerivativeCheckPoint { x, reported: x.cos() + 0.05 }).collect();
    let flagged = admitted(
        "an inconsistent derivative",
        finite_difference_consistency(|x| Ok(x.sin()), &wrong, 1e-2, 1e-3),
    );
    assert!(!flagged.passed());
    assert!(flagged.max_standardized() > 1.0);

    for step in [0.0, -1e-2, f64::NAN, f64::INFINITY] {
        assert_eq!(
            finite_difference_consistency(|x| Ok(x.sin()), &correct, step, 1e-6).err(),
            Some(antecedent_validate::ValidationError::NotApplicable {
                message: "derivative checks need a positive finite step and tolerance",
            }),
            "step {step}"
        );
    }
    for tolerance in [0.0, -1e-6, f64::NAN] {
        assert!(
            finite_difference_consistency(|x| Ok(x.sin()), &correct, 1e-2, tolerance).is_err(),
            "tolerance {tolerance}"
        );
    }
    assert!(finite_difference_consistency(|x| Ok(x.sin()), &[], 1e-2, 1e-6).is_err());
    assert!(finite_difference_consistency(|_| Ok(f64::NAN), &correct, 1e-2, 1e-6).is_err());
    assert!(finite_difference_consistency(|_| Ok(f64::INFINITY), &correct, 1e-2, 1e-6).is_err());
}

// -- score-difference variance -----------------------------------------------------------------

/// The variance of a mean difference under independence is `s^2 / n`; under a declared cluster
/// dependence it depends on the partition into clusters and not on the order of the cases or the
/// label values; under serial dependence with lag 0 it is the plain variance of the mean.
/// A single case, fewer than two clusters and a truncation lag that is not shorter than the
/// number of cases are refused.
#[test]
fn a_score_difference_variance_follows_the_declared_dependence_and_refuses_what_it_cannot_support()
{
    use predictive_assessment::DependenceDeclaration;

    let ctx = ctx();
    let d = [1.0, 2.0, 3.0, 4.0];
    let variance = |d: &[f64], dependence: &DependenceDeclaration, cluster: Option<&[u32]>| {
        predictive_assessment::score_difference_variance(d, dependence, cluster, &ctx)
    };

    // Independence: sum (x - 2.5)^2 / 3 = 5/3, over n = 4.
    let iid = admitted("independent cases", variance(&d, &DependenceDeclaration::Iid, None));
    assert!((iid - 5.0 / 12.0).abs() <= 1e-12);
    let permuted = admitted(
        "independent cases in another order",
        variance(&[3.0, 1.0, 4.0, 2.0], &DependenceDeclaration::Iid, None),
    );
    assert!(close(permuted, iid), "the order of independent cases is immaterial");

    // Clusters {1, 2} and {3, 4}: sums of deviations -2 and 2, G/(G-1) * 8 / 16 = 1.
    let clustered = DependenceDeclaration::Cluster { labels: vec![0, 0, 1, 1] };
    let by_cluster =
        admitted("two clusters", variance(&d, &clustered, Some(&[0_u32, 0, 1, 1][..])));
    assert!((by_cluster - 1.0).abs() <= 1e-12);
    let relabelled = DependenceDeclaration::Cluster { labels: vec![7, 5, 7, 5] };
    let reordered = admitted(
        "the same clusters in another order under other labels",
        variance(&[3.0, 1.0, 4.0, 2.0], &relabelled, Some(&[7_u32, 5, 7, 5][..])),
    );
    assert!(close(reordered, by_cluster), "a cluster is its members, not its label or position");
    let merged = DependenceDeclaration::Cluster { labels: vec![0, 0, 0, 0] };
    assert!(refused_with(variance(&d, &merged, Some(&[0_u32, 0, 0, 0][..])), "cluster"));
    assert!(variance(&d, &clustered, None).is_err(), "no cluster labels, no clusters");

    // Serial dependence: lag 0 keeps only the variance term, sum (x - 2.5)^2 / n / n.
    let serial = |lag: u32| DependenceDeclaration::Serial {
        time_index: vec![0, 1, 2, 3],
        truncation_lag: lag,
    };
    let lag_zero = admitted("a lag-0 serial declaration", variance(&d, &serial(0), None));
    assert!(close(lag_zero, 1.25 / 4.0), "{lag_zero}");
    assert!(variance(&d, &serial(3), None).is_ok(), "a lag shorter than the cases");
    assert!(refused_with(variance(&d, &serial(4), None), "truncation lag"));
    assert!(refused_with(variance(&d, &serial(9), None), "truncation lag"));

    // One case has no standard error.
    assert!(variance(&[1.0], &DependenceDeclaration::Iid, None).is_err());
    assert!(variance(&[], &DependenceDeclaration::Iid, None).is_err());
}

// -- measurement transport ---------------------------------------------------------------------

fn measurement_model(population: &str, sensitivity: f64, specificity: f64) -> MeasurementModel {
    MeasurementModel {
        model_id: format!("screen-{population}"),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "schema:flag".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "binary".into(),
        },
        construct: MeasurementVariable {
            id: "construct:disease".into(),
            kind: MeasurementKind::LatentScientific,
            units: "binary".into(),
        },
        binding: MeasurementBinding {
            population_id: population.into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity,
                specificity,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::ValidationSample {
            sample_id: format!("val-{population}"),
            units: 500,
        },
    }
}

fn data_binding(population: &str) -> DataBinding {
    DataBinding {
        population_id: population.into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
    }
}

fn premise(source: &str, target: &str, parameters: &[ErrorParameter]) -> PopulationErrorStructure {
    PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
        source, target, "analyst", parameters,
    ))
}

/// A model established for one population is carried to another only under a premise that
/// names the source population, the target population, the model's regime and every error
/// parameter the correction uses; a differential declaration carries nothing, and a model
/// established for the target is used as it is. The receipt of a carried model does not depend
/// on the order the invariant parameters were listed in and does change with the source rates.
#[test]
fn a_measurement_model_is_carried_only_under_a_premise_that_names_what_the_correction_uses() {
    use ErrorParameter::{Sensitivity, Specificity};
    let source = measurement_model("clinic_a", 0.9, 0.8);
    let target = data_binding("clinic_b");
    let carry = |models: &[MeasurementModel],
                 structure: Option<&PopulationErrorStructure>,
                 data: &DataBinding| {
        transported_measurement::transport_measurement_model(models, structure, data)
    };
    let refusal = |models: &[MeasurementModel],
                   structure: Option<&PopulationErrorStructure>,
                   data: &DataBinding,
                   expected: &str| {
        let error = carry(models, structure, data).err();
        assert_eq!(error.as_ref().map(|error| error.code), Some(expected), "the premise refusal");
        error.expect("the refusal was checked")
    };

    // The control: both parameters declared invariant between the two populations.
    let both = premise("clinic_a", "clinic_b", &[Sensitivity, Specificity]);
    let carried =
        admitted("a complete premise", carry(std::slice::from_ref(&source), Some(&both), &target));
    assert!(carried.receipt().carried());
    assert_eq!(carried.receipt().target_population, "clinic_b");
    assert_eq!(carried.receipt().source_population, "clinic_a");
    assert_eq!(carried.model().binding.population_id, "clinic_b");

    // Listing the parameters in another order is the same premise.
    let reversed = premise("clinic_a", "clinic_b", &[Specificity, Sensitivity]);
    let reordered = admitted(
        "the same premise in another order",
        carry(std::slice::from_ref(&source), Some(&reversed), &target),
    );
    assert_eq!(reordered.receipt().identity, carried.receipt().identity);
    // Other source rates are another receipt.
    let other_rates = measurement_model("clinic_a", 0.85, 0.8);
    let changed = admitted(
        "the premise over other rates",
        carry(std::slice::from_ref(&other_rates), Some(&both), &target),
    );
    assert_ne!(changed.receipt().identity, carried.receipt().identity);

    // A model established for the target is used as it is: nothing is carried.
    let own = measurement_model("clinic_b", 0.9, 0.8);
    let established = admitted("an established model", carry(&[own], None, &target));
    assert!(!established.receipt().carried());

    // No premise, a premise that leaves out a parameter the correction uses, a premise for
    // another target or source population and a premise for another regime are refused.
    let models = std::slice::from_ref(&source);
    refusal(models, None, &target, "transport_missing_evidence");
    let partial = premise("clinic_a", "clinic_b", &[Specificity]);
    let error = refusal(models, Some(&partial), &target, "transport_not_certified");
    assert!(error.message.contains("sensitivity"), "{}", error.message);
    let wrong_target = premise("clinic_a", "clinic_c", &[Sensitivity, Specificity]);
    refusal(models, Some(&wrong_target), &target, "transport_not_certified");
    let unknown_source = premise("clinic_z", "clinic_b", &[Sensitivity, Specificity]);
    refusal(models, Some(&unknown_source), &target, "transport_not_certified");
    let mut other_regime = data_binding("clinic_b");
    other_regime.regime_id = "do(a=1)".into();
    refusal(models, Some(&both), &other_regime, "measurement_binding_mismatch");
    // A differential declaration carries nothing, and no model is supplied at all.
    let differential = PopulationErrorStructure::Differential { declarer: "analyst".into() };
    refusal(models, Some(&differential), &target, "differential_error_not_pooled");
    refusal(&[], Some(&both), &target, "measurement_model_invalid");
}

// -- propagation chain record ------------------------------------------------------------------

fn chain_draft(changes: Vec<ChainChangeWire>) -> PropagationChainRecordWire {
    let draws =
        |shift: f64| -> Vec<f64> { (0..24).map(|i| shift + (f64::from(i) * 0.37).sin()).collect() };
    let sources = vec![
        ChainSourceWire::draws("effect", LawMeaning::Posterior, "table", &draws(0.5))
            .with_factor(SharedFactorKind::Row, "trial-rows"),
        ChainSourceWire::draws("cost", LawMeaning::Posterior, "table", &draws(0.2))
            .with_factor(SharedFactorKind::Prior, "cost-prior"),
    ];
    let stages = vec![
        ChainStageWire::new(
            "scaled",
            StageKind::DerivedQuantity,
            &["effect"],
            ChainOpWire::affine(ChainCoefficientWire::fixed(2.0), ChainCoefficientWire::fixed(0.0)),
        ),
        ChainStageWire::new(
            "shifted",
            StageKind::DerivedQuantity,
            &["cost"],
            ChainOpWire::affine(ChainCoefficientWire::fixed(1.0), ChainCoefficientWire::fixed(1.0)),
        ),
    ];
    let mut draft = PropagationChainRecordWire::draft(
        TableConstruction::JointDraws,
        ChainReading::Spread,
        "shifted",
        sources,
        stages,
    );
    draft.changes = changes;
    draft
}

fn withdraw(source: &str) -> ChainChangeWire {
    ChainChangeWire::Withdraw { source: source.to_owned() }
}

/// Sealing a draft computes every stage and its identity: the same draft seals to the same
/// identity, a withdrawn source invalidates exactly the stages that depend on it and leaves the
/// others current, the identity binds the change, and appending a change to a sealed record is
/// the same as sealing the draft with that change. A change that names no source, a source
/// withdrawn twice and a re-weighting without one log weight per draw row are refused.
#[test]
fn sealing_a_propagation_record_applies_its_changes_and_binds_them_in_its_identity() {
    let ctx = ctx();
    let plain =
        admitted("a plain draft", PropagationChainRecordWire::seal(chain_draft(vec![]), &ctx));
    let again =
        admitted("a plain draft", PropagationChainRecordWire::seal(chain_draft(vec![]), &ctx));
    assert!(!plain.identity.is_empty());
    assert_eq!(plain.identity, again.identity, "the same draft seals to the same identity");
    for result in &plain.results {
        assert_eq!(result.status, "current", "{}", result.stage);
    }

    let withdrawn = admitted(
        "a draft that withdraws a source",
        PropagationChainRecordWire::seal(chain_draft(vec![withdraw("effect")]), &ctx),
    );
    let stage = |name: &str| withdrawn.results.iter().find(|r| r.stage == name).expect("a stage");
    assert_eq!(stage("scaled").status, "invalidated");
    assert_eq!(stage("scaled").invalidated_by, vec!["effect".to_owned()]);
    assert_eq!(stage("shifted").status, "current", "a stage that does not read the source");
    assert_ne!(withdrawn.identity, plain.identity, "the change is part of the identity");

    let appended = admitted(
        "a change appended to a sealed record",
        plain.with_change(withdraw("effect"), &ctx),
    );
    assert_eq!(appended.identity, withdrawn.identity);
    assert_eq!(
        plain.identity, again.identity,
        "the record the change was appended to is unchanged"
    );

    // Refusals of the declaration.
    assert!(
        PropagationChainRecordWire::seal(chain_draft(vec![withdraw("nothing")]), &ctx).is_err(),
        "a change names a source that does not exist"
    );
    assert!(
        PropagationChainRecordWire::seal(
            chain_draft(vec![withdraw("effect"), withdraw("effect")]),
            &ctx
        )
        .is_err(),
        "a source withdrawn twice"
    );
    for rows in [25, 23, 3] {
        let misaligned = ChainChangeWire::Reweight {
            source: "effect".into(),
            log_weights: vec![0.0_f64.to_bits(); rows],
        };
        assert_eq!(
            PropagationChainRecordWire::seal(chain_draft(vec![misaligned]), &ctx).err(),
            Some(antecedent_io_core::propagation_chain_record::PropagationChainError::Malformed(
                "a re-weighting has one finite log weight per row of the draw table".to_owned(),
            )),
            "one log weight per draw row, not {rows}"
        );
    }
    let aligned = ChainChangeWire::Reweight {
        source: "effect".into(),
        log_weights: vec![0.0_f64.to_bits(); 24],
    };
    let reweighted = admitted(
        "a re-weighting with one log weight per row",
        PropagationChainRecordWire::seal(chain_draft(vec![aligned]), &ctx),
    );
    let scaled = reweighted.results.iter().find(|r| r.stage == "scaled").expect("a stage");
    assert_eq!(scaled.status, "reweighted");
}

// -- bridge image ------------------------------------------------------------------------------

fn bridge_quantity(variable: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "adults".into(),
        regime_id: "do(t=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn trial_experiment(level: f64, replicates: u32) -> TrialBridgeExperiment {
    let pairs: Vec<TrialEffectPair> = (0..12)
        .map(|i| {
            let surrogate = (f64::from(i) - 5.5) / 6.0;
            TrialEffectPair {
                surrogate_effect: surrogate,
                terminal_effect: 0.1 + 0.9 * surrogate + 0.05 * (f64::from(i) * 1.7).sin(),
            }
        })
        .collect();
    let contract = BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: bridge_quantity("trial:biomarker", "mmol_per_l"),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: bridge_quantity("trial:survival", "log_hazard"),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: ValueKind::Bootstrap,
        target_value: ValueKind::Bootstrap,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::TrialLevelLinear(TrialLevelValidation {
            trials: pairs,
            min_trials: 3,
            min_r_squared: 0.0,
        }),
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:fixture".into()),
        }],
        transport: None,
        mapping_uncertainty: None,
        source_dependence: Some(SourceMappingDependence::SharedTrialMean {
            evidence: "meta-analysis:fixture".into(),
        }),
        estimand_bridge: None,
    };
    TrialBridgeExperiment {
        contract,
        study: TrialMeanStudy::Shared,
        replicates,
        level,
        seed: 7,
        release_design: None,
    }
}

/// A replayed image is the same evaluation as the image: it has the same identity, and another
/// level is another image. A level outside (0, 1) and fewer than two replicates are refused, a
/// threshold reads only a posterior or trial interval, and a stored image opens only under the
/// program and result digests it was exported with and verifies only against that program.
#[test]
fn a_bridge_image_replays_to_its_identity_and_opens_only_under_its_stored_digests() {
    let expected_draw_refusal = |field: &str, remedy| antecedent_contract::ExternalRefusal {
        code: "scientific_bridge_invalid",
        stage: "declare",
        detail: antecedent_core::reason_details::scientific_bridge::DRAWS_UNUSABLE.to_owned(),
        offending: Some(field.to_owned()),
        expected: None,
        supplied: None,
        capability: None,
        remedy: Some(remedy),
    };

    let ctx = ctx();
    let request = BridgeImageRequest::TrialConfidence(Box::new(trial_experiment(0.9, 64)));
    let image = admitted("a trial image", BridgeImageRequest::evaluate(&request, &ctx));
    let replay = admitted("its replay", BridgeImageRequest::replay_image(&request, &ctx));
    assert_eq!(image.identity(), replay.identity());
    let wider = BridgeImageRequest::TrialConfidence(Box::new(trial_experiment(0.8, 64)));
    let narrower = admitted("another level", BridgeImageRequest::evaluate(&wider, &ctx));
    assert_ne!(narrower.identity(), image.identity(), "the level is part of the image");

    for level in [0.0, 1.0, -0.1, f64::NAN] {
        let invalid = BridgeImageRequest::TrialConfidence(Box::new(trial_experiment(level, 64)));
        for result in [
            BridgeImageRequest::evaluate(&invalid, &ctx),
            BridgeImageRequest::replay_image(&invalid, &ctx),
        ] {
            let refusal = result.err().and_then(|error| match error {
                antecedent_io_core::bridge_image_artifact::BridgeImageError::Mapping(
                    antecedent_io_core::bridge_joint_outcomes::JointOutcomeBridgeError::Contract(
                        refusal,
                    ),
                ) => Some(*refusal),
                _ => None,
            });
            assert_eq!(
                refusal,
                Some(expected_draw_refusal(
                    "interval experiment",
                    "supply a bootstrap contract, at least two draws and a level in (0,1)"
                )),
                "level {level}"
            );
        }
    }
    let one_replicate = BridgeImageRequest::TrialConfidence(Box::new(trial_experiment(0.9, 1)));
    assert!(BridgeImageRequest::evaluate(&one_replicate, &ctx).is_err());

    // A threshold reads one posterior or trial interval, not another threshold.
    let threshold = BridgeImageRequest::IntervalThreshold {
        interval: Box::new(request.clone()),
        quantity: bridge_quantity("trial:survival", "log_hazard"),
        threshold: 0.0,
    };
    assert!(BridgeImageRequest::evaluate(&threshold, &ctx).is_ok(), "an interval to cut");
    let nested = BridgeImageRequest::IntervalThreshold {
        interval: Box::new(threshold),
        quantity: bridge_quantity("trial:survival", "log_hazard"),
        threshold: 0.0,
    };
    // Refused as a threshold source, not by whatever reading another threshold would fail on.
    for result in [
        BridgeImageRequest::evaluate(&nested, &ctx),
        BridgeImageRequest::replay_image(&nested, &ctx),
    ] {
        let refusal = result.err().and_then(|error| match error {
            antecedent_io_core::bridge_image_artifact::BridgeImageError::Mapping(
                antecedent_io_core::bridge_joint_outcomes::JointOutcomeBridgeError::Contract(
                    refusal,
                ),
            ) => Some(*refusal),
            _ => None,
        });
        assert_eq!(
            refusal,
            Some(expected_draw_refusal(
                "threshold source",
                "supply a posterior or trial confidence interval"
            )),
            "a threshold of a threshold"
        );
    }

    // A stored image opens under its own digests and no others.
    let program = SemanticDigest::from_bytes([3; 32]);
    let other = SemanticDigest::from_bytes([4; 32]);
    let bytes =
        admitted("an exported image", request.export(&image, program, "adversarial-bridge-image"));
    match StoredBridgeImage::open(&bytes, program, image.identity()) {
        Ok(stored) => {
            let again =
                admitted("the opened request", BridgeImageRequest::evaluate(&stored.request, &ctx));
            assert_eq!(again.identity(), image.identity());
            assert!(stored.verify(program, &image).is_ok());
            let refusal = stored.verify(other, &image).err().and_then(|error| match error {
                antecedent_io_core::bridge_image_artifact::BridgeImageError::Declaration(
                    antecedent_io_core::bridge_artifact::ScientificBridgeArtifactError::ReplayMismatch(what),
                ) => Some(what),
                _ => None,
            });
            assert_eq!(
                refusal,
                Some("exact image or program"),
                "another program is not the stored one"
            );
        }
        Err(error) => panic!("the stored image was refused under its own digests: {error:?}"),
    }
    assert!(StoredBridgeImage::open(&bytes, other, image.identity()).is_err());
    assert!(StoredBridgeImage::open(&bytes, program, other).is_err());
}

// -- batch retarget ----------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// A completed batch of one average-effect query over 48 rows, its two target weightings of the
/// common rows and the row snapshot it was retained on.
fn completed_batch() -> (CompletedBatch, Vec<f64>, Vec<f64>, Option<String>) {
    let ctx = ctx();
    let n = 48;
    let mut rng = Lcg(11);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = rng.normal();
        let p = 1.0 / (1.0 + (-(0.8 * z[i])).exp());
        t[i] = f64::from(u8::from(rng.uniform() < p));
    }
    t[0] = 0.0;
    t[1] = 1.0;
    for i in 0..n {
        y[i] = 2.0 * t[i] + z[i] + 0.3 * rng.normal();
    }
    let data = admitted(
        "a three-column table",
        TabularData::from_f64_columns([
            ("t", t.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ]),
    );
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph
            .insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to))
            .expect("an acyclic edge");
    }
    let query = AverageEffectQuery::binary_ate(var(0), var(1));
    let batch = BatchStudy::new(data, graph)
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0);
    let prepared = admitted("a prepared batch", batch.prepare(&[query], &ctx));
    let completed = admitted("an executed batch", PreparedBatch::execute_retained(&prepared, &ctx));
    let rows = completed
        .scores()
        .common_rows()
        .ok()
        .flatten()
        .expect("a batch of one query has common rows");
    let weights = |sign: f64| -> Vec<f64> {
        rows.iter()
            .map(|row| {
                let at = usize::try_from(row.get()).unwrap_or(0) % n;
                (sign * 0.4 * z[at]).exp()
            })
            .collect()
    };
    let (up, down) = (weights(1.0), weights(-1.0));
    let snapshot = completed.scores().snapshot_id().ok().flatten();
    (completed, up, down, snapshot)
}

fn claim(name: &str, weights: &[f64]) -> RetargetClaim {
    RetargetClaim {
        name: name.into(),
        query_index: 0,
        weights: weights.to_vec(),
        depends_on: vec![var(2)],
    }
}

fn gap() -> RetargetContrast {
    RetargetContrast {
        name: "gap".into(),
        coefficients: vec![("up".into(), 1.0), ("down".into(), -1.0)],
    }
}

fn retarget_detail(
    completed: &CompletedBatch,
    request: &BatchRetargetRequest,
    ctx: &ExecutionContext,
) -> Option<&'static str> {
    CompletedBatch::retarget(completed, request, ctx).err().map(|error| error.detail)
}

/// A family of retargeted claims is admitted when it describes the batch, and its identity does
/// not depend on the order the claims were listed in. An empty family, a name used twice
/// (including by a claim and a contrast), a claim of a query the batch does not have, a
/// contrast over an undeclared claim or one claim twice or a non-finite coefficient, and a
/// family declared on another row snapshot are refused; a claim whose weights do not align with
/// the common rows or whose weights depend on the treatment is reported as a failed member, and
/// a family with a failed member offers no complete-family claim.
#[test]
fn a_batch_retarget_family_is_refused_when_its_declaration_does_not_describe_the_batch() {
    let ctx = ctx();
    let (completed, up, down, snapshot) = completed_batch();
    let request = BatchRetargetRequest {
        claims: vec![claim("up", &up), claim("down", &down)],
        contrasts: vec![gap()],
        expected_snapshot: snapshot.clone(),
    };
    let report = admitted("a valid family", CompletedBatch::retarget(&completed, &request, &ctx));
    assert_eq!(report.claims.len(), 2);
    assert!(report.claims.iter().all(|c| c.outcome.is_ok()), "{:?}", report.claims);
    assert_eq!(report.snapshot_id, snapshot);

    let reversed = BatchRetargetRequest {
        claims: vec![claim("down", &down), claim("up", &up)],
        ..request.clone()
    };
    let reordered = admitted(
        "the same family reordered",
        CompletedBatch::retarget(&completed, &reversed, &ctx),
    );
    assert_eq!(reordered.family_id, report.family_id, "claims are digested in name order");
    let renamed = BatchRetargetRequest {
        claims: vec![claim("up", &up), claim("other", &down)],
        contrasts: vec![],
        expected_snapshot: snapshot.clone(),
    };
    let another = admitted("another family", CompletedBatch::retarget(&completed, &renamed, &ctx));
    assert_ne!(another.family_id, report.family_id, "the family is part of its identity");

    let with = |claims: Vec<RetargetClaim>, contrasts: Vec<RetargetContrast>| {
        BatchRetargetRequest { claims, contrasts, expected_snapshot: snapshot.clone() }
    };
    let detail = |request: &BatchRetargetRequest| retarget_detail(&completed, request, &ctx);

    assert_eq!(detail(&with(vec![], vec![])), Some(batch_retarget::EMPTY_FAMILY));
    assert_eq!(
        detail(&with(vec![claim("up", &up), claim("up", &down)], vec![])),
        Some(batch_retarget::DUPLICATE_NAME)
    );
    assert_eq!(
        detail(&with(
            vec![claim("up", &up), claim("down", &down)],
            vec![RetargetContrast { name: "up".into(), ..gap() }]
        )),
        Some(batch_retarget::DUPLICATE_NAME)
    );
    assert_eq!(
        detail(&with(vec![claim("", &up)], vec![])),
        Some(batch_retarget::DUPLICATE_NAME),
        "a name is nonempty"
    );
    let second_query = RetargetClaim { query_index: 1, ..claim("up", &up) };
    assert_eq!(detail(&with(vec![second_query], vec![])), Some(batch_retarget::UNKNOWN_CLAIM));
    assert_eq!(
        detail(&with(vec![claim("up", &up)], vec![gap()])),
        Some(batch_retarget::UNKNOWN_CLAIM),
        "the contrast names a claim that was not declared"
    );
    let twice = RetargetContrast {
        name: "gap".into(),
        coefficients: vec![("up".into(), 1.0), ("up".into(), -1.0)],
    };
    assert_eq!(
        detail(&with(vec![claim("up", &up)], vec![twice])),
        Some(batch_retarget::INVALID_CONTRAST)
    );
    let infinite =
        RetargetContrast { name: "gap".into(), coefficients: vec![("up".into(), f64::INFINITY)] };
    assert_eq!(
        detail(&with(vec![claim("up", &up)], vec![infinite])),
        Some(batch_retarget::INVALID_CONTRAST)
    );
    let stale = BatchRetargetRequest {
        expected_snapshot: Some("not-the-snapshot-of-these-scores".into()),
        ..request.clone()
    };
    assert_eq!(detail(&stale), Some(batch_retarget::MIXED_SNAPSHOT));

    // A claim whose weights do not describe the common rows fails alone.
    let short = claim("down", &down[..down.len() - 1]);
    let partial = admitted(
        "a family with a misaligned claim",
        CompletedBatch::retarget(&completed, &with(vec![claim("up", &up), short], vec![]), &ctx),
    );
    assert!(partial.claims[0].outcome.is_ok());
    let misaligned = partial.claims[1].outcome.as_ref().expect_err("weights aligned with the rows");
    assert_eq!(misaligned.detail.as_deref(), Some(batch_retarget::INCOMPATIBLE_TARGET));
    assert!(
        misaligned.message.contains(&format!("declares {} weights", down.len() - 1)),
        "the member names its misaligned weights: {}",
        misaligned.message
    );
    assert_eq!(
        partial.complete_family().err().map(|error| error.detail),
        Some(batch_retarget::PARTIAL_FAMILY)
    );
    assert_eq!(
        BatchRetargetReport::simultaneous_interval(&partial, 0.95, 1, 1_000, &ctx)
            .err()
            .map(|error| error.detail),
        Some(batch_retarget::PARTIAL_FAMILY)
    );
    let negative = claim("up", &vec![-1.0; up.len()]);
    let signed = admitted(
        "a family with negative weights",
        CompletedBatch::retarget(&completed, &with(vec![negative], vec![]), &ctx),
    );
    assert!(signed.claims[0].outcome.is_err(), "weights are non-negative");
    // Weights whose parents include the treatment are not a declaration of the target.
    let on_treatment = RetargetClaim { depends_on: vec![var(0)], ..claim("up", &up) };
    let named = admitted(
        "a claim whose weights name the treatment",
        CompletedBatch::retarget(&completed, &with(vec![on_treatment], vec![]), &ctx),
    );
    assert!(named.claims[0].outcome.is_err(), "the weights must not depend on the treatment");
}

/// The simultaneous band of a complete family is `value +- c * se` with one critical value, the
/// critical value grows with the level, and a level outside the open unit interval or too few
/// draws for the level's empirical quantile are refused.
#[test]
fn a_simultaneous_band_refuses_an_invalid_level_or_too_few_draws() {
    let ctx = ctx();
    let (completed, up, down, snapshot) = completed_batch();
    let request = BatchRetargetRequest {
        claims: vec![claim("up", &up), claim("down", &down)],
        contrasts: vec![gap()],
        expected_snapshot: snapshot,
    };
    let report = admitted("a valid family", CompletedBatch::retarget(&completed, &request, &ctx));
    let band = admitted(
        "a band at level 0.95",
        BatchRetargetReport::simultaneous_interval(&report, 0.95, 5, 2_000, &ctx),
    );
    assert_eq!(band.members.len(), 2);
    for member in &band.members {
        assert!(close(member.upper - member.value, band.critical_value * member.std_error));
        assert!(close(member.value - member.lower, band.critical_value * member.std_error));
    }
    let wide = admitted(
        "a band at level 0.99",
        BatchRetargetReport::simultaneous_interval(&report, 0.99, 5, 2_000, &ctx),
    );
    assert!(wide.critical_value >= band.critical_value, "a higher level is a wider band");

    for level in [0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert_eq!(
            BatchRetargetReport::simultaneous_interval(&report, level, 5, 2_000, &ctx)
                .err()
                .map(|error| error.detail),
            Some(batch_retarget::MAX_T_INVALID_LEVEL),
            "level {level}"
        );
    }
    // A 0.95 empirical quantile needs 19 draws: 18 is refused although its quantile would be
    // finite, and 19 is admitted.
    for draws in [1, 18] {
        assert_eq!(
            BatchRetargetReport::simultaneous_interval(&report, 0.95, 5, draws, &ctx)
                .err()
                .map(|error| error.detail),
            Some(batch_retarget::MAX_T_DRAWS_OUT_OF_RANGE),
            "{draws} draws"
        );
    }
    let minimum = BatchRetargetReport::simultaneous_interval(&report, 0.95, 5, 19, &ctx);
    assert_eq!(
        minimum.as_ref().ok().map(|band| band.members.len()),
        Some(2),
        "the fewest draws for a 0.95 band"
    );
}

// -- cohort decision source --------------------------------------------------------------------

fn wire_quantity(
    id: &str,
    role: &str,
    units: &str,
    functional: &str,
    regime: &str,
) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: units.into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// The contrast `tau(z) = 2 + 0.5 z` over `z` in `[-1, 1]`, in `mmHg`.
fn compact_model() -> RetainedEffectModel {
    let export = admitted(
        "a compact export",
        CompactExport::build(ExportSpec {
            response: wire_quantity(
                "y",
                "outcome",
                "mmHg",
                CATE_FUNCTIONAL_ID,
                &ContrastDeclaration::regime_of("t", 1.0, 0.0),
            ),
            inputs: vec![ExportInput {
                quantity: wire_quantity("z", "covariate", "1", "mean", "observed"),
                support: InputSupport::Range { lo: -1.0, hi: 1.0 },
            }],
            terms: vec![TermSpec::Intercept, TermSpec::Linear { quantity: "z".into() }],
            coefficients: vec![2.0, 0.5],
            covariance: vec![0.04, -0.01, -0.01, 0.09],
            mask: vec![],
        }),
    );
    admitted("a retained model", RetainedEffectModel::from_compact_export(&export))
}

fn cohort(population: &str, z: &[f64], weights: &[f64]) -> CohortBinding {
    admitted(
        "a cohort",
        CohortBinding::new(
            "clinic-2026-q1",
            population,
            (0..z.len()).map(|i| format!("r{i}")).collect(),
            vec!["z".into()],
            vec![CohortColumn::Numeric(z.to_vec())],
            weights.to_vec(),
        ),
    )
}

/// The weighted mean contrast of the cohort `z = (-1, 0.5, 1)` with weights `(0.2, 0.3, 0.5)`
/// under `tau(z) = 2 + 0.5 z` is `0.2 * 1.5 + 0.3 * 2.25 + 0.5 * 2.5 = 2.225`. Blank outcome
/// units, units other than the model's, an expected contrast the model does not estimate, a
/// cohort of another population without a declared shift, a cohort with another feature
/// schema, a row outside the support and a cohort above the intake bound are refused.
#[test]
fn a_cohort_source_is_refused_when_it_does_not_match_its_model() {
    let ctx = ctx();
    let model = compact_model();
    let options = CohortOptions::default();
    let target = cohort("target", &[-1.0, 0.5, 1.0], &[0.2, 0.3, 0.5]);
    let source = admitted(
        "the cohort under its model",
        CohortDecisionSource::build(&model, &target, "mmHg", &options, &ctx),
    );
    assert!((source.mean_contrast() - 2.225).abs() < 1e-12);

    let detail = |result: Result<CohortDecisionSource, _>| {
        result
            .err()
            .map(|refusal: antecedent_io_core::cohort_decision::CohortRefusal| refusal.detail)
    };
    assert_eq!(
        detail(CohortDecisionSource::build(&model, &target, "  ", &options, &ctx)),
        Some(cohort_decision::OUTCOME_UNITS_REQUIRED)
    );
    assert_eq!(
        detail(CohortDecisionSource::build(&model, &target, "mg", &options, &ctx)),
        Some(cohort_decision::UNITS_MISMATCH)
    );
    let expected = |regime: &str| CohortOptions {
        expected_contrast_regime: Some(regime.into()),
        ..CohortOptions::default()
    };
    let matching = expected(&ContrastDeclaration::regime_of("t", 1.0, 0.0));
    assert!(CohortDecisionSource::build(&model, &target, "mmHg", &matching, &ctx).is_ok());
    assert_eq!(
        detail(CohortDecisionSource::build(
            &model,
            &target,
            "mmHg",
            &expected(&ContrastDeclaration::regime_of("t", 2.0, 0.0)),
            &ctx
        )),
        Some(cohort_decision::CONTRAST_MISMATCH)
    );
    let elsewhere = cohort("other", &[-1.0, 0.5, 1.0], &[0.2, 0.3, 0.5]);
    assert_eq!(
        detail(CohortDecisionSource::build(&model, &elsewhere, "mmHg", &options, &ctx)),
        Some(cohort_decision::SHIFT_DECLARATION_REQUIRED)
    );
    let two_features = admitted(
        "a cohort with an extra feature",
        CohortBinding::new(
            "clinic-2026-q1",
            "target",
            vec!["r0".into(), "r1".into(), "r2".into()],
            vec!["z".into(), "w".into()],
            vec![
                CohortColumn::Numeric(vec![-1.0, 0.5, 1.0]),
                CohortColumn::Numeric(vec![0.0, 1.0, 2.0]),
            ],
            vec![0.2, 0.3, 0.5],
        ),
    );
    let extra = CohortDecisionSource::build(&model, &two_features, "mmHg", &options, &ctx)
        .expect_err("a cohort with an extra feature is refused");
    assert_eq!(extra.detail, cohort_decision::FEATURE_SCHEMA_MISMATCH);
    assert_eq!(extra.subject, "w", "the refusal names the feature the model does not have");
    let outside = cohort("target", &[-1.0, 1.5, 2.0], &[0.2, 0.3, 0.5]);
    assert_eq!(
        detail(CohortDecisionSource::build(&model, &outside, "mmHg", &options, &ctx)),
        Some(cohort_decision::OUTSIDE_SUPPORT)
    );

    // The same source under the caller's intake bound: a bound below the rows refuses.
    let roomy = CohortIntakeLimits { max_rows: 3, ..CohortIntakeLimits::default() };
    let within = admitted(
        "the cohort within a bound that holds it",
        CohortDecisionSource::build_within(&model, &target, "mmHg", &options, &ctx, &roomy),
    );
    assert!((within.mean_contrast() - source.mean_contrast()).abs() < 1e-15);
    let tight = CohortIntakeLimits { max_rows: 2, ..CohortIntakeLimits::default() };
    assert_eq!(
        detail(CohortDecisionSource::build_within(&model, &target, "mmHg", &options, &ctx, &tight)),
        Some(cohort_decision::COHORT_TOO_LARGE)
    );
    assert_eq!(
        detail(CohortDecisionSource::build_within(&model, &target, " ", &options, &ctx, &roomy)),
        Some(cohort_decision::OUTCOME_UNITS_REQUIRED)
    );
}

// -- partial correlation -----------------------------------------------------------------------

/// The partial correlation of `x = (1, 2, 3, 4, 5)` and `y = (2, 1, 4, 3, 5)` is
/// `sum xy / sqrt(sum xx sum yy) = 8 / 10 = 0.8` with `n - 2 = 3` residual degrees of freedom
/// and a two-sided Student-t p-value of about 0.104. A constant variable has no partial
/// correlation and is refused rather than reported as independent, columns of different length
/// and fewer than two columns are refused, as is a residual-degrees-of-freedom budget used up
/// by the conditioning set and a block shuffle without blocks or replicates.
#[test]
fn a_single_partial_correlation_test_refuses_what_leaves_the_statistic_undefined() {
    let ctx = ctx();
    let test = PartialCorrelation::new();
    let x = [1.0, 2.0, 3.0, 4.0, 5.0];
    let y = [2.0, 1.0, 4.0, 3.0, 5.0];
    let mut workspace = CiWorkspace::default();
    let result = admitted(
        "an analytic test",
        test.test_one(&[&x, &y], &[], SignificanceMethod::Analytic, &mut workspace, &ctx),
    );
    assert!(close(result.statistic, 0.8), "{}", result.statistic);
    assert!(close(result.df, 3.0), "{}", result.df);
    assert!(0.09 < result.p_value && result.p_value < 0.12, "{}", result.p_value);

    // One conditioning column uses one more degree of freedom.
    let z = [1.0, 3.0, 2.0, 5.0, 4.0];
    let conditioned = admitted(
        "a conditioned test",
        test.test_one(&[&x, &y, &z], &[2], SignificanceMethod::Analytic, &mut workspace, &ctx),
    );
    assert!(close(conditioned.df, 2.0), "{}", conditioned.df);
    assert!(conditioned.statistic.abs() <= 1.0);

    // Undefined: a constant variable carries no information about the independence.
    let constant = [3.0; 5];
    assert!(
        test.test_one(&[&constant, &y], &[], SignificanceMethod::Analytic, &mut workspace, &ctx)
            .is_err()
    );
    assert!(
        test.test_one(&[&x, &constant], &[], SignificanceMethod::Analytic, &mut workspace, &ctx)
            .is_err()
    );
    // Shapes.
    assert!(refused_with(
        test.test_one(&[&x], &[], SignificanceMethod::Analytic, &mut workspace, &ctx),
        "need X and Y columns"
    ));
    let ragged_sets: [&[&[f64]]; 2] = [&[&x, &y[..4]], &[&x, &y, &z[..4]]];
    for ragged in ragged_sets {
        assert!(refused_with(
            test.test_one(ragged, &[], SignificanceMethod::Analytic, &mut workspace, &ctx),
            "column length mismatch"
        ));
    }
    // Three rows and one conditioning column leave no residual degrees of freedom.
    let (x3, y3, z3) = ([1.0, 2.0, 3.0], [2.0, 1.0, 3.0], [1.0, 3.0, 2.0]);
    assert!(
        test.test_one(&[&x3, &y3, &z3], &[2], SignificanceMethod::Analytic, &mut workspace, &ctx)
            .is_err()
    );

    // A block shuffle needs positive blocks and replicates.
    let shuffle = |replicates: u32, block_size: usize| {
        test.test_one(
            &[&x, &y],
            &[],
            SignificanceMethod::BlockShuffle { replicates, block_size },
            &mut CiWorkspace::default(),
            &ctx,
        )
    };
    let shuffled = admitted("a block shuffle", shuffle(50, 1));
    assert!(close(shuffled.statistic, 0.8));
    assert!(0.0 < shuffled.p_value && shuffled.p_value <= 1.0, "{}", shuffled.p_value);
    assert!(shuffle(0, 1).is_err());
    assert!(shuffle(50, 0).is_err());
}

// -- cross-fitted AIPW -------------------------------------------------------------------------

/// A learner that predicts the mean of its training target.
struct MeanFactory {
    binary: bool,
    weights: bool,
}

struct MeanPredictor {
    level: f64,
}

impl LearnerFactory for MeanFactory {
    fn task(&self) -> PredictionTask {
        if self.binary { PredictionTask::BinaryProbability } else { PredictionTask::Regression }
    }

    fn capabilities(&self) -> LearnerCapabilities {
        LearnerCapabilities {
            regression: !self.binary,
            binary_probability: self.binary,
            sample_weights: self.weights,
            missing_values: false,
            categorical_native: false,
            deterministic_seed: true,
            parallelism_control: false,
        }
    }

    fn fit(
        &self,
        _x: DesignView<'_>,
        y: TargetView<'_>,
        _weights: Option<&[f64]>,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn FittedPredictor>, LearnError> {
        let values = y.values();
        let mean =
            if values.is_empty() { 0.5 } else { values.iter().sum::<f64>() / values.len() as f64 };
        let level = if self.binary { mean.clamp(0.1, 0.9) } else { mean };
        Ok(Box::new(MeanPredictor { level }))
    }
}

impl FittedPredictor for MeanPredictor {
    fn predict(
        &self,
        _x: DesignView<'_>,
        out: &mut [f64],
        _ctx: &ExecutionContext,
    ) -> Result<(), LearnError> {
        out.fill(self.level);
        Ok(())
    }

    fn provenance(&self) -> LearnerProvenance {
        LearnerProvenance {
            spec: "mean".into(),
            implementation: "adversarial".into(),
            version: "0".into(),
        }
    }
}

/// The cross-fitted nuisances have one value per row; inputs that are not aligned to the same
/// rows, fold assignments outside the fold count, fewer than two folds or more folds than rows,
/// non-finite targets, a treatment that is not binary, learners whose tasks do not match their
/// roles, sampling weights for learners that do not declare them and weights that are negative,
/// without mass or of the wrong length are refused.
#[test]
fn cross_fitted_aipw_nuisances_refuse_misaligned_or_unsupported_inputs() {
    let ctx = ctx();
    let n = 24;
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.4).sin()).collect();
    let t: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 2 == 0))).collect();
    let y: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * x[i] + t[i] + 0.1 * (i as f64).cos()).collect();
    let folds: Vec<u16> = (0..n).map(|i| u16::from(i % 4 < 2)).collect();
    let regressor = MeanFactory { binary: false, weights: false };
    let classifier = MeanFactory { binary: true, weights: false };
    let weighted_regressor = MeanFactory { binary: false, weights: true };
    let weighted_classifier = MeanFactory { binary: true, weights: true };

    let run = |outcome: &MeanFactory,
               treatment: &MeanFactory,
               y: &[f64],
               t: &[f64],
               fold_count: usize,
               fold_ids: Vec<u16>,
               weights: Option<&[f64]>| {
        let x_outcome = DesignView::from_column_major(&x, n, 1).expect("a one-column design");
        let x_treat = DesignView::from_column_major(&x, n, 1).expect("a one-column design");
        cross_fit_aipw_with_factories(
            outcome,
            treatment,
            x_outcome,
            x_treat,
            y,
            t,
            (fold_count, fold_ids),
            &ctx,
            weights,
        )
    };

    let (mu0, mu1, ehat, treat) =
        admitted("aligned inputs", run(&regressor, &classifier, &y, &t, 2, folds.clone(), None));
    assert_eq!((mu0.len(), mu1.len(), ehat.len()), (n, n, n));
    assert!(ehat.iter().all(|p| (0.1..=0.9).contains(p)), "{ehat:?}");
    assert_eq!(treat.fold_assignment, folds);
    let ones = vec![1.0; n];
    assert!(
        run(&weighted_regressor, &weighted_classifier, &y, &t, 2, folds.clone(), Some(&ones))
            .is_ok(),
        "weights for learners that declare them"
    );

    let refused = |what: &str, result: Result<_, _>| {
        assert!(result.is_err(), "{what}: was admitted");
    };
    let learner_error =
        |result: Result<_, antecedent::estimate::external_learner::AipwCrossFitError>| {
            result.err().and_then(|error| match error {
                antecedent::estimate::external_learner::AipwCrossFitError::Learner(error) => {
                    Some(error)
                }
                _ => None,
            })
        };
    // An extra valid treatment is still misaligned, but cannot make row-indexed fitting
    // access past its treatment slice if the length check is omitted.
    let mut extra_treatment = t.clone();
    extra_treatment.push(0.0);
    assert_eq!(
        learner_error(run(&regressor, &classifier, &y, &extra_treatment, 2, folds.clone(), None)),
        Some(LearnError::Shape { message: "misaligned AIPW cross-fit inputs" }),
        "an extra treatment"
    );
    assert_eq!(
        learner_error(run(&regressor, &classifier, &y, &t[..n - 1], 2, folds.clone(), None)),
        Some(LearnError::Shape { message: "misaligned AIPW cross-fit inputs" }),
        "a short treatment"
    );
    refused(
        "a short outcome",
        run(&regressor, &classifier, &y[..n - 1], &t, 2, folds.clone(), None),
    );
    refused("short folds", run(&regressor, &classifier, &y, &t, 2, folds[..n - 1].to_vec(), None));
    assert_eq!(
        learner_error(run(&regressor, &classifier, &y, &t, 1, vec![0; n], None)),
        Some(LearnError::Shape { message: "misaligned AIPW cross-fit inputs" }),
        "one fold"
    );
    refused(
        "more folds than rows",
        run(&regressor, &classifier, &y, &t, n + 1, folds.clone(), None),
    );
    let mut out_of_range = folds.clone();
    out_of_range[3] = 2;
    assert_eq!(
        learner_error(run(&regressor, &classifier, &y, &t, 2, out_of_range, None)),
        Some(LearnError::Shape { message: "misaligned AIPW cross-fit inputs" }),
        "a fold outside the count"
    );
    let mut half = t.clone();
    half[4] = 0.5;
    assert_eq!(
        learner_error(run(&regressor, &classifier, &y, &half, 2, folds.clone(), None)),
        Some(LearnError::Backend("AIPW treatment must be binary".into())),
        "a treatment that is not binary"
    );
    let mut not_finite = y.clone();
    not_finite[5] = f64::NAN;
    assert_eq!(
        learner_error(run(&regressor, &classifier, &not_finite, &t, 2, folds.clone(), None)),
        Some(LearnError::NonFinite { message: "AIPW targets must be finite" }),
        "a non-finite outcome"
    );
    assert_eq!(
        learner_error(run(&classifier, &regressor, &y, &t, 2, folds.clone(), None)),
        Some(LearnError::TaskMismatch {
            requested: PredictionTask::Regression,
            supported: PredictionTask::BinaryProbability,
        }),
        "learners in the wrong roles"
    );
    assert_eq!(
        run(&regressor, &classifier, &y, &t, 2, folds.clone(), Some(&ones)).err().and_then(
            |error| match error {
                antecedent::estimate::external_learner::AipwCrossFitError::WeightsUnsupported {
                    message,
                } => Some(message),
                _ => None,
            }
        ),
        Some("nuisance learner does not support sampling weights".to_owned()),
        "weights for learners that do not declare them"
    );
    refused(
        "weights of the wrong length",
        run(
            &weighted_regressor,
            &weighted_classifier,
            &y,
            &t,
            2,
            folds.clone(),
            Some(&ones[..n - 1]),
        ),
    );
    let negative: Vec<f64> = (0..n).map(|i| if i == 2 { -1.0 } else { 1.0 }).collect();
    refused(
        "a negative weight",
        run(&weighted_regressor, &weighted_classifier, &y, &t, 2, folds.clone(), Some(&negative)),
    );
    refused(
        "weights without mass",
        run(&weighted_regressor, &weighted_classifier, &y, &t, 2, folds, Some(&vec![0.0; n])),
    );
}

// -- predictive checks -------------------------------------------------------------------------

fn bayes_estimator() -> BayesianGComputationAte {
    BayesianGComputationAte {
        backend: BayesianBackendKind::ConjugateGaussian,
        n_draws: 100,
        seed: 2,
        prior_scale: 10.0,
        ..BayesianGComputationAte::new()
    }
}

fn bayes_problem(
    estimator: &BayesianGComputationAte,
    adjustment: &[VariableId],
) -> PreparedBayesianProblem {
    let n = 60;
    let t: Vec<f64> = (0..n).map(|i| f64::from(i % 2)).collect();
    let z: Vec<f64> = (0..n).map(|i| f64::from(i) * 0.05).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * t[i as usize] + 0.3 * z[i as usize] + 0.2 * (f64::from(i) * 3.0).sin())
        .collect();
    let data = admitted(
        "a three-column table",
        TabularData::from_f64_columns([
            ("t", t.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ]),
    );
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(adjustment.to_vec()),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(var(0), var(1));
    admitted("a prepared problem", estimator.prepare(&data, &estimand, &query))
}

#[test]
fn prior_sensitivity_uses_the_declared_grid_and_refuses_other_prior_modes() {
    use antecedent_validate::PriorSensitivity;

    let estimator = bayes_estimator();
    let problem = bayes_problem(&estimator, &[var(2)]);
    let status = IdentificationStatus::NonparametricallyIdentified;
    let ctx = ExecutionContext::for_tests(2);
    let grid =
        PriorSensitivity { scales: Arc::from([2.0, 5.0]), ..PriorSensitivity::standard_grid() };
    let mut workspace = BayesianGCompWorkspace::default();
    let (direct, posteriors) =
        PriorSensitivity::evaluate(&grid, &estimator, &problem, status, &mut workspace, &ctx)
            .unwrap();
    let (routed, _) = PriorSensitivity::evaluate_in_force(
        &grid,
        &estimator,
        &problem,
        status,
        &mut workspace,
        &ctx,
    )
    .unwrap();
    assert_eq!(posteriors.len(), 2);
    let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&direct.effect_means), bits(&routed.effect_means));
    let alphas = PriorSensitivity::standard_alpha_grid();
    assert!(
        PriorSensitivity::evaluate(&alphas, &estimator, &problem, status, &mut workspace, &ctx)
            .is_err()
    );
    assert!(
        PriorSensitivity::evaluate_in_force(
            &alphas,
            &estimator,
            &problem,
            status,
            &mut workspace,
            &ctx
        )
        .is_err()
    );
}

/// The prior and posterior predictive checks take their observation family from the estimator
/// (the conjugate backend always fits the Gaussian likelihood), run 200 simulations and take
/// their seed from the execution context; a prior check reports the simulations it was asked
/// for, a posterior check reports at most the draws the posterior holds and refuses none, and a
/// posterior that does not carry the problem's coefficients is refused.
#[test]
fn predictive_checks_take_their_family_and_seed_from_the_estimator_and_context() {
    let ctx = ExecutionContext::production_default(41);
    let other = ExecutionContext::production_default(42);
    let laplace = BayesianGComputationAte::new().with_likelihood(BayesLikelihood::BernoulliLogit);
    let conjugate =
        BayesianGComputationAte::conjugate().with_likelihood(BayesLikelihood::BernoulliLogit);

    let prior = PriorPredictiveCheck::for_estimator(&laplace, &ctx);
    let posterior = PosteriorPredictiveCheck::for_estimator(&laplace, &ctx);
    assert_eq!((prior.n_sims, posterior.n_sims), (200, 200));
    assert_eq!(prior.seed, ctx.rng.master_seed());
    assert_eq!(posterior.seed, ctx.rng.master_seed());
    assert_ne!(PriorPredictiveCheck::for_estimator(&laplace, &other).seed, prior.seed);
    assert_ne!(PosteriorPredictiveCheck::for_estimator(&laplace, &other).seed, posterior.seed);
    assert_eq!(prior.family, laplace.glm_family());
    assert_eq!(posterior.family, laplace.glm_family());
    let gaussian_prior = PriorPredictiveCheck::new();
    let gaussian_posterior = PosteriorPredictiveCheck::new();
    assert_ne!(prior.family, gaussian_prior.family, "a logit likelihood is not the Gaussian one");
    assert_ne!(posterior.family, gaussian_posterior.family);
    assert_eq!(
        PriorPredictiveCheck::for_estimator(&conjugate, &ctx).family,
        gaussian_prior.family,
        "the conjugate backend forces the Gaussian likelihood"
    );
    assert_eq!(
        PosteriorPredictiveCheck::for_estimator(&conjugate, &ctx).family,
        gaussian_posterior.family
    );

    // Running the checks.
    let estimator = bayes_estimator();
    let adjusted = bayes_problem(&estimator, &[var(2)]);
    let mut workspace = BayesianGCompWorkspace::default();
    let fitted = admitted(
        "a fitted posterior",
        estimator.fit(
            &adjusted,
            IdentificationStatus::NonparametricallyIdentified,
            &mut workspace,
            &ctx,
        ),
    );
    let prior_report = admitted(
        "a prior check",
        PriorPredictiveCheck::for_estimator(&estimator, &ctx)
            .with_n_sims(50)
            .check(&adjusted, &ctx),
    );
    assert!(matches!(prior_report.kind, PredictiveCheckKind::Prior));
    assert_eq!(prior_report.n_sims, 50);
    let posterior_check = PosteriorPredictiveCheck::for_estimator(&estimator, &ctx);
    let capped = admitted(
        "a posterior check below the draws held",
        posterior_check.clone().with_n_sims(50).check_with_context_kernel(&adjusted, &fitted, &ctx),
    );
    assert!(matches!(capped.kind, PredictiveCheckKind::Posterior));
    assert_eq!(capped.n_sims, 50);
    let all = admitted(
        "a posterior check above the draws held",
        posterior_check
            .clone()
            .with_n_sims(1_000_000)
            .check_with_context_kernel(&adjusted, &fitted, &ctx),
    );
    assert!(usize::try_from(all.n_sims).is_ok_and(|n| n <= 100), "at most the posterior draws");
    assert_eq!(
        posterior_check
            .clone()
            .with_n_sims(0)
            .check_with_context_kernel(&adjusted, &fitted, &ctx)
            .err(),
        Some(antecedent_validate::ValidationError::Refused {
            message: "no posterior draws for PPC".to_owned(),
        }),
        "no posterior draws"
    );
}
