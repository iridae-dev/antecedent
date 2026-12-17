//! Input types and artifact formats refuse what their constructors and consumers document.
//!
//! Two groups of rules, each stated from the documentation of the entry it exercises and
//! checked on constructed inputs; no expected value comes from an earlier output:
//!
//! * an input type refuses a value outside its stated domain (a prior whose moments no
//!   distribution has, a rate outside `[0, 1]`, a reporting scale that is not declared, an edge
//!   from the future into the past, a dependence that was never declared) and admits the control
//!   input that differs only in that value;
//! * a sealed decision, schedule or causal payload artifact is admitted under the identity the
//!   consumer retained, and a stale identity, other evidence under the same terminal, a
//!   re-sealed edit, truncated bytes or bytes of another kind are refused with a typed error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Debug;
use std::io::Cursor;
use std::num::NonZeroU32;

use antecedent::analysis::events::HawkesParameters;
use antecedent::inference::measurement_error::{
    BinaryErrorRates, DetectionData, DetectionDeclaration, DetectionFunction,
    ExposureErrorStructure, ExposureOutcomeCounts, FalsePositiveRate, LatentClassConstraints,
    LatentClassData, LatentClassSettings,
};
use antecedent::inference::{BetaHyperparameters, GammaHyperparameters, KernelFamily};
use antecedent_contract::joint_law_rule::{
    InputAlignment, InputRole, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, RequestedReading, check_propagation,
};
use antecedent_contract::mechanism_composition::{
    MECHANISM_VALUE_FUNCTIONAL, MechanismCompositionDeclaration, MechanismDeclaration,
    MechanismOriginKind, UncertaintyRoute, check_mechanism_composition,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, Lag, NodeRef, SupportStatus, VariableId};
use antecedent_design::composition_bundle::{
    BundleLimits, BundleNode, CompositionBundle, NodeKind, NodeSource,
};
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, DeclaredExclusion, StructuralPolicy, SupportRule, UncertaintyKind,
    UncertaintyRequirement, UtilityExpr,
};
use antecedent_design::decision_reliability::{McEstimate, StandardErrorMethod};
use antecedent_design::decision_robust_artifact::{
    AdmissibleContractArtifact, RobustResultArtifact, admissible_contract_from_json_refusal,
    admissible_contract_to_json,
};
use antecedent_design::decision_robustness::{
    AtomSupport, ClaimProfile, RobustDecisionResult, evaluate_robust,
};
use antecedent_design::decision_structural::{
    AtomEvidence, AtomStatus, StructuralAtom, evaluate_structural,
};
use antecedent_design::decision_structural_artifact::StructuralResultArtifact;
use antecedent_design::intervention_schedule_decision::{
    CompiledScheduleEvidence, IntegratedScheduleBundle, PreparedIntegratedScheduleDecision,
    ScheduleBundleError, ScheduleDecisionDeclaration, ScheduleDecisionError, ScheduleEvidence,
    ScheduleSourceFit, ScheduleSourceSubject, ScheduleStructure, ScheduleTargetCohort,
    compile_program_schedule_bundle, consume_program_schedule_bundle,
    consume_program_schedule_bundle_expecting, inspect_program_schedule_bundle,
};
use antecedent_design::transport_sensitivity::{
    TransportRoute, TransportSensitivityRefusal, TransportSensitivitySpec, ViolationFamily,
    transport_assumption_range,
};
use antecedent_estimate::dose_grid_functional::{
    ClaimSet, DoseDesign, DoseFunctional, DoseGridRequest,
    estimate_dose_grid_functional_with_context,
};
use antecedent_estimate::joint_panel::PanelResponse;
use antecedent_estimate::measurement::{
    ExposureErrorDeclaration, ExposureMeasurement, RatePair,
    correct_detection_dependent_prevalence, correct_exposure_misclassification, fit_repeat_codings,
};
use antecedent_estimate::{
    AdjustedEstimate, MeanPair, ReportingScale, compare_raw_adjusted, transform_mean_pair,
};
use antecedent_graph::{GraphError, TemporalDag};
use antecedent_io::dose_grid_functional_artifact::{
    DoseClaimsWire, DoseFunctionalWire, DoseGridArtifactWire, DoseGridConsumeLimits,
    DoseGridRequestWire,
};
use antecedent_io::mechanism_discrepancy_artifact::{
    MeasurementWire, MechanismDiscrepancyArtifact, MechanismDiscrepancyRequestWire, ParentWire,
    PopulationWire,
};
use antecedent_io_core::artifact_codec::{
    ArtifactContainer, OutSection, container_kind, encode_container,
};
use antecedent_io_core::causal_artifact::{
    CausalPayloadHeader, CausalPayloadKind, CausalPayloadWire, decode_causal_payload_artifact,
    decode_causal_payload_artifact_expecting, encode_causal_payload_artifact,
};
use antecedent_io_core::convert::{from_cbor, to_cbor};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::propagation_chain_record::{
    PropagationChainLimits, PropagationChainRecordWire,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_io_core::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};
use antecedent_io_core::{
    ArtifactKind, ArtifactReader, CausalQueryWire, ResponseQueryWire, SectionBytes,
    section_descriptor,
};
use antecedent_validate::predictive_assessment::ScoreKind;
use antecedent_validate::{MsmWeightPeriod, msm_parameter_fit_refitting_weights};

fn ctx() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

fn id(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// The control input was admitted; its value.
fn admitted<T, E: Debug>(what: &str, result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: the control was refused: {error:?}"),
    }
}

fn refused<T, E>(what: &str, result: Result<T, E>) {
    assert!(result.is_err(), "{what}: was admitted");
}

fn refused_with<T, E: Debug>(what: &str, result: Result<T, E>, needle: &str) {
    let refusal = result.err().map(|error| format!("{error:?}"));
    assert_eq!(
        refusal.as_deref().map(|text| text.contains(needle)),
        Some(true),
        "{what}: expected refusal containing `{needle}`, got {refusal:?}"
    );
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

// -- prior hyperparameters and kernel names ----------------------------------------------------

/// A Beta prior needs a mean strictly inside `(0, 1)` and a variance below `mean (1 - mean)`; a
/// Gamma prior a positive mean and variance; a shape or rate that is not positive is no prior; a
/// kernel family is one of the three declared names.
#[test]
fn prior_hyperparameters_and_kernel_names_are_refused_outside_their_domain() {
    let beta = admitted("beta moments", BetaHyperparameters::from_moments(0.5, 0.05));
    assert!(close(beta.mean(), 0.5) && close(beta.variance(), 0.05));
    // A mean outside (0, 1) is refused as a mean, before its variance is read.
    for mean in [0.0, 1.0, -0.5, f64::NAN] {
        refused_with(
            "beta moments",
            BetaHyperparameters::from_moments(mean, 0.1),
            "mean must be finite and strictly inside (0, 1)",
        );
    }
    for (mean, variance) in [
        (0.0, 0.1),
        (1.0, 0.1),
        (-0.5, 0.1),
        (f64::NAN, 0.1),
        (0.5, 0.0),
        (0.5, -0.1),
        (0.5, 0.25),
        (0.5, 0.3),
        (0.5, f64::NAN),
    ] {
        refused("beta moments", BetaHyperparameters::from_moments(mean, variance));
    }
    admitted("beta mean and strength", BetaHyperparameters::from_mean_and_ess(0.3, 4.0));
    refused("beta negative strength", BetaHyperparameters::from_mean_and_ess(0.3, -1.0));
    refused("beta mean at the boundary", BetaHyperparameters::from_mean_and_ess(1.0, 4.0));
    admitted("beta shapes", BetaHyperparameters { alpha: 2.0, beta: 3.0 }.validate());
    for (alpha, beta) in
        [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (f64::NAN, 1.0), (1.0, f64::INFINITY)]
    {
        assert_eq!(
            BetaHyperparameters { alpha, beta }.validate().err(),
            Some(antecedent_prob::ProbError::InvalidPrior {
                message: "Beta shapes must be finite and > 0"
            })
        );
    }

    let gamma = admitted("gamma moments", GammaHyperparameters::from_moments(2.0, 4.0));
    assert!(close(gamma.mean(), 2.0) && close(gamma.variance(), 4.0));
    for (mean, variance) in
        [(0.0, 1.0), (-1.0, 1.0), (f64::NAN, 1.0), (2.0, 0.0), (2.0, -1.0), (2.0, f64::NAN)]
    {
        refused("gamma moments", GammaHyperparameters::from_moments(mean, variance));
    }
    admitted("gamma mean and strength", GammaHyperparameters::from_mean_and_ess(2.0, 3.0));
    refused("gamma negative strength", GammaHyperparameters::from_mean_and_ess(2.0, -1.0));
    admitted("gamma shapes", GammaHyperparameters { shape: 1.5, rate: 0.5 }.validate());
    for (shape, rate) in [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (1.0, f64::NAN)] {
        refused("gamma shapes", GammaHyperparameters { shape, rate }.validate());
    }

    for family in [KernelFamily::Gaussian, KernelFamily::Epanechnikov, KernelFamily::Tricube] {
        assert_eq!(admitted("a declared kernel", KernelFamily::parse(family.id())), family);
    }
    for name in ["boxcar", "Gaussian", "", "gaussian "] {
        assert_eq!(
            KernelFamily::parse(name).err(),
            Some(antecedent_prob::transport::TransportError::InvalidWeights {
                message: "unknown kernel family; use gaussian, epanechnikov or tricube",
            })
        );
    }
}

// -- measurement inputs ------------------------------------------------------------------------

fn latent_codings(units: usize) -> Vec<u8> {
    let mut codings = Vec::with_capacity(units * 3);
    for unit in 0..units {
        let level = (unit % 2) as u8;
        for coding in 0..3 {
            let flipped = (unit * 7 + coding * 3 + unit / 2) % 10 == 0;
            codings.push(if flipped { 1 - level } else { level });
        }
    }
    codings
}

/// Recorded detections need a covariate of the same length, finite and non-empty; a detection
/// net of false positives must clear the declared floor; exposure counts need a positive stratum
/// total no smaller than the exposed count; rates outside `[0, 1]` and an uninformative
/// indicator are refused; latent-class settings need at least one start and a positive
/// tolerance.
#[test]
fn measurement_inputs_are_refused_when_shapes_or_rates_do_not_identify() {
    let detected: Vec<bool> = (0..20).map(|i| i % 3 == 0).collect();
    let covariate: Vec<f64> = (0..20).map(|i| f64::from(i) / 10.0 - 1.0).collect();
    let logistic = DetectionDeclaration::Full(DetectionFunction::Logistic {
        intercept: 0.5,
        slope: 1.0,
        intercept_variance: 0.0,
        covariance: 0.0,
        slope_variance: 0.0,
    });
    let data = DetectionData { detected: &detected, covariate: &covariate };
    let run = |data: &DetectionData<'_>, fp: &FalsePositiveRate, floor: f64| {
        correct_detection_dependent_prevalence(data, &logistic, fp, floor, &ctx())
    };
    admitted("detection control", run(&data, &FalsePositiveRate::NONE, 0.05));
    let short = DetectionData { detected: &detected, covariate: &covariate[..19] };
    let refusal = run(&short, &FalsePositiveRate::NONE, 0.05).err();
    assert_eq!(
        refusal.map(|e| (e.code, e.detail, e.message)),
        Some((
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::measurement_model::INPUT_INVALID,
            "shape error: detections and covariate differ in length".to_owned(),
        ))
    );
    let empty = DetectionData { detected: &[], covariate: &[] };
    refused("no detections", run(&empty, &FalsePositiveRate::NONE, 0.05));
    let mut with_nan = covariate.clone();
    with_nan[3] = f64::NAN;
    let nan = DetectionData { detected: &detected, covariate: &with_nan };
    refused("a non-finite covariate", run(&nan, &FalsePositiveRate::NONE, 0.05));
    for floor in [0.0, 1.0, -0.1, f64::NAN] {
        let refusal = run(&data, &FalsePositiveRate::NONE, floor).err();
        assert_eq!(
            refusal.map(|e| (e.code, e.detail, e.message)),
            Some((
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::measurement_model::INPUT_INVALID,
                "invalid parameter: minimum net detection must lie in (0, 1)".to_owned(),
            ))
        );
    }
    for rate in [1.0, -0.1, 1.5] {
        let fp = FalsePositiveRate { rate, variance: 0.0 };
        refused("a false-positive rate outside [0, 1)", run(&data, &fp, 0.05));
    }

    let counts =
        ExposureOutcomeCounts { exposed_cases: 30, cases: 50, exposed_controls: 10, controls: 50 };
    let rates =
        |sensitivity, specificity| BinaryErrorRates::new(sensitivity, specificity, 0.0, 0.0);
    let shared = ExposureErrorStructure::Shared(admitted("exposure rates", rates(0.9, 0.95)));
    let correct = |counts: &ExposureOutcomeCounts, structure: &ExposureErrorStructure, floor| {
        correct_exposure_misclassification(counts, structure, floor, &ctx())
    };
    admitted("exposure control", correct(&counts, &shared, 0.1));
    let too_many = ExposureOutcomeCounts { exposed_cases: 51, ..counts };
    refused_with(
        "more exposed cases than cases",
        correct(&too_many, &shared, 0.1),
        "stratum total",
    );
    let no_controls = ExposureOutcomeCounts { exposed_controls: 0, controls: 0, ..counts };
    refused_with("an empty control stratum", correct(&no_controls, &shared, 0.1), "stratum total");
    let uninformative = ExposureErrorStructure::Shared(admitted("exposure rates", rates(0.5, 0.5)));
    refused("an indicator with no Youden margin", correct(&counts, &uninformative, 0.1));
    for floor in [0.0, 1.0, f64::NAN] {
        refused("a Youden floor outside (0, 1)", correct(&counts, &shared, floor));
    }
    for (sensitivity, specificity) in [(1.2, 0.9), (0.9, -0.1), (f64::NAN, 0.9)] {
        refused("rates outside [0, 1]", rates(sensitivity, specificity));
    }
    refused("a negative rate variance", BinaryErrorRates::new(0.9, 0.9, -1.0, 0.0));

    let units = 40;
    let codings = latent_codings(units);
    let latent = LatentClassData {
        codings: &codings,
        units,
        coding_count: 3,
        categories: 2,
        latent_levels: 2,
    };
    let constraints = LatentClassConstraints::default();
    let fit = |settings: &LatentClassSettings| {
        fit_repeat_codings(&latent, &constraints, settings, &ctx())
    };
    admitted("latent-class control", fit(&LatentClassSettings::default()));
    let base = LatentClassSettings::default();
    for settings in [
        LatentClassSettings { starts: 0, ..base },
        LatentClassSettings { max_iterations: 0, ..base },
        LatentClassSettings { tolerance: 0.0, ..base },
        LatentClassSettings { tolerance: f64::NAN, ..base },
        LatentClassSettings { min_separation: 1.0, ..base },
        LatentClassSettings { min_separation: -0.5, ..base },
    ] {
        let refusal = fit(&settings).err();
        assert_eq!(
            refusal.map(|e| (e.code, e.detail, e.message)),
            Some((
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::measurement_model::INPUT_INVALID,
                "invalid parameter: invalid latent-class settings".to_owned(),
            ))
        );
    }
}

/// The identity of a declared exposure measurement binds its kind and every recorded value:
/// listing the same values again is the same identity, one changed value or a changed floor is
/// another.
#[test]
fn an_exposure_measurement_identity_binds_its_kind_and_every_recorded_value() {
    let recorded: Vec<bool> = (0..12).map(|i| i % 3 == 0).collect();
    let rates = admitted("rate pair", RatePair::declared(0.9, 0.95, 0.0, 0.0));
    let misclassified = |recorded: Vec<bool>, min_youden: f64| ExposureMeasurement::Misclassified {
        recorded,
        error: ExposureErrorDeclaration::Shared(rates.clone()),
        min_youden,
    };
    let base = misclassified(recorded.clone(), 0.1);
    assert_eq!(base.identity(), misclassified(recorded.clone(), 0.1).identity());
    assert_eq!(base.units(), recorded.len());
    for index in 0..recorded.len() {
        let mut flipped = recorded.clone();
        flipped[index] = !flipped[index];
        assert_ne!(base.identity(), misclassified(flipped, 0.1).identity(), "value {index}");
    }
    assert_ne!(base.identity(), misclassified(recorded.clone(), 0.2).identity());

    let probability: Vec<f64> = (0..12).map(|i| 0.1 + f64::from(i) / 20.0).collect();
    let soft = ExposureMeasurement::Soft { probability: probability.clone() };
    assert_eq!(
        soft.identity(),
        ExposureMeasurement::Soft { probability: probability.clone() }.identity()
    );
    assert_ne!(soft.identity(), base.identity(), "another kind of declaration");
    for index in 0..probability.len() {
        let mut changed = probability.clone();
        changed[index] += 0.01;
        assert_ne!(
            soft.identity(),
            ExposureMeasurement::Soft { probability: changed }.identity(),
            "value {index}"
        );
    }
}

// -- descriptive comparison --------------------------------------------------------------------

/// The raw contrast is set beside an adjusted estimate of the same coding only: a difference of
/// means at active 1 against control 0 for all observed rows. A reporting scale is one of the
/// four declared names, and a transform outside a scale's domain is refused.
#[test]
fn a_descriptive_comparison_refuses_other_codings_other_populations_and_undeclared_scales() {
    let outcome = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let treatment = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let compare =
        |adjusted: AdjustedEstimate| compare_raw_adjusted(&outcome, &treatment, adjusted, &ctx());
    let comparison =
        admitted("comparison control", compare(AdjustedEstimate::mean_difference(2.5, Some(0.5))));
    assert!(close(comparison.gap, 0.5), "raw 3 less adjusted 2.5");
    let coding = antecedent_core::reason_details::descriptive_comparison::ESTIMAND_CODING_MISMATCH;
    let log_scale = AdjustedEstimate {
        estimate: 1.0,
        se: None,
        active: 1.0,
        control: 0.0,
        scale: ReportingScale::LogRiskRatio,
        all_observed_population: true,
    };
    refused_with("another scale", compare(log_scale), coding);
    let all_observed = AdjustedEstimate { scale: ReportingScale::MeanDifference, ..log_scale };
    refused_with(
        "another active level",
        compare(AdjustedEstimate { active: 2.0, ..all_observed }),
        coding,
    );
    refused_with(
        "another control level",
        compare(AdjustedEstimate { control: 0.5, ..all_observed }),
        coding,
    );
    admitted("a difference of means at 1 against 0", compare(all_observed));
    refused_with(
        "another target population",
        compare(AdjustedEstimate { all_observed_population: false, ..all_observed }),
        antecedent_core::reason_details::descriptive_comparison::POPULATION_NOT_ALL_OBSERVED,
    );
    refused(
        "a non-finite estimate",
        compare(AdjustedEstimate { estimate: f64::NAN, ..all_observed }),
    );
    refused(
        "a negative standard error",
        compare(AdjustedEstimate { se: Some(-1.0), ..all_observed }),
    );

    for scale in [
        ReportingScale::MeanDifference,
        ReportingScale::RiskDifference,
        ReportingScale::LogRiskRatio,
        ReportingScale::LogOddsRatio,
    ] {
        assert_eq!(admitted("a declared scale", ReportingScale::parse(scale.name())), scale);
    }
    for name in ["odds", "Mean_Difference", "", "risk difference"] {
        refused_with(
            "an undeclared scale",
            ReportingScale::parse(name),
            antecedent_core::reason_details::descriptive_comparison::SCALE_NOT_SUPPORTED,
        );
    }
    let domain = antecedent_core::reason_details::descriptive_comparison::TRANSFORM_DOMAIN;
    admitted(
        "an interior pair",
        transform_mean_pair(&MeanPair::new(0.5, 0.25, None), &[ReportingScale::LogRiskRatio]),
    );
    refused_with(
        "a zero control mean",
        transform_mean_pair(&MeanPair::new(0.5, 0.0, None), &[ReportingScale::LogRiskRatio]),
        domain,
    );
    refused_with(
        "a mean outside [0, 1]",
        transform_mean_pair(&MeanPair::new(1.5, 0.25, None), &[ReportingScale::RiskDifference]),
        domain,
    );
    refused_with(
        "a boundary mean",
        transform_mean_pair(&MeanPair::new(1.0, 0.25, None), &[ReportingScale::LogOddsRatio]),
        domain,
    );
    refused("no scale declared", transform_mean_pair(&MeanPair::new(0.5, 0.25, None), &[]));
}

// -- transport sensitivity ---------------------------------------------------------------------

fn target_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn sensitivity_spec() -> TransportSensitivitySpec {
    TransportSensitivitySpec {
        route: TransportRoute::StatisticalTransport,
        quantity: target_quantity(),
        point_value: 0.4,
        family: ViolationFamily::AdditiveShift { bound: 0.2 },
        grid_points: 5,
        source_population: "source".into(),
        target_population: "target".into(),
        query_binding: "query".into(),
        provider_snapshot: "snapshot".into(),
        causal_contract_id: "contract".into(),
    }
}

/// The assumption range of a transported point value needs a route with a scalar premise, a
/// finite point, a positive bound, a grid of at least two points, a target distinct from the
/// source with the quantity stated in it, and no blank identity.
#[test]
fn a_transport_sensitivity_spec_is_refused_outside_its_stated_domain() {
    let range = admitted("sensitivity control", transport_assumption_range(&sensitivity_spec()));
    assert_eq!(range.grid().len(), 5);
    assert!(close(*range.grid().last().expect("a grid"), 0.2));
    assert!(close(range.lower()[0], 0.4) && close(range.upper()[0], 0.4), "no shift at the point");
    assert!(close(range.lower()[4], 0.2) && close(range.upper()[4], 0.6));

    let with = |edit: &dyn Fn(&mut TransportSensitivitySpec)| {
        let mut spec = sensitivity_spec();
        edit(&mut spec);
        transport_assumption_range(&spec)
    };
    let err = |what: &str, edit: &dyn Fn(&mut TransportSensitivitySpec)| {
        with(edit).err().unwrap_or_else(|| panic!("{what}: was admitted"))
    };
    assert!(matches!(
        err("a structural premise", &|s| s.route = TransportRoute::DiscoveredStructure),
        TransportSensitivityRefusal::NoScalarFamily { .. }
    ));
    assert!(matches!(
        err("a non-finite point", &|s| s.point_value = f64::NAN),
        TransportSensitivityRefusal::NonFinitePoint
    ));
    for bound in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            err("a bound that is not finite and positive", &|s| {
                s.family = ViolationFamily::AdditiveShift { bound };
            }),
            TransportSensitivityRefusal::InvalidBound
        ));
    }
    // Probe the one-point boundary before zero so an omitted minimum
    // check exposes the invalid range before any zero-length arithmetic.
    for points in [1, 0, 1_000_000_000] {
        assert_eq!(
            with(&|s| s.grid_points = points).err(),
            Some(TransportSensitivityRefusal::InvalidGrid { points }),
            "sensitivity_grid_bounds"
        );
    }
    assert!(matches!(
        err("a proportional shift of zero", &|s| {
            s.point_value = 0.0;
            s.family = ViolationFamily::ProportionalShift { bound: 0.2 };
        }),
        TransportSensitivityRefusal::ProportionalAtZero
    ));
    assert_eq!(
        with(&|s| s.source_population = "target".into()).err(),
        Some(TransportSensitivityRefusal::NotTransported)
    );
    assert_eq!(
        with(&|s| s.quantity.population_id = "source".into()).err(),
        Some(TransportSensitivityRefusal::QuantityNotInTarget {
            quantity_population: "source".into(),
            target_population: "target".into(),
        })
    );
    for blank in 0..5 {
        assert!(matches!(
            err("a blank identity", &|s| match blank {
                0 => s.source_population = " ".into(),
                1 => s.target_population = String::new(),
                2 => s.query_binding = String::new(),
                3 => s.provider_snapshot = " ".into(),
                _ => s.causal_contract_id = String::new(),
            }),
            TransportSensitivityRefusal::BlankIdentity(_)
        ));
    }
}

// -- mechanism composition and propagation -----------------------------------------------------

fn quantity(variable: &str, role: QuantityRole) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role,
        units: "kg".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: MECHANISM_VALUE_FUNCTIONAL.into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn mechanism(
    variable: &str,
    role: QuantityRole,
    parents: &[(&str, QuantityRole)],
) -> MechanismDeclaration {
    MechanismDeclaration {
        output: quantity(variable, role),
        parents: parents.iter().map(|(p, r)| quantity(p, *r)).collect(),
        conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
        origin: MechanismOriginKind::Fitted,
        artifact_id: format!("fit:{variable}"),
        evidence_id: format!("data:{variable}"),
        latent_causes: Vec::new(),
    }
}

fn composition(
    dependence: antecedent_contract::DependenceDeclaration,
) -> MechanismCompositionDeclaration {
    MechanismCompositionDeclaration {
        target_population_id: "target".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![
            mechanism("x", QuantityRole::Treatment, &[]),
            mechanism("m", QuantityRole::Mediator, &[("x", QuantityRole::Treatment)]),
            mechanism(
                "y",
                QuantityRole::Outcome,
                &[("x", QuantityRole::Treatment), ("m", QuantityRole::Mediator)],
            ),
        ],
        edges: vec![("x".into(), "m".into()), ("x".into(), "y".into()), ("m".into(), "y".into())],
        admissions: Vec::new(),
        dependence,
        admit_declared_mechanisms: false,
    }
}

/// Unknown dependence between mechanism estimates is never converted into independence: the
/// composition is coherent but its uncertainty route is closed. Independence needs a
/// justification and distinct evidence, and each declared dependence is part of the plan's
/// identity.
#[test]
fn an_undeclared_dependence_between_mechanisms_never_becomes_independence() {
    use antecedent_contract::DependenceDeclaration as Dependence;
    let plan_of = |dependence: Dependence| check_mechanism_composition(&composition(dependence));
    let unknown = admitted("unknown dependence", plan_of(Dependence::Unknown));
    assert!(matches!(unknown.uncertainty_route(), UncertaintyRoute::Closed(_)));
    let routes = [
        (
            Dependence::IndependentByDesign { justification: "disjoint trials".into() },
            "declared_independent_by_design",
        ),
        (Dependence::AlignedJointLaw { law_id: "law-1".into() }, "aligned_joint_law"),
        (Dependence::CrossCovariance, "declared_cross_covariance"),
    ];
    let mut identities = vec![unknown.identity_hex()];
    for (dependence, name) in routes {
        let plan = admitted("a declared dependence", plan_of(dependence));
        assert_eq!(plan.uncertainty_route(), UncertaintyRoute::Declared(name));
        identities.push(plan.identity_hex());
    }
    identities.sort();
    identities.dedup();
    assert_eq!(identities.len(), 4, "every declared dependence is another identity");

    let missing = plan_of(Dependence::IndependentByDesign { justification: "  ".into() }).err();
    assert_eq!(missing.map(|items| items.into_iter().map(|item| item.detail).collect::<Vec<_>>()),
        Some(vec![antecedent_core::reason_details::mechanism_composition::POSTERIOR_DEPENDENCE_INDEPENDENCE_UNJUSTIFIED.to_owned()]));
    let mut shared =
        composition(Dependence::IndependentByDesign { justification: "disjoint".into() });
    shared.mechanisms[1].evidence_id = shared.mechanisms[0].evidence_id.clone();
    refused("independence over one evidence identity", check_mechanism_composition(&shared));
}

fn input(id: &str, evidence: &str, alignment: InputAlignment) -> PropagationInput {
    PropagationInput {
        id: id.into(),
        evidence_id: evidence.into(),
        role: InputRole::Estimate,
        alignment,
    }
}

fn aligned(alignment: &str) -> InputAlignment {
    InputAlignment::Aligned { alignment_id: alignment.into() }
}

/// Composed uncertainty needs a declared dependence: unknown dependence is refused, independence
/// only over distinct evidence, a nonlinear operation needs an aligned joint law with one
/// alignment identity, and a composed quantity carries no interval or posterior reading.
#[test]
fn a_propagation_request_is_refused_without_a_declared_dependence() {
    let request = |operation, inputs: Vec<PropagationInput>, dependence, reading| {
        PropagationRequest { operation, inputs, dependence, reading }
    };
    let marginals = || {
        vec![
            input("a", "evidence-1", InputAlignment::IndependentMarginals),
            input("b", "evidence-2", InputAlignment::IndependentMarginals),
        ]
    };
    let point = RequestedReading::Point;
    admitted(
        "distinct evidence declared independent",
        check_propagation(&request(
            PropagationOperation::Sum,
            marginals(),
            PropagationDependence::DeclaredIndependent,
            point,
        )),
    );
    refused(
        "unknown dependence",
        check_propagation(&request(
            PropagationOperation::Sum,
            marginals(),
            PropagationDependence::Unknown,
            point,
        )),
    );
    let same_evidence = vec![
        input("a", "evidence-1", InputAlignment::IndependentMarginals),
        input("b", "evidence-1", InputAlignment::IndependentMarginals),
    ];
    refused(
        "one evidence identity declared independent",
        check_propagation(&request(
            PropagationOperation::Sum,
            same_evidence,
            PropagationDependence::DeclaredIndependent,
            point,
        )),
    );
    refused(
        "a product declared independent",
        check_propagation(&request(
            PropagationOperation::Product,
            marginals(),
            PropagationDependence::DeclaredIndependent,
            point,
        )),
    );
    refused(
        "a product under a covariance",
        check_propagation(&request(
            PropagationOperation::Product,
            marginals(),
            PropagationDependence::Covariance { id: "cov".into() },
            point,
        )),
    );
    let joint = |first: &str, second: &str| {
        vec![input("a", "evidence-1", aligned(first)), input("b", "evidence-2", aligned(second))]
    };
    admitted(
        "one alignment identity",
        check_propagation(&request(
            PropagationOperation::Product,
            joint("law", "law"),
            PropagationDependence::AlignedJointLaw,
            point,
        )),
    );
    let mismatch = check_propagation(&request(
        PropagationOperation::Product,
        joint("law", "other"),
        PropagationDependence::AlignedJointLaw,
        point,
    ))
    .err();
    assert_eq!(
        mismatch.map(|error| (error.detail, error.offending, error.expected, error.supplied)),
        Some((
            "joint_law_propagation.alignment_mismatch".into(),
            Some("b".into()),
            Some("law".into()),
            Some("other".into())
        ))
    );
    refused(
        "index pairing of independent marginals",
        check_propagation(&request(
            PropagationOperation::Product,
            marginals(),
            PropagationDependence::AlignedJointLaw,
            point,
        )),
    );
    for reading in [RequestedReading::Interval, RequestedReading::Posterior] {
        refused(
            "a closed reading",
            check_propagation(&request(
                PropagationOperation::Sum,
                joint("law", "law"),
                PropagationDependence::AlignedJointLaw,
                reading,
            )),
        );
    }
    let duplicate =
        vec![input("a", "evidence-1", aligned("law")), input("a", "evidence-2", aligned("law"))];
    let repeated = check_propagation(&request(
        PropagationOperation::Sum,
        duplicate,
        PropagationDependence::AlignedJointLaw,
        point,
    ))
    .err();
    assert_eq!(
        repeated.map(|error| (error.code, error.detail, error.offending)),
        Some((
            antecedent_core::reason_code!("invalid_argument"),
            "joint_law_propagation.invalid_request".into(),
            Some("a".into())
        ))
    );
    refused(
        "one input for a combination",
        check_propagation(&request(
            PropagationOperation::Sum,
            vec![input("a", "evidence-1", aligned("law"))],
            PropagationDependence::AlignedJointLaw,
            point,
        )),
    );
}

// -- mechanism discrepancy request -------------------------------------------------------------

fn population(label: &str, slope: f64, yty: f64) -> PopulationWire {
    PopulationWire {
        label: label.into(),
        measurement: MeasurementWire {
            node: "y".into(),
            node_unit: "kg".into(),
            parents: vec![ParentWire { name: "x".into(), unit: "kg".into() }],
            protocol_id: "protocol".into(),
        },
        n: 50,
        xtx: vec![50.0, 0.0, 0.0, 50.0],
        xty: vec![0.0, 50.0 * slope],
        yty,
    }
}

fn discrepancy_request(dependence: &str, alpha: f64) -> MechanismDiscrepancyRequestWire {
    MechanismDiscrepancyRequestWire {
        source: population("source", 0.5, 50.0),
        target: population("target", 0.8, 100.0),
        compare_intercept: false,
        alpha,
        power: 0.8,
        dependence: dependence.into(),
    }
}

/// A discrepancy diagnostic runs only for independent samples at a level inside `(0, 1)`:
/// unknown or shared-unit dependence, an unspelled dependence and an invalid level are refused.
#[test]
fn a_mechanism_discrepancy_request_refuses_undeclared_dependence_and_invalid_levels() {
    admitted(
        "independent samples",
        MechanismDiscrepancyArtifact::seal(&discrepancy_request("independent", 0.05)),
    );
    for dependence in ["unknown", "shared_units"] {
        refused(
            "a dependence that does not run",
            MechanismDiscrepancyArtifact::seal(&discrepancy_request(dependence, 0.05)),
        );
    }
    for dependence in ["bogus", ""] {
        refused_with(
            "an unspelled dependence",
            MechanismDiscrepancyArtifact::seal(&discrepancy_request(dependence, 0.05)),
            "unknown dependence kind",
        );
    }
    for alpha in [0.0, 1.0, 1.5, -0.1, f64::NAN] {
        refused(
            "a level outside (0, 1)",
            MechanismDiscrepancyArtifact::seal(&discrepancy_request("independent", alpha)),
        );
    }
}

// -- binary instrument law ---------------------------------------------------------------------

/// An observed binary-instrument law has finite non-negative cells that sum to one within each
/// instrument arm; a law no response-type distribution reproduces has no sharp bounds.
#[test]
#[allow(deprecated, reason = "the bounds entry is the consumer of the law's rule")]
fn a_binary_iv_law_refuses_cells_that_are_not_a_law_within_each_arm() {
    use antecedent::identify::{BinaryIvLaw, binary_iv_ate_bounds};
    let law = BinaryIvLaw { cells: [[0.3, 0.2, 0.2, 0.3], [0.2, 0.3, 0.3, 0.2]] };
    admitted("a law", law.validate());
    admitted("its bounds", binary_iv_ate_bounds(law));
    for cells in [
        [[0.3, 0.2, 0.2, 0.2], [0.2, 0.3, 0.3, 0.2]],
        [[0.3, 0.2, 0.2, 0.3], [0.2, 0.3, 0.3, 0.3]],
        [[-0.1, 0.4, 0.4, 0.3], [0.2, 0.3, 0.3, 0.2]],
        [[f64::NAN, 0.2, 0.2, 0.3], [0.2, 0.3, 0.3, 0.2]],
    ] {
        assert_eq!(
            BinaryIvLaw { cells }.validate().err(),
            Some(antecedent_identify::IdentificationError::UnsupportedQuery {
                message: "binary-IV cells must be finite, non-negative, and sum to one by Z arm",
            })
        );
        refused("bounds of cells that are not a law", binary_iv_ate_bounds(BinaryIvLaw { cells }));
    }
    let normalized = BinaryIvLaw { cells: [[0.05, 0.8, 0.05, 0.1], [0.05, 0.1, 0.05, 0.8]] };
    admitted("a normalized law", normalized.validate());
}

// -- temporal graph edges ----------------------------------------------------------------------

/// A temporal graph holds lagged nodes only, runs edges from the past toward the present, and
/// refuses a contemporaneous self-edge, a repeated edge, a cycle and an unknown node.
#[test]
fn a_temporal_graph_refuses_edges_that_run_from_the_future_or_close_a_cycle() {
    let mut dag = TemporalDag::empty();
    let x_now = admitted("a lagged node", dag.add_lagged(id(0), Lag::CONTEMPORANEOUS));
    let y_now = admitted("a lagged node", dag.add_lagged(id(1), Lag::CONTEMPORANEOUS));
    let one = NonZeroU32::new(1).expect("a positive lag");
    let x_past = admitted("a lagged node", dag.add_lagged(id(0), Lag::historical(one)));
    assert!(matches!(
        dag.add_node(NodeRef::Static(id(2))),
        Err(GraphError::InvalidEndpoints { .. })
    ));

    admitted("past to present", dag.insert_directed(x_past, x_now));
    assert!(matches!(dag.insert_directed(x_past, x_now), Err(GraphError::DuplicateEdge { .. })));
    assert!(matches!(dag.insert_directed(x_now, x_past), Err(GraphError::FutureToPast { .. })));
    assert!(matches!(
        dag.insert_directed(x_now, x_now),
        Err(GraphError::ContemporaneousSelfEdge { .. })
    ));
    admitted("an edge within the present", dag.insert_directed(x_now, y_now));
    assert!(matches!(dag.insert_directed(y_now, x_now), Err(GraphError::Cycle { .. })));
    assert!(matches!(
        dag.insert_directed(x_now, antecedent_graph::DenseNodeId::from_raw(99)),
        Err(GraphError::UnknownNode { .. })
    ));
    assert_eq!(dag.edges().count(), 2, "a refused edge is never inserted");
}

// -- dose grid ---------------------------------------------------------------------------------

/// A dose-grid row refuses an observational dose, a simultaneous band, a derivative or level
/// without its declared claim, misaligned rows and a bandwidth outside its declared range; the
/// sealed request wire refuses an unspelled design and a stored table above the consumer's
/// bounds.
#[test]
fn a_dose_grid_request_is_refused_before_any_fit_and_its_wire_is_bounded() {
    let dose: Vec<f64> = (0..40).map(|i| f64::from(i) / 39.0).collect();
    let outcome: Vec<f64> =
        dose.iter().enumerate().map(|(i, d)| 2.0 * d + 0.05 * ((i * 7 % 5) as f64 - 2.0)).collect();
    let grid = [0.3, 0.5, 0.7];
    let level = ClaimSet { pointwise_level: true, ..ClaimSet::default() };
    let request = |design, functional, claims: ClaimSet, bandwidth: f64| DoseGridRequest {
        dose: &dose,
        outcome: &outcome,
        grid: &grid,
        bandwidth,
        bandwidth_range: (0.1, 0.5),
        minimum_local_ess: 5.0,
        functional,
        claims,
        design,
    };
    let run =
        |request: &DoseGridRequest<'_>| estimate_dose_grid_functional_with_context(request, &ctx());
    let randomized = DoseDesign::RandomizedDose;
    admitted("dose control", run(&request(randomized, DoseFunctional::Level, level, 0.25)));
    refused_with(
        "an observational dose",
        run(&request(DoseDesign::Observational, DoseFunctional::Level, level, 0.25)),
        "graph_not_certified",
    );
    refused_with(
        "a simultaneous band",
        run(&request(
            randomized,
            DoseFunctional::Level,
            ClaimSet { simultaneous_band: true, ..level },
            0.25,
        )),
        "no_simultaneous_band_method",
    );
    refused_with(
        "a derivative without its claim",
        run(&request(randomized, DoseFunctional::Derivative, level, 0.25)),
        "derivative_without_claim",
    );
    refused_with(
        "a level without its claim",
        run(&request(randomized, DoseFunctional::Level, ClaimSet::default(), 0.25)),
        "level_without_claim",
    );
    for bandwidth in [0.05, 0.6, f64::NAN] {
        refused_with(
            "a bandwidth outside the range",
            run(&request(randomized, DoseFunctional::Level, level, bandwidth)),
            "bandwidth_outside_range",
        );
    }
    let short = DoseGridRequest {
        outcome: &outcome[..39],
        ..request(randomized, DoseFunctional::Level, level, 0.25)
    };
    refused_with("misaligned rows", run(&short), "invalid_request");

    let wire = || DoseGridRequestWire {
        design: "randomized_dose".into(),
        quadratic_mean: false,
        functional: DoseFunctionalWire { kind: "level".into(), from: None, to: None },
        grid: grid.to_vec(),
        bandwidth: 0.25,
        bandwidth_range: (0.1, 0.5),
        minimum_local_ess: 5.0,
        claims: DoseClaimsWire {
            pointwise_level: true,
            derivative: false,
            simultaneous_band: false,
        },
        dose: dose.clone(),
        outcome: outcome.clone(),
        bias_aware: None,
        sampling_weights: None,
        cluster: None,
        serial_lag: None,
    };
    let sealed = admitted("a sealed dose grid", DoseGridArtifactWire::seal(wire()));
    let bytes = admitted("an exported dose grid", sealed.export());
    admitted(
        "a consumed dose grid",
        DoseGridArtifactWire::consume_with_limits(&bytes, DoseGridConsumeLimits::default()),
    );
    let small = DoseGridConsumeLimits { max_rows: Some(10), max_grid: Some(1_024) };
    let limited = DoseGridArtifactWire::consume_with_limits(&bytes, small).err();
    let observed = match &limited {
        Some(antecedent_io_core::IoError::Refused { code, message }) => {
            message.split_once(':').map(|(detail, _)| (*code, detail))
        }
        _ => None,
    };
    assert_eq!(
        observed,
        Some((
            "invalid_argument",
            antecedent_core::reason_details::dose_grid::CONSUMER_LIMIT_EXCEEDED
        )),
        "{limited:?}"
    );
    let few_doses = DoseGridConsumeLimits { max_rows: Some(100_000), max_grid: Some(1) };
    refused(
        "a grid above the consumer's doses",
        DoseGridArtifactWire::consume_with_limits(&bytes, few_doses),
    );
    assert_eq!(DoseGridArtifactWire::seal(DoseGridRequestWire { design: "bogus".into(), ..wire() })
                   .err(),
               Some(antecedent_io::dose_grid_functional_artifact::DoseGridArtifactError::UnsupportedSemantics("design spelling")));
    refused(
        "an observational design",
        DoseGridArtifactWire::seal(DoseGridRequestWire {
            design: "observational".into(),
            ..wire()
        }),
    );
}

// -- marginal structural weights ---------------------------------------------------------------

/// A weight period needs a 0/1 treatment, finite covariates and one value per row, and the
/// weight-refit standard error needs at least 99 bootstrap replicates.
#[test]
fn msm_weight_periods_are_refused_before_any_weight_model_is_fit() {
    let rows = 60;
    let outcome: Vec<f64> = (0..rows).map(|i| f64::from(i % 7)).collect();
    let exposure: Vec<f64> = (0..rows).map(|i| f64::from(i % 2)).collect();
    let period = |treatment: Vec<f64>| MsmWeightPeriod {
        treatment,
        numerator: Vec::new(),
        denominator: vec![(0..rows).map(|i| f64::from(i % 5)).collect()],
    };
    let valid: Vec<f64> = (0..rows).map(|i| f64::from(i % 2)).collect();
    let fit = |periods: &[MsmWeightPeriod], replicates| {
        msm_parameter_fit_refitting_weights(
            &outcome,
            std::slice::from_ref(&exposure),
            periods,
            replicates,
            7,
        )
    };
    assert_eq!(
        fit(&[period(valid.clone())], 98).err(),
        Some(antecedent_validate::ValidationError::NotApplicable {
            message: "the weight-refit standard error needs at least 99 bootstrap replicates",
        })
    );
    let invalid_period = |period: MsmWeightPeriod| {
        assert_eq!(
            fit(&[period], 200).err(),
            Some(antecedent_validate::ValidationError::NotApplicable {
                message: "every weight period needs a 0/1 treatment and finite covariates, one value per row",
            })
        );
    };
    let mut coded_two = valid.clone();
    coded_two[3] = 2.0;
    invalid_period(period(coded_two));
    invalid_period(period(valid[..rows as usize - 1].to_vec()));
    let mut nan_covariate = period(valid.clone());
    nan_covariate.denominator[0][4] = f64::NAN;
    invalid_period(nan_covariate);
    let mut short_numerator = period(valid);
    short_numerator.numerator = vec![vec![0.0; 3]];
    invalid_period(short_numerator);
    let none = fit(&[], 200).err().map(|error| format!("{error:?}"));
    assert!(none.expect("no period is refused").contains("weight period"));
}

// -- propagation chain bounds ------------------------------------------------------------------

/// A propagation chain record above the consumer's byte bound is refused as exceeding it before
/// it is read; within the bound the same bytes fail only as an undecodable record.
#[test]
fn a_propagation_chain_record_above_the_consumer_bound_is_refused_before_it_is_read() {
    let bytes = vec![0x5A_u8; 64];
    let bounded = PropagationChainLimits { max_bytes: 16, ..PropagationChainLimits::default() };
    refused_with(
        "bytes above the bound",
        PropagationChainRecordWire::decode_within(&bytes, &bounded),
        "LimitsExceeded",
    );
    let roomy = PropagationChainLimits { max_bytes: 4096, ..PropagationChainLimits::default() };
    let within = PropagationChainRecordWire::decode_within(&bytes, &roomy)
        .err()
        .map(|error| format!("{error:?}"))
        .expect("garbage is not a record");
    assert!(!within.contains("LimitsExceeded"), "{within}");
    let none = PropagationChainLimits { max_bytes: 0, ..PropagationChainLimits::default() };
    refused_with(
        "any byte above a zero bound",
        PropagationChainRecordWire::decode_within(&bytes[..1], &none),
        "LimitsExceeded",
    );
}

// -- typed wire values -------------------------------------------------------------------------

/// A typed wire value decodes to itself, refuses truncated bytes and bytes of another shape,
/// and a scoring rule is found only by the stable name it reports.
#[test]
fn typed_wire_values_decode_to_themselves_and_refuse_foreign_bytes() {
    let estimate = McEstimate {
        value: 1.25,
        standard_error: 0.0625,
        effective_sample_size: 512.0,
        n_draws: 640,
        method: StandardErrorMethod::IidSampleVariance,
    };
    let response = PanelResponse { program: "program-1".into(), means: vec![0.5, 0.75, 1.0] };
    let hawkes = HawkesParameters {
        baseline: vec![0.25, 0.5],
        branching: vec![0.25, 0.0, 0.125, 0.25],
        decay: vec![1.0, 2.0, 1.0, 2.0],
    };
    let estimate_bytes = admitted("an estimate", to_cbor(&estimate));
    let response_bytes = admitted("a response", to_cbor(&response));
    let hawkes_bytes = admitted("parameters", to_cbor(&hawkes));

    assert_eq!(admitted("an estimate", from_cbor::<McEstimate>(&estimate_bytes)), estimate);
    assert_eq!(admitted("a response", from_cbor::<PanelResponse>(&response_bytes)), response);
    let decoded = admitted("parameters", from_cbor::<HawkesParameters>(&hawkes_bytes));
    assert_eq!(decoded.baseline, hawkes.baseline);
    assert_eq!(decoded.branching, hawkes.branching);
    assert_eq!(decoded.decay, hawkes.decay);

    for bytes in [&estimate_bytes, &response_bytes, &hawkes_bytes] {
        for cut in [0, 1, bytes.len() / 2, bytes.len() - 1] {
            refused("truncated bytes", from_cbor::<McEstimate>(&bytes[..cut]));
            refused("truncated bytes", from_cbor::<PanelResponse>(&bytes[..cut]));
            refused("truncated bytes", from_cbor::<HawkesParameters>(&bytes[..cut]));
        }
    }
    refused("a response read as an estimate", from_cbor::<McEstimate>(&response_bytes));
    refused("parameters read as a response", from_cbor::<PanelResponse>(&hawkes_bytes));
    refused("an estimate read as parameters", from_cbor::<HawkesParameters>(&estimate_bytes));

    for kind in ScoreKind::ALL {
        assert_eq!(ScoreKind::from_name(kind.name()), Some(kind));
    }
    for name in ["", "log", "Brier", "brier ", "energy"] {
        assert_eq!(ScoreKind::from_name(name), None, "{name}");
    }
}

// -- schedule declaration ----------------------------------------------------------------------

fn schedule_declaration() -> ScheduleDecisionDeclaration {
    ScheduleDecisionDeclaration {
        schedules: vec![0, 1, 2, 3],
        structures: vec![ScheduleStructure::BothActionsCausal, ScheduleStructure::FirstActionOnly],
        preference_costs: vec![[0.0, 0.0625, 0.125, 0.1875], [0.0, 0.125, 0.0625, 0.25]],
        calibration_design: None,
    }
}

fn schedule_source() -> Vec<ScheduleSourceSubject> {
    let mut rows = Vec::new();
    for baseline in [false, true] {
        for code in 0..4_usize {
            for i in 0..24 {
                let endpoint = 0.25 + 0.125 * code as f64 + if baseline { 0.0625 } else { 0.0 };
                rows.push(ScheduleSourceSubject {
                    baseline,
                    actions: [code >= 2, code % 2 == 1],
                    endpoint: (i < 22).then_some(endpoint),
                });
            }
        }
    }
    rows
}

fn schedule_target() -> Vec<bool> {
    (0..40).map(|i| i % 2 == 0).collect()
}

/// A schedule decision needs both declared structural alternatives, sorted schedules, costs on
/// the endpoint scale, ten uncensored endpoints in every baseline-by-schedule cell and twenty
/// target rows.
#[test]
fn a_schedule_decision_is_refused_without_its_declared_alternatives_and_support() {
    let fit = admitted("source fit", ScheduleSourceFit::fit(&schedule_source()));
    let cohort = admitted("target cohort", ScheduleTargetCohort::fit(&schedule_target()));
    let compile = |problem: ScheduleDecisionDeclaration| {
        PreparedIntegratedScheduleDecision::compile(fit, cohort, problem)
    };
    admitted("a complete declaration", compile(schedule_declaration()));
    let missing = |edit: &dyn Fn(&mut ScheduleDecisionDeclaration)| {
        let mut problem = schedule_declaration();
        edit(&mut problem);
        compile(problem).err()
    };
    assert_eq!(
        missing(&|p| {
            p.structures.pop();
        }),
        Some(ScheduleDecisionError::MissingJointEvidence)
    );
    assert_eq!(
        missing(&|p| p.structures = vec![ScheduleStructure::BothActionsCausal; 2]),
        Some(ScheduleDecisionError::MissingJointEvidence)
    );
    assert_eq!(
        missing(&|p| p.preference_costs.clear()),
        Some(ScheduleDecisionError::MissingJointEvidence)
    );
    assert_eq!(
        missing(&|p| p.schedules = vec![1, 0, 2, 3]),
        Some(ScheduleDecisionError::InvalidDeclaration)
    );
    assert_eq!(
        missing(&|p| p.schedules = vec![0, 4]),
        Some(ScheduleDecisionError::InvalidDeclaration)
    );
    assert_eq!(
        missing(&|p| p.preference_costs[0][2] = 1.5),
        Some(ScheduleDecisionError::InvalidDeclaration)
    );
    assert_eq!(
        missing(&|p| p.preference_costs[1][3] = f64::NAN),
        Some(ScheduleDecisionError::InvalidDeclaration)
    );
    assert_eq!(
        ScheduleTargetCohort::fit(&[]).err(),
        Some(ScheduleDecisionError::MissingJointEvidence)
    );
    assert_eq!(
        ScheduleTargetCohort::fit(&[true; 19]).err(),
        Some(ScheduleDecisionError::InadequateOverlap)
    );
    let mut thin = schedule_source();
    for row in thin.iter_mut().filter(|row| !row.baseline && row.actions == [true, true]).skip(9) {
        row.endpoint = None;
    }
    assert_eq!(ScheduleSourceFit::fit(&thin).err(), Some(ScheduleDecisionError::InadequateOverlap));
    let mut outside = schedule_source();
    outside[0].endpoint = Some(1.5);
    assert_eq!(
        ScheduleSourceFit::fit(&outside).err(),
        Some(ScheduleDecisionError::InvalidDeclaration)
    );
}

// -- sealed container helpers ------------------------------------------------------------------

/// The same sections of `bytes` under another artifact kind, with one payload byte of the first
/// section flipped when `flip` names a position. The container is sealed afresh, so a checksum
/// cannot tell the edit.
fn rewrite(bytes: &[u8], kind: &str, flip: Option<usize>) -> Vec<u8> {
    let Ok(mut reader) = ArtifactReader::open_seek(Cursor::new(bytes)) else {
        panic!("a sealed artifact opens");
    };
    let descriptors: Vec<(String, String)> = reader
        .manifest()
        .sections
        .iter()
        .map(|section| (section.id.clone(), section.content_type.clone()))
        .collect();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    for (id, _) in &descriptors {
        let Ok(section) = reader.load_section(id) else { panic!("a sealed section loads") };
        payloads.push(section.as_bytes().to_vec());
    }
    if let (Some(at), Some(first)) = (flip, payloads.first_mut())
        && !first.is_empty()
    {
        let position = at % first.len();
        first[position] ^= 0x55;
    }
    let sections: Vec<OutSection<'_>> = descriptors
        .iter()
        .zip(&payloads)
        .map(|((id, content_type), bytes)| OutSection { id, content_type, bytes })
        .collect();
    let header = ArtifactContainer {
        kind,
        note: "rewritten",
        max_bytes: Some(1 << 26),
        artifact_id: "rewritten-1",
        library_version: env!("CARGO_PKG_VERSION"),
    };
    let Ok(out) = encode_container(&header, &sections) else {
        panic!("a rewritten container encodes")
    };
    out
}

fn kind_of(bytes: &[u8]) -> String {
    container_kind(bytes).expect("a sealed artifact has a kind label")
}

/// Positions across a payload, each stepping past the last by a prime.
fn flip_positions() -> impl Iterator<Item = usize> {
    (0..40).map(|step| step * 13 + 1)
}

fn noise() -> Vec<u8> {
    (0..2048_u32).map(|i| (i.wrapping_mul(31) % 251) as u8).collect()
}

fn other_identity() -> RetainedArtifactIdentity {
    RetainedArtifactIdentity::of_bytes(b"an artifact the consumer did not retain")
}

fn binding_refused(text: &str) -> bool {
    text.contains(RETAINED_ARTIFACT_REFUSAL)
}

// -- decision fixtures -------------------------------------------------------------------------

fn decision_quantity(variable: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        regime_id: regime.into(),
        ..target_quantity()
    }
}

fn law(a: f64, b: f64) -> Box<DistributionArtifact> {
    let columns = [decision_quantity("a", "do(a=1)"), decision_quantity("b", "do(a=0)")];
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "structure".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration".into(),
            causal_contract_id: "checked".into(),
        },
    )
    .expect("a distribution identity");
    Box::new(
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [2, 2],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            vec![a, b, a, b],
        )
        .expect("a distribution artifact"),
    )
}

fn evaluated(id: &str, a: f64, b: f64) -> StructuralAtom {
    StructuralAtom {
        id: id.into(),
        probability: None,
        evidence: AtomEvidence::Evaluated(law(a, b)),
    }
}

fn base_contract(policy: StructuralPolicy) -> DecisionContract {
    let action = |id: &str, variable: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![decision_quantity(variable, regime)],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("A", "a", "do(a=1)"), action("B", "b", "do(a=0)")],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: policy,
    }
}

fn require_supported() -> AdmissibilityRules {
    AdmissibilityRules {
        default_weakest_support: Some(SupportStatus::Supported),
        ..AdmissibilityRules::default()
    }
}

fn rich_rules() -> AdmissibilityRules {
    AdmissibilityRules {
        default_weakest_support: Some(SupportStatus::WeakOverlap),
        support_rules: vec![
            SupportRule {
                action_id: "A".into(),
                input: 0,
                weakest_allowed: SupportStatus::Supported,
            },
            SupportRule {
                action_id: "B".into(),
                input: 0,
                weakest_allowed: SupportStatus::Extrapolative,
            },
        ],
        declared_exclusions: vec![
            DeclaredExclusion { action_id: "A".into(), reason: "legal".into() },
            DeclaredExclusion { action_id: "B".into(), reason: "not supported".into() },
        ],
        uncertainty: UncertaintyRequirement::StructuralEnvelope,
    }
}

fn admissible(policy: StructuralPolicy, rules: AdmissibilityRules) -> AdmissibleDecisionContract {
    AdmissibleDecisionContract { contract: base_contract(policy), rules }
}

fn supported_profile() -> ClaimProfile {
    ClaimProfile {
        uncertainty: UncertaintyKind::StructuralEnvelope,
        support: vec![
            ("s1".to_owned(), AtomSupport::supported()),
            ("s2".to_owned(), AtomSupport::supported()),
        ],
    }
}

fn two_atoms() -> Vec<StructuralAtom> {
    vec![evaluated("s1", 5.0, 3.0), evaluated("s2", 6.0, 2.0)]
}

/// The bytes of `bytes` are refused as another artifact: empty, noise, truncated, retagged as a
/// foreign kind and retagged as the kind of `other`.
fn assert_unreadable_or_foreign<T>(
    name: &str,
    bytes: &[u8],
    other: &[u8],
    load: &dyn Fn(&[u8]) -> Result<T, String>,
) {
    let kind = kind_of(bytes);
    let foreign = rewrite(bytes, "foreign_artifact_kind", None);
    assert!(load(&rewrite(&foreign, &kind, None)).is_ok(), "{name}: retagging is lossless");
    for (label, input) in [
        ("empty", Vec::new()),
        ("0xFF", vec![0xFF; 16]),
        ("noise", noise()),
        ("truncated", bytes[..bytes.len() / 2].to_vec()),
        ("header only", bytes[..8.min(bytes.len())].to_vec()),
        ("foreign kind", foreign),
        ("another format", other.to_vec()),
        ("another format retagged", rewrite(other, &kind, None)),
    ] {
        assert!(load(&input).is_err(), "{name}: {label} bytes were admitted");
    }
}

// -- admissible decision contract --------------------------------------------------------------

/// A sealed admissible contract is admitted under the identity the consumer retained. A stale
/// identity, a contract of other rules sealed afresh and a re-sealed edit are refused; no flipped
/// byte admits a different contract; bytes of another kind are refused.
#[test]
fn a_stale_or_edited_admissible_contract_is_refused_and_the_retained_one_admitted() {
    let contract = admissible(StructuralPolicy::RequireInvariantBestAction, rich_rules());
    let artifact =
        admitted("an admissible artifact", AdmissibleContractArtifact::new(contract.clone()));
    let retained = artifact.identity().to_owned();
    let bytes = admitted("sealed bytes", artifact.to_bytes("contract"));
    assert_eq!(kind_of(&bytes), "admissible_decision_contract_v1");
    let loaded = admitted(
        "the retained contract",
        AdmissibleContractArtifact::from_bytes(&bytes, &retained),
    );
    assert_eq!(loaded.contract(), &contract);
    assert_eq!(loaded.identity(), retained);

    refused_with(
        "a stale identity",
        AdmissibleContractArtifact::from_bytes(&bytes, &"0".repeat(64)),
        "identity_expected",
    );
    let mut edited = contract.clone();
    edited.rules.support_rules[0].weakest_allowed = SupportStatus::Extrapolative;
    let forged = admitted(
        "a forged artifact",
        admitted("an edited contract", AdmissibleContractArtifact::new(edited))
            .to_bytes("contract"),
    );
    refused_with(
        "a contract of other rules sealed afresh",
        AdmissibleContractArtifact::from_bytes(&forged, &retained),
        "identity_expected",
    );
    refused_with(
        "the retained identity of other bytes",
        AdmissibleContractArtifact::from_bytes_expecting(&bytes, &retained, &other_identity()),
        RETAINED_ARTIFACT_REFUSAL,
    );
    admitted(
        "the retained bytes",
        AdmissibleContractArtifact::from_bytes_expecting(
            &bytes,
            &retained,
            &RetainedArtifactIdentity::of_bytes(&bytes),
        ),
    );
    for at in flip_positions() {
        let resealed = rewrite(&bytes, &kind_of(&bytes), Some(at));
        if let Ok(admitted_artifact) = AdmissibleContractArtifact::from_bytes(&resealed, &retained)
        {
            assert_eq!(
                admitted_artifact.contract(),
                &contract,
                "a flipped byte at {at} admitted another contract"
            );
        }
    }
    let structural = {
        let atoms = two_atoms();
        let c = base_contract(StructuralPolicy::Maximin);
        let result = admitted("a structural result", evaluate_structural(&c, &atoms));
        StructuralResultArtifact::new(result, &atoms).to_bytes("other").expect("structural bytes")
    };
    assert_unreadable_or_foreign("admissible contract", &bytes, &structural, &|input| {
        AdmissibleContractArtifact::from_bytes(input, &retained)
            .map(|_| ())
            .map_err(|error| format!("{error:?}"))
    });

    // The JSON declaration a host language builds recovers the contract, and an edited or
    // truncated declaration is another contract or refused.
    let json = admitted("a declaration", admissible_contract_to_json(&contract));
    let parsed = admitted("the declaration", admissible_contract_from_json_refusal(&json));
    assert_eq!(parsed, contract);
    let edited_json = json.replace("legal", "illegal");
    assert_ne!(edited_json, json);
    let edited =
        admitted("an edited declaration", admissible_contract_from_json_refusal(&edited_json));
    assert_ne!(
        admitted("an identity", edited.identity()),
        admitted("an identity", contract.identity()),
        "an edited declaration is another contract"
    );
    refused(
        "a truncated declaration",
        admissible_contract_from_json_refusal(&json[..json.len() / 2]),
    );
    refused("an empty declaration", admissible_contract_from_json_refusal("{}"));
}

// -- structural decision result ----------------------------------------------------------------

/// A sealed structural result is admitted under the contract and structures it was computed from;
/// another contract, other structure ids or draws, a re-sealed edit of a contract identity it names
/// and bytes of another kind are refused on load; any other re-sealed edit is refused by replay, as
/// is a replay of other structures or another contract.
#[test]
fn a_stale_or_edited_structural_result_is_refused_and_the_retained_one_admitted() {
    let contract = base_contract(StructuralPolicy::Maximin);
    let identity = admitted("a contract identity", contract.identity());
    let atoms = vec![evaluated("graph-1", 2.0, 0.0), evaluated("graph-2", -1.0, 1.0)];
    let result = admitted("a structural result", evaluate_structural(&contract, &atoms));
    let artifact = StructuralResultArtifact::new(result, &atoms);
    let digests = artifact.atom_digests().to_vec();
    let bytes = admitted("sealed bytes", artifact.to_bytes("structural"));
    assert_eq!(kind_of(&bytes), "decision_structural_result_v1");
    let loaded = admitted(
        "the retained result",
        StructuralResultArtifact::from_bytes(&bytes, &identity, &digests),
    );
    assert_eq!(loaded, artifact);
    admitted("a replay", loaded.replay(&contract, &atoms));

    refused_with(
        "another contract identity",
        StructuralResultArtifact::from_bytes(&bytes, &"0".repeat(64), &digests),
        "contract_expected",
    );
    let other =
        admitted("another identity", base_contract(StructuralPolicy::ReportOnly).identity());
    refused_with(
        "another policy's contract",
        StructuralResultArtifact::from_bytes(&bytes, &other, &digests),
        "contract_expected",
    );
    let mut renamed = digests.clone();
    renamed[0].0 = "graph-9".into();
    refused_with(
        "a renamed structure",
        StructuralResultArtifact::from_bytes(&bytes, &identity, &renamed),
        "atoms_expected",
    );
    let mut changed = digests.clone();
    changed[1].1 = Some("0".repeat(64));
    refused_with(
        "other draws",
        StructuralResultArtifact::from_bytes(&bytes, &identity, &changed),
        "atoms_expected",
    );
    refused_with(
        "the retained identity of other bytes",
        StructuralResultArtifact::from_bytes_expecting(
            &bytes,
            &identity,
            &digests,
            &other_identity(),
        ),
        RETAINED_ARTIFACT_REFUSAL,
    );
    admitted(
        "the retained bytes",
        StructuralResultArtifact::from_bytes_expecting(
            &bytes,
            &identity,
            &digests,
            &RetainedArtifactIdentity::of_bytes(&bytes),
        ),
    );
    for at in flip_positions() {
        let resealed = rewrite(&bytes, &kind_of(&bytes), Some(at));
        if let Ok(admitted_result) =
            StructuralResultArtifact::from_bytes(&resealed, &identity, &digests)
        {
            assert_eq!(
                structural_identities(&admitted_result),
                structural_identities(&artifact),
                "a flipped byte at {at} admitted another contract identity"
            );
            if admitted_result != artifact {
                assert!(
                    admitted_result.replay(&contract, &atoms).is_err(),
                    "a flipped byte at {at} admitted an edit its replay reproduces"
                );
            }
        }
    }

    let other_atoms = vec![evaluated("graph-1", 2.0, 0.0), evaluated("graph-2", -1.0, 9.0)];
    refused_with("other structures", loaded.replay(&contract, &other_atoms), "replay_atoms");
    refused_with(
        "another contract",
        loaded.replay(&base_contract(StructuralPolicy::ReportOnly), &atoms),
        "replay_contract",
    );
    let contract_bytes = admitted(
        "contract bytes",
        admitted(
            "an artifact",
            AdmissibleContractArtifact::new(admissible(StructuralPolicy::Maximin, rich_rules())),
        )
        .to_bytes("other"),
    );
    assert_unreadable_or_foreign("structural result", &bytes, &contract_bytes, &|input| {
        StructuralResultArtifact::from_bytes(input, &identity, &digests)
            .map(|_| ())
            .map_err(|error| format!("{error:?}"))
    });
}

/// The contract identity of a structural result and, per atom, the identity of the contract an
/// evaluated atom was decided under.
fn structural_identities(artifact: &StructuralResultArtifact) -> (String, Vec<Option<String>>) {
    let result = artifact.result();
    let atoms = result
        .atoms
        .iter()
        .map(|atom| match &atom.status {
            AtomStatus::Evaluated(inner) => Some(inner.contract_identity.clone()),
            _ => None,
        })
        .collect();
    (result.contract_identity.clone(), atoms)
}

// -- robust decision result --------------------------------------------------------------------

fn robust_fixture()
-> (AdmissibleDecisionContract, Vec<StructuralAtom>, ClaimProfile, RobustDecisionResult) {
    let contract = admissible(StructuralPolicy::RequireInvariantBestAction, require_supported());
    let atoms = two_atoms();
    let claims = supported_profile();
    let result = admitted("a robust result", evaluate_robust(&contract, &atoms, &claims)).1;
    (contract, atoms, claims, result)
}

/// A sealed robust result is admitted under the admissible contract and structure draws it was
/// assessed from; a result of another contract is not sealed, and another contract, other draws,
/// a re-sealed edit of the admissible or base contract identity and bytes of another kind are
/// refused on load; any other re-sealed edit is refused by replay, as is a replay of other
/// structures or another contract.
#[test]
fn a_stale_or_edited_robust_result_is_refused_and_the_retained_one_admitted() {
    let (contract, atoms, claims, result) = robust_fixture();
    let again = admitted("a robust result", evaluate_robust(&contract, &atoms, &claims)).1;
    let artifact = admitted(
        "a robust artifact",
        RobustResultArtifact::new(&contract, again, &claims, &atoms, vec![]),
    );
    let identity = admitted("a contract identity", contract.identity());
    let digests = artifact.atom_digests();
    let bytes = admitted("sealed bytes", artifact.to_bytes("robust"));
    assert_eq!(kind_of(&bytes), "robust_decision_result_v1");
    let loaded = admitted(
        "the retained result",
        RobustResultArtifact::from_bytes(&bytes, &identity, &digests),
    );
    assert_eq!(loaded, artifact);
    let receipt = admitted("a replay", loaded.replay(&contract, &atoms, &claims));
    assert!(receipt.recomputed && receipt.native_verified && receipt.external_atoms.is_empty());

    let other_contract = admissible(StructuralPolicy::Maximin, require_supported());
    refused_with(
        "a result bound to another contract",
        RobustResultArtifact::new(&other_contract, result, &claims, &atoms, vec![]),
        "result_contract",
    );
    refused_with(
        "another contract identity",
        RobustResultArtifact::from_bytes(&bytes, &"0".repeat(64), &digests),
        "contract_expected",
    );
    let mut changed = digests.clone();
    changed[0].1 = Some("0".repeat(64));
    refused_with(
        "other draws",
        RobustResultArtifact::from_bytes(&bytes, &identity, &changed),
        "atoms_expected",
    );
    refused_with(
        "the retained identity of other bytes",
        RobustResultArtifact::from_bytes_expecting(&bytes, &identity, &digests, &other_identity()),
        RETAINED_ARTIFACT_REFUSAL,
    );
    admitted(
        "the retained bytes",
        RobustResultArtifact::from_bytes_expecting(
            &bytes,
            &identity,
            &digests,
            &RetainedArtifactIdentity::of_bytes(&bytes),
        ),
    );
    for at in flip_positions() {
        let resealed = rewrite(&bytes, &kind_of(&bytes), Some(at));
        if let Ok(admitted_result) =
            RobustResultArtifact::from_bytes(&resealed, &identity, &digests)
        {
            let identities = |loaded: &RobustResultArtifact| {
                (
                    loaded.result().contract_identity.clone(),
                    loaded.result().base_contract_identity.clone(),
                )
            };
            assert_eq!(
                identities(&admitted_result),
                identities(&artifact),
                "a flipped byte at {at} admitted another contract identity"
            );
            if admitted_result != artifact {
                assert!(
                    admitted_result.replay(&contract, &atoms, &claims).is_err(),
                    "a flipped byte at {at} admitted an edit its replay reproduces"
                );
            }
        }
    }

    let other_atoms = vec![evaluated("s1", 5.0, 3.0), evaluated("s2", 1.0, 9.0)];
    refused_with(
        "other structures",
        loaded.replay(&contract, &other_atoms, &claims),
        "replay_atoms",
    );
    refused_with(
        "another contract",
        loaded.replay(&other_contract, &atoms, &claims),
        "replay_contract",
    );
    let contract_bytes = admitted(
        "contract bytes",
        admitted("an artifact", AdmissibleContractArtifact::new(contract.clone()))
            .to_bytes("other"),
    );
    assert_unreadable_or_foreign("robust result", &bytes, &contract_bytes, &|input| {
        RobustResultArtifact::from_bytes(input, &identity, &digests)
            .map(|_| ())
            .map_err(|error| format!("{error:?}"))
    });
}

// -- causal payload ----------------------------------------------------------------------------

fn response_query() -> CausalQueryWire {
    CausalQueryWire::Response(ResponseQueryWire {
        functional: antecedent_io_core::ResponseFunctionalWire::AverageDerivative {
            outcome: 1,
            treatment: 0,
            weighting: antecedent_io_core::DerivativeWeightingWire::Observed,
        },
        target_population: antecedent_io_core::TargetPopulationWire::AllObserved,
        observation: antecedent_io_core::ObservationSpecWire::Complete,
        observation_assumptions: Vec::new(),
        temporal: None,
        outcome_functional: antecedent_io_core::query_wire::OutcomeFunctionalWire::Mean,
    })
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

fn causal_bytes(payload: &CausalPayloadWire) -> Vec<u8> {
    let artifact = admitted(
        "a causal payload",
        encode_causal_payload_artifact(payload, names(&["a", "y"]), "payload"),
    );
    let mut bytes = Vec::new();
    admitted("written bytes", artifact.write_to(&mut bytes));
    bytes
}

/// A causal payload artifact names every variable of its query once and non-blank; a payload
/// naming a variable beyond its header, a header edited afterwards, bytes of another kind and
/// truncated bytes are refused, and the retained bytes are admitted.
#[test]
fn a_causal_payload_naming_variables_beyond_its_header_or_of_another_kind_is_refused() {
    let payload = CausalPayloadWire::Query(Box::new(response_query()));
    let bytes = causal_bytes(&payload);
    let (_, header, decoded) = admitted("the payload", decode_causal_payload_artifact(&bytes));
    assert_eq!(decoded, payload);
    assert_eq!(header.variable_names, ["a", "y"]);
    assert_eq!(kind_of(&bytes), "causal_payload");

    let convert_error = |error| match error {
        antecedent_io_core::IoError::Convert(message) => Some(message),
        _ => None,
    };
    for (variables, expected) in [
        (&["a", "a"][..], "duplicate causal payload variable name `a`".to_owned()),
        (&["a", " "][..], "causal payload variable names must be non-blank".to_owned()),
        (
            &["a"][..],
            format!(
                "{}: variable id 1 is outside causal payload header bounds (len=1)",
                antecedent_core::reason_details::causal_artifact::VARIABLE_ID_OUT_OF_BOUNDS
            ),
        ),
    ] {
        assert_eq!(
            encode_causal_payload_artifact(&payload, names(variables), "payload")
                .err()
                .and_then(convert_error),
            Some(expected)
        );
    }
    refused("empty header", encode_causal_payload_artifact(&payload, names(&[]), "payload"));
    let mut stale = admitted(
        "a causal payload",
        encode_causal_payload_artifact(&payload, names(&["a", "y"]), "payload"),
    );
    let narrow = admitted(
        "a header",
        to_cbor(&CausalPayloadHeader {
            payload_kind: CausalPayloadKind::Query,
            variable_names: names(&["a"]),
        }),
    );
    stale.sections[0] = SectionBytes::new("causal_payload.header", narrow.clone());
    stale.manifest.sections[0] =
        section_descriptor("causal_payload.header", "application/cbor", &narrow);
    let mut edited = Vec::new();
    admitted("written bytes", stale.write_to(&mut edited));
    refused("a header edited to cover fewer variables", decode_causal_payload_artifact(&edited));

    let mut foreign = admitted(
        "a causal payload",
        encode_causal_payload_artifact(&payload, names(&["a", "y"]), "payload"),
    );
    foreign.manifest.artifact_kind = ArtifactKind::Other("foreign_artifact_kind".into());
    let mut swapped = Vec::new();
    admitted("written bytes", foreign.write_to(&mut swapped));
    assert_eq!(
        decode_causal_payload_artifact(&swapped).err().and_then(convert_error),
        Some("expected a causal_payload artifact".to_owned())
    );

    for (label, input) in [
        ("empty", Vec::new()),
        ("noise", noise()),
        ("truncated", bytes[..bytes.len() / 2].to_vec()),
        ("header only", bytes[..8].to_vec()),
    ] {
        refused(label, decode_causal_payload_artifact(&input));
    }
    let refusal = decode_causal_payload_artifact_expecting(&bytes, &other_identity())
        .err()
        .map(|error| format!("{error:?}"))
        .expect("bytes of another artifact are refused");
    assert!(binding_refused(&refusal), "{refusal}");
    admitted(
        "the retained bytes",
        decode_causal_payload_artifact_expecting(
            &bytes,
            &RetainedArtifactIdentity::of_bytes(&bytes),
        ),
    );
}

// -- integrated schedule decision --------------------------------------------------------------

const PROGRAM: [u8; 32] = [7; 32];

fn schedule_children(target: &[bool]) -> [CompiledScheduleEvidence; 3] {
    [
        admitted(
            "source evidence",
            CompiledScheduleEvidence::compile(ScheduleEvidence::Source { rows: schedule_source() }),
        ),
        admitted(
            "target evidence",
            CompiledScheduleEvidence::compile(ScheduleEvidence::Target {
                baseline: target.to_vec(),
            }),
        ),
        admitted(
            "declaration evidence",
            CompiledScheduleEvidence::compile(ScheduleEvidence::Declaration {
                problem: schedule_declaration(),
            }),
        ),
    ]
}

fn schedule_bundle(target: &[bool]) -> IntegratedScheduleBundle {
    admitted(
        "a schedule bundle",
        compile_program_schedule_bundle(&schedule_children(target), PROGRAM, &ctx()),
    )
}

fn embedded(nodes: &[BundleNode], id: &str) -> Vec<u8> {
    let node = nodes.iter().find(|node| node.id == id).expect("the bundle holds the node");
    match &node.source {
        NodeSource::Embedded { bytes } => bytes.clone(),
        NodeSource::Reference { .. } => panic!("{id} is embedded"),
    }
}

/// Bytes and identity of the bundle with `edit` applied to its nodes and the same edges.
fn rebundled(
    built: &IntegratedScheduleBundle,
    edit: impl FnOnce(&mut Vec<BundleNode>),
) -> (Vec<u8>, String) {
    let limits = BundleLimits::default();
    let mut nodes = built.bundle.nodes().to_vec();
    edit(&mut nodes);
    let edges: Vec<(String, String)> =
        built.bundle.edges().iter().map(|edge| (edge.from.clone(), edge.to.clone())).collect();
    let bundle = admitted("a rebundled schedule", CompositionBundle::new(nodes, &edges, &limits));
    (
        admitted("rebundled bytes", bundle.to_bytes("tampered", &limits)),
        bundle.identity().to_owned(),
    )
}

fn replace_bytes(nodes: &mut [BundleNode], id: &str, bytes: Vec<u8>) {
    let node = nodes.iter_mut().find(|node| node.id == id).expect("the bundle holds the node");
    node.source = NodeSource::Embedded { bytes };
}

/// A schedule decision is admitted under the bundle identity and program the consumer retained.
/// A stale bundle identity, another program, the retained identity of other bytes, truncated
/// bytes, the same terminal over other target evidence and evidence bytes in the terminal's
/// place are refused.
#[test]
fn a_schedule_decision_over_other_evidence_or_program_is_refused_and_the_retained_one_admitted() {
    let built = schedule_bundle(&schedule_target());
    let limits = BundleLimits::default();
    let bytes = admitted("bundle bytes", built.bundle.to_bytes("schedule", &limits));
    let identity = built.bundle.identity().to_owned();
    let nodes = built.bundle.nodes().to_vec();
    assert_eq!(kind_of(&embedded(&nodes, "decision")), "integrated_schedule_decision_v1");

    let consumed = admitted(
        "the retained decision",
        consume_program_schedule_bundle(&bytes, &identity, PROGRAM, &ctx()),
    );
    assert_eq!(consumed, built.decision);
    assert!(matches!(
        consume_program_schedule_bundle(&bytes, &identity, [8; 32], &ctx()),
        Err(ScheduleBundleError::ChangedProgram)
    ));
    assert!(matches!(
        consume_program_schedule_bundle(&bytes, &"0".repeat(64), PROGRAM, &ctx()),
        Err(ScheduleBundleError::Bundle(_))
    ));
    let binding = consume_program_schedule_bundle_expecting(
        &bytes,
        &identity,
        PROGRAM,
        &ctx(),
        &other_identity(),
    )
    .err()
    .map(|error| format!("{error:?}"))
    .expect("bytes of another artifact are refused");
    assert!(binding_refused(&binding), "{binding}");
    admitted(
        "the retained bytes",
        consume_program_schedule_bundle_expecting(
            &bytes,
            &identity,
            PROGRAM,
            &ctx(),
            &RetainedArtifactIdentity::of_bytes(&bytes),
        ),
    );
    for cut in [0, 8, bytes.len() / 2, bytes.len() - 1] {
        refused(
            "truncated bytes",
            consume_program_schedule_bundle(&bytes[..cut], &identity, PROGRAM, &ctx()),
        );
    }

    // The terminal of this target over another target sample's evidence node.
    let changed = schedule_bundle(&[true; 40]);
    let changed_target = embedded(changed.bundle.nodes(), "target");
    assert_ne!(changed.bundle.identity(), identity);
    let swapped_node = changed
        .bundle
        .nodes()
        .iter()
        .find(|node| node.id == "target")
        .expect("the changed bundle holds the target")
        .clone();
    let (substituted, substituted_identity) = rebundled(&built, |nodes| {
        let at = nodes.iter().position(|node| node.id == "target").expect("a target node");
        nodes[at] = swapped_node;
    });
    assert_ne!(changed_target, embedded(&nodes, "target"));
    // Refused because the terminal names other parents than the evidence it is bundled with.
    refused_with(
        "the terminal over other target evidence",
        consume_program_schedule_bundle(&substituted, &substituted_identity, PROGRAM, &ctx()),
        "schedule decision parent identity changed",
    );

    // Evidence bytes in the terminal's place.
    let source_bytes = embedded(&nodes, "source");
    let (swapped, swapped_identity) =
        rebundled(&built, |nodes| replace_bytes(nodes, "decision", source_bytes));
    refused(
        "evidence bytes as the terminal",
        consume_program_schedule_bundle(&swapped, &swapped_identity, PROGRAM, &ctx()),
    );

    // A re-sealed edit of one evidence child never admits another decision.
    let declaration = embedded(&nodes, "declaration");
    for at in flip_positions() {
        let edited = rewrite(&declaration, &kind_of(&declaration), Some(at));
        let (resealed, resealed_identity) =
            rebundled(&built, |nodes| replace_bytes(nodes, "declaration", edited));
        if let Ok(decision) =
            consume_program_schedule_bundle(&resealed, &resealed_identity, PROGRAM, &ctx())
        {
            assert_eq!(
                decision, built.decision,
                "a flipped byte at {at} admitted another decision"
            );
        }
    }
}

/// The evidence children of a schedule bundle are read by their role and kind: the source,
/// target and declaration come back as supplied; a child under another role, a node of another
/// kind in an evidence role, terminal bytes in an evidence role and children compiled in another
/// order are refused with a typed error.
#[test]
fn schedule_evidence_under_another_role_or_kind_is_refused() {
    let built = schedule_bundle(&schedule_target());
    let limits = BundleLimits::default();
    let bytes = admitted("bundle bytes", built.bundle.to_bytes("schedule", &limits));
    let identity = built.bundle.identity().to_owned();
    let nodes = built.bundle.nodes().to_vec();
    assert_eq!(kind_of(&embedded(&nodes, "source")), "integrated_schedule_evidence_v1");

    let inputs =
        admitted("the inspected inputs", inspect_program_schedule_bundle(&bytes, &identity));
    assert_eq!(inputs.source, schedule_source());
    assert_eq!(inputs.target, schedule_target());
    assert_eq!(inputs.problem, schedule_declaration());
    assert_eq!(inputs.program_identity, PROGRAM);
    assert!(matches!(
        inspect_program_schedule_bundle(&bytes, &"0".repeat(64)),
        Err(ScheduleBundleError::Bundle(_))
    ));

    // Source evidence in the target's role.
    let source_bytes = embedded(&nodes, "source");
    let (under_target, target_identity) =
        rebundled(&built, |nodes| replace_bytes(nodes, "target", source_bytes.clone()));
    assert!(matches!(
        inspect_program_schedule_bundle(&under_target, &target_identity),
        Err(ScheduleBundleError::MissingParent)
    ));
    refused(
        "evidence under another role",
        consume_program_schedule_bundle(&under_target, &target_identity, PROGRAM, &ctx()),
    );

    // The source node declared as another kind.
    let source_node = nodes.iter().find(|node| node.id == "source").expect("a source node").clone();
    let (mislabeled, mislabeled_identity) = rebundled(&built, |nodes| {
        let at = nodes.iter().position(|node| node.id == "source").expect("a source node");
        nodes[at] = BundleNode::embedded(
            "source",
            NodeKind::IntegratedScheduleDecision,
            &source_node.identity,
            source_bytes.clone(),
        );
    });
    assert!(matches!(
        inspect_program_schedule_bundle(&mislabeled, &mislabeled_identity),
        Err(ScheduleBundleError::MissingParent)
    ));

    // Terminal bytes in an evidence role.
    let terminal_bytes = embedded(&nodes, "decision");
    let (terminal_as_source, terminal_identity) =
        rebundled(&built, |nodes| replace_bytes(nodes, "source", terminal_bytes));
    refused(
        "terminal bytes as evidence",
        inspect_program_schedule_bundle(&terminal_as_source, &terminal_identity),
    );

    // Children compiled in another order are not the three roles.
    let [source, target, declaration] = schedule_children(&schedule_target());
    refused(
        "children in another order",
        compile_program_schedule_bundle(&[target, source, declaration], PROGRAM, &ctx()),
    );
    let thin = admitted(
        "thin evidence",
        CompiledScheduleEvidence::compile(ScheduleEvidence::Target { baseline: vec![true; 40] }),
    );
    assert_ne!(
        thin.snapshot_identity(),
        schedule_children(&schedule_target())[1].snapshot_identity(),
        "other target rows are other evidence"
    );
}
