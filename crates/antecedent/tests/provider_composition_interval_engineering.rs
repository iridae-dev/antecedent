//! The interval of a contrast of a provider composition, through the facade: the central
//! interval of the law of the contrast under the composed model, the simulation error of its
//! quantiles reported beside it, the premise that each provider law is the law of its quantity
//! carried on the composition, and the refusals that stay refusals.
//!
//! Hand-computed oracle. `X = 1 + 2 e_X` (declared linear), and the provider law is
//! `Y | x ~ Normal(0.5 + 2 x, 0.5^2)`. Under `do(X=2)` the law of `Y` is `N(4.5, 0.5^2)`, so the
//! central 95% interval is `4.5 -/+ 1.96 * 0.5 = [3.52, 5.48]`, with median 4.5. Under `do(X=0)`
//! it is `N(0.5, 0.5^2)`. The empirical quantile at `p` of `n` draws has standard error
//! `sqrt(p (1 - p) / n) / f(q)`, with `f` the density at the quantile; every tolerance below is
//! a multiple of it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::mechanism_composition::{
    PROVIDER_INTERVAL_PREMISE, PreparedProviderComposition, ProviderCompositionRequest,
    ProviderLawInput,
};
use antecedent::{
    DependenceInput, DisturbanceCoupling, LawExecutor, MechanismCompositionRefusal, MechanismInput,
    MechanismSource, ProbePlan, ProviderFailure, ProviderLawDeclaration, StudyBuilder,
    VerifiedProviderLaw, verify_provider_law,
};
use antecedent_contract::interface_contract::SupportDomain;
use antecedent_contract::{
    DistributionMeaning, ExternalCapability as C, ExternalTrustState, LawProviderContract,
    MechanismDeclaration, MechanismOriginKind, ProviderObjectIdentity, QuantityRole,
    ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_core::reason_details::mechanism_composition as detail;
use antecedent_kernels::special::{norm_cdf, norm_inv};
use antecedent_model::compose::{ContrastArm, Domain, MeanContrast};

/// Rows per arm of every interval below.
const DRAWS: usize = 10_000;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1).with_composition_interval_draws(DRAWS)
}

fn unit(seed: u64) -> f64 {
    ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

/// `Y | x ~ Normal(0.5 + 2 x, 0.5^2)`. Every operation is implemented; which of them a
/// request may use is decided by the declaration alone.
struct NormalLaw;

impl NormalLaw {
    fn location(x: f64) -> f64 {
        0.5 + 2.0 * x
    }
}

impl LawExecutor for NormalLaw {
    fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
        for (slot, &x) in output.iter_mut().zip(parents[0]) {
            *slot = Self::location(x);
        }
        Ok(())
    }

    fn sample(
        &self,
        parents: &[&[f64]],
        seeds: &[u64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for ((slot, &x), &seed) in output.iter_mut().zip(parents[0]).zip(seeds) {
            *slot = Self::location(x) + 0.5 * norm_inv(unit(seed));
        }
        Ok(())
    }

    fn cdf(
        &self,
        parents: &[&[f64]],
        values: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for ((slot, &x), &value) in output.iter_mut().zip(parents[0]).zip(values) {
            *slot = norm_cdf((value - Self::location(x)) / 0.5);
        }
        Ok(())
    }

    fn quantile(
        &self,
        parents: &[&[f64]],
        probabilities: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for ((slot, &x), &p) in output.iter_mut().zip(parents[0]).zip(probabilities) {
            *slot = Self::location(x) + 0.5 * norm_inv(p);
        }
        Ok(())
    }
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role: if variable == "Y" { QuantityRole::Outcome } else { QuantityRole::Treatment },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn declaration(
    coupling: DisturbanceCoupling,
    capabilities: &[C],
    version: &str,
) -> ProviderLawDeclaration {
    ProviderLawDeclaration {
        contract: LawProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: "provider".into(),
                object_id: "law".into(),
                version_id: version.into(),
                snapshot_id: "snapshot".into(),
                request_id: "request".into(),
            },
            quantities: vec![quantity("Y")],
            meaning: DistributionMeaning::InterventionalPredictive,
            capabilities: capabilities.to_vec(),
        },
        parents: vec!["X".into()],
        parent_domains: vec![SupportDomain::Real],
        output_support: SupportDomain::Real,
        integer_valued: false,
        atoms: Vec::new(),
        coupling,
        residual_reference: (coupling == DisturbanceCoupling::AdditiveResidual).then(|| vec![0.0]),
        closed_form_digest: None,
        invariance: Vec::new(),
    }
}

fn verified(declaration: &ProviderLawDeclaration) -> VerifiedProviderLaw {
    verify_provider_law(
        declaration,
        Arc::new(NormalLaw),
        &ProbePlan::new(5, 2048, 17).with_probe_range(-2.0, 2.0),
        &ExecutionContext::for_tests(3),
    )
    .expect("the stand-in law verifies")
}

fn x_mechanism() -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity("X"),
            parents: Vec::new(),
            conditioning_variable_ids: Vec::new(),
            origin: MechanismOriginKind::Declared,
            artifact_id: "fit:X".into(),
            evidence_id: "data:X".into(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredLinear {
            intercept: 1.0,
            sigma: 2.0,
            coefficients: Vec::new(),
        },
        output_support: Domain::Real,
        parent_domains: Vec::new(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn prepare(law: VerifiedProviderLaw) -> PreparedProviderComposition {
    let request = ProviderCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![x_mechanism()],
        provider_laws: vec![ProviderLawInput::for_law(
            MechanismDeclaration {
                output: quantity("Y"),
                parents: vec![quantity("X")],
                conditioning_variable_ids: vec!["X".into()],
                origin: MechanismOriginKind::ExternalBinding,
                artifact_id: "overwritten".into(),
                evidence_id: "overwritten".into(),
                latent_causes: Vec::new(),
            },
            law,
        )],
        edges: vec![("X".into(), "Y".into())],
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: true,
    };
    StudyBuilder::provider_composition(&request, &ExecutionContext::for_tests(1))
        .expect("the composition prepares")
}

fn sampling_law() -> PreparedProviderComposition {
    prepare(verified(&declaration(
        DisturbanceCoupling::AdditiveResidual,
        &[C::Sample, C::Mean],
        "v1",
    )))
}

fn arm(weight: f64, level: f64) -> ContrastArm {
    ContrastArm { weight, interventions: vec![("X".into(), level)] }
}

fn contrast(arms: Vec<ContrastArm>) -> MeanContrast {
    MeanContrast { outcome: "Y".into(), arms }
}

fn refused(refusal: &MechanismCompositionRefusal, code: &str, why: &str) {
    assert_eq!(refusal.code(), code, "{refusal}");
    assert_eq!(refusal.details(), [why], "{refusal}");
}

/// The 0.975 quantile of the standard normal.
const Z_975: f64 = 1.959_963_984_540_054;

/// The sample sizes below are `DRAWS = 10_000`. The 0.025 quantile of `N(4.5, 0.25)` has density
/// `phi(1.96) / 0.5 = 0.0584 / 0.5 = 0.1169`, so its standard error is
/// `sqrt(0.025 * 0.975 / 10_000) / 0.1169 = 0.00156 / 0.1169 = 0.0134`; the median's is
/// `sqrt(0.25 / 10_000) / 0.7979 = 0.0063`.
const TAIL_SE: f64 = 0.0134;
const MEDIAN_SE: f64 = 0.0063;

#[test]
#[allow(
    clippy::float_cmp,
    reason = "the requested level is exactly 0.95 and no parameter uncertainty is represented"
)]
fn the_interval_of_a_gaussian_provider_law_is_the_central_interval_of_that_law() {
    let composition = sampling_law();
    let (interval, simulation) = composition
        .interval_with_simulation_error_in(&contrast(vec![arm(1.0, 2.0)]), 0.95, &ctx())
        .unwrap();

    // The law is N(4.5, 0.25): median 4.5, bounds 4.5 -/+ 1.96 * 0.5 = 3.52 and 5.48, each within
    // five standard errors of an empirical quantile of 10_000 draws.
    assert!((interval.point - 4.5).abs() <= 5.0 * MEDIAN_SE, "{interval:?}");
    assert!((interval.lower - (4.5 - Z_975 * 0.5)).abs() <= 5.0 * TAIL_SE, "{interval:?}");
    assert!((interval.upper - (4.5 + Z_975 * 0.5)).abs() <= 5.0 * TAIL_SE, "{interval:?}");
    assert_eq!(interval.level, 0.95);
    // The interval is the law's own spread: no parameter variance is represented.
    assert_eq!(interval.standard_error, 0.0);
    assert_eq!(
        interval.calibration,
        antecedent_io_core::contract_section::CalibrationSlotWire::not_measured(
            antecedent_io_core::calibration::CONSTRUCTION_NOT_MEASURED,
        )
    );

    // The simulation error is reported apart: each simulated quantile lies inside its own
    // order-statistic bracket, and the brackets are of the order of the standard errors above
    // (a 95% bracket is about +/- 2 standard errors).
    assert!(!simulation.is_exact());
    assert_eq!(simulation.draws(), DRAWS);
    let (low, high) = simulation.lower_bracket().expect("bracketed");
    assert!(low <= interval.lower && interval.lower <= high);
    assert!(high - low <= 8.0 * TAIL_SE, "{low} {high}");
    let (low, high) = simulation.point_bracket().expect("bracketed");
    assert!(low <= interval.point && interval.point <= high);
    assert!(high - low <= 8.0 * MEDIAN_SE, "{low} {high}");
    let (low, high) = simulation.upper_bracket().expect("bracketed");
    assert!(low <= interval.upper && interval.upper <= high);
}

#[test]
fn a_declared_quantile_gives_the_bounds_exactly_and_no_simulation_error() {
    // A rank-preserving law declares its quantile, and the arm sets the law's one parent: the
    // bounds are Q(0.025 | x = 2) = 4.5 - 1.959964 * 0.5 and Q(0.975 | x = 2), whatever the
    // draws would have said.
    let composition = prepare(verified(&declaration(
        DisturbanceCoupling::RankPreserving,
        &[C::Sample, C::Cdf, C::Quantile, C::Mean],
        "v1",
    )));
    let (interval, simulation) = composition
        .interval_with_simulation_error_in(&contrast(vec![arm(1.0, 2.0)]), 0.95, &ctx())
        .unwrap();
    assert!((interval.lower - (4.5 - Z_975 * 0.5)).abs() <= 1e-6, "{interval:?}");
    assert!((interval.upper - (4.5 + Z_975 * 0.5)).abs() <= 1e-6, "{interval:?}");
    assert!((interval.point - 4.5).abs() <= 1e-6, "{interval:?}");
    assert!(simulation.is_exact());
    assert_eq!(simulation.lower_bracket(), None);
}

#[test]
fn the_interval_follows_the_level_and_the_draw_count_and_the_run_replays() {
    let composition = sampling_law();
    let one_arm = contrast(vec![arm(1.0, 2.0)]);
    let first = composition.interval_in(&one_arm, 0.95, &ctx()).unwrap();
    let again = composition.interval_in(&one_arm, 0.95, &ctx()).unwrap();
    assert_eq!(first, again, "a seeded run repeats bit for bit");
    assert_eq!(first.method, antecedent_core::IntervalMethod::DeclaredLawQuantile);
    assert_eq!(first.premise.kind(), PROVIDER_INTERVAL_PREMISE);
    assert_eq!(first.interval.point.to_bits(), first.point.to_bits());

    // A wider level widens the interval of the same law: z(0.995) = 2.576 against 1.960.
    let wider = composition.interval_in(&one_arm, 0.99, &ctx()).unwrap();
    assert!(wider.upper - wider.lower > first.upper - first.lower);

    // The law does not narrow with more draws; only the simulation error does: the bracket of
    // the lower bound shrinks by about a half with four times the draws.
    let more = ctx().with_composition_interval_draws(4 * DRAWS);
    let (large, simulation_large) =
        composition.interval_with_simulation_error_in(&one_arm, 0.95, &more).unwrap();
    let (_, simulation) =
        composition.interval_with_simulation_error_in(&one_arm, 0.95, &ctx()).unwrap();
    assert!(((large.upper - large.lower) - (first.upper - first.lower)).abs() < 0.2);
    let width = |(low, high): (f64, f64)| high - low;
    assert!(
        width(simulation_large.lower_bracket().unwrap())
            < width(simulation.lower_bracket().unwrap())
    );
}

#[test]
fn the_law_of_a_contrast_of_paired_arms_is_that_of_the_row_contrasts() {
    let composition = sampling_law();
    // Both arms read one seeded stream, so row i of do(X=2) and of do(X=0) carry the same
    // disturbance: the row contrast is (0.5 + 4 + e) - (0.5 + 0 + e) = 4 for every row. Were the
    // arms independent the law would be N(4, 0.5) with a central 95% interval 4 -/+ 1.38.
    let difference = contrast(vec![arm(1.0, 2.0), arm(-1.0, 0.0)]);
    let interval = composition.interval_in(&difference, 0.95, &ctx()).unwrap();
    assert!((interval.point - 4.0).abs() <= 1e-6, "{interval:?}");
    assert!(interval.upper - interval.lower <= 1e-6, "{interval:?}");
}

#[test]
fn the_premise_travels_with_the_composition_the_interval_ran_on() {
    // A provider law enters a composition only with the receipt of its verification, so the
    // interval is always read beside the standing the law holds: exact-request verification of
    // its declaration by a library run, which shows coherence with the declaration and nothing
    // about whether the law is right. The origin names the operations the law declared.
    let composition = sampling_law();
    let origins = composition.provider_origins();
    assert_eq!(origins.len(), 1);
    assert_eq!(origins[0].variable, "Y");
    assert!(matches!(origins[0].trust, ExternalTrustState::ExactRequestVerified(_)));
    assert_eq!(origins[0].operations, ["sample", "mean"]);
}

#[test]
fn a_law_with_no_operation_to_draw_from_is_refused_naming_the_assumption_that_would_supply_one() {
    // A law that declares a mean, a distribution function and its quantile but no sampler and no
    // coupling has no draws to form the interval of a contrast of two arms from: the declared
    // quantile answers only the law of one arm that sets every parent.
    let composition = prepare(verified(&declaration(
        DisturbanceCoupling::None,
        &[C::Mean, C::Cdf, C::Quantile],
        "v1",
    )));
    let refusal = composition
        .interval_in(&contrast(vec![arm(1.0, 2.0), arm(-1.0, 1.0)]), 0.95, &ctx())
        .unwrap_err();
    refused(&refusal, "external_capability_missing", detail::PROVIDER_LAW_OPERATION_UNDECLARED);
    let named = &refusal.refusals[0];
    assert_eq!(named.capability, Some(C::Sample));
    assert!(named.remedy.unwrap().contains("assumption"), "{named:?}");
}

#[test]
fn a_malformed_request_keeps_its_registered_refusal() {
    let composition = sampling_law();
    let one_arm = contrast(vec![arm(1.0, 2.0)]);

    let refusal = composition.interval_in(&one_arm, 1.5, &ctx()).unwrap_err();
    refused(&refusal, "invalid_argument", detail::INTERVAL_INVALID);
    let refusal = composition.interval_in(&one_arm, 0.0, &ctx()).unwrap_err();
    refused(&refusal, "invalid_argument", detail::INTERVAL_INVALID);

    let refusal = composition.interval_in(&contrast(Vec::new()), 0.95, &ctx()).unwrap_err();
    refused(&refusal, "route_not_supported", detail::REQUEST_UNSUPPORTED);

    let unknown_outcome = MeanContrast { outcome: "W".into(), arms: one_arm.arms.clone() };
    let refusal = composition.interval_in(&unknown_outcome, 0.95, &ctx()).unwrap_err();
    refused(&refusal, "quantity_semantics_mismatch", detail::IDENTITY_DECLARATION_UNKNOWN_VARIABLE);

    // A budget the draws exceed is a resource refusal, and a cancelled run is no claim.
    let little_work = ctx().with_composition_work_limit(10);
    let refusal = composition.interval_in(&one_arm, 0.95, &little_work).unwrap_err();
    refused(&refusal, "execution_resource_limit", detail::PROVIDER_LAW_RESOURCE_REFUSED);
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    let refusal = composition.interval_in(&one_arm, 0.95, &cancelled).unwrap_err();
    assert_eq!(refusal.code(), "cancelled_no_claim");
}

#[cfg(feature = "development")]
#[test]
fn the_interval_publishes_under_its_own_unit() {
    // A development build runs a route whose unit is not yet supported and records what a
    // release build would refuse; the entry names the unit of the interval, not the unit of the
    // composition's draws.
    let composition = sampling_law();
    let run = ctx();
    composition.interval_in(&contrast(vec![arm(1.0, 2.0)]), 0.95, &run).unwrap();
    let entries = format!("{:?}", run.would_refuse());
    assert!(
        entries.contains("provider_composition_interval")
            || entries.contains("ProviderCompositionInterval"),
        "{entries}"
    );
}

#[test]
fn the_draw_count_is_not_part_of_the_plan() {
    // The setting changes the interval's program (pinned beside its question, in the module of
    // the route) and nothing of the composition: its plan identity is the same whatever the
    // context asks of the interval, and the observational operations do not read it.
    let composition = sampling_law();
    let one_arm = contrast(vec![arm(1.0, 2.0)]);
    let before = composition.plan_identity_hex();
    let identity = composition.identity_hex().to_owned();
    composition.interval_in(&one_arm, 0.95, &ctx().with_composition_interval_draws(500)).unwrap();
    composition.interval_in(&one_arm, 0.95, &ctx().with_composition_interval_draws(900)).unwrap();
    assert_eq!(composition.plan_identity_hex(), before);
    assert_eq!(composition.identity_hex(), identity);
    assert_eq!(sampling_law().plan_identity_hex(), before);
    assert_eq!(
        composition.sample_in(&[], 100, &ctx()).unwrap().plan_identity,
        composition
            .sample_in(&[], 100, &ctx().with_composition_interval_draws(7))
            .unwrap()
            .plan_identity,
    );
}
