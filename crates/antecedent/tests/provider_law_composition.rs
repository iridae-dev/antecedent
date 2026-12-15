//! A verified provider-supplied conditional law as a mechanism of a composed model, through
//! the facade: it runs under observation and under an intervention for the operations it
//! declared, an undeclared operation is a typed refusal, and the plan identity follows the
//! declaration and the receipt.
//!
//! Hand-computed oracle. `X = 1 + 2 e_X` (declared linear), and the provider law is
//! `Y | x ~ Normal(0.5 + 2 x, 0.5^2)`:
//!   E[Y | do(X=2)] = 4.5, E[Y] = 0.5 + 2 E[X] = 2.5, Var(Y | x) = 0.25;
//!   factual (X=1, Y=3.0): the residual is 3.0 - 2.5 = 0.5, so under do(X=2) the
//!   counterfactual Y is 4.5 + 0.5 = 5.0.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::mechanism_composition::{
    PreparedProviderComposition, ProviderCompositionRequest, ProviderLawInput, ProviderLawOperation,
};
use antecedent::{
    DependenceInput, DisturbanceCoupling, LawExecutor, MechanismCompositionRefusal, MechanismInput,
    MechanismSource, ProbePlan, ProviderClosedForm, ProviderFailure, ProviderLawDeclaration,
    StudyBuilder, VerifiedProviderLaw, closed_form_digest, verify_provider_law,
    verify_provider_law_with_closed_form,
};
use antecedent_contract::interface_contract::SupportDomain;
use antecedent_contract::{
    DistributionMeaning, ExternalCapability as C, ExternalTrustState, LawProviderContract,
    MechanismDeclaration, MechanismOriginKind, ProviderObjectIdentity, QuantityRole,
    ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_core::reason_details::{mechanism_composition as detail, provider_transport};
use antecedent_kernels::special::{norm_cdf, norm_inv};
use antecedent_model::compose::{ContrastArm, Domain, MeanContrast, MechanismForm};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn unit(seed: u64) -> f64 {
    ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

/// `Y | x ~ Normal(0.5 + 2 x, 0.5^2)`. Every operation is implemented; which of them a
/// request may use is decided by the declaration alone.
struct NormalLaw;

impl NormalLaw {
    const INTERCEPT: f64 = 0.5;
    const SLOPE: f64 = 2.0;
    const SIGMA: f64 = 0.5;

    fn location(x: f64) -> f64 {
        Self::INTERCEPT + Self::SLOPE * x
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
            *slot = Self::location(x) + Self::SIGMA * norm_inv(unit(seed));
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
            *slot = norm_cdf((value - Self::location(x)) / Self::SIGMA);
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
            *slot = Self::location(x) + Self::SIGMA * norm_inv(p);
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

fn identity(version: &str) -> ProviderObjectIdentity {
    ProviderObjectIdentity {
        provider_id: "provider".into(),
        object_id: "law".into(),
        version_id: version.into(),
        snapshot_id: "snapshot".into(),
        request_id: "request".into(),
    }
}

fn law_declaration(
    coupling: DisturbanceCoupling,
    capabilities: &[C],
    parent_domain: SupportDomain,
    version: &str,
    form_digest: Option<String>,
) -> ProviderLawDeclaration {
    ProviderLawDeclaration {
        contract: LawProviderContract {
            identity: identity(version),
            quantities: vec![quantity("Y")],
            meaning: DistributionMeaning::InterventionalPredictive,
            capabilities: capabilities.to_vec(),
        },
        parents: vec!["X".into()],
        parent_domains: vec![parent_domain],
        output_support: SupportDomain::Real,
        integer_valued: false,
        atoms: Vec::new(),
        coupling,
        residual_reference: (coupling == DisturbanceCoupling::AdditiveResidual).then(|| vec![0.0]),
        closed_form_digest: form_digest,
        invariance: Vec::new(),
    }
}

/// A law that declares a mean and draws, with an additive residual.
fn mean_sample_declaration(version: &str) -> ProviderLawDeclaration {
    law_declaration(
        DisturbanceCoupling::AdditiveResidual,
        &[C::Sample, C::Mean],
        SupportDomain::Real,
        version,
        None,
    )
}

/// A law that declares draws, a mean, a distribution function and a quantile, with a rank
/// coupling, and no density.
fn rank_declaration() -> ProviderLawDeclaration {
    law_declaration(
        DisturbanceCoupling::RankPreserving,
        &[C::Sample, C::Cdf, C::Quantile, C::Mean],
        SupportDomain::Real,
        "v1",
        None,
    )
}

fn plan(seed: u64) -> ProbePlan {
    ProbePlan::new(5, 2048, seed).with_probe_range(-2.0, 2.0)
}

fn verified(declaration: &ProviderLawDeclaration, seed: u64) -> VerifiedProviderLaw {
    verify_provider_law(
        declaration,
        Arc::new(NormalLaw),
        &plan(seed),
        &ExecutionContext::for_tests(3),
    )
    .expect("the stand-in law verifies")
}

fn x_mechanism(intercept: f64) -> MechanismInput {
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
        source: MechanismSource::DeclaredLinear { intercept, sigma: 2.0, coefficients: Vec::new() },
        output_support: Domain::Real,
        parent_domains: Vec::new(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn provider_mechanism(law: VerifiedProviderLaw) -> ProviderLawInput {
    ProviderLawInput::for_law(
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
    )
}

fn request(law: VerifiedProviderLaw) -> ProviderCompositionRequest {
    ProviderCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![x_mechanism(1.0)],
        provider_laws: vec![provider_mechanism(law)],
        edges: vec![("X".into(), "Y".into())],
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: true,
    }
}

fn prepare(law: VerifiedProviderLaw) -> PreparedProviderComposition {
    StudyBuilder::provider_composition(&request(law), &ctx()).expect("the composition prepares")
}

fn refused(refusal: &MechanismCompositionRefusal, code: &str, why: &str) {
    assert_eq!(refusal.code(), code, "{refusal}");
    assert_eq!(refusal.details(), [why], "{refusal}");
}

fn column<'a>(
    sample: &'a antecedent::analysis::mechanism_composition::ProviderComposedSample,
    name: &str,
) -> &'a [f64] {
    let index = sample.table.variables.iter().position(|v| v == name).expect("variable");
    &sample.table.columns[index]
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

#[test]
#[allow(
    clippy::float_cmp,
    reason = "the intervention and the declared mean are the exact values 2 and 4.5"
)]
fn a_verified_law_runs_under_observation_and_intervention_and_matches_the_hand_values() {
    let law = verified(&mean_sample_declaration("v1"), 17);
    let composition = prepare(law.clone());
    assert_eq!(composition.variables(), ["X", "Y"]);
    assert_eq!(composition.provider_variables(), ["Y"]);

    // Observation: Y = 0.5 + 2 X + e with e ~ Normal(0, 0.25), so E[Y] = 2.5.
    let rows = 20_000;
    let observed = composition.sample_in(&[], rows, &ctx()).unwrap();
    assert!((mean(column(&observed, "X")) - 1.0).abs() < 0.1);
    assert!((mean(column(&observed, "Y")) - 2.5).abs() < 0.2);
    let residual: Vec<f64> = column(&observed, "Y")
        .iter()
        .zip(column(&observed, "X"))
        .map(|(y, x)| y - (0.5 + 2.0 * x))
        .collect();
    assert!(mean(&residual).abs() < 0.02, "the law's residual has mean zero");
    let variance = residual.iter().map(|e| e * e).sum::<f64>() / residual.len() as f64;
    assert!((variance - 0.25).abs() < 0.02, "the law's residual variance is 0.25: {variance}");

    // Intervention: do(X = 2) gives E[Y] = 4.5.
    let intervened = composition.interventional_mean_in("Y", &[("X", 2.0)], rows, &ctx()).unwrap();
    assert_eq!(intervened.draws, rows);
    assert!(intervened.standard_error > 0.0 && intervened.standard_error < 0.01);
    assert!(
        (intervened.mean - 4.5).abs() < 5.0 * intervened.standard_error,
        "{} vs 4.5 with standard error {}",
        intervened.mean,
        intervened.standard_error
    );
    let held = composition.sample_in(&[("X", 2.0)], 10, &ctx()).unwrap();
    assert!(column(&held, "X").iter().all(|x| *x == 2.0));

    // The declared mean evaluated at stated parents is exact.
    let exact = composition
        .conditional_in("Y", ProviderLawOperation::Mean, &[("X", 2.0)], &[], &ctx())
        .unwrap();
    assert_eq!(exact, [4.5]);

    // The additive coupling carries the factual residual into the other world.
    let counterfactual =
        composition.counterfactual_in(&[("X", 1.0), ("Y", 3.0)], &[("X", 2.0)], &ctx()).unwrap();
    assert_eq!(counterfactual, [("X".to_owned(), 2.0), ("Y".to_owned(), 5.0)]);

    // The result keeps the provider identity, what one draw means and the trust.
    assert_eq!(intervened.plan_identity, composition.plan_identity_hex());
    let [origin] = intervened.providers.as_slice() else { panic!("one provider law") };
    assert_eq!(origin.variable, "Y");
    assert_eq!(&origin.identity, law.provider_identity());
    assert_eq!(origin.declaration_digest, law.declaration_digest());
    assert_eq!(origin.receipt_digest, law.receipt_digest());
    assert_eq!(origin.meaning, DistributionMeaning::InterventionalPredictive);
    assert_eq!(origin.operations, ["sample", "mean"]);
    assert!(matches!(origin.trust, ExternalTrustState::ExactRequestVerified(_)));
    let entered = |operation: &'static str| {
        composition
            .enter(operation, |_| {}, &ctx())
            .expect("the family admits the shell")
            .1
            .identity()
    };
    assert_eq!(entered("sample_in"), entered("sample_in"));
    assert_ne!(entered("sample_in"), entered("mean_in"));
}

#[test]
fn a_rank_coupled_law_answers_every_declared_operation_exactly() {
    let composition = prepare(verified(&rank_declaration(), 17));
    let at = [("X", 2.0)];
    let median = composition
        .conditional_in("Y", ProviderLawOperation::Quantile, &at, &[0.5], &ctx())
        .unwrap();
    assert!((median[0] - 4.5).abs() < 1e-9, "the median of Normal(4.5, 0.25) is 4.5");
    let cdf =
        composition.conditional_in("Y", ProviderLawOperation::Cdf, &at, &[4.5], &ctx()).unwrap();
    assert!((cdf[0] - 0.5).abs() < 1e-12);

    // Rank-preserving abduction: the factual Y = 4.7 under X = 2 sits at rank
    // Phi(0.2 / 0.5); under do(X = 3) it maps to 6.5 + 0.5 * 0.4 = 6.7.
    let counterfactual =
        composition.counterfactual_in(&[("X", 2.0), ("Y", 4.7)], &[("X", 3.0)], &ctx()).unwrap();
    assert!((counterfactual[1].1 - 6.7).abs() < 1e-6, "{counterfactual:?}");
}

#[test]
fn an_operation_the_law_did_not_declare_is_a_typed_refusal() {
    let missing = "external_capability_missing";
    let at = [("X", 2.0)];

    // A law that declared only a mean and draws is not asked for a quantile, a distribution
    // function or a density, and nothing is built from its draws instead.
    let composition = prepare(verified(&mean_sample_declaration("v1"), 17));
    for (operation, arguments) in [
        (ProviderLawOperation::Quantile, [0.5]),
        (ProviderLawOperation::Cdf, [4.5]),
        (ProviderLawOperation::LogProbability, [4.5]),
    ] {
        let refusal =
            composition.conditional_in("Y", operation, &at, &arguments, &ctx()).unwrap_err();
        refused(&refusal, missing, detail::PROVIDER_LAW_OPERATION_UNDECLARED);
        assert!(refusal.to_string().contains('Y'), "the law is named: {refusal}");
        assert!(refusal.refusals[0].capability.is_some(), "{refusal:?}");
    }

    // A law that declared everything but a density is not asked for one either.
    let ranked = prepare(verified(&rank_declaration(), 17));
    let refusal = ranked
        .conditional_in("Y", ProviderLawOperation::LogProbability, &at, &[4.5], &ctx())
        .unwrap_err();
    refused(&refusal, missing, detail::PROVIDER_LAW_OPERATION_UNDECLARED);

    // A declared operation is not refused for the others' sake.
    assert!(ranked.conditional_in("Y", ProviderLawOperation::Mean, &at, &[], &ctx()).is_ok());
}

#[test]
fn an_intervention_runs_only_the_operations_the_provider_declared() {
    // An uncoupled law that declares a distribution function and a quantile, and not draws,
    // still answers the quantile. Drawing it under an intervention on its parent asks for
    // the sample, which was not declared.
    let declared = law_declaration(
        DisturbanceCoupling::None,
        &[C::Cdf, C::Quantile],
        SupportDomain::Real,
        "v1",
        None,
    );
    let composition = prepare(verified(&declared, 17));
    let at = [("X", 2.0)];
    let median =
        composition.conditional_in("Y", ProviderLawOperation::Quantile, &at, &[0.5], &ctx());
    assert!((median.unwrap()[0] - 4.5).abs() < 1e-9);
    let refusal = composition.interventional_mean_in("Y", &at, 8, &ctx()).unwrap_err();
    refused(&refusal, "external_capability_missing", detail::PROVIDER_LAW_OPERATION_UNDECLARED);
    assert_eq!(refusal.refusals[0].capability, Some(C::Sample));
    assert!(refusal.to_string().contains('Y'), "the law is named: {refusal}");
}

#[test]
fn a_law_not_verified_for_the_exact_request_is_refused() {
    let law = verified(&mean_sample_declaration("v1"), 17);

    let mut other_request = request(law.clone());
    other_request.provider_laws[0].expected_identity.request_id = "another request".into();
    let refusal = StudyBuilder::provider_composition(&other_request, &ctx()).unwrap_err();
    refused(&refusal, "external_verification_failed", provider_transport::RECEIPT_DOES_NOT_COVER);

    let mut other_version = request(law.clone());
    other_version.provider_laws[0].expected_identity.version_id = "v2".into();
    let refusal = StudyBuilder::provider_composition(&other_version, &ctx()).unwrap_err();
    refused(&refusal, "external_verification_failed", provider_transport::RECEIPT_DOES_NOT_COVER);

    // The composition names another quantity than the law was verified for.
    let mut other_quantity = request(law);
    other_quantity.provider_laws[0].declaration.output = quantity("Z");
    let refusal = StudyBuilder::provider_composition(&other_quantity, &ctx()).unwrap_err();
    refused(&refusal, "external_binding_mismatch", provider_transport::QUANTITY_NOT_DECLARED);
}

#[test]
fn the_plan_identity_follows_the_declaration_and_the_receipt_and_nothing_else() {
    let base = prepare(verified(&mean_sample_declaration("v1"), 17));
    let again = prepare(verified(&mean_sample_declaration("v1"), 17));
    assert_eq!(base.plan_identity_hex(), again.plan_identity_hex());
    assert_eq!(base.identity_hex(), again.identity_hex());

    // Another declaration: the provider version is a declared field.
    let other_declaration = prepare(verified(&mean_sample_declaration("v2"), 17));
    assert_ne!(base.plan_identity_hex(), other_declaration.plan_identity_hex());
    assert_ne!(base.identity_hex(), other_declaration.identity_hex());

    // The same declaration with another receipt: the probes drew other seeds.
    let first = verified(&mean_sample_declaration("v1"), 17);
    let second = verified(&mean_sample_declaration("v1"), 18);
    assert_eq!(first.declaration_digest(), second.declaration_digest());
    assert_ne!(first.receipt_digest(), second.receipt_digest());
    let other_receipt = prepare(second);
    assert_ne!(base.plan_identity_hex(), other_receipt.plan_identity_hex());
    assert_ne!(base.identity_hex(), other_receipt.identity_hex());

    // A number of the linear mechanism is not part of the plan, and is part of the identity.
    let mut shifted = request(verified(&mean_sample_declaration("v1"), 17));
    shifted.mechanisms = vec![x_mechanism(1.5)];
    let shifted = StudyBuilder::provider_composition(&shifted, &ctx()).unwrap();
    assert_eq!(base.plan_identity_hex(), shifted.plan_identity_hex());
    assert_ne!(base.identity_hex(), shifted.identity_hex());
}

#[test]
fn a_small_budget_refuses_with_the_resource_limit_and_the_registered_detail() {
    let composition = prepare(verified(&mean_sample_declaration("v1"), 17));
    let resource = "execution_resource_limit";

    let little_work = ctx().with_composition_work_limit(10);
    let refusal = composition.sample_in(&[], 1_000, &little_work).unwrap_err();
    refused(&refusal, resource, detail::PROVIDER_LAW_RESOURCE_REFUSED);

    let little_memory = ExecutionContext::for_tests(1).with_memory_limit(Some(1_024));
    let refusal = composition.sample_in(&[], 10_000, &little_memory).unwrap_err();
    refused(&refusal, resource, detail::PROVIDER_LAW_RESOURCE_REFUSED);
    let refusal =
        composition.interventional_mean_in("Y", &[("X", 2.0)], 10_000, &little_memory).unwrap_err();
    refused(&refusal, resource, detail::PROVIDER_LAW_RESOURCE_REFUSED);

    // The same run under the default budget is fine, and a cancelled one is no claim.
    assert!(composition.sample_in(&[], 1_000, &ctx()).is_ok());
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    let refusal = composition.sample_in(&[], 1_000, &cancelled).unwrap_err();
    assert_eq!(refusal.code(), "cancelled_no_claim");
}

#[test]
fn a_value_outside_the_declared_region_is_refused_and_never_evaluated() {
    let law = verified(
        &law_declaration(
            DisturbanceCoupling::AdditiveResidual,
            &[C::Sample, C::Mean],
            SupportDomain::interval(0.0, 1.0),
            "v1",
            None,
        ),
        17,
    );
    let composition = prepare(law);
    // Inside the declared parent domain the law runs.
    assert!(composition.sample_in(&[("X", 0.5)], 100, &ctx()).is_ok());
    // Outside it, whether intervened or produced upstream, the law is not evaluated.
    let refusal = composition.sample_in(&[("X", 5.0)], 100, &ctx()).unwrap_err();
    refused(&refusal, "route_not_supported", detail::PROVIDER_LAW_REGION_VIOLATED);
    let refusal = composition.sample_in(&[], 100, &ctx()).unwrap_err();
    refused(&refusal, "route_not_supported", detail::PROVIDER_LAW_REGION_VIOLATED);
    let refusal = composition
        .conditional_in("Y", ProviderLawOperation::Mean, &[("X", -1.0)], &[], &ctx())
        .unwrap_err();
    refused(&refusal, "route_not_supported", detail::PROVIDER_LAW_REGION_VIOLATED);
}

#[test]
fn what_an_executed_law_cannot_honour_is_refused_not_ignored() {
    let law = verified(&mean_sample_declaration("v1"), 17);
    let composition = prepare(law.clone());

    // A parameter law or a dependence between estimates describes parameters the law lacks.
    let mut joint = request(law.clone());
    joint.dependence = DependenceInput::AlignedJointLaw {
        law_id: "joint".into(),
        meaning: antecedent_model::compose::UncertaintyMeaning::Posterior,
        parameters: Vec::new(),
        covariance: Vec::new(),
    };
    let refusal = StudyBuilder::provider_composition(&joint, &ctx()).unwrap_err();
    refused(&refusal, "route_not_supported", detail::PROVIDER_LAW_INPUT_NOT_HONOURED);

    let mut parameter_law = request(law);
    parameter_law.mechanisms[0].uncertainty =
        Some(antecedent_model::compose::MechanismUncertainty {
            meaning: antecedent_model::compose::UncertaintyMeaning::SamplingDistribution,
            parameters: vec![antecedent_model::compose::ParameterTerm::Intercept],
            covariance: vec![0.25],
        });
    let refusal = StudyBuilder::provider_composition(&parameter_law, &ctx()).unwrap_err();
    refused(&refusal, "route_not_supported", detail::PROVIDER_LAW_INPUT_NOT_HONOURED);

    // The interval is the central interval of the law of the contrast under the model: under
    // do(X=1) the law of Y is N(2.5, 0.5^2), so the median is 2.5 and the central 95% interval is
    // 2.5 -/+ 1.96 * 0.5. The empirical quantile at 0.025 of 10_000 draws has standard error
    // sqrt(0.025 * 0.975 / 10_000) / (phi(1.96) / 0.5) = 0.0134; the tolerance is five of them.
    let contrast = MeanContrast {
        outcome: "Y".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] }],
    };
    let interval = composition
        .interval_in(&contrast, 0.95, &ctx().with_composition_interval_draws(10_000))
        .unwrap();
    assert!((interval.point - 2.5).abs() < 0.07, "{interval:?}");
    assert!((interval.lower - 1.52).abs() < 0.07, "{interval:?}");
    assert!((interval.upper - 3.48).abs() < 0.07, "{interval:?}");
    let refusal = composition.interval_in(&contrast, 1.5, &ctx()).unwrap_err();
    assert_eq!(refusal.details(), [detail::INTERVAL_INVALID]);
}

#[test]
fn a_counterfactual_needs_a_declared_coupling() {
    let uncoupled = law_declaration(
        DisturbanceCoupling::None,
        &[C::Sample, C::Mean, C::Cdf, C::Quantile],
        SupportDomain::Real,
        "v1",
        None,
    );
    let composition = prepare(verified(&uncoupled, 17));
    // Forward draws and interventions work without a coupling.
    assert!(composition.sample_in(&[("X", 2.0)], 100, &ctx()).is_ok());
    let refusal = composition
        .counterfactual_in(&[("X", 1.0), ("Y", 3.0)], &[("X", 2.0)], &ctx())
        .unwrap_err();
    refused(&refusal, "route_not_supported", detail::PROVIDER_LAW_COUPLING_UNDECLARED);
}

#[test]
fn an_additive_coupling_on_a_bounded_output_is_refused_at_verification() {
    let mut bounded = mean_sample_declaration("v1");
    bounded.output_support = SupportDomain::interval(0.0, 1.0);
    let refusal = verify_provider_law(
        &bounded,
        Arc::new(NormalLaw),
        &plan(17),
        &ExecutionContext::for_tests(3),
    )
    .unwrap_err();
    assert_eq!(refusal.code, "mechanism_composition_incoherent");
    assert_eq!(refusal.detail, detail::PROVIDER_LAW_COUPLING_SUPPORT_INADMISSIBLE);
}

#[test]
fn a_closed_form_exists_only_when_the_law_was_verified_against_one() {
    // No declared form: the law is reached through its own operations.
    let without = prepare(verified(&mean_sample_declaration("v1"), 17));
    let refusal = without.closed_form("Y").unwrap_err();
    refused(&refusal, "route_not_supported", detail::PROVIDER_LAW_CLOSED_FORM_ABSENT);
    let refusal = without.into_closed_form_composition().unwrap_err();
    refused(&refusal, "route_not_supported", detail::PROVIDER_LAW_CLOSED_FORM_ABSENT);

    // A declared and verified form is the form the closed-form composition would read, and
    // rebuilding the composition from it would lose the provider's identity.
    let form = ProviderClosedForm::linear_gaussian(0.5, &[2.0], 0.25).unwrap();
    let declaration = law_declaration(
        DisturbanceCoupling::AdditiveResidual,
        &[C::Sample, C::Mean],
        SupportDomain::Real,
        "v1",
        Some(closed_form_digest(&form)),
    );
    let law = verify_provider_law_with_closed_form(
        &declaration,
        Arc::new(NormalLaw),
        &form,
        &plan(17),
        &ExecutionContext::for_tests(3),
    )
    .expect("the executor agrees with the form");
    let with = prepare(law);
    assert_eq!(
        with.closed_form("Y").unwrap(),
        MechanismForm::LinearGaussian {
            intercept: 0.5,
            sigma: 0.5,
            coefficients: vec![("X".into(), 2.0)],
        }
    );
    let refusal = with.into_closed_form_composition().unwrap_err();
    refused(
        &refusal,
        "mechanism_composition_incoherent",
        detail::PROVIDER_LAW_ORIGIN_NOT_PRESERVED,
    );
}
