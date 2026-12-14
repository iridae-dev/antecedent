//! Provider reverification and interval execution with a declared Gaussian law.
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(not(test), no_main)]

use std::sync::Arc;

use antecedent::analysis::mechanism_composition::{
    PreparedProviderComposition, ProviderCompositionRequest, ProviderLawInput,
};
use antecedent::{
    DependenceInput, DisturbanceCoupling, LawExecutor, MechanismInput, MechanismSource, ProbePlan,
    ProviderFailure, ProviderLawDeclaration, StudyBuilder, VerifiedProviderLaw,
    verify_provider_law,
};
use antecedent_contract::interface_contract::SupportDomain;
use antecedent_contract::{
    DistributionMeaning, ExternalCapability as C, LawProviderContract, MechanismDeclaration,
    MechanismOriginKind, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::{ContrastArm, Domain, MeanContrast};
use antecedent_stats::normal_ppf;

/// Rows per arm of every interval below.
const DRAWS: usize = 2048;

fn ctx(seed: u64) -> ExecutionContext {
    ExecutionContext::production(seed, 1).with_composition_interval_draws(DRAWS)
}

fn unit(seed: u64) -> f64 {
    ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

/// `Y | x ~ Normal(0.5 + 2 x, 0.5^2)`. The declaration admits sampling and means.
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
            *slot = Self::location(x) + 0.5 * normal_ppf(unit(seed));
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

fn reverify_binding(unusual: bool, seed: u64) {
    let mut declared =
        declaration(DisturbanceCoupling::AdditiveResidual, &[C::Sample, C::Mean], "v1");
    let original = verified(&declared);
    if unusual {
        declared.contract.identity.version_id = format!("another-version-{seed}");
    }
    let plan = ProbePlan::new(5, 2048, 17).with_probe_range(-2.0, 2.0);
    let result =
        VerifiedProviderLaw::reverify(&original, &declared, Arc::new(NormalLaw), &plan, &ctx(seed));
    if unusual {
        let refusal =
            result.expect_err("a new provider declaration cannot borrow an old verification");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::provider_transport::IDENTITY_MISMATCH
        );
    } else {
        let renewed = result.expect("the same provider declaration verifies again");
        assert_eq!(renewed.declaration_digest(), original.declaration_digest());
    }
}

fn provider_interval(unusual: bool, seed: u64) {
    let composition = sampling_law();
    let contrast = contrast(vec![arm(1.0, 2.0)]);
    let level = if unusual { 1.0 } else { 0.95 };
    let result =
        PreparedProviderComposition::interval_in(&composition, &contrast, level, &ctx(seed));
    if unusual {
        let refusal = result.expect_err("the confidence level is in the open unit interval");
        assert_eq!(refusal.code(), "invalid_argument");
        assert_eq!(
            refusal.details(),
            [antecedent_core::reason_details::mechanism_composition::INTERVAL_INVALID]
        );
    } else {
        let result = result.expect("the aligned provider supplies the interval law");
        // Under do(X=2), this provider has location 4.5 and scale 0.5.
        assert!((result.point - 4.5).abs() < 0.3);
        assert!(result.lower < result.point && result.point < result.upper);
    }
}

#[test]
fn provider_reverification_requires_the_original_declaration_digest() {
    reverify_binding(false, 7);
    reverify_binding(true, 7);
}

#[test]
fn provider_composition_rejects_an_invalid_interval_level() {
    provider_interval(false, 7);
    provider_interval(true, 7);
}

#[cfg(not(test))]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let Some((&lane, payload)) = data.split_first() else { return };
    let seed = payload.iter().take(8).fold(0_u64, |acc, byte| (acc << 8) | u64::from(*byte));
    let unusual = payload.first().is_some_and(|byte| byte & 1 != 0);
    if lane & 1 == 0 { reverify_binding(unusual, seed) } else { provider_interval(unusual, seed) }
});
