//! Engineering tests of the surface `external_prior_composition_known_truth.rs` covers. `external_prior_composition_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "exact values are compared exactly")]

use std::sync::Arc;

use antecedent_prob::{
    BetaHyperparameters, ComposedPrior, ExternalPriorSource, ExternalPriorWeight,
    GammaHyperparameters, GaussianCoefficientPrior, KernelFamily, PriorSet, PriorSpec, ProbError,
    TransportAdjustment, TransportContext, TransportKernel, TransportPolicy, WeightedTarget,
    apply_transport, apply_weighted_target_transport, compose_beta_power_priors,
    compose_external_priors, compose_gamma_power_priors, compose_with_transport,
    compose_with_weighted_target_transport, kernel_bandwidth_sensitivity,
};

fn close(got: f64, want: f64, what: &str) {
    let scale = want.abs().max(1.0);
    assert!((got - want).abs() <= 1e-12 * scale, "{what}: got {got}, want {want}");
}

fn gaussian(mean: &[f64], variance: &[f64]) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
        mean: Arc::from(mean.to_vec()),
        variance: Arc::from(variance.to_vec()),
    }));
    prior
}

fn source(
    id: &str,
    mean: &[f64],
    variance: &[f64],
    weight: ExternalPriorWeight,
    ess: Option<f64>,
) -> ExternalPriorSource {
    ExternalPriorSource { id: Arc::from(id), prior: gaussian(mean, variance), weight, ess }
}

fn power(alpha: f64) -> ExternalPriorWeight {
    ExternalPriorWeight::power(alpha).unwrap()
}

fn moments(prior: &PriorSet) -> (Vec<f64>, Vec<f64>) {
    let coef = prior.gaussian_coefficients().unwrap();
    (coef.mean.to_vec(), coef.variance.to_vec())
}

/// The precision-weighted closed form of one coefficient: `(mean, variance)` of
/// `N(m0, v0) * prod N(m_k, v_k)^alpha_k`.
fn tempered_product(m0: f64, v0: f64, parts: &[(f64, f64, f64)]) -> (f64, f64) {
    let mut precision = 1.0 / v0;
    let mut weighted = m0 / v0;
    for &(mean, variance, alpha) in parts {
        precision += alpha / variance;
        weighted += alpha * mean / variance;
    }
    (weighted / precision, 1.0 / precision)
}

fn refusal_code(error: &ProbError) -> &'static str {
    match error {
        ProbError::Refused { code, .. } => code,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn mixture_composition_and_claim_only_transport_match_their_closed_forms() {
    // Mixture: weight 0.4 on N(10, 1 / alpha) with alpha 1/2 (so variance 2), leftover 0.6 on
    // the baseline N(0, 100). Mean 0.4 * 10 = 4; second moment 0.4 * (2 + 100) + 0.6 * 100 =
    // 100.8; variance 100.8 - 16 = 84.8. The mixture path reports no composed ESS.
    let mixed = compose_external_priors(
        &[source(
            "m",
            &[10.0],
            &[1.0],
            ExternalPriorWeight::power_mixture(0.5, 0.4).unwrap(),
            Some(50.0),
        )],
        &gaussian(&[0.0], &[100.0]),
    )
    .unwrap();
    let (mean, variance) = moments(&mixed.prior);
    close(mean[0], 4.0, "mixture mean");
    close(variance[0], 84.8, "mixture variance");
    assert_eq!(mixed.composed_ess, None);
    close(mixed.effective_ess[0].unwrap(), 25.0, "mixture effective ess");

    // A claim-only transfer (populations differ, an invariance declared, no reweighting)
    // keeps the source's moments and discount, so the composition is the plain closed form.
    let sources = [source("c", &[1.5], &[0.5], power(0.8), None)];
    let context = TransportContext {
        source_populations: &[Some("us")],
        target_population: Some("eu"),
        policy: Some(TransportPolicy::InvariantEffectModifiers),
        adjustment: None,
        coef_index: None,
    };
    let baseline = gaussian(&[0.0], &[4.0]);
    let (composed, outcomes) = compose_with_transport(&sources, &baseline, &context).unwrap();
    assert!(outcomes[0].required && outcomes[0].alpha_override.is_none());
    let (mean, variance) = moments(&composed.prior);
    let (m, v) = tempered_product(0.0, 4.0, &[(1.5, 0.5, 0.8)]);
    close(mean[0], m, "claim-only mean");
    close(variance[0], v, "claim-only variance");
}

#[test]
fn composition_and_transport_refusals_name_what_is_wrong() {
    let baseline = gaussian(&[0.0], &[4.0]);
    // Mixture weights on some sources but not others are refused, not guessed.
    let mixed_modes = [
        source("a", &[1.0], &[1.0], power(1.0), None),
        source("b", &[2.0], &[1.0], ExternalPriorWeight::power_mixture(1.0, 0.5).unwrap(), None),
    ];
    assert!(matches!(
        compose_external_priors(&mixed_modes, &baseline),
        Err(ProbError::InvalidPrior { .. })
    ));
    // A source of a different dimension is a shape refusal.
    let wide = [source("w", &[1.0, 2.0], &[1.0, 1.0], power(1.0), None)];
    assert!(matches!(compose_external_priors(&wide, &baseline), Err(ProbError::Shape { .. })));
    // A count discount outside [0, 1], and more successes than trials, are refused.
    let base = BetaHyperparameters { alpha: 1.0, beta: 1.0 };
    assert!(compose_beta_power_priors(base, &[(3, 10, 1.5)]).is_err());
    assert!(compose_beta_power_priors(base, &[(11, 10, 0.5)]).is_err());
    let rate = GammaHyperparameters { shape: 1.0, rate: 1.0 };
    assert!(compose_gamma_power_priors(rate, &[(3, -1.0, 0.5)]).is_err());
    // Differing populations without a declared invariance are refused with a typed code.
    let sources = [source("s", &[1.0], &[1.0], power(1.0), None)];
    let undeclared = TransportContext {
        source_populations: &[Some("us")],
        target_population: Some("eu"),
        policy: None,
        adjustment: None,
        coef_index: None,
    };
    let error = apply_transport(&sources, &undeclared).unwrap_err();
    assert_eq!(error.code(), "transport_policy_required");
    let error = compose_with_transport(&sources, &baseline, &undeclared).unwrap_err();
    assert_eq!(refusal_code(&error), "transport_policy_required");
    // An invariant propensity without weights forces the discount to zero with its reason.
    let propensity = TransportContext {
        policy: Some(TransportPolicy::InvariantPropensity),
        ..undeclared.clone()
    };
    let (_, outcomes) = apply_transport(&sources, &propensity).unwrap();
    assert_eq!(outcomes[0].alpha_override, Some(0.0));
    assert!(outcomes[0].zero_reason.as_deref().unwrap().contains("target_weights"));
    // A weighted target with 15 rows has Kish ESS 15 < 20 and is refused with a next attempt.
    let thin = WeightedTarget::from_row_weights(vec![1.0; 15], vec![1.0; 15]).unwrap();
    let error = apply_weighted_target_transport(
        &sources,
        TransportPolicy::InvariantConditionalOutcome,
        &thin,
        None,
    )
    .unwrap_err();
    assert_eq!(refusal_code(&error), "transport_target_overlap_failed");
    assert!(error.to_string().contains("Next attempt"));
    // A coefficient index past the prior's width is refused.
    let adjustment = TransportAdjustment::new(vec![1.0; 30], vec![1.0; 30]).unwrap();
    let out_of_range = TransportContext {
        policy: Some(TransportPolicy::InvariantConditionalOutcome),
        adjustment: Some(&adjustment),
        coef_index: Some(3),
        ..undeclared
    };
    assert_eq!(
        apply_transport(&sources, &out_of_range).unwrap_err().code(),
        "transport_coef_index_out_of_range"
    );
    // An empty bandwidth set is refused.
    assert!(
        kernel_bandwidth_sensitivity(KernelFamily::Gaussian, &[], &[0.0], &[1.0], 0.05).is_err()
    );
}

fn restriction<'a>(composed: &'a ComposedPrior, id: &str) -> Vec<&'a str> {
    composed
        .prior
        .restrictions
        .iter()
        .filter(|r| r.id.as_ref() == id)
        .map(|r| r.description.as_ref())
        .collect()
}

#[test]
fn the_composed_prior_records_its_composition_transport_and_kernel_assumptions() {
    let baseline = gaussian(&[0.0], &[4.0]);
    // The composition records every source with its requested and applied discounts.
    let sources = [
        source("first", &[1.0], &[1.0], power(0.5), None),
        source("second", &[2.0], &[1.0], power(0.25), None),
    ];
    let composed = compose_external_priors(&sources, &baseline).unwrap();
    let described = restriction(&composed, "external_composed_prior");
    assert_eq!(described.len(), 1);
    assert!(described[0].contains("first:alpha_req=0.5,alpha_app=0.5,w=none"));
    assert!(described[0].contains("second:alpha_req=0.25,alpha_app=0.25,w=none"));

    // A forced-zero transport records the requested and the applied discount apart, and the
    // transport claim with its populations.
    let context = TransportContext {
        source_populations: &[Some("us"), None],
        target_population: Some("eu"),
        policy: Some(TransportPolicy::InvariantPropensity),
        adjustment: None,
        coef_index: None,
    };
    let (transported, _) = compose_with_transport(&sources, &baseline, &context).unwrap();
    let described = restriction(&transported, "external_composed_prior");
    assert!(described[0].contains("first:alpha_req=0.5,alpha_app=0,w=none"));
    let claims = restriction(&transported, "external_transport_prior");
    assert_eq!(claims.len(), 2);
    assert!(claims[0].contains("TransportPolicy invariant_propensity for source=first"));
    assert!(claims[0].contains("source_pop=us target_pop=eu"));

    // A kernel target records the weighting and the kernel, whose id carries the exact
    // bandwidth bits, so two bandwidths give two different prior identities.
    let effects: Vec<f64> = (0..100).map(|i| 0.01 * f64::from(i)).collect();
    let distances: Vec<f64> = (0..100).map(|i| 0.02 * f64::from(i)).collect();
    for h in [0.75, 1.5] {
        let kernel = TransportKernel::new(KernelFamily::Gaussian, h).unwrap();
        let target = WeightedTarget::from_kernel(effects.clone(), &distances, kernel).unwrap();
        let (composed, _) = compose_with_weighted_target_transport(
            &sources[..1],
            &baseline,
            TransportPolicy::InvariantConditionalOutcome,
            &target,
            None,
        )
        .unwrap();
        assert_eq!(restriction(&composed, "external_transport_target_weighting").len(), 1);
        let kernel_id = format!("transport_kernel:gaussian:bandwidth_bits={:016x}", h.to_bits());
        assert_eq!(restriction(&composed, &kernel_id).len(), 1, "{kernel_id}");
    }
}
