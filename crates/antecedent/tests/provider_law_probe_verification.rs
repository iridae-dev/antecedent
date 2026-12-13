//! Verification of the probes that test a provider's supplied conditional law against its
//! declaration and a stated closed form.
//!
//! What the unit computes is a set of coherence probes, not a goodness-of-fit test against a true
//! law: (1) the quantile function inverts the distribution function, `F(Q(u)) = u`; (2) a
//! declared mean agrees with the mean of seeded draws within `k` standard errors of that mean,
//! `se = sd / sqrt(n)`, plus a tolerance; (3) a declared log density has total mass one, summed
//! over a finite support or integrated (adaptive Gauss-Kronrod) over a bounded interval; (4) an
//! executor agrees with a declared closed form at its probe points. Passing shows the executor is
//! coherent with what it declares; it shows nothing about whether the law is scientifically right.
//!
//! Each probe is checked by presenting a deliberately wrong law and comparing the value the
//! refusal reports with a number computed by `scipy` 1.14.1
//! (`assurance/verification/conformance/composition/provider_law_verification/reference.py`,
//! locked beside it), and by hand:
//!
//! * a quantile function shifted by `delta` has `F(Q(u)) = Phi(Phi^-1(u) + delta / sigma)`; for
//!   `u = 0.1`, `delta = 0.25`, `sigma = 0.5` the refusal reports `Phi(-1.2816 + 0.5) = 0.2172`;
//! * the density `k * 12 x (1 - x)^2` on `[0, 1]` has total mass `12 B(2, 3) k = 12 (1! 2! / 4!) k
//!   = k`, so `k = 1.2` is refused with total 1.2;
//! * masses `(0.3, 0.8)` on `{0, 1}` sum to 1.1;
//! * a Bernoulli(0.3) executor has `F(0) = 0.7` while a declared table with `P(1) = 0.4` has
//!   `F(0) = 0.6`.
//!
//! Error probabilities of the test itself. Every refusal asserted here is deterministic except the
//! mean probe, which compares a seeded sample mean with a declared one. A correct law is refused
//! by one mean probe with probability at most `2 (1 - Phi(5)) = 5.7e-7` (one probe point for a
//! parent-free law; the oracle stores the value). The wrong mean is off by 0.5 = 64 standard
//! errors of 4096 draws with `sigma = 0.5`, so it escapes only if the draw error offsets 59
//! standard errors, a probability below `1e-300`. The assertion that the reported sample mean is
//! within six standard errors of the true mean fails with probability `2 (1 - Phi(6)) = 2.0e-9`.
//! The fixed seed makes the outcome the same on every run.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{
    DisturbanceCoupling, LawExecutor, ProbePlan, ProviderClosedForm, ProviderFailure,
    ProviderLawDeclaration, closed_form_digest, verify_provider_law,
    verify_provider_law_with_closed_form,
};
use antecedent_contract::interface_contract::SupportDomain;
use antecedent_contract::{
    DistributionMeaning, ExternalCapability as C, ExternalRefusal, LawProviderContract,
    ProviderObjectIdentity, QuantityRole, ScientificQuantity, VerificationProbeKind, probe_name,
};
use antecedent_core::ExecutionContext;
use antecedent_core::reason_details::{external_object_verification, provider_transport};
use antecedent_kernels::special::{norm_cdf, norm_inv};
use serde_json::Value;

/// The reference values.
const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assurance/verification/conformance/composition/provider_law_verification/expected.json"
));

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("the provider law verification oracle parses")
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("the oracle value is a number")
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn plan(oracle: &Value) -> ProbePlan {
    let draws = oracle["normal"]["draws"].as_u64().expect("draws");
    ProbePlan::new(1, usize::try_from(draws).expect("a draw count"), 17)
}

fn unit(seed: u64) -> f64 {
    ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

/// `Y ~ Normal(mu, sigma^2)` with no parents. `mean_bias` is added to the declared mean only, and
/// `quantile_shift` to the quantile function only.
struct NormalLaw {
    mu: f64,
    sigma: f64,
    mean_bias: f64,
    quantile_shift: f64,
}

impl LawExecutor for NormalLaw {
    fn mean(&self, _parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
        output.fill(self.mu + self.mean_bias);
        Ok(())
    }

    fn sample(
        &self,
        _parents: &[&[f64]],
        seeds: &[u64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for (slot, &seed) in output.iter_mut().zip(seeds) {
            *slot = self.mu + self.sigma * norm_inv(unit(seed));
        }
        Ok(())
    }

    fn cdf(
        &self,
        _parents: &[&[f64]],
        values: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for (slot, &value) in output.iter_mut().zip(values) {
            *slot = norm_cdf((value - self.mu) / self.sigma);
        }
        Ok(())
    }

    fn quantile(
        &self,
        _parents: &[&[f64]],
        probabilities: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for (slot, &p) in output.iter_mut().zip(probabilities) {
            *slot = self.mu + self.sigma * norm_inv(p) + self.quantile_shift;
        }
        Ok(())
    }
}

/// `Y ~ Bernoulli(p)` with no parents, as a distribution function and a quantile function.
struct BernoulliLaw {
    p: f64,
}

impl LawExecutor for BernoulliLaw {
    fn cdf(
        &self,
        _parents: &[&[f64]],
        values: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for (slot, &value) in output.iter_mut().zip(values) {
            *slot = if value < 0.0 {
                0.0
            } else if value < 1.0 {
                1.0 - self.p
            } else {
                1.0
            };
        }
        Ok(())
    }

    fn quantile(
        &self,
        _parents: &[&[f64]],
        probabilities: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for (slot, &level) in output.iter_mut().zip(probabilities) {
            *slot = f64::from(level > 1.0 - self.p);
        }
        Ok(())
    }
}

/// A mass function on `{0, 1}` that declares only its log probability.
struct MassFunction {
    masses: [f64; 2],
}

impl LawExecutor for MassFunction {
    fn log_probability(
        &self,
        _parents: &[&[f64]],
        values: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for (slot, &value) in output.iter_mut().zip(values) {
            *slot = if value > 0.5 { self.masses[1].ln() } else { self.masses[0].ln() };
        }
        Ok(())
    }
}

/// The density `scale * 12 x (1 - x)^2` on `[0, 1]`, declared only as a log density.
struct BetaDensity {
    scale: f64,
}

impl LawExecutor for BetaDensity {
    fn log_probability(
        &self,
        _parents: &[&[f64]],
        values: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for (slot, &x) in output.iter_mut().zip(values) {
            *slot = (self.scale * 12.0 * x * (1.0 - x) * (1.0 - x)).ln();
        }
        Ok(())
    }
}

fn declaration(
    capabilities: &[C],
    output: SupportDomain,
    form_digest: Option<String>,
) -> ProviderLawDeclaration {
    ProviderLawDeclaration {
        contract: LawProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: "provider".into(),
                object_id: "law".into(),
                version_id: "v1".into(),
                snapshot_id: "snapshot".into(),
                request_id: "request".into(),
            },
            quantities: vec![ScientificQuantity {
                variable_id: "Y".into(),
                variable_name: "label of Y".into(),
                role: QuantityRole::Outcome,
                units: "u".into(),
                population_id: "pop".into(),
                regime_id: "observational".into(),
                horizon: 0,
                functional_id: "realization".into(),
                conditioning: Vec::new(),
                transform_id: "identity".into(),
            }],
            meaning: DistributionMeaning::InterventionalPredictive,
            capabilities: capabilities.to_vec(),
        },
        parents: Vec::new(),
        parent_domains: Vec::new(),
        output_support: output,
        integer_valued: false,
        atoms: Vec::new(),
        coupling: DisturbanceCoupling::None,
        residual_reference: None,
        closed_form_digest: form_digest,
        invariance: Vec::new(),
    }
}

fn normal_operations() -> [C; 4] {
    [C::Sample, C::Mean, C::Cdf, C::Quantile]
}

/// A failed probe of the named kind, with the observed and expected values it reports.
fn failed(refusal: &ExternalRefusal, kind: VerificationProbeKind) -> (f64, f64) {
    assert_eq!(refusal.detail, external_object_verification::FAILED_PROBE, "{refusal:?}");
    let offending = refusal.offending.as_deref().unwrap_or_default();
    assert!(offending.starts_with(probe_name(kind)), "{offending}");
    let observed =
        refusal.supplied.as_deref().expect("the observed value").parse().expect("a number");
    let expected = refusal
        .expected
        .as_deref()
        .and_then(|text| text.split_whitespace().next())
        .expect("the expected value")
        .parse()
        .expect("a number");
    (observed, expected)
}

fn close(observed: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((observed - expected).abs() <= tolerance, "{what}: {observed} vs {expected}");
}

/// A normal law that agrees with its declaration and its closed form is verified and verifies
/// again; a declared mean that the seeded draws do not support is refused, and the refusal
/// reports the sample mean of the draws, which lies within six standard errors of the true mean.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_declared_mean_is_held_to_the_standard_error_of_the_seeded_draws() {
    antecedent::evidence_unit!("capability", "structural.provider_law_verification");
    let oracle = oracle();
    let mu = number(&oracle["normal"]["mu"]);
    let sigma = number(&oracle["normal"]["sigma"]);
    let plan = plan(&oracle);
    let honest = || NormalLaw { mu, sigma, mean_bias: 0.0, quantile_shift: 0.0 };

    let form = ProviderClosedForm::linear_gaussian(mu, &[], sigma * sigma).expect("a form");
    let named =
        declaration(&normal_operations(), SupportDomain::Real, Some(closed_form_digest(&form)));
    let law =
        verify_provider_law_with_closed_form(&named, Arc::new(honest()), &form, &plan, &ctx())
            .expect("a law that matches its declaration and closed form is verified");
    // Verifying again under the same declaration is accepted; another declaration is not.
    let again = law
        .reverify(&named, Arc::new(honest()), &plan, &ctx())
        .expect("the same declaration verifies again");
    assert_eq!(again.declaration_digest(), law.declaration_digest());
    let mut changed = named.clone();
    changed.contract.identity.version_id = "v2".into();
    let refusal = law
        .reverify(&changed, Arc::new(honest()), &plan, &ctx())
        .expect_err("a changed declaration is refused");
    assert_eq!(refusal.detail, provider_transport::IDENTITY_MISMATCH);

    // A declared mean 0.5 away from the law's mean is 64 standard errors of 4096 draws.
    let offset = number(&oracle["normal"]["wrong_mean_offset"]);
    let biased = || NormalLaw { mu, sigma, mean_bias: offset, quantile_shift: 0.0 };
    let plain = declaration(&normal_operations(), SupportDomain::Real, None);
    let refusal = verify_provider_law(&plain, Arc::new(biased()), &plan, &ctx())
        .expect_err("a declared mean the draws do not support is refused");
    let (sample_mean, declared) = failed(&refusal, VerificationProbeKind::Moments);
    close(declared, mu + offset, 1e-12, "the declared mean");
    let band = number(&oracle["normal"]["sample_mean_band_six_standard_errors"]);
    close(sample_mean, mu, band, "the sample mean of the seeded draws");
    // Verifying again with a wrong executor is refused as well.
    let refusal = law
        .reverify(&named, Arc::new(biased()), &plan, &ctx())
        .expect_err("a re-presented provider is probed afresh");
    assert_eq!(refusal.detail, external_object_verification::FAILED_PROBE);
}

/// A quantile function that does not invert the distribution function is refused at the first
/// level, and the refusal reports `F(Q(u)) = Phi(Phi^-1(u) + delta / sigma)`.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_quantile_function_must_invert_the_distribution_function() {
    antecedent::evidence_unit!("capability", "structural.provider_law_verification");
    let oracle = oracle();
    let tolerance = number(&oracle["tolerance"]["absolute"]);
    let mu = number(&oracle["normal"]["mu"]);
    let sigma = number(&oracle["normal"]["sigma"]);
    let shift = number(&oracle["quantile_shift"]["shift"]);
    let plain = declaration(&normal_operations(), SupportDomain::Real, None);

    let sound = NormalLaw { mu, sigma, mean_bias: 0.0, quantile_shift: 0.0 };
    assert!(verify_provider_law(&plain, Arc::new(sound), &plan(&oracle), &ctx()).is_ok());

    let skewed = NormalLaw { mu, sigma, mean_bias: 0.0, quantile_shift: shift };
    let refusal = verify_provider_law(&plain, Arc::new(skewed), &plan(&oracle), &ctx())
        .expect_err("a shifted quantile function is refused");
    let (observed, expected) = failed(&refusal, VerificationProbeKind::Normalization);
    close(expected, number(&oracle["quantile_shift"]["first_level"]), 1e-15, "the level");
    close(
        observed,
        number(&oracle["quantile_shift"]["cdf_at_shifted_first_quantile"]),
        tolerance,
        "the distribution function at the shifted quantile",
    );
}

/// A declared log density has total mass one: the density `12 x (1 - x)^2` of a Beta(2, 3) law
/// integrates to `12 B(2, 3) = 1` and is verified; scaled by 1.2 its mass is 1.2 and it is
/// refused with that total. Masses `(0.7, 0.3)` on `{0, 1}` are verified; `(0.3, 0.8)` sum to 1.1
/// and are refused with that total.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_declared_density_must_have_total_mass_one() {
    antecedent::evidence_unit!("capability", "structural.provider_law_verification");
    let oracle = oracle();
    let tolerance = number(&oracle["tolerance"]["absolute"]);
    let plan = plan(&oracle);

    let bounded = declaration(&[C::LogProbability], SupportDomain::interval(0.0, 1.0), None);
    let right = number(&oracle["bounded_density"]["correct_scale"]);
    assert!(
        verify_provider_law(&bounded, Arc::new(BetaDensity { scale: right }), &plan, &ctx())
            .is_ok()
    );
    let wrong = number(&oracle["bounded_density"]["wrong_scale"]);
    let refusal =
        verify_provider_law(&bounded, Arc::new(BetaDensity { scale: wrong }), &plan, &ctx())
            .expect_err("a density of mass 1.2 is refused");
    let (total, expected) = failed(&refusal, VerificationProbeKind::Normalization);
    close(expected, 1.0, 1e-15, "the required mass");
    close(total, number(&oracle["bounded_density"]["wrong_integral"]), tolerance, "scipy quad");
    close(total, 1.2, tolerance, "the hand integral 1.2 * 12 B(2, 3)");

    let finite = declaration(&[C::LogProbability], SupportDomain::Binary, None);
    let normalised = MassFunction { masses: [0.7, 0.3] };
    assert!(verify_provider_law(&finite, Arc::new(normalised), &plan, &ctx()).is_ok());
    let masses = oracle["finite_support"]["unnormalised_masses"].as_array().expect("masses");
    let lopsided = MassFunction { masses: [number(&masses[0]), number(&masses[1])] };
    let refusal = verify_provider_law(&finite, Arc::new(lopsided), &plan, &ctx())
        .expect_err("masses that sum to 1.1 are refused");
    let (total, _) = failed(&refusal, VerificationProbeKind::Normalization);
    close(total, number(&oracle["finite_support"]["unnormalised_total"]), tolerance, "the sum");
    close(total, 1.1, tolerance, "the hand sum 0.3 + 0.8");
}

/// An executor must agree with the closed form its declaration names. A Bernoulli(0.3) executor
/// has `F(0) = 0.7`; the declared table `(0.6, 0.4)` has `F(0) = 0.6`, and the refusal reports
/// both at the first threshold. The matching table verifies.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn an_executor_is_held_to_its_declared_closed_form_at_the_probe_points() {
    antecedent::evidence_unit!("capability", "structural.provider_law_verification");
    let oracle = oracle();
    let tolerance = number(&oracle["tolerance"]["absolute"]);
    let plan = plan(&oracle);
    let executor_p = number(&oracle["closed_form"]["executor_probability_of_one"]);
    let form_p = number(&oracle["closed_form"]["form_probability_of_one"]);
    let levels: Vec<String> = vec!["0".into(), "1".into()];
    let table = |p: f64| {
        ProviderClosedForm::finite_table(&levels, &[(Vec::new(), vec![1.0 - p, p])])
            .expect("a table")
    };
    #[allow(
        clippy::result_large_err,
        reason = "the verification returns the shared ExternalRefusal"
    )]
    let run = |form: &ProviderClosedForm| {
        let named = declaration(
            &[C::Cdf, C::Quantile],
            SupportDomain::Binary,
            Some(closed_form_digest(form)),
        );
        verify_provider_law_with_closed_form(
            &named,
            Arc::new(BernoulliLaw { p: executor_p }),
            form,
            &plan,
            &ctx(),
        )
    };
    assert!(run(&table(executor_p)).is_ok(), "the matching table verifies");
    let refusal = run(&table(form_p)).expect_err("a table the executor does not follow is refused");
    let (observed, expected) = failed(&refusal, VerificationProbeKind::ClosedFormAgreement);
    close(observed, number(&oracle["closed_form"]["executor_cdf_at_zero"]), tolerance, "executor");
    close(expected, number(&oracle["closed_form"]["form_cdf_at_zero"]), tolerance, "table");
    close(observed, 1.0 - 0.3, tolerance, "F(0) = 1 - p, by hand");
    close(expected, 1.0 - 0.4, tolerance, "F(0) = 1 - p, by hand");
}
