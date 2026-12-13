//! Verification of the model-based central interval of the law of a contrast composed from a
//! supplied conditional law, and of the simulation error reported beside it.
//!
//! The contrast is the outcome `Y` of one arm, `Y | x ~ Normal(0.5 + 2 x, 0.5^2)` under `do(X = 1)`,
//! whose law is `Normal(2.5, 0.5^2)`. The interval of level `L` is the pair of quantiles of that law
//! at `(1 - L) / 2` and `(1 + L) / 2`, so its bounds are `2.5 -/+ z * 0.5` with
//! `z = Phi^-1((1 + L) / 2)`; at `L = 0.95`, `z = 1.96` and the interval is `(1.52, 3.48)`. The
//! interval is the law's own spread under the premise that the supplied law is the law of its
//! quantity; it represents no estimation uncertainty of the law's parameters, so its first-order
//! standard error is zero.
//!
//! * When the law declares its quantile and the arm sets every parent, the bounds are the declared
//!   quantiles and there is no simulation error: they equal `scipy.stats.norm.ppf` to a few ulps.
//! * Otherwise the bounds are empirical quantiles of draws. A sample `p`-quantile has standard
//!   error `sqrt(p (1 - p) / n) / f(q)` (Serfling 1980; van der Vaart 1998); for `n = 20000`,
//!   `p = 0.05`, `f(q) = phi(1.6449) / 0.5 = 0.20628`: `sqrt(0.0475 / 20000) / 0.20628 = 0.00747`.
//!   The tolerance is six of them, stored by the oracle.
//! * The simulation error of each quantile is a distribution-free bracket `[x_(l), x_(u)]` of
//!   order statistics: with `B` the number of draws below the true quantile, `B ~ Binomial(n, p)`
//!   and the bracket covers it with probability `P(l <= B <= u - 1)`, the widest ranks with each
//!   tail at most 0.025 (David and Nagaraja 2003; Hahn and Meeker 1991). The ranks are those of
//!   `scipy.stats.binom`. The test checks them without a statistical tolerance: the executor
//!   records every draw it produces, and the bracket must equal the order statistics of the
//!   recorded draws at the oracle's ranks. By hand, for `n = 10` and `p = 0.5`:
//!   `P(B <= 1) = 11 / 1024 < 0.025 < P(B <= 2) = 56 / 1024` gives `l = 2`, symmetrically
//!   `u = 9`, with coverage `1 - 22 / 1024`.
//!
//! Error probabilities of the test itself: the empirical-quantile and bracket-endpoint comparisons
//! are within six standard errors, each failing by chance with probability `2.0e-9` (nine
//! statistics); every other assertion is deterministic given the recorded draws.
//!
//! The reference values are computed by `numpy` 2.1.3 and `scipy` 1.14.1
//! (`assurance/verification/conformance/composition/provider_composition_interval/reference.py`,
//! locked beside it).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, Mutex};

use antecedent::analysis::mechanism_composition::{
    PreparedProviderComposition, ProviderCompositionRequest, ProviderLawInput,
};
use antecedent::{
    DependenceInput, DisturbanceCoupling, LawExecutor, MechanismInput, MechanismSource, ProbePlan,
    ProviderFailure, ProviderLawDeclaration, StudyBuilder, verify_provider_law,
};
use antecedent_contract::interface_contract::SupportDomain;
use antecedent_contract::{
    DistributionMeaning, ExternalCapability as C, LawProviderContract, MechanismDeclaration,
    MechanismOriginKind, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_kernels::special::{norm_cdf, norm_inv};
use antecedent_model::compose::{ContrastArm, Domain, MeanContrast};
use serde_json::Value;

/// The reference values.
const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assurance/verification/conformance/composition/provider_composition_interval/expected.json"
));

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("the interval oracle parses")
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("the oracle value is a number")
}

fn rank(value: &Value) -> usize {
    usize::try_from(value.as_u64().expect("a rank")).expect("a rank")
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn unit(seed: u64) -> f64 {
    ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

/// `Y | x ~ Normal(0.5 + 2 x, 0.5^2)`, answering every operation and recording every draw it
/// returns. Which operations a request may use is decided by the declaration alone.
struct RecordingNormal {
    drawn: Mutex<Vec<f64>>,
}

impl RecordingNormal {
    const INTERCEPT: f64 = 0.5;
    const SLOPE: f64 = 2.0;
    const SIGMA: f64 = 0.5;

    fn location(x: f64) -> f64 {
        Self::INTERCEPT + Self::SLOPE * x
    }

    fn take(&self) -> Vec<f64> {
        let mut drawn = self.drawn.lock().expect("the record");
        std::mem::take(&mut *drawn)
    }
}

impl LawExecutor for RecordingNormal {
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
        self.drawn.lock().expect("the record").extend_from_slice(output);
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

fn declaration(capabilities: &[C]) -> ProviderLawDeclaration {
    ProviderLawDeclaration {
        contract: LawProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: "provider".into(),
                object_id: "law".into(),
                version_id: "v1".into(),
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
        coupling: DisturbanceCoupling::None,
        residual_reference: None,
        closed_form_digest: None,
        invariance: Vec::new(),
    }
}

/// The composition `X -> Y` whose `Y` is the supplied law, declaring `capabilities`; the executor
/// is returned so a test can read what it drew.
fn composition(capabilities: &[C]) -> (PreparedProviderComposition, Arc<RecordingNormal>) {
    let executor = Arc::new(RecordingNormal { drawn: Mutex::new(Vec::new()) });
    let law = verify_provider_law(
        &declaration(capabilities),
        executor.clone(),
        &ProbePlan::new(5, 2048, 17).with_probe_range(-2.0, 2.0),
        &ExecutionContext::for_tests(3),
    )
    .expect("the supplied law is coherent with its declaration");
    let provider = ProviderLawInput::for_law(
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
    );
    let root = MechanismInput {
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
    };
    let prepared = StudyBuilder::provider_composition(
        &ProviderCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms: vec![root],
            provider_laws: vec![provider],
            edges: vec![("X".into(), "Y".into())],
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: true,
        },
        &ctx(),
    )
    .expect("the composition prepares");
    (prepared, executor)
}

/// The contrast: the outcome `Y` under `do(X = 1)`, one arm of weight one.
fn contrast() -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] }],
    }
}

/// The weighted empirical quantile the interval reads: the smallest draw whose running share
/// `(i + 1) / n` reaches `p` (the order statistic of rank `n p` for equal weights).
fn empirical_quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len() as f64;
    for (index, value) in sorted.iter().enumerate() {
        if (index + 1) as f64 / n >= p {
            return *value;
        }
    }
    sorted[sorted.len() - 1]
}

/// When the law declares its quantile and the arm sets its parent, the interval is the law's
/// declared quantile pair, exact, with no simulation error and no parameter uncertainty.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
#[allow(clippy::float_cmp, reason = "the declared quantile and the requested level are exact")]
fn the_interval_of_a_law_with_a_declared_quantile_is_its_exact_quantile_pair() {
    antecedent::evidence_unit!("capability", "structural.provider_composition_interval");
    let oracle = oracle();
    let (prepared, _) = composition(&[C::Sample, C::Mean, C::Cdf, C::Quantile]);
    for row in oracle["exact"].as_array().expect("exact") {
        let level = number(&row["level"]);
        let (interval, simulation) = prepared
            .interval_with_simulation_error_in(&contrast(), level, &ctx())
            .expect("the declared quantiles answer");
        assert!(simulation.is_exact(), "level {level}: no draw is taken");
        assert!(simulation.point_bracket().is_none() && simulation.lower_bracket().is_none());
        assert_eq!(interval.standard_error, 0.0, "no parameter uncertainty is represented");
        assert_eq!(interval.level, level);
        for (name, got, want) in [
            ("lower", interval.lower, number(&row["lower"])),
            ("point", interval.point, number(&row["point"])),
            ("upper", interval.upper, number(&row["upper"])),
        ] {
            assert!((got - want).abs() <= 1e-11, "level {level}: {name} {got} vs {want}");
        }
    }
    // By hand at 95 percent: 2.5 -/+ 1.96 * 0.5 = (1.52, 3.48); the tabulated 1.96 differs from
    // 1.959964 by 3.6e-5, so the bounds differ from the hand values by at most 1.8e-5.
    let (interval, _) =
        prepared.interval_with_simulation_error_in(&contrast(), 0.95, &ctx()).unwrap();
    assert!((interval.lower - 1.52).abs() <= 2e-5 && (interval.upper - 3.48).abs() <= 2e-5);
}

/// Bounds from draws are empirical quantiles of the law within six standard errors of a sample
/// quantile, and each carries an order-statistic bracket whose endpoints are the draws at the
/// binomial ranks and lie near the law's quantiles at those ranks.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
#[allow(clippy::float_cmp, reason = "the interval is the order statistic of the same draws")]
fn the_interval_from_draws_is_within_the_standard_error_of_a_sample_quantile_and_bracketed() {
    antecedent::evidence_unit!("capability", "structural.provider_composition_interval");
    let oracle = oracle();
    let empirical = &oracle["empirical"];
    let draws = usize::try_from(empirical["draws"].as_u64().expect("draws")).expect("draws");
    let level = number(&empirical["level"]);
    let (prepared, executor) = composition(&[C::Sample, C::Mean]);
    let _ = executor.take();

    let context = ctx().with_composition_interval_draws(draws);
    let (interval, simulation) = prepared
        .interval_with_simulation_error_in(&contrast(), level, &context)
        .expect("the draws answer");
    let recorded = executor.take();
    assert!(!simulation.is_exact());
    assert_eq!(simulation.draws(), draws);
    assert!((simulation.confidence() - 0.95).abs() <= 1e-15);
    assert_eq!(interval.standard_error, 0.0, "no parameter uncertainty is represented");
    assert!(interval.lower <= interval.point && interval.point <= interval.upper);

    let values = [interval.lower, interval.point, interval.upper];
    let brackets =
        [simulation.lower_bracket(), simulation.point_bracket(), simulation.upper_bracket()];
    assert_eq!(recorded.len(), draws, "one draw per row of the arm");
    let mut sorted = recorded;
    sorted.sort_by(f64::total_cmp);
    for (index, quantile) in
        empirical["quantiles"].as_array().expect("quantiles").iter().enumerate()
    {
        let p = number(&quantile["p"]);
        // The bound is the sample quantile of the draws, and lies within six standard errors of
        // the normal quantile.
        assert_eq!(values[index], empirical_quantile(&sorted, p), "p = {p}");
        let band = number(&quantile["band"]);
        let truth = number(&quantile["true_quantile"]);
        assert!(
            (values[index] - truth).abs() <= band,
            "p = {p}: {} vs {truth} (band {band})",
            values[index]
        );
        // The bracket is the pair of order statistics at the binomial ranks.
        let item = &empirical["brackets"][index];
        assert_eq!(number(&item["p"]), p);
        let (lower_rank, upper_rank) = (rank(&item["lower_rank"]), rank(&item["upper_rank"]));
        let (low, high) = brackets[index].expect("a bracket of draws");
        assert_eq!(
            low,
            sorted[lower_rank - 1],
            "p = {p}: the order statistic of rank {lower_rank}"
        );
        assert_eq!(
            high,
            sorted[upper_rank - 1],
            "p = {p}: the order statistic of rank {upper_rank}"
        );
        assert!(low <= values[index] && values[index] <= high);
        assert!(
            (low - number(&item["lower_theory"])).abs() <= number(&item["lower_band"]),
            "p = {p}: lower bracket {low}"
        );
        assert!(
            (high - number(&item["upper_theory"])).abs() <= number(&item["upper_band"]),
            "p = {p}: upper bracket {high}"
        );
        assert!(number(&item["coverage"]) >= 0.95, "the stated coverage of the ranks");
    }
}

/// The ranks of the brackets at 100 draws are those of the binomial distribution: the bracket of
/// the quartiles and the median equal the order statistics of the recorded draws at the ranks of
/// `scipy.stats.binom` (the widest pair with each tail at most 0.025), and the exact coverage of
/// each pair is the binomial probability stored with it.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
#[allow(clippy::float_cmp, reason = "the interval is the order statistic of the same draws")]
fn the_bracket_ranks_are_the_binomial_ranks_at_one_hundred_draws() {
    antecedent::evidence_unit!("capability", "structural.provider_composition_interval");
    let oracle = oracle();
    let ranks = &oracle["ranks"];
    let draws = usize::try_from(ranks["draws"].as_u64().expect("draws")).expect("draws");
    let (prepared, executor) = composition(&[C::Sample, C::Mean]);
    let _ = executor.take();
    let (interval, simulation) = prepared
        .interval_with_simulation_error_in(
            &contrast(),
            number(&ranks["level"]),
            &ctx().with_composition_interval_draws(draws),
        )
        .expect("one hundred draws bracket the quartiles");
    let mut sorted = executor.take();
    assert_eq!(sorted.len(), draws);
    sorted.sort_by(f64::total_cmp);

    let values = [interval.lower, interval.point, interval.upper];
    let brackets =
        [simulation.lower_bracket(), simulation.point_bracket(), simulation.upper_bracket()];
    for (index, item) in ranks["brackets"].as_array().expect("brackets").iter().enumerate() {
        let p = number(&item["p"]);
        let (lower_rank, upper_rank) = (rank(&item["lower_rank"]), rank(&item["upper_rank"]));
        assert_eq!(values[index], empirical_quantile(&sorted, p), "p = {p}");
        let (low, high) = brackets[index].expect("a bracket");
        assert_eq!(low, sorted[lower_rank - 1], "p = {p}: rank {lower_rank}");
        assert_eq!(high, sorted[upper_rank - 1], "p = {p}: rank {upper_rank}");
        assert!(number(&item["coverage"]) >= number(&ranks["confidence"]), "p = {p}");
    }
    // The median's ranks at 100 draws are (40, 61), the hand-checkable instance of the same rule
    // at ten draws being (2, 9) with coverage 1 - 22 / 1024.
    assert_eq!(rank(&ranks["brackets"][1]["lower_rank"]), 40);
    assert_eq!(rank(&ranks["brackets"][1]["upper_rank"]), 61);
    let tiny = &oracle["hand_tiny"];
    assert_eq!((rank(&tiny["lower_rank"]), rank(&tiny["upper_rank"])), (2, 9));
    assert!((number(&tiny["coverage"]) - (1.0 - 22.0 / 1024.0)).abs() <= 1e-15);
}
