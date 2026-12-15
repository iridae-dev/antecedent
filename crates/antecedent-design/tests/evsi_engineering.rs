//! Engineering tests of the surface `evsi.rs` covers. `evsi.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use std::sync::Arc;

use antecedent_contract::{
    ExternalCapability, ExternalContractError, ExternalScientificObject, ExternalTrustState,
    ProviderObjectIdentity, QuantityRole, ScientificQuantity, SignalProviderContract,
};
use std::collections::BTreeMap;

use antecedent_contract::evidence_ledger::{
    EvidenceLedger, Lineage, ObservationId, SourceDeclaration, SourceKind,
};
use antecedent_core::CancellationToken;
use antecedent_core::CausalRng;
use antecedent_design::evsi::{
    CostToUtilityMap, EvsiCandidate, EvsiError, EvsiRequest, IntegrationMethod, RankingBasis,
    StudyCostSpec, evaluate_evsi,
};
use antecedent_design::evsi::{EvsiEvidence, evaluate_evsi_with_evidence};
use antecedent_design::preposterior::DecisionSignal;
use antecedent_design::signal::{
    ExternalDecisionValues, ExternalLaw, ExternalSignal, ExternalSignalBody, NativeBinomialSignal,
    NativeGaussianMeanSignal, SignalLimits, SignalProvider, SignalRequest, SignalTrustLabel,
    SignalUpdateMode,
};
use antecedent_design::signal::{PreparedLaw, PreparedSignal, SignalError};
use antecedent_design::{
    AffineUtility, CandidateDesign, DecisionPrior, DecisionProblem, DesignCost, DesignError,
    DesignRankConfig, SamplingPlan,
};
use antecedent_test_support::within as near;

const EVSI_GAUSSIAN: f64 = 0.041_657_735_293_843_15;
const EVPI_GAUSSIAN: f64 = 0.197_796_557_401_306_07;

mod common;

fn quantity(role: QuantityRole, id: &str) -> ScientificQuantity {
    ScientificQuantity {
        role,
        units: "dimensionless".into(),
        functional_id: "state".into(),
        ..common::quantity(id)
    }
}

fn signal_request(candidate: &str, n: u64) -> SignalRequest {
    SignalRequest {
        candidate_id: candidate.into(),
        prior_id: "prior-1".into(),
        state_quantity: quantity(QuantityRole::Outcome, "schema:theta"),
        observation_quantity: quantity(QuantityRole::Outcome, "schema:signal"),
        sample_size: n,
        rng_seed: 11,
        evidence_lineage: vec!["snapshot:a".into()],
        conditional_independence: "iid_given_state".into(),
        limits: SignalLimits::default(),
    }
}

fn sampling(n: u64) -> CandidateDesign {
    CandidateDesign::IncreaseSamplingRate(SamplingPlan {
        additional_samples: n,
        cost: DesignCost::zero(),
        tag: 0,
    })
}

fn external(
    req: &SignalRequest,
    capabilities: Vec<ExternalCapability>,
    law: ExternalLaw,
) -> Arc<dyn SignalProvider> {
    let object = ExternalScientificObject::Signal(SignalProviderContract {
        identity: ProviderObjectIdentity {
            provider_id: "lab".into(),
            object_id: format!("signal-{}", req.candidate_id),
            version_id: "v1".into(),
            snapshot_id: "snap".into(),
            request_id: req.fingerprint(),
        },
        candidate_id: req.candidate_id.clone(),
        prior_id: req.prior_id.clone(),
        observation: req.observation_quantity.clone(),
        capabilities,
    });
    let trust = ExternalTrustState::attest(&object, "lab-qa").unwrap();
    let body = ExternalSignalBody {
        sample_size: req.sample_size,
        state_quantity: req.state_quantity.clone(),
        observation_quantity: req.observation_quantity.clone(),
        law,
    };
    Arc::new(ExternalSignal::new(object, trust, body).unwrap())
}

const FACTOR: [ExternalCapability; 3] =
    [ExternalCapability::Sample, ExternalCapability::Factor, ExternalCapability::Update];
const UPDATE: [ExternalCapability; 2] = [ExternalCapability::Sample, ExternalCapability::Update];

fn candidate(
    id: &str,
    n: u64,
    provider: Arc<dyn SignalProvider>,
    cost: f64,
    unit: &str,
) -> EvsiCandidate {
    EvsiCandidate {
        semantic_id: id.into(),
        design: sampling(n),
        signal_request: signal_request(id, n),
        provider,
        cost: StudyCostSpec { amount: cost, unit: unit.into() },
        reused_observation_ids: vec!["obs-future".into()],
    }
}

fn request(
    action_ids: &[&str],
    candidates: Vec<EvsiCandidate>,
    cost_map: Option<CostToUtilityMap>,
) -> EvsiRequest {
    EvsiRequest {
        decision_contract_identity: "contract-1".into(),
        utility_unit: "utility".into(),
        action_ids: action_ids.iter().map(|s| (*s).to_owned()).collect(),
        candidates,
        cost_map,
        require_net_value: false,
        prior_observation_ids: vec!["obs-prior".into()],
        rank_config: DesignRankConfig {
            min_batches: 4,
            max_batches: 4,
            batch_size: 4,
            rank_uncertainty_threshold: 0.0,
        },
        rng_seed: 5,
        mc_error_tolerance: 1e-3,
        tie_tolerance: 1e-12,
        max_candidates: 16,
    }
}

fn utility_map() -> CostToUtilityMap {
    CostToUtilityMap {
        cost_unit: "utility".into(),
        utility_unit: "utility".into(),
        utility_per_cost: 1.0,
    }
}

/// Bet (`U = scale * (theta - 1/2) + shift`) or abstain (`U = shift`).
fn bet_problem(scale: f64, shift: f64) -> DecisionProblem<usize, f64> {
    let utility = AffineUtility::new(vec![shift, shift - 0.5 * scale], vec![0.0, scale]).unwrap();
    DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![])
}

fn bet_prior() -> DecisionPrior<f64> {
    DecisionPrior::Draws(vec![0.25, 0.75])
}

const BET_ACTIONS: [&str; 2] = ["abstain", "bet"];

fn binomial_likelihood() -> ExternalLaw {
    ExternalLaw::Likelihood {
        states: vec![0.25, 0.75],
        statistics: vec![0.0, 1.0, 2.0],
        probabilities: vec![vec![0.5625, 0.0625], vec![0.375, 0.375], vec![0.0625, 0.5625]],
    }
}

fn binomial_posterior() -> ExternalLaw {
    ExternalLaw::Posterior {
        states: vec![0.25, 0.75],
        statistics: vec![0.0, 1.0, 2.0],
        predictive: vec![0.3125, 0.375, 0.3125],
        posterior: vec![vec![0.9, 0.1], vec![0.5, 0.5], vec![0.1, 0.9]],
    }
}

fn binomial_values() -> ExternalLaw {
    ExternalLaw::DecisionValues(ExternalDecisionValues {
        branch_probabilities: vec![0.3125, 0.375, 0.3125],
        action_ids: vec!["abstain".into(), "bet".into()],
        values: vec![vec![0.0, -0.2], vec![0.0, 0.0], vec![0.0, 0.2]],
    })
}

fn run(
    problem: &DecisionProblem<usize, f64>,
    prior: &DecisionPrior<f64>,
    req: &EvsiRequest,
) -> Result<antecedent_design::evsi::EvsiReport, EvsiError> {
    evaluate_evsi(problem, prior, req, &CancellationToken::new())
}

fn gaussian_problem(scale: f64, shift: f64) -> DecisionProblem<usize, f64> {
    // stay: U = shift; treat: U = scale * theta + shift (positive affine image of 0 and theta).
    let utility = AffineUtility::new(vec![shift, shift], vec![0.0, scale]).unwrap();
    DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![])
}

fn gaussian_request(scale_unused: f64) -> EvsiRequest {
    let _ = scale_unused;
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeGaussianMeanSignal::new(12.0).unwrap());
    request(&["stay", "treat"], vec![candidate("gauss", 4, provider, 0.0, "utility")], None)
}

#[test]
fn binomial_enumeration_matches_native_and_every_external_update_mode() {
    let problem = bet_problem(1.0, 0.0);
    let prior = bet_prior();
    let req_for = |id: &str| signal_request(id, 2);
    let providers: Vec<(&str, Arc<dyn SignalProvider>, SignalUpdateMode, SignalTrustLabel)> = vec![
        (
            "native",
            Arc::new(NativeBinomialSignal) as Arc<dyn SignalProvider>,
            SignalUpdateMode::NativeUpdate,
            SignalTrustLabel::NativeSupported,
        ),
        (
            "ext_likelihood",
            external(&req_for("ext_likelihood"), FACTOR.to_vec(), binomial_likelihood()),
            SignalUpdateMode::NativeUpdate,
            SignalTrustLabel::ExternallyAttested,
        ),
        (
            "ext_posterior",
            external(&req_for("ext_posterior"), UPDATE.to_vec(), binomial_posterior()),
            SignalUpdateMode::ExternalPosterior,
            SignalTrustLabel::ExternallyAttested,
        ),
        (
            "ext_values",
            external(&req_for("ext_values"), UPDATE.to_vec(), binomial_values()),
            SignalUpdateMode::ExternalDecisionValues,
            SignalTrustLabel::ExternallyAttested,
        ),
    ];
    for (id, provider, mode, trust) in providers {
        let req = request(&BET_ACTIONS, vec![candidate(id, 2, provider, 0.0, "utility")], None);
        let report = run(&problem, &prior, &req).unwrap();
        let row = &report.candidates[0];
        // EVSI = 5/16 * 1/5 = 1/16; EVPI = 1/8; both from the enumeration above.
        assert!(near(row.evsi, 1.0 / 16.0, 1e-12), "{id}: {}", row.evsi);
        assert!(near(row.evpi, 0.125, 1e-12), "{id}: {}", row.evpi);
        assert_eq!(row.update_mode, mode, "{id}");
        assert_eq!(row.provider_trust, trust, "{id}");
        assert_eq!(row.signal_receipt.request_fingerprint, req_for(id).fingerprint(), "{id}");
        assert_eq!(
            row.signal_receipt.provider_identity.is_some(),
            trust != SignalTrustLabel::NativeSupported,
            "{id}"
        );
        assert_eq!(
            row.integration.method,
            if mode == SignalUpdateMode::ExternalDecisionValues {
                IntegrationMethod::ExternallyComputed
            } else {
                IntegrationMethod::Exact
            },
            "{id}"
        );
        if mode.externally_computed() {
            assert!(
                row.assumptions
                    .iter()
                    .any(|a| a == "update_computed_externally_not_verified_by_antecedent")
            );
        }
    }
}

#[test]
fn evsi_is_nonnegative_bounded_by_evpi_and_positive_affine_invariant() {
    let prior = bet_prior();
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
    let req =
        request(&BET_ACTIONS, vec![candidate("c", 2, Arc::clone(&provider), 0.0, "utility")], None);
    let base = run(&bet_problem(1.0, 0.0), &prior, &req).unwrap();
    let base_row = &base.candidates[0];
    assert!(base_row.evsi >= 0.0 && base_row.evsi <= base_row.evpi + 1e-12);
    // U' = 3 U + 10 scales EVSI and EVPI by 3 and leaves the action set unchanged.
    let scaled = run(&bet_problem(3.0, 10.0), &prior, &req).unwrap();
    let row = &scaled.candidates[0];
    assert!(near(row.evsi, 3.0 / 16.0, 1e-12), "{}", row.evsi);
    assert!(near(row.evpi, 3.0 / 8.0, 1e-12), "{}", row.evpi);
    assert_eq!(scaled.action_ids, base.action_ids);
    assert_eq!(scaled.bayes_action, base.bayes_action);
    // Gaussian: U' = 2 U + 5 doubles the closed-form values.
    let gaussian_prior = DecisionPrior::Normal { mean: 0.5, variance: 1.0 };
    let doubled =
        run(&gaussian_problem(2.0, 5.0), &gaussian_prior, &gaussian_request(2.0)).unwrap();
    let row = &doubled.candidates[0];
    assert!(near(row.evsi, 2.0 * EVSI_GAUSSIAN, 1e-7));
    assert!(near(row.evpi, 2.0 * EVPI_GAUSSIAN, 1e-7));
    assert!(row.evsi <= row.evpi);
}

#[test]
fn monte_carlo_is_labelled_with_error_replicates_ess_and_convergence() {
    // Bet pays theta - 0.45 over draws {0.2, 0.5, 0.8}: EVPI = (0 + 0.05 + 0.35) / 3 - 0.05 = 1/12.
    let utility = AffineUtility::new(vec![0.0, -0.45], vec![0.0, 1.0]).unwrap();
    let problem = DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]);
    let prior = DecisionPrior::Draws(vec![0.2, 0.5, 0.8]);
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeGaussianMeanSignal::new(0.25).unwrap());
    let mut req = request(&BET_ACTIONS, vec![candidate("mc", 4, provider, 0.0, "utility")], None);
    req.rank_config = DesignRankConfig {
        min_batches: 16,
        max_batches: 16,
        batch_size: 64,
        rank_uncertainty_threshold: 0.0,
    };
    req.mc_error_tolerance = 1.0;
    let report = run(&problem, &prior, &req).unwrap();
    let row = &report.candidates[0];
    assert_eq!(row.integration.method, IntegrationMethod::MonteCarlo);
    assert_eq!(row.integration.replicates, 16 * 64);
    assert_eq!(row.integration.ess, Some(1024.0));
    assert!(row.integration.stderr > 0.0);
    assert!(row.integration.converged);
    assert!(near(row.evpi, 1.0 / 12.0, 1e-12));
    assert!(row.evsi.is_finite());
    // Closeness of the Monte-Carlo estimate to the exact value (for this prior Ybar ~ N(theta, 0.25 / 4),
    // exact EVSI 0.0538382731697) in units of its reported standard error is a repeated-sampling
    // claim, measured by `evsi_monte_carlo_score_error_and_net_value_precision` in
    // `evsi_precision_measurement.rs` (bias, SE/RMSE ratio and 95 percent error containment).
    // The same seed reproduces the estimate exactly; a zero tolerance is not converged.
    let again = run(&problem, &prior, &req).unwrap();
    assert!(near(again.candidates[0].evsi, row.evsi, 0.0));
    req.mc_error_tolerance = 0.0;
    let strict = run(&problem, &prior, &req).unwrap();
    assert!(!strict.candidates[0].integration.converged);
}

/// The frozen EVSI decision: guess the binary state; accuracy `a` gives EVSI `a - 1/2`.
fn guess_problem() -> DecisionProblem<usize, f64> {
    // guess0 pays 1 - theta, guess1 pays theta.
    let utility = AffineUtility::new(vec![1.0, 0.0], vec![-1.0, 1.0]).unwrap();
    DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![])
}

fn accuracy_law(accuracy: f64) -> ExternalLaw {
    ExternalLaw::Posterior {
        states: vec![0.0, 1.0],
        statistics: vec![0.0, 1.0],
        predictive: vec![0.5, 0.5],
        posterior: vec![vec![accuracy, 1.0 - accuracy], vec![1.0 - accuracy, accuracy]],
    }
}

fn guess_candidate(id: &str, accuracy: f64, cost: f64, unit: &str) -> EvsiCandidate {
    let req = signal_request(id, 1);
    candidate(id, 1, external(&req, UPDATE.to_vec(), accuracy_law(accuracy)), cost, unit)
}

fn guess_prior() -> DecisionPrior<f64> {
    DecisionPrior::Draws(vec![0.0, 1.0])
}

const GUESS_ACTIONS: [&str; 2] = ["guess0", "guess1"];

#[test]
fn frozen_record_values_and_net_value_only_with_a_cost_mapping() {
    let problem = guess_problem();
    let prior = guess_prior();
    // Without a mapping: value and cost are reported separately.
    let separate = run(
        &problem,
        &prior,
        &request(&GUESS_ACTIONS, vec![guess_candidate("study", 0.75, 0.1, "usd")], None),
    )
    .unwrap();
    let row = &separate.candidates[0];
    assert!(near(row.evsi, 0.25, 1e-12));
    assert!(near(row.evpi, 0.5, 1e-12));
    assert!(near(separate.prior_expected_utility, 0.5, 1e-12));
    assert!(row.net_value.is_none() && row.study_cost_utility.is_none());
    assert_eq!(row.study_cost, StudyCostSpec { amount: 0.1, unit: "usd".into() });
    assert_eq!(separate.basis, RankingBasis::Evsi);

    // With a valid utility-unit mapping: net = 1/4 - 1/10 = 3/20.
    let net = run(
        &problem,
        &prior,
        &request(
            &GUESS_ACTIONS,
            vec![guess_candidate("study", 0.75, 0.1, "utility")],
            Some(utility_map()),
        ),
    )
    .unwrap();
    let row = &net.candidates[0];
    assert!(near(row.study_cost_utility.unwrap(), 0.1, 1e-12));
    assert!(near(row.net_value.unwrap(), 0.15, 1e-12));
    assert_eq!(net.basis, RankingBasis::NetValue);

    // A scaling map: 2 utility per currency unit prices the same cost at 1/5.
    let currency = CostToUtilityMap {
        cost_unit: "usd".into(),
        utility_unit: "utility".into(),
        utility_per_cost: 2.0,
    };
    let priced = run(
        &problem,
        &prior,
        &request(&GUESS_ACTIONS, vec![guess_candidate("study", 0.75, 0.1, "usd")], Some(currency)),
    )
    .unwrap();
    assert!(near(priced.candidates[0].net_value.unwrap(), 0.25 - 0.2, 1e-12));
}

#[test]
fn incompatible_cost_units_and_missing_maps_refuse() {
    let problem = guess_problem();
    let prior = guess_prior();
    // Currency cost with a utility-unit map: units differ.
    let error = run(
        &problem,
        &prior,
        &request(
            &GUESS_ACTIONS,
            vec![guess_candidate("study", 0.75, 0.1, "usd")],
            Some(utility_map()),
        ),
    )
    .unwrap_err();
    assert!(matches!(error, EvsiError::CostUnitsMismatch(_)), "{error:?}");
    let refusal = error.to_refusal();
    assert_eq!(refusal.detail, antecedent_core::reason_details::evsi::COST_UNITS_MISMATCH);
    assert_eq!(refusal.code, "design_cost_units_mismatch");

    // A map into a different utility unit than the decision's.
    let wrong_target = CostToUtilityMap {
        cost_unit: "usd".into(),
        utility_unit: "qaly".into(),
        utility_per_cost: 1.0,
    };
    let error = run(
        &problem,
        &prior,
        &request(
            &GUESS_ACTIONS,
            vec![guess_candidate("study", 0.75, 0.1, "usd")],
            Some(wrong_target),
        ),
    )
    .unwrap_err();
    assert!(matches!(error, EvsiError::CostUnitsMismatch(_)), "{error:?}");

    // Net value demanded without any mapping.
    let mut demanding =
        request(&GUESS_ACTIONS, vec![guess_candidate("study", 0.75, 0.1, "usd")], None);
    demanding.require_net_value = true;
    let error = run(&problem, &prior, &demanding).unwrap_err();
    assert_eq!(error, EvsiError::CostMapRequired);
    assert_eq!(error.to_refusal().detail, antecedent_core::reason_details::evsi::COST_MAP_REQUIRED);

    // Nonpositive rates and negative costs are invalid, not silently clamped.
    let free = CostToUtilityMap { utility_per_cost: 0.0, ..utility_map() };
    let error = run(
        &problem,
        &prior,
        &request(&GUESS_ACTIONS, vec![guess_candidate("study", 0.75, 0.1, "utility")], Some(free)),
    )
    .unwrap_err();
    assert!(matches!(error, EvsiError::InvalidCost(_)));
    let error = run(
        &problem,
        &prior,
        &request(&GUESS_ACTIONS, vec![guess_candidate("study", 0.75, -1.0, "utility")], None),
    )
    .unwrap_err();
    assert!(matches!(error, EvsiError::InvalidCost(_)));
}

#[test]
fn changed_terminal_action_set_and_incoherent_values_refuse() {
    let problem = bet_problem(1.0, 0.0);
    let prior = bet_prior();
    let id = "values";
    let values = |actions: [&str; 2], bet: [f64; 3]| {
        ExternalLaw::DecisionValues(ExternalDecisionValues {
            branch_probabilities: vec![0.3125, 0.375, 0.3125],
            action_ids: actions.iter().map(|s| (*s).to_owned()).collect(),
            values: vec![vec![0.0, bet[0]], vec![0.0, bet[1]], vec![0.0, bet[2]]],
        })
    };
    let attempt = |law: ExternalLaw| {
        let provider = external(&signal_request(id, 2), UPDATE.to_vec(), law);
        run(
            &problem,
            &prior,
            &request(&BET_ACTIONS, vec![candidate(id, 2, provider, 0.0, "utility")], None),
        )
        .unwrap_err()
    };
    // The provider evaluates a different action set ("other" instead of "bet").
    let error = attempt(values(["abstain", "other"], [-0.2, 0.0, 0.2]));
    assert_eq!(error, EvsiError::ActionSetChanged);
    assert_eq!(
        error.to_refusal().detail,
        antecedent_core::reason_details::evsi::ACTION_SET_CHANGED
    );
    // Branch values that do not average to the prior value (0.3125 * (-0.2 + 0.5) != 0).
    let error = attempt(values(["abstain", "bet"], [-0.2, 0.0, 0.5]));
    assert_eq!(error, EvsiError::DecisionValuesIncoherent(id.into()));
    assert_eq!(
        error.to_refusal().detail,
        antecedent_core::reason_details::evsi::DECISION_VALUES_INCOHERENT
    );

    // A request whose action ids do not align with the problem is invalid.
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
    let error = run(
        &problem,
        &prior,
        &request(&["abstain"], vec![candidate("c", 2, provider, 0.0, "utility")], None),
    )
    .unwrap_err();
    assert!(matches!(error, EvsiError::InvalidRequest(_)));
}

#[test]
fn external_law_for_other_prior_draws_or_sample_size_refuses() {
    let problem = bet_problem(1.0, 0.0);
    let prior = bet_prior();
    let other_states = ExternalLaw::Likelihood {
        states: vec![0.1, 0.9],
        statistics: vec![0.0, 1.0, 2.0],
        probabilities: vec![vec![0.81, 0.01], vec![0.18, 0.18], vec![0.01, 0.81]],
    };
    let provider = external(&signal_request("c", 2), FACTOR.to_vec(), other_states);
    let error = run(
        &problem,
        &prior,
        &request(&BET_ACTIONS, vec![candidate("c", 2, provider, 0.0, "utility")], None),
    )
    .unwrap_err();
    assert_eq!(error, EvsiError::PriorStatesMismatch("c".into()));
    assert_eq!(
        error.to_refusal().detail,
        antecedent_core::reason_details::evsi::PRIOR_STATES_MISMATCH
    );

    // The prepared signal's sample size is the request's `n`. A design row count
    // that differs is not a mismatch: the native provider overrides the design field.
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
    let mut overridden = candidate("c", 2, Arc::clone(&provider), 0.0, "utility");
    overridden.design = sampling(3);
    let report = run(&problem, &prior, &request(&BET_ACTIONS, vec![overridden], None)).unwrap();
    assert_eq!(report.candidates[0].sample_size, 2);
    let aligned = run(
        &problem,
        &prior,
        &request(&BET_ACTIONS, vec![candidate("c", 2, provider, 0.0, "utility")], None),
    )
    .unwrap();
    assert_eq!(report.candidates[0].evsi.to_bits(), aligned.candidates[0].evsi.to_bits());

    // A signal whose own rule reports a different n is the mismatch.
    let provider: Arc<dyn SignalProvider> = Arc::new(ReportingSize(9));
    let error = run(
        &problem,
        &prior,
        &request(&BET_ACTIONS, vec![candidate("c", 2, provider, 0.0, "utility")], None),
    )
    .unwrap_err();
    assert_eq!(error, EvsiError::SampleSizeMismatch("c".into()));
}

/// Prepared signal that reports `n` regardless of the design.
struct ReportingSize(u64);

impl DecisionSignal<f64> for ReportingSize {
    fn name(&self) -> &'static str {
        "reporting_size"
    }

    fn sample_size(&self, _candidate: &CandidateDesign) -> Option<u64> {
        Some(self.0)
    }

    fn log_likelihood(
        &self,
        _statistic: f64,
        _n: u64,
        states: &[f64],
        out: &mut [f64],
    ) -> Result<(), DesignError> {
        out[..states.len()].fill(0.0);
        Ok(())
    }

    fn sample_statistic(
        &self,
        _state: &f64,
        _n: u64,
        _rng: &mut CausalRng,
    ) -> Result<f64, DesignError> {
        Ok(0.0)
    }
}

impl SignalProvider for ReportingSize {
    fn prepare(&self, request: &SignalRequest) -> Result<PreparedSignal, SignalError> {
        let mut prepared = NativeBinomialSignal.prepare(request)?;
        prepared.law = PreparedLaw::Likelihood(Arc::new(ReportingSize(self.0)));
        Ok(prepared)
    }
}

#[test]
fn source_overlap_between_prior_and_study_data_refuses() {
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
    let mut overlapping = candidate("c", 2, provider, 0.0, "utility");
    overlapping.reused_observation_ids = vec!["obs-future".into(), "obs-prior".into()];
    let error =
        run(&bet_problem(1.0, 0.0), &bet_prior(), &request(&BET_ACTIONS, vec![overlapping], None))
            .unwrap_err();
    assert_eq!(error, EvsiError::SourceOverlap(vec!["obs-prior".into()]));
    assert_eq!(error.to_refusal().detail, antecedent_core::reason_details::evsi::SOURCE_OVERLAP);

    // The successful path reports the (empty) overlap diagnostic it checked.
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
    let report = run(
        &bet_problem(1.0, 0.0),
        &bet_prior(),
        &request(&BET_ACTIONS, vec![candidate("c", 2, provider, 0.0, "utility")], None),
    )
    .unwrap();
    let overlap = &report.candidates[0].source_overlap;
    assert!(overlap.overlapping.is_empty());
    assert_eq!(overlap.observations_checked, 2);
}

#[test]
fn signal_provider_refusals_surface_with_their_namespace() {
    // The provider's exact-request check fires when the request was altered after the
    // external object was bound to its fingerprint.
    let problem = bet_problem(1.0, 0.0);
    let prior = bet_prior();
    let provider = external(&signal_request("c", 2), FACTOR.to_vec(), binomial_likelihood());
    let mut altered = candidate("c", 2, provider, 0.0, "utility");
    altered.signal_request.rng_seed = 99;
    let error = run(&problem, &prior, &request(&BET_ACTIONS, vec![altered], None)).unwrap_err();
    assert_eq!(
        error.to_refusal().detail,
        antecedent_core::reason_details::signal_provider::REQUEST_FINGERPRINT_MISMATCH
    );
}

#[test]
fn ties_truncation_and_cancellation_are_reported() {
    let problem = bet_problem(1.0, 0.0);
    let prior = bet_prior();
    let make = |id: &str| {
        let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
        candidate(id, 2, provider, 0.0, "utility")
    };
    // Tied candidates (identical signal, size and cost) are flagged uncertain and ordered
    // by semantic id, whatever order they were supplied in.
    let report =
        run(&problem, &prior, &request(&BET_ACTIONS, vec![make("b"), make("a")], None)).unwrap();
    let ids: Vec<&str> = report.candidates.iter().map(|c| c.semantic_id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b"]);
    assert_eq!(report.ties, vec![("a".to_owned(), "b".to_owned())]);
    assert!(report.candidates.iter().all(|c| c.rank_uncertain));
    assert!(!report.search.truncated);
    let ids = ["b".to_owned(), "a".to_owned(), "c".to_owned()];
    antecedent_design::identity_laws::set_laws(&ids, |items| {
        if items.iter().enumerate().any(|(i, id)| items[..i].iter().any(|earlier| earlier == id)) {
            return None;
        }
        let candidates: Vec<_> = items.iter().map(|id| make(id)).collect();
        antecedent_design::evsi::evaluate_in_context(
            &problem,
            &prior,
            &request(&BET_ACTIONS, candidates, None),
            None,
            &antecedent_core::ExecutionContext::for_tests(1),
        )
        .ok()
        .map(|evaluated| {
            evaluated
                .report()
                .candidates
                .iter()
                .map(|row| row.semantic_id.clone())
                .collect::<Vec<_>>()
        })
    });

    // A bounded search evaluates the first `max_candidates` in canonical order and says so.
    let mut bounded = request(&BET_ACTIONS, vec![make("c"), make("a"), make("b")], None);
    bounded.max_candidates = 2;
    let report = run(&problem, &prior, &bounded).unwrap();
    assert!(report.search.truncated);
    assert_eq!(report.search.supplied, 3);
    assert_eq!(report.search.evaluated, 2);
    assert_eq!(report.search.unevaluated_ids, vec!["c".to_owned()]);
    assert_eq!(report.candidates.len(), 2);

    // Cancellation before evaluation produces no claim.
    let token = CancellationToken::new();
    token.cancel();
    let error =
        evaluate_evsi(&problem, &prior, &request(&BET_ACTIONS, vec![make("a")], None), &token)
            .unwrap_err();
    assert_eq!(error, EvsiError::Cancelled);
    assert_eq!(error.to_refusal().detail, antecedent_core::reason_details::evsi::CANCELLED);

    // Duplicate semantic ids are ambiguous.
    let error = run(&problem, &prior, &request(&BET_ACTIONS, vec![make("a"), make("a")], None))
        .unwrap_err();
    assert_eq!(error, EvsiError::DuplicateCandidate("a".into()));
    let low = make("low");
    let high = make("high");
    let search = antecedent_design::evsi::SearchReceipt {
        supplied: 2,
        evaluated: 2,
        truncated: false,
        unevaluated_ids: Vec::new(),
    };
    let ranked = |order: [&antecedent_design::evsi::EvsiCandidate; 2]| {
        let rows: Vec<_> = order
            .iter()
            .map(|candidate| {
                if candidate.semantic_id == "high" {
                    antecedent_design::evsi::Evaluated::ranking_row(2.0, 1)
                } else {
                    antecedent_design::evsi::Evaluated::ranking_row(1.0, 0)
                }
            })
            .collect();
        antecedent_design::evsi::assemble(
            &prior,
            &request(&BET_ACTIONS, vec![order[0].clone(), order[1].clone()], None),
            &order,
            &rows,
            search.clone(),
        )
    };
    assert_eq!(ranked([&low, &high]).candidates[0].semantic_id, "high");
    assert_eq!(ranked([&high, &low]).candidates[0].semantic_id, "high");
}

#[test]
fn candidates_rank_by_net_value_and_larger_samples_are_worth_more() {
    // Two-point prior, bet pays theta - 1/2, equal prior weights: after outcome y the
    // marginal-weighted bet value is (1/2)(1/4)(P(y | 3/4) - P(y | 1/4)), so
    // EVSI(n) = (1/8) * sum_y max(0, P(y | 3/4) - P(y | 1/4)).
    // n = 2: only y = 2 contributes, (9 - 1)/16 = 1/2, so EVSI = 1/16.
    // n = 4: P(y | 1/4) = (81, 108, 54, 12, 1)/256 and P(y | 3/4) is the reverse; y = 3 gives
    // (108 - 12)/256 and y = 4 gives (81 - 1)/256, y = 2 ties at 0, so the sum is 176/256 and
    // EVSI = 176/2048 = 11/128 < EVPI = 1/8.
    let problem = bet_problem(1.0, 0.0);
    let prior = bet_prior();
    let make = |id: &str, n: u64, cost: f64| {
        let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
        candidate(id, n, provider, cost, "utility")
    };
    let report = run(
        &problem,
        &prior,
        &request(
            &BET_ACTIONS,
            vec![make("small", 2, 0.0), make("large", 4, 0.0)],
            Some(utility_map()),
        ),
    )
    .unwrap();
    let large = report.candidates.iter().find(|c| c.semantic_id == "large").unwrap();
    let small = report.candidates.iter().find(|c| c.semantic_id == "small").unwrap();
    assert!(near(small.evsi, 1.0 / 16.0, 1e-12), "{}", small.evsi);
    assert!(near(large.evsi, 11.0 / 128.0, 1e-12), "{}", large.evsi);
    assert!(large.evsi <= large.evpi + 1e-12);
    assert_eq!(report.candidates[0].semantic_id, "large");
    // A cost above the extra value reverses the net-value order.
    let report = run(
        &problem,
        &prior,
        &request(
            &BET_ACTIONS,
            vec![make("small", 2, 0.0), make("large", 4, 1.0)],
            Some(utility_map()),
        ),
    )
    .unwrap();
    assert_eq!(report.candidates[0].semantic_id, "small");
    assert!(report.candidates[0].net_value.unwrap() > report.candidates[1].net_value.unwrap());
    let low = make("low", 2, 0.0);
    let high = make("high", 2, 0.0);
    let search = antecedent_design::evsi::SearchReceipt {
        supplied: 2,
        evaluated: 2,
        truncated: false,
        unevaluated_ids: Vec::new(),
    };
    let ranked = |order: [&antecedent_design::evsi::EvsiCandidate; 2]| {
        let rows: Vec<_> = order
            .iter()
            .map(|candidate| {
                if candidate.semantic_id == "high" {
                    antecedent_design::evsi::Evaluated::ranking_row(2.0, 1)
                } else {
                    antecedent_design::evsi::Evaluated::ranking_row(1.0, 0)
                }
            })
            .collect();
        antecedent_design::evsi::assemble(
            &prior,
            &request(&BET_ACTIONS, vec![order[0].clone(), order[1].clone()], None),
            &order,
            &rows,
            search.clone(),
        )
    };
    assert_eq!(ranked([&low, &high]).candidates[0].semantic_id, "high");
    assert_eq!(ranked([&high, &low]).candidates[0].semantic_id, "high");
}

fn ledger_request(ids: Vec<&str>) -> EvsiRequest {
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
    let mut req = request(
        &BET_ACTIONS,
        ids.into_iter()
            .map(|id| {
                let mut c = candidate(id, 2, Arc::clone(&provider), 0.0, "utility");
                c.reused_observation_ids = vec![];
                c
            })
            .collect(),
        None,
    );
    req.prior_observation_ids = vec![];
    req
}

fn row(domain: &str, key: &str) -> ObservationId {
    ObservationId::from_key(domain, key.as_bytes())
}

#[test]
fn a_study_derived_from_the_priors_data_under_another_id_is_refused_as_shared() {
    // The prior rests on rows {r1, r2}. The study is a duplicate of the prior's source and
    // names no rows of its own, so a string-set comparison of declared ids sees nothing; the
    // ledger resolves its rows through lineage and finds both shared.
    let mut ledger = EvidenceLedger::new();
    let prior_source = ledger
        .add_source(
            SourceDeclaration::new("historical prior", SourceKind::Prior)
                .with_observations([row("t", "r1"), row("t", "r2")]),
        )
        .unwrap();
    let derived = ledger
        .add_source(
            SourceDeclaration::new("re-encoded copy", SourceKind::ObservationSet)
                .with_lineage(Lineage::Duplicate { of: prior_source }),
        )
        .unwrap();
    let fresh =
        ledger
            .add_source(
                SourceDeclaration::new("new trial", SourceKind::ObservationSet)
                    .with_observations([row("t", "n1"), row("t", "n2"), row("t", "n3")]),
            )
            .unwrap();
    let bound = BTreeMap::from([("derived".to_owned(), derived), ("fresh".to_owned(), fresh)]);
    let evidence = EvsiEvidence::new(&ledger, prior_source, &bound);
    let (problem, prior) = (bet_problem(1.0, 0.0), bet_prior());

    let error = evaluate_evsi_with_evidence(
        &problem,
        &prior,
        &ledger_request(vec!["derived"]),
        &evidence,
        &CancellationToken::new(),
    )
    .unwrap_err();
    let EvsiError::SourceOverlap(ids) = &error else {
        panic!("expected shared overlap: {error:?}")
    };
    assert_eq!(ids.len(), 2);
    assert_eq!(error.to_refusal().detail, antecedent_core::reason_details::evsi::SOURCE_OVERLAP);

    // Disjoint data passes and reports the two sources' observations it compared (2 + 3).
    let report = evaluate_evsi_with_evidence(
        &problem,
        &prior,
        &ledger_request(vec!["fresh"]),
        &evidence,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(report.candidates[0].source_overlap.observations_checked, 5);
    assert!(report.candidates[0].source_overlap.overlapping.is_empty());
    assert!(near(report.candidates[0].evsi, 1.0 / 16.0, 1e-12));
}

#[test]
fn unknown_lineage_or_an_unbound_candidate_is_refused_never_independent() {
    let mut ledger = EvidenceLedger::new();
    let prior_source = ledger
        .add_source(
            SourceDeclaration::new("historical prior", SourceKind::Prior)
                .with_observations([row("t", "r1")]),
        )
        .unwrap();
    // First-hand source whose observations the producer did not declare.
    let opaque = ledger
        .add_source(SourceDeclaration::new("opaque study", SourceKind::ObservationSet))
        .unwrap();
    let bound = BTreeMap::from([("opaque".to_owned(), opaque)]);
    let evidence = EvsiEvidence::new(&ledger, prior_source, &bound);
    let (problem, prior) = (bet_problem(1.0, 0.0), bet_prior());
    for id in ["opaque", "unbound"] {
        let error = evaluate_evsi_with_evidence(
            &problem,
            &prior,
            &ledger_request(vec![id]),
            &evidence,
            &CancellationToken::new(),
        )
        .unwrap_err();
        assert!(
            matches!(&error, EvsiError::SourceOverlapUnknown { candidate, .. } if candidate == id),
            "{id}: {error:?}"
        );
        let refusal = error.to_refusal();
        assert_eq!(refusal.code, "evidence_overlap_unknown");
        assert_eq!(refusal.detail, antecedent_core::reason_details::evsi::SOURCE_OVERLAP_UNKNOWN);
    }

    // The ledger is the only overlap model on this path: string lists are refused.
    let mut with_strings = ledger_request(vec!["opaque"]);
    with_strings.prior_observation_ids = vec!["obs-prior".into()];
    let error = evaluate_evsi_with_evidence(
        &problem,
        &prior,
        &with_strings,
        &evidence,
        &CancellationToken::new(),
    )
    .unwrap_err();
    assert!(matches!(error, EvsiError::InvalidRequest(_)));
}

fn monte_carlo_problem() -> (DecisionProblem<usize, f64>, DecisionPrior<f64>) {
    let utility = AffineUtility::new(vec![0.0, -0.45], vec![0.0, 1.0]).unwrap();
    (
        DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]),
        DecisionPrior::Draws(vec![0.2, 0.5, 0.8]),
    )
}

#[test]
fn monte_carlo_streams_are_keyed_by_replicate_and_shared_across_candidates() {
    let (problem, prior) = monte_carlo_problem();
    let make = |id: &str, n: u64| {
        let provider: Arc<dyn SignalProvider> =
            Arc::new(NativeGaussianMeanSignal::new(0.25).unwrap());
        candidate(id, n, provider, 0.0, "utility")
    };
    let build = |candidates: Vec<EvsiCandidate>| {
        let mut req = request(&BET_ACTIONS, candidates, None);
        req.rank_config = DesignRankConfig {
            min_batches: 4,
            max_batches: 4,
            batch_size: 16,
            rank_uncertainty_threshold: 0.0,
        };
        req.mc_error_tolerance = 1.0;
        req
    };
    let alone = run(&problem, &prior, &build(vec![make("mc", 4)])).unwrap();
    let find = |report: &antecedent_design::evsi::EvsiReport, id: &str| {
        report.candidates.iter().find(|c| c.semantic_id == id).unwrap().clone()
    };
    // Another candidate in the catalog (before it in canonical order, with a different
    // sample size) leaves this candidate's replicates, hence its estimate, bit-identical.
    let crowded = run(&problem, &prior, &build(vec![make("a-other", 8), make("mc", 4)])).unwrap();
    let (x, y) = (find(&alone, "mc"), find(&crowded, "mc"));
    assert_eq!(x.evsi.to_bits(), y.evsi.to_bits());
    assert_eq!(x.integration.stderr.to_bits(), y.integration.stderr.to_bits());
    assert_eq!(x.integration.replicates, 64);
    // The stream coordinates are in the receipt, and another semantic id is another stream.
    let stream = |row: &antecedent_design::evsi::EvsiCandidateRow| {
        row.assumptions.iter().find(|a| a.starts_with("monte_carlo_streams:")).cloned()
    };
    assert!(stream(&x).is_some());
    assert_eq!(stream(&x), stream(&y));
    // Common random numbers: a renamed candidate and a tied twin see the same noise.
    let renamed = run(&problem, &prior, &build(vec![make("mc2", 4)])).unwrap();
    assert_eq!(stream(&x), stream(&find(&renamed, "mc2")));
    assert_eq!(x.evsi.to_bits(), find(&renamed, "mc2").evsi.to_bits());
    let twins = run(&problem, &prior, &build(vec![make("t1", 4), make("t2", 4)])).unwrap();
    assert_eq!(find(&twins, "t1").evsi.to_bits(), find(&twins, "t2").evsi.to_bits());
}

#[test]
fn external_values_use_origin_independent_coherence_and_centered_evsi() {
    let prior = bet_prior();
    let make_law = |shift: f64, bias: f64| {
        ExternalLaw::DecisionValues(ExternalDecisionValues {
            branch_probabilities: vec![0.25, 0.5, 0.25],
            action_ids: vec!["abstain".into(), "bet".into()],
            values: vec![
                vec![shift, shift - 1.0 + bias],
                vec![shift, shift + bias],
                vec![shift, shift + 1.0 + bias],
            ],
        })
    };
    let evaluate = |shift, bias| {
        let id = "external_centered";
        let provider = external(&signal_request(id, 2), UPDATE.to_vec(), make_law(shift, bias));
        run(
            &bet_problem(4.0, shift),
            &prior,
            &request(&BET_ACTIONS, vec![candidate(id, 2, provider, 0.0, "utility")], None),
        )
    };
    let baseline = evaluate(0.0, 0.0).unwrap();
    let translated = evaluate(1e8, 0.0).unwrap();
    assert!((baseline.candidates[0].evsi - 0.25).abs() < 1e-12);
    assert_eq!(translated.candidates[0].evsi.to_bits(), baseline.candidates[0].evsi.to_bits());
    let error = evaluate(1e8, -0.5).unwrap_err();
    assert_eq!(error, EvsiError::DecisionValuesIncoherent("external_centered".into()));
}

#[test]
fn external_values_do_not_hide_unnormalized_branch_mass_by_centering() {
    let id = "missing_mass";
    let shift = 1e8;
    let law = ExternalLaw::DecisionValues(ExternalDecisionValues {
        branch_probabilities: vec![0.25, 0.5, 0.25 - 1e-10],
        action_ids: vec!["abstain".into(), "bet".into()],
        values: vec![vec![shift, shift - 1.0], vec![shift, shift], vec![shift, shift + 1.0]],
    });
    let provider = external(&signal_request(id, 2), UPDATE.to_vec(), law);
    let error = run(
        &bet_problem(4.0, shift),
        &bet_prior(),
        &request(&BET_ACTIONS, vec![candidate(id, 2, provider, 0.0, "utility")], None),
    )
    .unwrap_err();
    assert_eq!(error, EvsiError::DecisionValuesIncoherent(id.into()));
}

// -- constrained prospective valuation over a joint prior ----------------------------------

mod constrained_posteriors {
    use super::*;
    use antecedent_design::design_ranking_artifact::{
        ConsumeExpectation, ReplayKind, SealInputs, consume_wire, seal,
    };
    use antecedent_design::evsi::EvsiCandidateRow;
    use antecedent_design::preposterior::{
        GaussianMeanSignal, PreposteriorAnalysis, StatewiseConstraint,
    };
    use antecedent_design::signal::ExternalPosteriorRows;
    use antecedent_design::{GridUtility, ScoreEvaluation};

    const STATES: [f64; 3] = [-1.0, 0.5, 2.0];
    const WEIGHTS: [f64; 3] = [0.1, 0.5, 0.4];
    const SAFE: [bool; 3] = [false, true, true];
    /// `act` is attractive exactly where it is unsafe, so the constraint binds.
    const CONSTRAINED_ACT: [f64; 3] = [2.0, -0.5, 0.4];
    const FREE_ACT: [f64; 3] = [-3.0, 0.5, 1.0];
    const MIN_SAFE: f64 = 0.8;
    const N: u64 = 4;
    const NOISE: f64 = 1.0;

    fn weighted_prior() -> DecisionPrior<f64> {
        DecisionPrior::WeightedDraws { states: STATES.to_vec(), weights: WEIGHTS.to_vec() }
    }

    fn problem(act: [f64; 3], constrained: bool, with_hold: bool) -> DecisionProblem<usize, f64> {
        let mut rows = Vec::new();
        let mut holds = Vec::new();
        if with_hold {
            rows.push(vec![0.0; 3]);
            holds.push(vec![true; 3]);
        }
        rows.push(act.to_vec());
        holds.push(SAFE.to_vec());
        let actions = (0..rows.len()).collect();
        let mut problem = DecisionProblem::new(
            actions,
            Arc::new(GridUtility::new(STATES.to_vec(), rows).unwrap()),
            vec![],
        );
        if constrained {
            problem.statewise_constraints =
                vec![StatewiseConstraint { min_probability: MIN_SAFE, holds }];
        }
        problem
    }

    /// Posterior over the three rows after a binary signal with `P(y = 1 | row) = p[row]`.
    fn bayes(p: [f64; 3], y: bool) -> ([f64; 3], f64) {
        let joint: Vec<f64> =
            (0..3).map(|k| WEIGHTS[k] * if y { p[k] } else { 1.0 - p[k] }).collect();
        let mass: f64 = joint.iter().sum();
        ([joint[0] / mass, joint[1] / mass, joint[2] / mass], mass)
    }

    /// Value of the best feasible action under posterior `q`, written out directly.
    fn oracle_value(act: [f64; 3], constrained: bool, q: &[f64; 3]) -> f64 {
        let safe_mass: f64 = (0..3).filter(|&k| SAFE[k]).map(|k| q[k]).sum();
        let act_value: f64 = (0..3).map(|k| q[k] * act[k]).sum();
        if !constrained || safe_mass >= MIN_SAFE { act_value.max(0.0) } else { 0.0 }
    }

    fn prior_value(act: [f64; 3], constrained: bool) -> f64 {
        oracle_value(act, constrained, &WEIGHTS)
    }

    /// EVSI by dense trapezoid quadrature of the Gaussian-mean predictive density.
    fn quadrature_evsi(act: [f64; 3], constrained: bool) -> f64 {
        let sd = (NOISE / N as f64).sqrt();
        let (lo, hi, steps) = (-7.0_f64, 8.0_f64, 60_000_usize);
        let h = (hi - lo) / steps as f64;
        let density = |y: f64, k: usize| {
            let z = (y - STATES[k]) / sd;
            (-0.5 * z * z).exp() / (sd * std::f64::consts::TAU.sqrt())
        };
        let mut total = 0.0;
        for i in 0..=steps {
            let y = lo + h * i as f64;
            let joint: Vec<f64> = (0..3).map(|k| WEIGHTS[k] * density(y, k)).collect();
            let predictive: f64 = joint.iter().sum();
            if predictive <= 0.0 {
                continue;
            }
            let q = [joint[0] / predictive, joint[1] / predictive, joint[2] / predictive];
            let edge = if i == 0 || i == steps { 0.5 } else { 1.0 };
            total += edge * predictive * oracle_value(act, constrained, &q);
        }
        total * h - prior_value(act, constrained)
    }

    #[test]
    fn continuous_signal_constrained_value_matches_quadrature_and_enforces_feasibility() {
        let signal = GaussianMeanSignal::new(NOISE).unwrap();
        let constrained_problem = problem(CONSTRAINED_ACT, true, true);
        let prior = weighted_prior();
        let analysis = PreposteriorAnalysis::new(&constrained_problem, &prior, &signal).unwrap();
        assert_eq!(analysis.evaluation(N), ScoreEvaluation::MonteCarlo);
        assert_eq!(analysis.exact_evsi(N).unwrap(), None);

        let oracle = quadrature_evsi(CONSTRAINED_ACT, true);
        let unconstrained = quadrature_evsi(CONSTRAINED_ACT, false);
        // The constraint changes the answer: the unconstrained value of the same table differs.
        assert!((oracle - unconstrained).abs() > 0.02, "{oracle} vs {unconstrained}");

        let mut rng = CausalRng::from_seed(20_260);
        let replicates = 60_000_u32;
        let draws: Vec<f64> =
            (0..replicates).map(|_| analysis.sample_evsi(N, &mut rng).unwrap()).collect();
        let mean = draws.iter().sum::<f64>() / f64::from(replicates);
        let variance =
            draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / f64::from(replicates - 1);
        let stderr = (variance / f64::from(replicates)).sqrt();
        assert!((mean - oracle).abs() < 4.5 * stderr, "mc {mean} oracle {oracle} se {stderr}");

        // The composed evaluation reports the same constrained estimate as Monte Carlo.
        let provider: Arc<dyn SignalProvider> =
            Arc::new(NativeGaussianMeanSignal::new(NOISE).unwrap());
        let mut req =
            request(&["hold", "act"], vec![candidate("gauss", N, provider, 0.0, "utility")], None);
        req.rank_config.batch_size = 6_000;
        let report = run(&constrained_problem, &prior, &req).unwrap();
        let row: &EvsiCandidateRow = &report.candidates[0];
        assert_eq!(row.integration.method, IntegrationMethod::MonteCarlo);
        assert_eq!(row.integration.replicates, 24_000);
        assert!(
            (row.evsi - oracle).abs() < 4.5 * row.integration.stderr + 1e-4,
            "evaluated {} oracle {oracle} se {}",
            row.evsi,
            row.integration.stderr
        );
    }

    /// Two rows, two actions, each safe in one row: a posterior that is balanced between the
    /// rows leaves neither action feasible, while the prior and both certain posteriors do.
    fn fork() -> (DecisionProblem<usize, f64>, DecisionPrior<f64>) {
        let mut problem = DecisionProblem::new(
            vec![0, 1],
            Arc::new(
                GridUtility::new(vec![0.0, 1.0], vec![vec![1.0, -1.0], vec![0.0, 2.0]]).unwrap(),
            ),
            vec![],
        );
        problem.statewise_constraints = vec![StatewiseConstraint {
            min_probability: 0.7,
            holds: vec![vec![true, false], vec![false, true]],
        }];
        (problem, DecisionPrior::WeightedDraws { states: vec![0.0, 1.0], weights: vec![0.8, 0.2] })
    }

    #[test]
    fn a_simulated_posterior_with_no_feasible_action_refuses_with_a_typed_error() {
        let signal = GaussianMeanSignal::new(1.0).unwrap();
        let (fork_problem, fork_prior) = fork();
        let analysis = PreposteriorAnalysis::new(&fork_problem, &fork_prior, &signal).unwrap();
        let mut rng = CausalRng::from_seed(9);
        let mut refused = 0;
        for _ in 0..4_000 {
            match analysis.sample_evsi(1, &mut rng) {
                Ok(_) => {}
                Err(DesignError::NoAdmissibleAction(_)) => refused += 1,
                Err(other) => panic!("unexpected {other:?}"),
            }
        }
        assert!(refused > 0);
        // A prior that already fails the constraint refuses before any signal is drawn.
        let prior = weighted_prior();
        let strict = {
            let mut p = problem(CONSTRAINED_ACT, true, true);
            p.statewise_constraints[0].min_probability = 0.95;
            p.statewise_constraints[0].holds[0] = vec![false; 3];
            p
        };
        assert!(matches!(
            PreposteriorAnalysis::new(&strict, &prior, &signal),
            Err(DesignError::NoAdmissibleAction(_))
        ));
    }

    fn rows(p: [f64; 3]) -> ExternalPosteriorRows {
        let (q0, m0) = bayes(p, false);
        let (q1, m1) = bayes(p, true);
        ExternalPosteriorRows {
            states: STATES.to_vec(),
            weights: WEIGHTS.to_vec(),
            statistics: vec![0.0, 1.0],
            branch_masses: Some(vec![m0, m1]),
            posterior: vec![q0.to_vec(), q1.to_vec()],
        }
    }

    fn contract(
        id: &str,
        n: u64,
        capabilities: Vec<ExternalCapability>,
    ) -> ExternalScientificObject {
        let req = signal_request(id, n);
        ExternalScientificObject::Signal(SignalProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: "boed-engine".into(),
                object_id: format!("design-{id}"),
                version_id: "v1".into(),
                snapshot_id: "snap".into(),
                request_id: req.fingerprint(),
            },
            candidate_id: req.candidate_id.clone(),
            prior_id: req.prior_id.clone(),
            observation: req.observation_quantity.clone(),
            capabilities,
        })
    }

    fn provider(
        id: &str,
        n: u64,
        law: ExternalPosteriorRows,
        capabilities: Vec<ExternalCapability>,
    ) -> Result<Arc<dyn SignalProvider>, SignalError> {
        let req = signal_request(id, n);
        let object = contract(id, n, capabilities);
        let trust = ExternalTrustState::attest(&object, "lab-qa").unwrap();
        let body = ExternalSignalBody {
            sample_size: n,
            state_quantity: req.state_quantity.clone(),
            observation_quantity: req.observation_quantity.clone(),
            law: ExternalLaw::PosteriorRows(law),
        };
        Ok(Arc::new(ExternalSignal::new(object, trust, body)?))
    }

    fn ranked_under(
        problem: &DecisionProblem<usize, f64>,
        prior: &DecisionPrior<f64>,
        law: ExternalPosteriorRows,
    ) -> Result<EvsiCandidateRow, EvsiError> {
        let provider = provider("engine", 1, law, UPDATE.to_vec()).unwrap();
        let req =
            request(&["hold", "act"], vec![candidate("engine", 1, provider, 0.0, "utility")], None);
        run(problem, prior, &req).map(|mut report| report.candidates.remove(0))
    }

    fn ranked(
        problem: &DecisionProblem<usize, f64>,
        law: ExternalPosteriorRows,
    ) -> Result<EvsiCandidateRow, EvsiError> {
        ranked_under(problem, &weighted_prior(), law)
    }

    const BINARY: [f64; 3] = [0.9, 0.5, 0.2];

    #[test]
    fn provider_posteriors_are_revalued_under_the_constraint_exactly_and_by_simulation() {
        let constrained_problem = problem(CONSTRAINED_ACT, true, true);
        let (q0, m0) = bayes(BINARY, false);
        let (q1, m1) = bayes(BINARY, true);
        let expected = m0 * oracle_value(CONSTRAINED_ACT, true, &q0)
            + m1 * oracle_value(CONSTRAINED_ACT, true, &q1)
            - prior_value(CONSTRAINED_ACT, true);
        // y = 1 leaves too little safe mass for `act`: the constraint removes it there.
        assert!(q1[1] + q1[2] < MIN_SAFE);

        let exact = ranked(&constrained_problem, rows(BINARY)).unwrap();
        assert!((exact.evsi - expected).abs() < 1e-12, "{} vs {expected}", exact.evsi);
        assert_eq!(exact.integration.method, IntegrationMethod::Exact);
        assert_eq!(exact.update_mode, SignalUpdateMode::ExternalPosterior);
        assert_eq!(exact.provider_trust, SignalTrustLabel::ExternallyAttested);
        assert_eq!(
            exact.signal_receipt.provider_identity.as_ref().unwrap().provider_id,
            "boed-engine"
        );
        assert_eq!(exact.signal_receipt.attestor.as_deref(), Some("lab-qa"));

        // The same enumeration supplied as a likelihood, which Antecedent updates itself.
        let likelihood = ExternalLaw::Likelihood {
            states: STATES.to_vec(),
            statistics: vec![0.0, 1.0],
            probabilities: vec![BINARY.iter().map(|p| 1.0 - p).collect(), BINARY.to_vec()],
        };
        let native = external(&signal_request("engine", 1), FACTOR.to_vec(), likelihood);
        let native_req =
            request(&["hold", "act"], vec![candidate("engine", 1, native, 0.0, "utility")], None);
        let native_row =
            run(&constrained_problem, &weighted_prior(), &native_req).unwrap().candidates.remove(0);
        assert!((native_row.evsi - exact.evsi).abs() < 1e-12);

        // Provider-simulated signals: equally weighted draws of the predictive law.
        let mut state = 12_345_u64;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let draws: u32 = 4_000;
        let mut statistics = Vec::new();
        let mut posterior = Vec::new();
        let mut values = Vec::new();
        for _ in 0..draws {
            let mut u = uniform();
            let mut truth = 2;
            for (k, w) in WEIGHTS.iter().enumerate() {
                if u < *w {
                    truth = k;
                    break;
                }
                u -= w;
            }
            let y = uniform() < BINARY[truth];
            let (q, _) = bayes(BINARY, y);
            statistics.push(f64::from(u8::from(y)));
            values
                .push(oracle_value(CONSTRAINED_ACT, true, &q) - prior_value(CONSTRAINED_ACT, true));
            posterior.push(q.to_vec());
        }
        let mean = values.iter().sum::<f64>() / f64::from(draws);
        let sd =
            (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / f64::from(draws - 1)).sqrt();
        let simulated = ExternalPosteriorRows {
            states: STATES.to_vec(),
            weights: WEIGHTS.to_vec(),
            statistics,
            branch_masses: None,
            posterior,
        };
        let row = ranked(&constrained_problem, simulated).unwrap();
        assert_eq!(row.integration.method, IntegrationMethod::MonteCarlo);
        assert_eq!(row.integration.replicates, u64::from(draws));
        assert!((row.evsi - mean).abs() < 1e-12, "{} vs {mean}", row.evsi);
        assert!((row.integration.stderr - sd / f64::from(draws).sqrt()).abs() < 1e-12);
        // And it estimates the exact enumeration within its own error.
        assert!((row.evsi - expected).abs() < 4.5 * row.integration.stderr);
    }

    #[test]
    fn provider_posteriors_that_are_unnormalized_mismatched_or_infeasible_refuse() {
        let constrained_problem = problem(CONSTRAINED_ACT, true, true);
        let good = rows(BINARY);
        let refuses = |law: ExternalPosteriorRows| {
            provider("engine", 1, law, UPDATE.to_vec()).err().expect("refused at construction")
        };

        let mut unnormalized = good.clone();
        unnormalized.posterior[0] = vec![0.5, 0.5, 0.5];
        assert_eq!(refuses(unnormalized), SignalError::PosteriorIncoherent);

        let mut nonfinite = good.clone();
        nonfinite.posterior[1][0] = f64::NAN;
        assert!(matches!(refuses(nonfinite), SignalError::InvalidTable(_)));

        let mut incoherent = good.clone();
        incoherent.branch_masses = Some(vec![0.5, 0.5]);
        assert_eq!(refuses(incoherent), SignalError::PosteriorIncoherent);

        let mut excluded = good.clone();
        excluded.weights = vec![0.0, 0.6, 0.4];
        excluded.branch_masses = None;
        assert_eq!(refuses(excluded), SignalError::PosteriorIncoherent);

        let mut ragged = good.clone();
        ragged.posterior[1].pop();
        assert!(matches!(refuses(ragged), SignalError::InvalidTable(_)));

        // One simulated draw has no standard error to retain or replay.
        let single = ExternalPosteriorRows {
            statistics: vec![0.0],
            branch_masses: None,
            posterior: vec![good.posterior[0].clone()],
            ..good.clone()
        };
        assert!(matches!(refuses(single), SignalError::InvalidTable(_)));

        // An undeclared operation: a posterior needs the update capability.
        // The provider contract itself refuses a signal that declares no update.
        assert!(matches!(
            ExternalTrustState::attest(
                &contract("engine", 1, vec![ExternalCapability::Sample]),
                "lab-qa"
            ),
            Err(ExternalContractError::InvalidDeclaration)
        ));

        // A law updated from other prior masses, or other rows, answers another problem.
        let mut other_masses = good.clone();
        other_masses.weights = vec![0.2, 0.4, 0.4];
        other_masses.branch_masses = None;
        other_masses.posterior = vec![vec![0.2, 0.4, 0.4]; 2];
        other_masses.statistics = vec![0.0, 1.0];
        assert_eq!(
            ranked(&constrained_problem, other_masses).unwrap_err(),
            EvsiError::PriorStatesMismatch("engine".into())
        );
        let mut other_rows = good.clone();
        other_rows.states = vec![-1.0, 0.5, 2.5];
        assert_eq!(
            ranked(&constrained_problem, other_rows).unwrap_err(),
            EvsiError::PriorStatesMismatch("engine".into())
        );

        // A posterior after which no action is feasible refuses rather than being skipped.
        let (fork_problem, fork_prior) = fork();
        let balanced = ExternalPosteriorRows {
            states: vec![0.0, 1.0],
            weights: vec![0.8, 0.2],
            statistics: vec![0.0, 1.0],
            branch_masses: None,
            posterior: vec![vec![0.5, 0.5]; 2],
        };
        let error = ranked_under(&fork_problem, &fork_prior, balanced).unwrap_err();
        assert!(
            matches!(error, EvsiError::Design(DesignError::NoAdmissibleAction(_))),
            "{error:?}"
        );
    }

    #[test]
    fn provider_posteriors_replay_from_the_sealed_artifact() {
        let free_problem = problem(FREE_ACT, false, true);
        let prior = weighted_prior();
        let law = rows(BINARY);
        let provider = provider("engine", 1, law.clone(), UPDATE.to_vec()).unwrap();
        let req =
            request(&["hold", "act"], vec![candidate("engine", 1, provider, 0.0, "utility")], None);
        let report = run(&free_problem, &prior, &req).unwrap();
        let (q0, m0) = bayes(BINARY, false);
        let (q1, m1) = bayes(BINARY, true);
        let expected = m0 * oracle_value(FREE_ACT, false, &q0)
            + m1 * oracle_value(FREE_ACT, false, &q1)
            - prior_value(FREE_ACT, false);
        assert!(expected > 1e-3);
        assert!((report.candidates[0].evsi - expected).abs() < 1e-12);

        let wire = seal(&SealInputs {
            problem: &free_problem,
            prior: &prior,
            request: &req,
            report: &report,
            source_digests: &[],
        })
        .unwrap();
        let consumed = consume_wire(&wire, &ConsumeExpectation::default()).unwrap();
        assert_eq!(consumed.candidates[0].replay, ReplayKind::AttestedLawArithmetic);
        assert_eq!(consumed.candidates[0].update_mode, SignalUpdateMode::ExternalPosterior);
        assert_eq!(consumed.candidates[0].trust, SignalTrustLabel::ExternallyAttested);

        // A resealed artifact whose retained posterior was altered no longer reproduces the value.
        let mut tampered = wire.clone();
        let antecedent_design::design_ranking_artifact::LawWire::PosteriorRows {
            posterior, ..
        } = &mut tampered.candidates[0].law
        else {
            panic!("retained posterior rows");
        };
        posterior.swap(0, 1);
        tampered.reseal().unwrap();
        assert!(consume_wire(&tampered, &ConsumeExpectation::default()).is_err());

        // So does one whose retained rows no longer sit in the decision prior's order.
        let mut permuted = wire.clone();
        let antecedent_design::design_ranking_artifact::LawWire::PosteriorRows { states, .. } =
            &mut permuted.candidates[0].law
        else {
            panic!("retained posterior rows");
        };
        states.swap(0, 1);
        permuted.reseal().unwrap();
        assert!(consume_wire(&permuted, &ConsumeExpectation::default()).is_err());
    }
}
