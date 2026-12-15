//! EVSI through the existing `ReduceDecisionRegret` path with declared
//! integration, cost mapping, ties, truncation and source-overlap refusals.
//!
//! Independent oracles (constants written out; nothing is read from the code under test):
//!
//! * Two-action Gaussian-mean decision. `U(stay, theta) = 0`, `U(treat, theta) = theta`,
//!   prior `theta ~ N(mu0, tau^2)` with `mu0 = 1/2`, `tau^2 = 1`; `n = 4` observations of
//!   noise variance `sigma^2 = 12`. The posterior mean is preposteriorly `N(mu0, s^2)` with
//!   `s^2 = tau^2 * n tau^2 / (n tau^2 + sigma^2) = 4 / 16 = 1/4`, so `s = 1/2`. The break-even
//!   state is `mu_b = 0`, so `z = |mu0 - mu_b| / s = 1`, and
//!   `EVSI = |delta beta| * s * G(z)` with the unit normal linear-loss integral
//!   `G(z) = phi(z) - z * (1 - Phi(z))`; EVSI is the same with `s` replaced by `tau` and
//!   `z = |mu0 - mu_b| / tau = 1/2` for EVPI. Standard normal values:
//!   `phi(1) = 0.24197072451914337`, `1 - Phi(1) = 0.15865525393145707`,
//!   `phi(1/2) = 0.35206532676429952`, `1 - Phi(1/2) = 0.30853753872598690`. Hence
//!   `G(1) = 0.24197072451914337 - 0.15865525393145707 = 0.08331547058768630`,
//!   `EVSI = 0.5 * G(1) = 0.04165773529384315`, and
//!   `G(1/2) = 0.35206532676429952 - 0.5 * 0.30853753872598690 = 0.19779655740130607 = EVPI`.
//! * Binomial signal with a two-point prior `theta in {1/4, 3/4}` (equal weight), `n = 2`
//!   trials, bet (`U = theta - 1/2`) or abstain (`U = 0`). Outcomes `y = 0, 1, 2` have
//!   `P(y | 1/4) = (9/16, 6/16, 1/16)` and `P(y | 3/4) = (1/16, 6/16, 9/16)`, so
//!   `P(y) = (5/16, 6/16, 5/16)` and `P(theta = 1/4 | y) = (9/10, 1/2, 1/10)`. The bet's
//!   posterior value is `(-1/5, 0, 1/5)`; the prior value of both actions is 0. Then
//!   `EVSI = 5/16 * 1/5 = 1/16` and `EVPI = 1/2 * (0 + 1/4) = 1/8`.
//! * Frozen EVSI record: binary state, guess the state (utility 1 if right), prior 1/2, signal
//!   accuracy `a`. Current value 1/2, post-signal value `a`, `EVSI = a - 1/2`, `EVPI = 1/2`.
//!   `a = 3/4` gives `EVSI = 1/4` and, with a utility-unit cost 1/10, net `3/20`.

use std::sync::Arc;

use antecedent_contract::{QuantityRole, ScientificQuantity};

use antecedent_core::CancellationToken;
use antecedent_design::evsi::{
    CostToUtilityMap, EvsiCandidate, EvsiError, EvsiRequest, IntegrationMethod, RankingBasis,
    StudyCostSpec, evaluate_evsi,
};
use antecedent_design::signal::{
    NativeBinomialSignal, NativeGaussianMeanSignal, SignalLimits, SignalProvider, SignalRequest,
    SignalTrustLabel, SignalUpdateMode,
};
use antecedent_design::{
    AffineUtility, CandidateDesign, DecisionPrior, DecisionProblem, DesignCost, DesignRankConfig,
    SamplingPlan,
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
fn gaussian_mean_matches_the_closed_form_normal_linear_loss_value() {
    let prior = DecisionPrior::Normal { mean: 0.5, variance: 1.0 };
    let report = run(&gaussian_problem(1.0, 0.0), &prior, &gaussian_request(1.0)).unwrap();
    let row = &report.candidates[0];
    assert!(near(row.evsi, EVSI_GAUSSIAN, 1e-7), "{} vs {EVSI_GAUSSIAN}", row.evsi);
    assert!(near(row.evpi, EVPI_GAUSSIAN, 1e-7), "{} vs {EVPI_GAUSSIAN}", row.evpi);
    assert_eq!(row.integration.method, IntegrationMethod::Exact);
    assert!(row.integration.converged);
    assert!(near(row.integration.stderr, 0.0, 0.0));
    assert_eq!(row.sample_size, 4);
    assert_eq!(row.provider_trust, SignalTrustLabel::NativeSupported);
    assert_eq!(row.update_mode, SignalUpdateMode::NativeUpdate);
    // Prior value of treating is mu0 = 1/2 > 0, so the Bayes action is "treat" (index 1).
    assert_eq!(report.bayes_action, 1);
    assert!(near(report.prior_expected_utility, 0.5, 1e-12));
    assert!(row.net_value.is_none() && row.study_cost_utility.is_none());
    assert_eq!(report.basis, RankingBasis::Evsi);
    assert!(
        row.assumptions
            .iter()
            .any(|a| a == "terminal_action_set_identical_before_and_after_information")
    );
}

#[test]
fn report_action_ids_align_with_the_bayes_action_index() {
    let prior = DecisionPrior::Normal { mean: 0.5, variance: 1.0 };
    let mut asked = gaussian_request(1.0);
    asked.action_ids = vec!["z-stay".into(), "a-treat".into()];
    let report = run(&gaussian_problem(1.0, 0.0), &prior, &asked).unwrap();
    assert_eq!(report.action_ids[report.bayes_action], "a-treat");
    asked.action_ids = vec!["a-treat".into(), "z-stay".into()];
    let swapped = run(&gaussian_problem(1.0, 0.0), &prior, &asked).unwrap();
    assert_eq!(swapped.bayes_action, report.bayes_action);
    assert_ne!(swapped.action_ids[swapped.bayes_action], "a-treat");
    let low = candidate("low", 2, Arc::new(NativeBinomialSignal), 0.0, "utility");
    let high = candidate("high", 2, Arc::new(NativeBinomialSignal), 0.0, "utility");
    let draws = DecisionPrior::Draws(vec![0.5]);
    let search = antecedent_design::evsi::SearchReceipt {
        supplied: 2,
        evaluated: 2,
        truncated: false,
        unevaluated_ids: Vec::new(),
    };
    let ranked = |order: [&EvsiCandidate; 2], ids: &[&str]| {
        let rows: Vec<_> = order
            .iter()
            .map(|candidate| {
                if candidate.semantic_id == "high" {
                    antecedent_design::evsi::Evaluated::ranking_row(2.0, 0)
                } else {
                    antecedent_design::evsi::Evaluated::ranking_row(1.0, 1)
                }
            })
            .collect();
        antecedent_design::evsi::assemble(
            &draws,
            &request(ids, vec![order[0].clone(), order[1].clone()], None),
            &order,
            &rows,
            search.clone(),
        )
    };
    let forward = ranked([&low, &high], &["z-stay", "a-treat"]);
    let backward = ranked([&high, &low], &["z-stay", "a-treat"]);
    assert_eq!(forward.candidates[0].semantic_id, "high");
    assert_eq!(backward.candidates[0].semantic_id, "high");
    assert_eq!(forward.action_ids[forward.bayes_action], "a-treat");
    let relabelled = ranked([&low, &high], &["a-treat", "z-stay"]);
    assert_eq!(relabelled.bayes_action, forward.bayes_action);
    assert_ne!(relabelled.action_ids[relabelled.bayes_action], "a-treat");
}
