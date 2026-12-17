//! The durable `design_ranking_v1` artifact and its independent consumer.
//!
//! Oracles are the constants of the core EVSI tests, written out by hand and not read from the
//! code under test:
//!
//! * Gaussian-mean decision, prior `N(1/2, 1)`, `n = 4`, noise variance 12:
//!   `EVSI = 0.04165773529384315` (unit normal linear loss `G(1) / 2`).
//! * Binomial bet with a two-point prior `{1/4, 3/4}` and `n = 2`: `EVSI = 1/16`, `EVPI = 1/8`.
//! * Frozen guess-decision record: binary state, guess it for utility 1, prior 1/2; signals of accuracy 3/4
//!   and 5/8 have `EVSI = 1/4` and `1/8`; with an identical utility-unit cost 1/10 the net values
//!   are `3/20` and `1/40`, in that order.
//!
//! Every "resealed" case recomputes the digest after the mutation, so only the independent
//! recomputation (or a retained expectation) can refuse it.

#[path = "../src/identity_laws.rs"]
#[allow(dead_code, reason = "each fixture uses a subset of the shared laws")]
mod identity_laws;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_contract::{
    ExternalCapability, ExternalScientificObject, ExternalTrustState, ProviderObjectIdentity,
    ScientificQuantity, SignalProviderContract,
};
use antecedent_core::CancellationToken;
use antecedent_design::design_ranking_artifact::{
    ConsumeExpectation, ConsumedCandidate, DesignRankingArtifactError, DesignRankingArtifactWire,
    EvsiCandidateWire, LawWire, MAX_RANKING_CANDIDATES, ReplayKind, SealInputs, consume,
    consume_wire, seal,
};
use antecedent_design::evsi::{
    CostToUtilityMap, EvsiCandidate, EvsiError, EvsiReport, EvsiRequest, StudyCostSpec,
    evaluate_evsi,
};
use antecedent_design::ranking::RankingError;
use antecedent_design::signal::{
    ExternalDecisionValues, ExternalLaw, ExternalSignal, ExternalSignalBody, NativeBinomialSignal,
    NativeGaussianMeanSignal, SignalLimits, SignalProvider, SignalRequest, SignalTrustLabel,
    SignalUpdateMode,
};
use antecedent_design::{
    AffineUtility, CandidateDesign, DecisionPrior, DecisionProblem, DesignCost, DesignRankConfig,
    SamplingPlan,
};
use antecedent_test_support::within as near;

const EVSI_GAUSSIAN: f64 = 0.041_657_735_293_843_15;

mod common;

fn quantity(id: &str) -> ScientificQuantity {
    ScientificQuantity {
        units: "dimensionless".into(),
        functional_id: "state".into(),
        ..common::quantity(id)
    }
}

fn signal_request(candidate: &str, n: u64) -> SignalRequest {
    SignalRequest {
        candidate_id: candidate.into(),
        prior_id: "prior-1".into(),
        state_quantity: quantity("schema:state"),
        observation_quantity: quantity("schema:signal"),
        sample_size: n,
        rng_seed: 3,
        evidence_lineage: vec!["snapshot:a".into()],
        conditional_independence: "iid_given_state".into(),
        limits: SignalLimits::default(),
    }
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
        design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: n,
            cost: DesignCost::zero(),
            tag: 0,
        }),
        signal_request: signal_request(id, n),
        provider,
        cost: StudyCostSpec { amount: cost, unit: unit.into() },
        reused_observation_ids: vec!["obs-future".into()],
    }
}

fn request(
    actions: &[&str],
    candidates: Vec<EvsiCandidate>,
    cost_map: Option<CostToUtilityMap>,
) -> EvsiRequest {
    EvsiRequest {
        decision_contract_identity: "contract-1".into(),
        utility_unit: "utility".into(),
        action_ids: actions.iter().map(|s| (*s).to_owned()).collect(),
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

fn digests() -> Vec<String> {
    vec!["digest-b".into(), "digest-a".into()]
}

// -- the frozen guess decision ----------------------------------------------------------------

const GUESS: [&str; 2] = ["guess0", "guess1"];

fn guess_problem() -> DecisionProblem<usize, f64> {
    // guess0 pays 1 - theta, guess1 pays theta.
    let utility = AffineUtility::new(vec![1.0, 0.0], vec![-1.0, 1.0]).unwrap();
    DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![])
}

fn guess_prior() -> DecisionPrior<f64> {
    DecisionPrior::Draws(vec![0.0, 1.0])
}

fn accuracy_law(accuracy: f64) -> ExternalLaw {
    ExternalLaw::Posterior {
        states: vec![0.0, 1.0],
        statistics: vec![0.0, 1.0],
        predictive: vec![0.5, 0.5],
        posterior: vec![vec![accuracy, 1.0 - accuracy], vec![1.0 - accuracy, accuracy]],
    }
}

fn guess_candidate(id: &str, accuracy: f64) -> EvsiCandidate {
    let req = signal_request(id, 1);
    candidate(id, 1, external(&req, UPDATE.to_vec(), accuracy_law(accuracy)), 0.1, "utility")
}

fn frozen_candidates() -> Vec<EvsiCandidate> {
    vec![guess_candidate("cand-1", 0.75), guess_candidate("cand-2", 0.625)]
}

fn seal_guess(candidates: Vec<EvsiCandidate>) -> DesignRankingArtifactWire {
    let problem = guess_problem();
    let prior = guess_prior();
    let req = request(&GUESS, candidates, Some(utility_map()));
    let report = evaluate_evsi(&problem, &prior, &req, &CancellationToken::new()).unwrap();
    seal(&SealInputs {
        problem: &problem,
        prior: &prior,
        request: &req,
        report: &report,
        source_digests: &digests(),
    })
    .unwrap()
}

fn resealed(mut wire: DesignRankingArtifactWire) -> DesignRankingArtifactWire {
    wire.reseal().unwrap();
    wire
}

fn open() -> ConsumeExpectation {
    ConsumeExpectation::default()
}

fn retained(wire: &DesignRankingArtifactWire) -> ConsumeExpectation {
    ConsumeExpectation {
        artifact_identity: Some(wire.digest.clone()),
        decision_contract_identity: Some("contract-1".into()),
        signal_identities: Some(
            wire.candidates
                .iter()
                .map(|c| (c.semantic_id.clone(), c.signal_identity.clone()))
                .collect::<BTreeMap<_, _>>(),
        ),
        source_digests: Some(digests()),
        cost_mapping: Some(Some(utility_map())),
    }
}

fn refusal_detail(error: &DesignRankingArtifactError) -> String {
    error.refusal().expect("a refusal").detail
}

fn candidate_mut<'a>(
    wire: &'a mut DesignRankingArtifactWire,
    id: &str,
) -> &'a mut EvsiCandidateWire {
    wire.candidates.iter_mut().find(|c| c.semantic_id == id).unwrap()
}

#[test]
fn round_trip_retains_net_values_three_twentieths_and_one_fortieth() {
    let wire = seal_guess(frozen_candidates());
    assert_eq!(wire.calibration, antecedent_io_core::unit_calibration::LEGACY_WIRE_STATUS);
    assert_eq!(wire.calibration, "not_measured");
    let bytes = wire.to_bytes("ranking-1").unwrap();
    let consumed = consume(&bytes, &retained(&wire)).unwrap();
    assert_eq!(consumed.identity, wire.digest);
    assert_eq!(consumed.calibration, "not_measured");
    assert_eq!(consumed.provenance_chain, wire.provenance_chain().unwrap());
    let entries = &consumed.ranking.entries;
    assert_eq!(entries[0].semantic_id, "cand-1");
    assert_eq!(entries[1].semantic_id, "cand-2");
    assert!(near(entries[0].net_value.unwrap(), 0.15, 1e-12));
    assert!(near(entries[1].net_value.unwrap(), 0.025, 1e-12));
    assert!(near(entries[0].evsi, 0.25, 1e-12) && near(entries[1].evsi, 0.125, 1e-12));
    assert!(near(entries[0].evpi, 0.5, 1e-12));
    assert_eq!(consumed.ranking.rng_seed, Some(5));
    assert_eq!(consumed.ranking.source_digests, vec!["digest-a".to_owned(), "digest-b".to_owned()]);
    // The retained wire carries the references the receipt promises.
    let first = &wire.candidates.iter().find(|c| c.semantic_id == "cand-1").unwrap();
    assert_eq!(first.request.prior_id, "prior-1");
    assert_eq!(first.request_fingerprint, signal_request("cand-1", 1).fingerprint());
    assert_eq!(first.update_mode, "external_posterior");
    assert_eq!(first.trust, "externally_attested");
    assert_eq!(first.attestor.as_deref(), Some("lab-qa"));
    assert_eq!(first.provider.as_ref().unwrap().request_id, first.request_fingerprint);
    assert_eq!(wire.decision.contract_identity, "contract-1");
    assert!(near(wire.cost_map.as_ref().unwrap().utility_per_cost, 1.0, 0.0));
    // Bytes are deterministic and reproduce through a second consume.
    assert_eq!(consume(&bytes, &open()).unwrap().ranking, consumed.ranking);
    // The attested posterior is arithmetic-recomputed, never natively replayed.
    for item in &consumed.candidates {
        assert_eq!(item.replay, ReplayKind::AttestedLawArithmetic);
        assert!(!item.natively_replayed());
        assert_eq!(item.trust, SignalTrustLabel::ExternallyAttested);
        assert!(item.trust_limit.contains("not verified or natively replayed"));
    }
}

#[test]
fn a_consumed_ranking_measures_the_design_ranking_evaluation_unit() {
    let wire = seal_guess(frozen_candidates());
    let consumed = consume(&wire.to_bytes("ranking-1").unwrap(), &open()).unwrap();
    assert_eq!(
        consumed.measurement().unit(),
        Some("capability:planning.design_ranking_evaluation")
    );
}

#[test]
fn seal_refuses_a_later_declaration_with_the_same_id() {
    let problem = guess_problem();
    let prior = guess_prior();
    let unique = frozen_candidates();
    let req = request(&GUESS, unique, Some(utility_map()));
    let report = evaluate_evsi(&problem, &prior, &req, &CancellationToken::new()).unwrap();
    let mut duplicated = frozen_candidates();
    duplicated.push(guess_candidate("cand-1", 0.9));
    let bad = request(&GUESS, duplicated, Some(utility_map()));
    let error = seal(&SealInputs {
        problem: &problem,
        prior: &prior,
        request: &bad,
        report: &report,
        source_digests: &digests(),
    })
    .unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::InvalidWire("duplicate candidate")));
    let wire = seal_guess(frozen_candidates());
    let digests = ["b".to_owned(), "a".to_owned(), "c".to_owned()];
    identity_laws::multiset_laws(&digests, |items| {
        let mut body = wire.clone();
        body.source_digests = items.to_vec();
        Some(body.canonical().source_digests)
    });
}

#[test]
fn reordered_candidates_preserve_identity_and_bytes() {
    let forward = seal_guess(frozen_candidates());
    let mut reversed_input = frozen_candidates();
    reversed_input.reverse();
    let reversed = seal_guess(reversed_input);
    assert_eq!(forward.digest, reversed.digest);
    assert_eq!(forward.to_bytes("r").unwrap(), reversed.to_bytes("r").unwrap());
    assert_eq!(forward.ranking_identity, reversed.ranking_identity);
    // Reordering the stored list leaves the digest and the verdict unchanged.
    let mut shuffled = forward.clone();
    shuffled.candidates.reverse();
    assert_eq!(shuffled.compute_digest().unwrap(), forward.digest);
    assert!(consume_wire(&shuffled, &retained(&forward)).is_ok());
    let candidates = forward.candidates.clone();
    let unique = |items: &[EvsiCandidateWire]| {
        items.iter().enumerate().any(|(i, item)| {
            items[..i].iter().any(|earlier| earlier.semantic_id == item.semantic_id)
        })
    };
    identity_laws::set_laws(&candidates, |items| {
        if unique(items) {
            return None;
        }
        let mut body = forward.clone();
        body.candidates = items.to_vec();
        body.digest.clear();
        body.compute_digest().ok()
    });
    identity_laws::set_laws(&candidates, |items| {
        if unique(items) {
            return None;
        }
        let mut body = forward.clone();
        body.candidates = items.to_vec();
        body.to_bytes("r").ok()
    });
    let digests = ["b".to_owned(), "a".to_owned(), "c".to_owned()];
    identity_laws::multiset_laws(&digests, |items| {
        let mut body = forward.clone();
        body.source_digests = items.to_vec();
        Some(body.canonical().source_digests)
    });
}

#[test]
fn unsealed_mutation_corruption_and_unknown_version_refuse() {
    let wire = seal_guess(frozen_candidates());
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "cand-1").evsi = 0.9;
    let error = consume_wire(&edited, &open()).unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::DigestMismatch), "{error:?}");
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::DIGEST_MISMATCH
    );

    // A flipped byte is a container failure, not a refusal.
    let mut bytes = wire.to_bytes("r").unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x55;
    let error = consume(&bytes, &open()).unwrap_err();
    assert!(error.refusal().is_none(), "{error:?}");

    // Truncation and an unknown major version also refuse.
    let good = wire.to_bytes("r").unwrap();
    let truncated = consume(&good[..good.len() / 2], &open()).unwrap_err();
    assert!(
        matches!(truncated, DesignRankingArtifactError::Io(_))
            && format!("{truncated:?}").contains("UnexpectedEof"),
        "{truncated:?}"
    );
    let mut future = wire.clone();
    future.version = 2;
    let error = consume(&future.to_bytes("r").unwrap(), &open()).unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::UnsupportedVersion(2)), "{error:?}");
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::UNSUPPORTED_VERSION
    );

    // A retained identity that differs refuses even for an honest artifact.
    let wrong = ConsumeExpectation { artifact_identity: Some("other".into()), ..open() };
    let error = consume_wire(&wire, &wrong).unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::ExpectedIdentityMismatch), "{error:?}");
}

/// An altered request or attested law is refused even when the artifact is resealed.
fn altered_request_or_law_is_refused_when_resealed(wire: &DesignRankingArtifactWire) {
    type CandidateMutation = Box<dyn Fn(&mut EvsiCandidateWire)>;
    // The exact request changed (RNG seed, sample size): its fingerprint no longer matches.
    let mutations: Vec<CandidateMutation> = vec![
        Box::new(|c| c.request.rng_seed = 99),
        Box::new(|c| c.sample_size = 2),
        Box::new(|c| c.request.evidence_lineage.push("snapshot:forged".into())),
    ];
    for mutate in &mutations {
        let mut edited = wire.clone();
        mutate(candidate_mut(&mut edited, "cand-1"));
        let error = consume_wire(&resealed(edited), &open()).unwrap_err();
        assert!(
            matches!(
                &error,
                DesignRankingArtifactError::SignalInconsistent { slot: "request_fingerprint", .. }
            ),
            "{error:?}"
        );
    }

    // The attested law itself altered: the recomputed EVSI no longer matches the stored one.
    let mut edited = wire.clone();
    match &mut candidate_mut(&mut edited, "cand-1").law {
        LawWire::FinitePosterior { posterior, .. } => {
            *posterior = vec![vec![0.9, 0.1], vec![0.1, 0.9]];
        }
        other => panic!("expected an attested posterior, found {other:?}"),
    }
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::ReplayMismatch { quantity: "evsi", .. }),
        "{error:?}"
    );
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::REPLAY_MISMATCH
    );
}

#[test]
fn altered_signal_or_update_is_refused_even_when_resealed() {
    let wire = seal_guess(frozen_candidates());
    assert!(consume_wire(&wire, &open()).is_ok());

    // Update mode relabelled to the other mode the law could claim.
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "cand-1").update_mode = "native_update".into();
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(
            &error,
            DesignRankingArtifactError::SignalInconsistent { slot: "update_mode", .. }
        ),
        "{error:?}"
    );
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::SIGNAL_INCONSISTENT
    );

    // An external law relabelled native trust.
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "cand-1").trust = "native_supported".into();
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::SignalInconsistent { slot: "trust", .. }),
        "{error:?}"
    );

    altered_request_or_law_is_refused_when_resealed(&wire);

    // A stored number edited and resealed.
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "cand-2").evsi = 0.3;
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(matches!(&error, DesignRankingArtifactError::ReplayMismatch { .. }), "{error:?}");

    // A consumer that retained the original signal identities refuses a swapped signal
    // whose numbers happen to agree (here: the same law answered for another request).
    let swapped = seal_guess(vec![
        guess_candidate("cand-1", 0.75),
        candidate(
            "cand-2",
            1,
            external(
                &signal_request("cand-2", 1),
                vec![
                    ExternalCapability::Sample,
                    ExternalCapability::Factor,
                    ExternalCapability::Update,
                ],
                ExternalLaw::Likelihood {
                    states: vec![0.0, 1.0],
                    statistics: vec![0.0, 1.0],
                    probabilities: vec![vec![0.625, 0.375], vec![0.375, 0.625]],
                },
            ),
            0.1,
            "utility",
        ),
    ]);
    assert!(near(
        swapped.candidates.iter().find(|c| c.semantic_id == "cand-2").unwrap().evsi,
        0.125,
        1e-12
    ));
    let error = consume_wire(&swapped, &retained(&wire)).unwrap_err();
    assert!(
        matches!(
            &error,
            DesignRankingArtifactError::ExpectedIdentityMismatch
                | DesignRankingArtifactError::Ranking(RankingError::SignalMismatch(_))
        ),
        "{error:?}"
    );
    let signals_only =
        ConsumeExpectation { signal_identities: retained(&wire).signal_identities, ..open() };
    let error = consume_wire(&swapped, &signals_only).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::Ranking(RankingError::SignalMismatch(id)) if id == "cand-2"),
        "{error:?}"
    );
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::SIGNAL_MISMATCH
    );
}

#[test]
fn signal_checks_bind_the_update_mode_and_lineage_to_the_candidate() {
    let wire = seal_guess(frozen_candidates());
    let stored = wire.candidates.iter().find(|c| c.semantic_id == "cand-1").unwrap();
    assert!(antecedent_design::design_ranking_artifact::check_signal(stored).is_ok());
    let mut relabelled = stored.clone();
    relabelled.update_mode = "native_update".into();
    assert!(antecedent_design::design_ranking_artifact::check_signal(&relabelled).is_err());
    let mut repeated = stored.clone();
    let first_lineage = repeated.request.evidence_lineage[0].clone();
    repeated.request.evidence_lineage.push(first_lineage);
    assert!(antecedent_design::design_ranking_artifact::check_signal(&repeated).is_err());
    let lineage = ["b".to_owned(), "a".to_owned(), "c".to_owned()];
    identity_laws::multiset_laws(&lineage, |items| {
        let mut request = signal_request("cand", 1);
        request.evidence_lineage = items.to_vec();
        Some(antecedent_design::design_ranking_artifact::request_wire(&request).evidence_lineage)
    });
    let mut other_role = signal_request("other", 1);
    other_role.evidence_lineage = lineage.to_vec();
    let mut same_role = signal_request("cand", 1);
    same_role.evidence_lineage = other_role.evidence_lineage.clone();
    assert_eq!(
        antecedent_design::design_ranking_artifact::request_wire(&same_role).evidence_lineage,
        antecedent_design::design_ranking_artifact::request_wire(&other_role).evidence_lineage,
    );
    assert_ne!(
        antecedent_design::design_ranking_artifact::request_wire(&same_role).candidate_id,
        antecedent_design::design_ranking_artifact::request_wire(&other_role).candidate_id,
    );
}

#[test]
fn altered_cost_mapping_amount_or_unit_is_refused_even_when_resealed() {
    let wire = seal_guess(frozen_candidates());

    let mut edited = wire.clone();
    candidate_mut(&mut edited, "cand-2").cost_unit = "usd".into();
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::CostUnitsMismatch(_)), "{error:?}");
    let refusal = error.refusal().unwrap();
    assert_eq!(refusal.code, "design_cost_units_mismatch");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::design_ranking::COST_UNITS_MISMATCH
    );

    let mut edited = wire.clone();
    edited.cost_map.as_mut().unwrap().utility_unit = "qaly".into();
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::CostUnitsMismatch(_)), "{error:?}");

    let mut edited = wire.clone();
    candidate_mut(&mut edited, "cand-1").cost_amount = 0.2;
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::ReplayMismatch { quantity: "net_value", .. }),
        "{error:?}"
    );

    let mut edited = wire.clone();
    edited.cost_map.as_mut().unwrap().utility_per_cost = 2.0;
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(matches!(&error, DesignRankingArtifactError::ReplayMismatch { .. }), "{error:?}");
    // The consumer's retained mapping must equal the stored one.
    let other = CostToUtilityMap { utility_per_cost: 2.0, ..utility_map() };
    let expectation = ConsumeExpectation { cost_mapping: Some(Some(other)), ..open() };
    let error = consume_wire(&wire, &expectation).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::Ranking(RankingError::CostMappingMismatch)),
        "{error:?}"
    );
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::COST_UNITS_MISMATCH
    );
    let none = ConsumeExpectation { cost_mapping: Some(None), ..open() };
    assert!(matches!(
        consume_wire(&wire, &none).unwrap_err(),
        DesignRankingArtifactError::Ranking(RankingError::CostMappingMismatch)
    ));
}

#[test]
fn source_overlap_is_refused_before_ranking_and_when_resealed() {
    // The evaluator refuses to produce the ranking at all.
    let mut overlapping = frozen_candidates();
    overlapping[0].reused_observation_ids = vec!["obs-prior".into()];
    let problem = guess_problem();
    let req = request(&GUESS, overlapping, Some(utility_map()));
    assert!(matches!(
        evaluate_evsi(&problem, &guess_prior(), &req, &CancellationToken::new()),
        Err(EvsiError::SourceOverlap(ids)) if ids == ["obs-prior"]
    ));

    // An artifact whose reuse list was edited to overlap and resealed refuses at consumption.
    let wire = seal_guess(frozen_candidates());
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "cand-1").reused_observation_ids.push("obs-prior".into());
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    match &error {
        DesignRankingArtifactError::SourceOverlap { candidate, ids } => {
            assert_eq!(candidate, "cand-1");
            assert_eq!(ids, &vec!["obs-prior".to_owned()]);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::SOURCE_OVERLAP
    );

    // A consumer's retained source digests must equal the stored ones.
    let other_sources =
        ConsumeExpectation { source_digests: Some(vec!["digest-z".into()]), ..open() };
    let error = consume_wire(&wire, &other_sources).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::Ranking(RankingError::SourceDigestMismatch)),
        "{error:?}"
    );
    // Rewriting the stored digests and resealing breaks the ranking value's own identity.
    let mut hidden = wire.clone();
    hidden.source_digests = vec!["digest-z".into()];
    let error = consume_wire(&resealed(hidden), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::RankMismatch("ranking_identity")),
        "{error:?}"
    );
}

#[test]
fn stored_order_and_search_receipt_must_follow_from_the_values() {
    let wire = seal_guess(frozen_candidates());
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "cand-1").rank = 1;
    candidate_mut(&mut edited, "cand-2").rank = 0;
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(matches!(&error, DesignRankingArtifactError::RankMismatch("rank")), "{error:?}");
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::RANK_MISMATCH
    );

    let mut edited = wire.clone();
    edited.search.truncated = true;
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::RankMismatch("search_receipt")),
        "{error:?}"
    );
    let mut duplicated = wire.clone();
    duplicated.search.truncated = true;
    duplicated.search.unevaluated_ids = vec!["not-evaluated".into(), "not-evaluated".into()];
    duplicated.search.supplied = duplicated.search.evaluated + 2;
    let error = consume_wire(&resealed(duplicated), &open()).unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::RankMismatch("search_receipt")));
    let digests = wire.source_digests.clone();
    identity_laws::set_laws(&digests, |items| {
        let mut edited = wire.clone();
        edited.source_digests = items.to_vec();
        edited.reseal_ranking().ok()?;
        Some(edited.ranking_identity)
    });
    let source_digests = ["b".to_owned(), "a".to_owned(), "c".to_owned()];
    identity_laws::set_laws(&source_digests, |items| {
        let mut edited = wire.clone();
        edited.source_digests = items.to_vec();
        antecedent_design::design_ranking_artifact::rebuild_ranking(&edited)
            .ok()
            .map(|ranking| (ranking.source_digests.clone(), ranking.identity()))
    });
}

#[test]
fn bounds_are_checked_before_any_recomputation() {
    let wire = seal_guess(frozen_candidates());
    let mut huge = wire.clone();
    let template = huge.candidates[0].clone();
    for i in 0..=MAX_RANKING_CANDIDATES {
        let mut extra = template.clone();
        extra.semantic_id = format!("extra-{i}");
        huge.candidates.push(extra);
    }
    let error = consume_wire(&huge, &open()).unwrap_err();
    assert!(matches!(&error, DesignRankingArtifactError::Bounds("candidates")), "{error:?}");
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::design_ranking::BOUNDS_EXCEEDED
    );
    // Oversized bytes refuse before decoding.
    let big = vec![0_u8; 9 * 1024 * 1024];
    let oversized = consume(&big, &open()).unwrap_err();
    assert!(
        matches!(oversized, DesignRankingArtifactError::Io(_))
            && format!("{oversized:?}").contains("TooLarge"),
        "{oversized:?}"
    );
}

// -- native exact recomputation -------------------------------------------------------------

const BET: [&str; 2] = ["abstain", "bet"];

fn bet_problem() -> DecisionProblem<usize, f64> {
    let utility = AffineUtility::new(vec![0.0, -0.5], vec![0.0, 1.0]).unwrap();
    DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![])
}

fn posterior_for_bet() -> ExternalLaw {
    ExternalLaw::Posterior {
        states: vec![0.25, 0.75],
        statistics: vec![0.0, 1.0, 2.0],
        predictive: vec![0.3125, 0.375, 0.3125],
        posterior: vec![vec![0.9, 0.1], vec![0.5, 0.5], vec![0.1, 0.9]],
    }
}

fn values_for_bet() -> ExternalLaw {
    ExternalLaw::DecisionValues(ExternalDecisionValues {
        branch_probabilities: vec![0.3125, 0.375, 0.3125],
        action_ids: vec!["abstain".into(), "bet".into()],
        values: vec![vec![0.0, -0.2], vec![0.0, 0.0], vec![0.0, 0.2]],
    })
}

fn seal_bet(candidates: Vec<EvsiCandidate>) -> (DesignRankingArtifactWire, EvsiReport) {
    let problem = bet_problem();
    let prior = DecisionPrior::Draws(vec![0.25, 0.75]);
    let req = request(&BET, candidates, None);
    let report = evaluate_evsi(&problem, &prior, &req, &CancellationToken::new()).unwrap();
    let wire = seal(&SealInputs {
        problem: &problem,
        prior: &prior,
        request: &req,
        report: &report,
        source_digests: &digests(),
    })
    .unwrap();
    (wire, report)
}

#[test]
fn native_binomial_is_natively_replayed_and_equivalent_external_signals_are_not() {
    let native: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
    let (wire, _) = seal_bet(vec![
        candidate("a_native", 2, native, 0.0, "utility"),
        candidate(
            "b_posterior",
            2,
            external(&signal_request("b_posterior", 2), UPDATE.to_vec(), posterior_for_bet()),
            0.0,
            "utility",
        ),
        candidate(
            "c_values",
            2,
            external(&signal_request("c_values", 2), UPDATE.to_vec(), values_for_bet()),
            0.0,
            "utility",
        ),
    ]);
    // Native and equivalent external signals agree on the fixed known-truth decision.
    for c in &wire.candidates {
        assert!(near(c.evsi, 1.0 / 16.0, 1e-12), "{}: {}", c.semantic_id, c.evsi);
        assert!(near(c.evpi, 0.125, 1e-12), "{}: {}", c.semantic_id, c.evpi);
    }
    assert_eq!(wire.basis, "evsi");
    let consumed = consume(&wire.to_bytes("bets").unwrap(), &open()).unwrap();
    let by_id: BTreeMap<&str, &ConsumedCandidate> =
        consumed.candidates.iter().map(|c| (c.semantic_id.as_str(), c)).collect();
    assert_eq!(by_id["a_native"].replay, ReplayKind::NativeExactRecomputed);
    assert!(by_id["a_native"].natively_replayed());
    assert_eq!(by_id["a_native"].trust, SignalTrustLabel::NativeSupported);
    assert_eq!(by_id["b_posterior"].replay, ReplayKind::AttestedLawArithmetic);
    assert_eq!(by_id["b_posterior"].update_mode, SignalUpdateMode::ExternalPosterior);
    assert_eq!(by_id["c_values"].replay, ReplayKind::AttestedValuesCombined);
    assert_eq!(by_id["c_values"].update_mode, SignalUpdateMode::ExternalDecisionValues);
    for id in ["b_posterior", "c_values"] {
        assert!(!by_id[id].natively_replayed(), "{id}");
        assert_eq!(by_id[id].trust, SignalTrustLabel::ExternallyAttested, "{id}");
    }
    // The native law is retained as its family, not as a table; the attested values verbatim.
    let native_row = wire.candidates.iter().find(|c| c.semantic_id == "a_native").unwrap();
    assert!(matches!(native_row.law, LawWire::Binomial));
    let values = wire.candidates.iter().find(|c| c.semantic_id == "c_values").unwrap();
    match &values.law {
        LawWire::DecisionValues { branch_probabilities, values, .. } => {
            assert_eq!(branch_probabilities, &vec![0.3125, 0.375, 0.3125]);
            assert_eq!(values[2], vec![0.0, 0.2]);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(values.request_fingerprint, signal_request("c_values", 2).fingerprint());
}

#[test]
fn attested_decision_values_stay_attested_when_altered_or_relabelled() {
    let (wire, _) = seal_bet(vec![candidate(
        "values",
        2,
        external(&signal_request("values", 2), UPDATE.to_vec(), values_for_bet()),
        0.0,
        "utility",
    )]);
    // Values that no longer average to the prior value are incoherent even when resealed.
    let mut edited = wire.clone();
    match &mut candidate_mut(&mut edited, "values").law {
        LawWire::DecisionValues { values, .. } => values[2] = vec![0.0, 0.5],
        other => panic!("{other:?}"),
    }
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::SignalInconsistent { slot: "law", .. }),
        "{error:?}"
    );
    // Both prior action means and EVSI survive this edit. A constant utility
    // of zero still cannot have either nonzero conditional mean.
    let mut edited = wire.clone();
    match &mut candidate_mut(&mut edited, "values").law {
        LawWire::DecisionValues { values, .. } => {
            values[1][0] = -5.0 / 48.0;
            values[2][0] = 0.125;
        }
        other => panic!("{other:?}"),
    }
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::SignalInconsistent { slot: "law", .. }),
        "{error:?}"
    );
    // Relabelling externally computed values as a native update contradicts the law.
    let mut edited = wire.clone();
    {
        let c = candidate_mut(&mut edited, "values");
        c.update_mode = "native_update".into();
        c.trust = "native_supported".into();
        c.provider = None;
        c.attestor = None;
    }
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(matches!(&error, DesignRankingArtifactError::SignalInconsistent { .. }), "{error:?}");
    // Dropping the provider identity of an external law is also refused.
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "values").provider = None;
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::SignalInconsistent { slot: "provider", .. }),
        "{error:?}"
    );
}

#[test]
fn native_gaussian_matches_the_closed_form_and_alterations_are_refused() {
    let utility = AffineUtility::new(vec![0.0, 0.0], vec![0.0, 1.0]).unwrap();
    let problem = DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]);
    let prior = DecisionPrior::Normal { mean: 0.5, variance: 1.0 };
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeGaussianMeanSignal::new(12.0).unwrap());
    let req =
        request(&["stay", "treat"], vec![candidate("gauss", 4, provider, 0.0, "utility")], None);
    let report = evaluate_evsi(&problem, &prior, &req, &CancellationToken::new()).unwrap();
    let wire = seal(&SealInputs {
        problem: &problem,
        prior: &prior,
        request: &req,
        report: &report,
        source_digests: &digests(),
    })
    .unwrap();
    assert!(near(wire.candidates[0].evsi, EVSI_GAUSSIAN, 1e-7));
    let consumed = consume(&wire.to_bytes("gauss").unwrap(), &open()).unwrap();
    assert_eq!(consumed.candidates[0].replay, ReplayKind::NativeExactRecomputed);
    assert!(consumed.candidates[0].natively_replayed());
    assert!(near(consumed.ranking.entries[0].evsi, EVSI_GAUSSIAN, 1e-7));

    // A different noise variance is a different signal: the law digest no longer matches.
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "gauss").law = LawWire::GaussianMean { noise_variance: 1.0 };
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::SignalInconsistent { slot: "law_digest", .. }),
        "{error:?}"
    );
    // A stored value edited and resealed is caught by the closed-form recomputation.
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "gauss").evsi = 0.05;
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(
        matches!(&error, DesignRankingArtifactError::ReplayMismatch { quantity: "evsi", .. }),
        "{error:?}"
    );
    // A different prior in the decision table changes the decision baseline.
    let mut edited = wire.clone();
    edited.decision.prior =
        antecedent_design::design_ranking_artifact::PriorWire::Normal { mean: 0.6, variance: 1.0 };
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(matches!(&error, DesignRankingArtifactError::ReplayMismatch { .. }), "{error:?}");
}

#[test]
fn monte_carlo_value_is_bound_but_never_marked_replayed() {
    let utility = AffineUtility::new(vec![0.0, -0.45], vec![0.0, 1.0]).unwrap();
    let problem = DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]);
    let prior = DecisionPrior::Draws(vec![0.2, 0.5, 0.8]);
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeGaussianMeanSignal::new(0.25).unwrap());
    let mut req = request(&BET, vec![candidate("mc", 4, provider, 0.0, "utility")], None);
    req.rank_config = DesignRankConfig {
        min_batches: 16,
        max_batches: 16,
        batch_size: 64,
        rank_uncertainty_threshold: 0.0,
    };
    req.mc_error_tolerance = 1.0;
    let report = evaluate_evsi(&problem, &prior, &req, &CancellationToken::new()).unwrap();
    let wire = seal(&SealInputs {
        problem: &problem,
        prior: &prior,
        request: &req,
        report: &report,
        source_digests: &digests(),
    })
    .unwrap();
    let row = &wire.candidates[0];
    assert_eq!(row.integration, "monte_carlo");
    assert_eq!(row.replicates, 16 * 64);
    assert!(row.stderr > 0.0 && row.converged);
    assert!(near(row.evpi, 1.0 / 12.0, 1e-12));
    let consumed = consume(&wire.to_bytes("mc").unwrap(), &open()).unwrap();
    assert_eq!(consumed.candidates[0].replay, ReplayKind::MonteCarloNotReplayed);
    assert!(!consumed.candidates[0].natively_replayed());
    assert_eq!(consumed.calibration, "not_measured");
    // Its error cannot be erased: a Monte Carlo value claiming zero error is refused.
    let mut edited = wire.clone();
    candidate_mut(&mut edited, "mc").stderr = 0.0;
    candidate_mut(&mut edited, "mc").replicates = 0;
    let error = consume_wire(&resealed(edited), &open()).unwrap_err();
    assert!(matches!(&error, DesignRankingArtifactError::ReplayMismatch { .. }), "{error:?}");
}

/// Relabel one candidate `exact_request_verified` and recompute its signal
/// identity, as a forger who can reseal would.
fn relabelled_verified(wire: &DesignRankingArtifactWire, id: &str) -> DesignRankingArtifactWire {
    use antecedent_design::signal::SignalReceipt;
    let mut edited = wire.clone();
    let candidate = candidate_mut(&mut edited, id);
    candidate.trust = "exact_request_verified".into();
    let provider = candidate.provider.clone().expect("an external candidate");
    let mut lineage = candidate.request.evidence_lineage.clone();
    lineage.sort();
    let receipt = SignalReceipt {
        request_fingerprint: candidate.request_fingerprint.clone(),
        candidate_id: candidate.request.candidate_id.clone(),
        prior_id: candidate.request.prior_id.clone(),
        sample_size: candidate.sample_size,
        rng_seed: candidate.request.rng_seed,
        family: candidate.family.clone(),
        update_mode: SignalUpdateMode::ExternalPosterior,
        trust: SignalTrustLabel::ExactRequestVerified,
        attestor: candidate.attestor.clone(),
        provider_identity: Some(ProviderObjectIdentity {
            provider_id: provider.provider_id,
            object_id: provider.object_id,
            version_id: provider.version_id,
            snapshot_id: provider.snapshot_id,
            request_id: provider.request_id,
        }),
        evidence_lineage: lineage,
        conditional_independence: candidate.request.conditional_independence.clone(),
        limits: SignalLimits {
            max_sample_size: candidate.request.max_sample_size,
            max_support: usize::try_from(candidate.request.max_support).unwrap(),
        },
        law_digest: candidate.law_digest.clone(),
    };
    candidate.signal_identity = receipt.identity();
    edited.reseal_ranking().unwrap();
    edited
}

#[test]
fn a_stored_verification_label_without_a_receipt_is_consumed_as_an_attestation() {
    let wire = seal_guess(frozen_candidates());
    let edited = relabelled_verified(&wire, "cand-1");

    // No receipt supplied: the label cannot be re-derived, so it is read as an attestation.
    let consumed = consume_wire(&edited, &open()).unwrap();
    let one = consumed.candidates.iter().find(|c| c.semantic_id == "cand-1").unwrap();
    assert_eq!(one.trust, SignalTrustLabel::ExternallyAttested);
    assert!(one.trust_limit.contains("no receipt"));
    assert!(!one.natively_replayed());

    // A consumer that holds the receipt for that candidate keeps the label.
    let receipts: std::collections::BTreeSet<String> = ["cand-1".to_owned()].into();
    let verified = antecedent_design::design_ranking_artifact::consume_wire_with_receipts(
        &edited,
        &open(),
        &receipts,
    )
    .unwrap();
    let one = verified.candidates.iter().find(|c| c.semantic_id == "cand-1").unwrap();
    assert_eq!(one.trust, SignalTrustLabel::ExactRequestVerified);
}

#[test]
fn a_newer_body_version_is_refused_as_a_version_before_any_field_is_read() {
    // A body whose version word is not this reader's and whose shape is
    // unrelated: the refusal names the version, not a field.
    #[derive(serde::Serialize)]
    struct Future {
        version: u32,
        unrelated: Vec<String>,
    }
    let body = antecedent_io_core::convert::to_cbor(&Future {
        version: 99,
        unrelated: vec!["a new layout".into()],
    })
    .unwrap();
    let bytes = antecedent_io_core::encode_container(
        &antecedent_io_core::ArtifactContainer {
            kind: antecedent_design::design_ranking_artifact::DESIGN_RANKING_ARTIFACT_KIND,
            note: "design_ranking",
            max_bytes: Some(8 * 1024 * 1024),
            artifact_id: "future",
            library_version: "0.0.0",
        },
        &[antecedent_io_core::OutSection {
            id: "design_ranking_body",
            content_type: antecedent_io_core::CONTENT_CBOR,
            bytes: &body,
        }],
    )
    .unwrap();
    let error = DesignRankingArtifactWire::from_bytes(&bytes).unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::UnsupportedVersion(99)), "{error:?}");
}

/// A provider whose second preparation would supply a different scientific law.
/// Publication must use the first preparation even when the process memo is warm.
#[derive(Default)]
struct ChangingProvider {
    calls: std::sync::atomic::AtomicUsize,
    law: std::sync::Mutex<Option<std::sync::Weak<dyn antecedent_design::DecisionSignal<f64>>>>,
}

impl SignalProvider for ChangingProvider {
    fn prepare(
        &self,
        request: &SignalRequest,
    ) -> Result<antecedent_design::signal::PreparedSignal, antecedent_design::signal::SignalError>
    {
        let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let prepared = NativeGaussianMeanSignal::new(if call == 0 { 12.0 } else { 99.0 })
            .unwrap()
            .prepare(request)?;
        let antecedent_design::signal::PreparedLaw::Likelihood(law) = &prepared.law else {
            unreachable!("native Gaussian provider returns a likelihood");
        };
        *self.law.lock().unwrap() = Some(Arc::downgrade(law));
        Ok(prepared)
    }
}

#[test]
fn contextual_evsi_owns_the_exact_law_through_seal_without_process_retention() {
    use antecedent_core::{CachePolicy, ExecutionContext};
    use antecedent_design::design_ranking_artifact::seal_with_context;
    use antecedent_design::evsi::evaluate_evsi_with_context;
    use std::sync::atomic::Ordering;

    let utility = AffineUtility::new(vec![0.0, 0.0], vec![0.0, 1.0]).unwrap();
    let problem = DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]);
    let prior = DecisionPrior::Normal { mean: 0.5, variance: 1.0 };
    let disabled = ExecutionContext::for_tests(999);
    let mut bounded = disabled.clone();
    bounded.cache_policy = CachePolicy::enabled(Some(1024));
    let mut finite = disabled.clone().with_memory_limit(Some(1 << 20));
    finite.cache_policy = CachePolicy::enabled(None);
    for (label, ctx) in [("disabled", disabled), ("bounded", bounded), ("finite", finite)] {
        let id = format!("context-law-{label}");
        let native: Arc<dyn SignalProvider> =
            Arc::new(NativeGaussianMeanSignal::new(12.0).unwrap());
        let mut req =
            request(&["stay", "treat"], vec![candidate(&id, 4, native, 0.0, "utility")], None);
        // Populate the identical receipt key under the legacy process-owned policy.
        let warm = evaluate_evsi(&problem, &prior, &req, &CancellationToken::new()).unwrap();
        let sources = digests();
        let baseline = seal(&SealInputs {
            problem: &problem,
            prior: &prior,
            request: &req,
            report: &warm,
            source_digests: &sources,
        })
        .unwrap();
        let provider = Arc::new(ChangingProvider::default());
        req.candidates[0].provider = provider.clone();
        let before = ctx.admission().available();
        let evaluated = evaluate_evsi_with_context(&problem, &prior, &req, &ctx).unwrap();
        assert_eq!(evaluated.report(), &warm, "{label}: receipts and values stay exact");
        let sealed = seal_with_context(
            &SealInputs {
                problem: &problem,
                prior: &prior,
                request: &req,
                report: evaluated.report(),
                source_digests: &sources,
            },
            &evaluated,
            &ctx,
        )
        .unwrap();
        assert_eq!(sealed, baseline, "{label}: the warm memo cannot replace the evaluated law");
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1, "publication never re-prepares");
        let weak = provider.law.lock().unwrap().clone().unwrap();
        assert!(weak.upgrade().is_some(), "the evaluation owns its law until publication");
        drop(evaluated);
        assert!(weak.upgrade().is_none(), "{label}: no process entry may retain this run's law");
        assert_eq!(ctx.admission().available(), before);
    }
}

#[test]
fn contextual_evsi_cancellation_refuses_before_provider_work_and_before_seal() {
    use antecedent_core::ExecutionContext;
    use antecedent_design::design_ranking_artifact::seal_with_context;
    use antecedent_design::evsi::{EvsiError, evaluate_evsi_with_context};
    use std::sync::atomic::Ordering;

    let problem = guess_problem();
    let prior = DecisionPrior::Normal { mean: 0.5, variance: 1.0 };
    let provider = Arc::new(ChangingProvider::default());
    let req = request(
        &GUESS,
        vec![candidate("context-cancel", 4, provider.clone(), 0.0, "utility")],
        None,
    );
    let ctx = ExecutionContext::for_tests(5);
    let evaluated = evaluate_evsi_with_context(&problem, &prior, &req, &ctx).unwrap();
    let sources = digests();
    let mut changed = evaluated.report().clone();
    changed.rng_seed ^= 1;
    let error = seal_with_context(
        &SealInputs {
            problem: &problem,
            prior: &prior,
            request: &req,
            report: &changed,
            source_digests: &sources,
        },
        &evaluated,
        &ctx,
    )
    .unwrap_err();
    assert!(matches!(error, DesignRankingArtifactError::InvalidWire("evaluation report differs")));
    ctx.cancellation.cancel();
    let error = evaluate_evsi_with_context(&problem, &prior, &req, &ctx).err().unwrap();
    assert!(matches!(error, EvsiError::Cancelled));
    assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
    let error = seal_with_context(
        &SealInputs {
            problem: &problem,
            prior: &prior,
            request: &req,
            report: evaluated.report(),
            source_digests: &sources,
        },
        &evaluated,
        &ctx,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        DesignRankingArtifactError::Design(antecedent_design::DesignError::Cancelled)
    ));
    assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn retained_decision_state_is_checked_against_every_signal_after_reseal() {
    let mut wire = seal_guess(frozen_candidates());
    let legacy_digest = wire.digest.clone();
    wire.decision.state_quantity = Some((&quantity("schema:state")).into());
    wire.reseal().unwrap();
    assert_ne!(wire.digest, legacy_digest);
    consume_wire(&wire, &open()).unwrap();
    wire.decision.state_quantity.as_mut().unwrap().population_id = "elsewhere".into();
    wire.reseal().unwrap();
    assert!(consume_wire(&wire, &open()).is_err());
    let sealed = seal_guess(frozen_candidates());
    let digests = ["b".to_owned(), "a".to_owned(), "c".to_owned()];
    identity_laws::multiset_laws(&digests, |items| {
        let mut body = sealed.clone();
        body.source_digests = items.to_vec();
        Some(body.canonical().source_digests)
    });
}

#[test]
fn read_limits_within_follow_the_context_memory_limit() {
    use antecedent_core::ExecutionContext;
    use antecedent_design::design_ranking_artifact::DesignRankingReadLimits;
    let ctx = ExecutionContext::for_tests(1).with_memory_limit(Some(1 << 30));
    let limits = DesignRankingReadLimits::within(&ctx);
    assert_eq!(limits.max_bytes, 1 << 30);
    assert!(limits.max_states >= DesignRankingReadLimits::default().max_states);
    // A container the untrusted-input default refuses is read under the larger budget: the
    // zero bytes are no container, so the refusal is a layout one, not a size one.
    let big = vec![0_u8; 9 * 1024 * 1024];
    let error =
        antecedent_design::design_ranking_artifact::DesignRankingArtifactWire::from_bytes_within(
            &big, &ctx,
        )
        .unwrap_err();
    assert!(!format!("{error:?}").contains("TooLarge"), "{error:?}");
}

/// A wire that lists two candidates under one semantic id has one digest in either listing
/// order. The old order by semantic id alone left the listing order in the digest.
#[test]
fn artifact_digest_does_not_depend_on_the_order_of_candidates_sharing_an_id() {
    let wire = seal_guess(frozen_candidates());
    let first = wire.candidates[0].clone();
    let mut second = first.clone();
    second.evsi += 0.5;
    let mut forward = wire.clone();
    forward.candidates = vec![first.clone(), second.clone()];
    let mut backward = wire.clone();
    backward.candidates = vec![second, first];
    assert_eq!(forward.compute_digest().unwrap(), backward.compute_digest().unwrap());
    assert_ne!(forward.compute_digest().unwrap(), wire.compute_digest().unwrap());
}

/// Candidates that share a rank and an id are written to the container in one order whatever
/// order they are listed in.
#[test]
fn container_bytes_do_not_depend_on_the_order_of_candidates_sharing_rank_and_id() {
    let wire = seal_guess(frozen_candidates());
    let first = wire.candidates[0].clone();
    let mut second = first.clone();
    second.evsi += 0.5;
    let mut forward = wire.clone();
    forward.candidates = vec![first.clone(), second.clone()];
    let mut backward = wire.clone();
    backward.candidates = vec![second, first];
    assert_eq!(forward.to_bytes("tie").unwrap(), backward.to_bytes("tie").unwrap());
}
