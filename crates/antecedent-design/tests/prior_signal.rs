//! The checked adapter from `PriorCatalog` posterior sources to a future candidate
//! signal likelihood. All expected draws are enumerated by hand from the documented
//! rule: sources are processed in artifact-id order; each source's draws are mapped to
//! the target coordinate, tempered about their own mean by `1 / sqrt(strength)`, and
//! their location moved toward the pooled weighted mean (`weight`) by
//! `conflict_shrinkage`, keeping the within-source spread; `resolution` draws are allocated
//! by largest remainder and each source contributes stratified quantiles
//! `sorted[floor((2j + 1) * len / (2 * count))]`.

use antecedent_design::preposterior::DecisionPrior;
use antecedent_design::prior_signal::{
    CandidateSignalSource, NativeSignalFamily, PriorSignalRequest,
    PriorSourceInput, SourceToTarget, adapt_prior_to_signal,
};
use antecedent_design::signal::SignalProvider;
use antecedent_design::signal::{NativeBinomialSignal, SignalLimits, SignalRequest};
use antecedent_io_core::{
    DesignVariableRole, DesignVariableSummary, EstimandFingerprint, PriorCatalog, PriorSourceMeta,
    PriorSourceRef, TargetDesign,
};

fn meta(id: &str, outcome: &str) -> PriorSourceMeta {
    PriorSourceMeta::new(
        id,
        EstimandFingerprint::new("ate", "t", outcome),
        "NonparametricallyIdentified",
    )
    .with_design(vec![
        DesignVariableSummary::new("t", DesignVariableRole::Treatment),
        DesignVariableSummary::new("y", DesignVariableRole::Outcome),
    ])
}

fn catalog() -> PriorCatalog {
    PriorCatalog::from_sources(vec![
        PriorSourceRef::from_meta(meta("A", "y")),
        PriorSourceRef::from_meta(meta("B", "y")),
        // Estimand mismatch with no declared mapping: the catalog rejects it.
        PriorSourceRef::from_meta(meta("wrong", "other_y")),
    ])
}

fn target() -> TargetDesign {
    TargetDesign::new(EstimandFingerprint::new("ate", "t", "y"), ["t", "y"])
}

fn source(id: &str, draws: &[f64], weight: f64, observations: &[&str]) -> PriorSourceInput {
    PriorSourceInput {
        artifact_id: id.into(),
        source_population: "target".into(),
        draws: draws.to_vec(),
        weight,
        prior_strength: 1.0,
        conflict_shrinkage: 0.0,
        lineage: vec![format!("lineage:{id}")],
        observation_ids: observations.iter().map(|s| (*s).to_owned()).collect(),
        source_to_target: SourceToTarget::Identity,
    }
}

fn request(sources: Vec<PriorSourceInput>, resolution: usize) -> PriorSignalRequest {
    PriorSignalRequest {
        prior_id: "prior-1".into(),
        sources,
        signal: CandidateSignalSource::Native(NativeSignalFamily::Binomial),
        target_population: "target".into(),
        transport: None,
        candidate_observation_ids: vec!["future-1".into()],
        resolution,
    }
}

fn two_sources() -> Vec<PriorSourceInput> {
    vec![
        source("A", &[0.2, 0.4], 1.0, &["obs-a1", "obs-a2"]),
        source("B", &[0.6, 0.8], 1.0, &["obs-b1"]),
    ]
}

fn draws_of(prior: &DecisionPrior<f64>) -> Vec<f64> {
    match prior {
        DecisionPrior::Draws(d) => d.clone(),
        DecisionPrior::Normal { .. } => panic!("expected draws"),
    }
}

fn close_all(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
}

#[test]
fn equal_weight_sources_pool_into_the_enumerated_draws_and_a_signal() {
    let result = adapt_prior_to_signal(&catalog(), &target(), &request(two_sources(), 4)).unwrap();
    // quotas 2 and 2; A: sorted [0.2, 0.4] -> idx 0, 1; B: [0.6, 0.8] -> idx 0, 1.
    assert!(close_all(&draws_of(&result.prior), &[0.2, 0.4, 0.6, 0.8]));
    let d = &result.diagnostics;
    assert_eq!(d.source_ids, vec!["A".to_owned(), "B".to_owned()]);
    assert!(close_all(&d.effective_weights, &[0.5, 0.5]));
    assert_eq!(d.draws_allocated, vec![2, 2]);
    // pooled mean = 0.5 * mean(0.2, 0.4) + 0.5 * mean(0.6, 0.8) = 0.15 + 0.35.
    assert!((d.pooled_mean - 0.5).abs() < 1e-12);
    assert_eq!(d.lineage, vec!["lineage:A".to_owned(), "lineage:B".to_owned()]);
    assert_eq!(d.observations_checked, 3);
    assert!(d.overlapping_observations.is_empty());
    assert_eq!(result.prior_id, "prior-1");
    // The prior is paired with a real signal provider that answers an exact request.
    let signal_request = SignalRequest {
        candidate_id: "study".into(),
        prior_id: result.prior_id.clone(),
        state_quantity: antecedent_contract::ScientificQuantity {
            variable_id: "schema:p".into(),
            variable_name: "p".into(),
            role: antecedent_contract::QuantityRole::Outcome,
            units: "probability".into(),
            population_id: "target".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "state".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        },
        observation_quantity: antecedent_contract::ScientificQuantity {
            variable_id: "schema:k".into(),
            variable_name: "k".into(),
            role: antecedent_contract::QuantityRole::Outcome,
            units: "count".into(),
            population_id: "target".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "successes".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        },
        sample_size: 10,
        rng_seed: 1,
        evidence_lineage: d.lineage.clone(),
        conditional_independence: "iid_given_state".into(),
        limits: SignalLimits::default(),
    };
    assert!(result.provider.prepare(&signal_request).is_ok());
    assert!(NativeBinomialSignal.prepare(&signal_request).is_ok());
}

