//! Fuzz the decision, design, distribution and prior inputs: decision contracts and their
//! admissibility wrapper, decision draws, distribution and retained-artifact identities, finite
//! sequential models, adaptive and choice result requests, preference declarations, planner
//! candidates and prior composition options, all built from raw bytes.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::VariableId;
use antecedent_design::accepted_preferences::AcceptedPreferences;
use antecedent_design::choice_evsi;
use antecedent_design::decision_contract::{AdmissibilityRules, AdmissibleDecisionContract};
use antecedent_design::decision_reliability::DecisionDraws;
use antecedent_design::preference_model::{PreferenceExpr, PreferenceSet, ValueModel};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, FiniteSequentialModel,
};
use antecedent_design::study_planner::{self, StudyCost};
use antecedent_design::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, HardConstraint,
    StructuralPolicy, UtilityExpr,
};
use antecedent_io::adaptive_inference_result_artifact::AdaptiveResultSpec;
use antecedent_io::choice_inference_result_artifact::ChoiceResultSpec;
use antecedent_io_core::distribution_artifact::{DistributionArtifact, DistributionIdentity};
use antecedent_io_core::from_cbor;
use antecedent_io_core::retained_artifact::RetainedArtifactIdentity;
use antecedent_prob::external_prior::{ExternalPriorSource, ExternalPriorWeight};
use antecedent_prob::power_prior_alpha::{AlphaCriterion, AlphaSelectionOptions};
use antecedent_prob::prior::PriorSet;
use libfuzzer_sys::fuzz_target;

const MAX_ITEMS: usize = 8;

fn real(chunk: &[u8]) -> f64 {
    let mut raw = [0u8; 8];
    let len = chunk.len().min(raw.len());
    raw[..len].copy_from_slice(&chunk[..len]);
    f64::from_le_bytes(raw)
}

fn reals(data: &[u8], n: usize) -> Vec<f64> {
    data.chunks(8).take(n).map(real).collect()
}

fn pick<T: Copy>(options: &[T], byte: u8) -> T {
    options[usize::from(byte) % options.len()]
}

fn quantity(byte: u8, role: QuantityRole) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: format!("v{}", byte % 4),
        variable_name: format!("v{}", byte % 4),
        role,
        units: "unit".to_owned(),
        population_id: "population".to_owned(),
        regime_id: "observational".to_owned(),
        horizon: u32::from(byte % 3),
        functional_id: "mean".to_owned(),
        conditioning: Vec::new(),
        transform_id: "identity".to_owned(),
    }
}

fn decision_contract(data: &[u8]) -> DecisionContract {
    let n = data.len().min(MAX_ITEMS);
    let actions = data[..n]
        .iter()
        .enumerate()
        .map(|(i, &b)| DecisionAction {
            id: format!("a{}", usize::from(b) % 6),
            kind: pick::<ActionKind>(
                &[
                    ActionKind::Intervention,
                    ActionKind::Policy,
                    ActionKind::Regime,
                    ActionKind::Study,
                    ActionKind::External,
                ],
                b,
            ),
            inputs: vec![
                quantity(b, QuantityRole::Outcome),
                quantity(b >> 2, QuantityRole::Utility),
            ],
            utility: match b % 4 {
                0 => UtilityExpr::Input(i % 3),
                1 => UtilityExpr::sum(UtilityExpr::Input(0), UtilityExpr::Const(f64::from(b))),
                2 => UtilityExpr::difference(UtilityExpr::Input(1), UtilityExpr::Input(0)),
                _ => UtilityExpr::maximum(UtilityExpr::Const(0.0), UtilityExpr::Input(1)),
            },
        })
        .collect();
    let first = data.first().copied().unwrap_or(0);
    DecisionContract {
        actions,
        utility_units: "unit".to_owned(),
        criterion: match first % 4 {
            0 => DecisionCriterion::PosteriorExpectedUtility,
            1 => DecisionCriterion::PosteriorExpectedLoss,
            2 => DecisionCriterion::ThresholdProbability { threshold: f64::from(first) },
            _ => DecisionCriterion::Quantile { p: f64::from(first) / 255.0 },
        },
        constraints: vec![HardConstraint {
            id: "c0".to_owned(),
            expr: UtilityExpr::Input(0),
            bound: f64::from(first),
            min_probability: f64::from(first) / 255.0,
            units: "unit".to_owned(),
            applies_to: Vec::new(),
        }],
        target_population: "population".to_owned(),
        horizon: u32::from(first % 3),
        structural_policy: pick::<StructuralPolicy>(
            &[
                StructuralPolicy::RequireInvariantBestAction,
                StructuralPolicy::Maximin,
                StructuralPolicy::BayesOverStructures,
                StructuralPolicy::ReportOnly,
            ],
            first >> 2,
        ),
    }
}

fn sequential_model(data: &[u8]) -> FiniteSequentialModel {
    let numbers = reals(data, 12);
    let at = |i: usize| numbers.get(i).copied().unwrap_or(0.5);
    FiniteSequentialModel {
        label: "model".to_owned(),
        population: "population".to_owned(),
        regime: "regime".to_owned(),
        period: "period".to_owned(),
        state_variable: "state".to_owned(),
        states: vec!["low".to_owned(), "high".to_owned()],
        initial: vec![at(0), at(1)],
        horizon: usize::from(data.first().copied().unwrap_or(0) % 4),
        actions: vec![ActionSpec {
            label: "commit".to_owned(),
            role: ActionRole::Commit,
            utility_cost: at(2),
            resource_use: at(3),
            transition: vec![at(4), at(5), at(6), at(7)],
            channel: None,
            immediate_utility: vec![at(8), at(9)],
            delayed: None,
        }],
        terminal_utility: vec![at(10), at(11)],
        censoring: pick::<CensoringRule>(
            &[CensoringRule::Refuse, CensoringRule::Forfeit],
            data.len() as u8,
        ),
        resource_budget: None,
        stopping: Vec::new(),
        support: ActionSupport::everywhere(1),
    }
}

fn result_specs(data: &[u8]) {
    let numbers = reals(data, 4);
    let at = |i: usize| numbers.get(i).copied().unwrap_or(1.0);
    let look = u32::from(data.first().copied().unwrap_or(0));
    let adaptive =
        AdaptiveResultSpec::BayesianPosterior { look, prior_alpha: at(0), prior_beta: at(1) };
    let _ = AdaptiveResultSpec::paradigm(&adaptive);
    let _ = AdaptiveResultSpec::look(&adaptive);
    let choice = ChoiceResultSpec::Hierarchical {
        look,
        shapes: numbers.clone(),
        log_concentration_mean: at(2),
        log_concentration_sd: at(3),
    };
    let _ = ChoiceResultSpec::paradigm(&choice);
    let _ = ChoiceResultSpec::outcome(&choice);
    let stopping = ChoiceResultSpec::Stopping { look };
    let _ = ChoiceResultSpec::paradigm(&stopping);
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };

    // Decision contract and its admissibility wrapper.
    let contract = decision_contract(rest);
    let _ = DecisionContract::validate(&contract);
    let _ = DecisionContract::identity(&contract);
    let admissible = AdmissibleDecisionContract { contract, rules: AdmissibilityRules::default() };
    let _ = AdmissibleDecisionContract::validate(&admissible);
    let _ = AdmissibleDecisionContract::identity(&admissible);

    // Decision draws and distribution artifacts, as JSON, as CBOR and as identity-bound bytes.
    if let Ok(draws) = serde_json::from_slice::<DecisionDraws>(rest) {
        let _ = DecisionDraws::n_candidates(&draws);
    }
    if let Ok(draws) = from_cbor::<DecisionDraws>(rest) {
        let _ = DecisionDraws::n_draws(&draws);
    }
    let split = rest.len().min(usize::from(selector));
    let (identity_bytes, artifact_bytes) = rest.split_at(split);
    if let Ok(identity) = from_cbor::<DistributionIdentity>(identity_bytes) {
        let _ = DistributionArtifact::from_bytes(artifact_bytes, &identity);
    }
    let _ = RetainedArtifactIdentity::of_bytes(rest);
    let _ = RetainedArtifactIdentity::from_hex(&String::from_utf8_lossy(rest));

    // Sequential model.
    let model = sequential_model(rest);
    let _ = FiniteSequentialModel::validate(&model);
    invariants::checked_hex(&FiniteSequentialModel::identity_hex(&model));

    // Adaptive and choice result requests.
    result_specs(rest);

    // Preferences.
    let value_model = ValueModel {
        attributes: Vec::new(),
        preferences: PreferenceSet {
            parameters: Vec::new(),
            relations: Vec::new(),
            value_relations: Vec::new(),
        },
        value: PreferenceExpr::Const(real(rest)),
        utility_units: "unit".to_owned(),
    };
    let _ = AcceptedPreferences::declared(value_model);

    // Planner candidates.
    let id: Arc<str> = Arc::from(format!("s{}", selector % 8));
    let candidate = study_planner::StudyCandidate {
        id: Arc::clone(&id),
        population: Arc::from("population"),
        interventions: Arc::from(vec![VariableId::from_raw(u32::from(selector % 4))]),
        levels: None,
        measured: Arc::from(vec![VariableId::from_raw(u32::from(selector >> 4))]),
        recruitment: Arc::from("sample"),
        cost: StudyCost { units: u64::from(selector), sample_budget: u64::from(selector) },
        requires: Arc::from(Vec::<Arc<str>>::new()),
        conflicts: Arc::from(Vec::<Arc<str>>::new()),
        feasibility_constraints: Arc::from(Vec::<Arc<str>>::new()),
    };
    let _ = candidate.cost;
    let choice_candidate = choice_evsi::StudyCandidate {
        label: "extra".to_owned(),
        observations: u32::from(selector),
        cost: real(rest),
    };
    let _ = choice_candidate.observations;

    // Prior sources and alpha selection.
    let numbers = reals(rest, 6);
    let at = |i: usize| numbers.get(i).copied().unwrap_or(0.5);
    if let Ok(weight) = ExternalPriorWeight::new(at(0), (selector % 2 == 0).then(|| at(1))) {
        let source = ExternalPriorSource {
            id: Arc::from("source"),
            prior: PriorSet::new(),
            weight,
            ess: Some(at(2)),
        };
        let _ = source.ess;
    }
    let mut options = AlphaSelectionOptions::new(AlphaCriterion::CrossValidated {
        folds: usize::from(selector % 8),
    });
    options.grid = numbers.clone();
    options.level = at(3);
    options.discrepancy_bound = (selector % 3 == 0).then(|| at(4));
    options.seed = u64::from(selector);
    let _ = options.level;
});
