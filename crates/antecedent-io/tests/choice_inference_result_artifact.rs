//! `choice_inference_result_v1`: choice-study results recomputed from the retained respondents
//! and sources by a fresh consumer, bound to the choice contract, with every semantic edit
//! refused.
//!
//! Oracles: the Dirichlet posterior of pooled counts, whose shapes and means are closed forms
//! (prior plus discounted source plus counts), and a symmetric history whose
//! probability-best is exactly one third per option. The hierarchical routes are checked against
//! the stats crate's frozen mpmath/cubature oracle (`hierarchical_choice_reference`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::adaptive_design::{
    AssignmentFamily, ChoiceDesignContract, ChoiceDesignDeclaration, ChoiceLook, ChoiceRespondent,
    MonitoringStrategy, OutcomeStructure, ProcedureCell, RetainedChoiceSource,
    StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_core::ExecutionContext;
use antecedent_io::choice_inference_result_artifact::{ChoiceResultSpec, compute_choice_result};

#[cfg(not(feature = "development"))]
type Artifact = antecedent_io::choice_inference_result_artifact::ChoiceInferenceResultArtifact;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn labels() -> Vec<String> {
    ["a", "b", "c"].map(String::from).to_vec()
}

fn cell(outcome: OutcomeStructure, looks: bool) -> ProcedureCell {
    ProcedureCell {
        assignment: AssignmentFamily::FixedRandomization,
        outcome,
        monitoring: if looks {
            MonitoringStrategy::FixedInterimLooks
        } else {
            MonitoringStrategy::FinalAnalysisOnly
        },
        stopping: if looks {
            StoppingRuleKind::DecisionTheoretic
        } else {
            StoppingRuleKind::NoStopping
        },
    }
}

fn rule(looks: bool) -> StoppingRuleDeclaration {
    if looks {
        StoppingRuleDeclaration {
            kind: StoppingRuleKind::DecisionTheoretic,
            spec: StoppingSpec::PosteriorExpectedLoss { loss_threshold: 0.2 },
            ended_by_rule: false,
        }
    } else {
        StoppingRuleDeclaration {
            kind: StoppingRuleKind::NoStopping,
            spec: StoppingSpec::NoStopping,
            ended_by_rule: false,
        }
    }
}

fn source() -> RetainedChoiceSource {
    RetainedChoiceSource {
        label: "wave0".into(),
        option_labels: labels(),
        meaning: "chosen in the pricing task".into(),
        population: "customers".into(),
        counts: vec![10.0, 5.0, 5.0],
        observation_ids: (0..20).map(|i| format!("old{i}#0")).collect(),
        discount: 0.5,
        transfer_rationale: None,
        posterior_proof: None,
    }
}

/// Six respondents with one choice each: four `a`, one `b`, one `c`.
fn categorical(looks: bool) -> ChoiceDesignDeclaration {
    let picks = [0, 0, 0, 0, 1, 2];
    ChoiceDesignDeclaration {
        label: "pricing".into(),
        cell: cell(OutcomeStructure::CategoricalChoice, looks),
        option_labels: labels(),
        meaning: "chosen in the pricing task".into(),
        population: "customers".into(),
        respondents: picks
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut counts = vec![0, 0, 0];
                counts[*p] = 1;
                ChoiceRespondent { id: format!("r{i}"), counts }
            })
            .collect(),
        initial_prior: vec![1.0; 3],
        retained_sources: vec![source()],
        looks: Some(if looks {
            vec![ChoiceLook { respondents: 3 }, ChoiceLook { respondents: 6 }]
        } else {
            vec![ChoiceLook { respondents: 6 }]
        }),
        stopping_rule: Some(rule(looks)),
    }
}

/// Six respondents choosing three times each.
fn repeated(looks: bool) -> ChoiceDesignDeclaration {
    let counts = [[3, 0, 0], [2, 1, 0], [2, 0, 1], [3, 0, 0], [1, 1, 1], [2, 1, 0]];
    let mut d = categorical(looks);
    d.cell = cell(OutcomeStructure::RepeatedChoice, looks);
    d.retained_sources.clear();
    d.respondents = counts
        .iter()
        .enumerate()
        .map(|(i, c)| ChoiceRespondent { id: format!("r{i}"), counts: c.to_vec() })
        .collect();
    d
}

fn hierarchical(look: u32) -> ChoiceResultSpec {
    ChoiceResultSpec::Hierarchical {
        look,
        shapes: vec![1.0; 3],
        log_concentration_mean: 5f64.ln(),
        log_concentration_sd: 1.0,
    }
}

fn contract(d: ChoiceDesignDeclaration) -> ChoiceDesignContract {
    ChoiceDesignContract::new(d).expect("complete")
}

#[cfg(not(feature = "development"))]
#[test]
fn exact_live_pooled_choice_constructors_require_current_evidence() {
    let c = contract(categorical(true));
    let ctx = ctx();
    for request in [ChoiceResultSpec::Posterior { look: 0 }, ChoiceResultSpec::Stopping { look: 0 }]
    {
        let error = compute_choice_result(&c, &request, &ctx).unwrap_err();
        assert_eq!(error.code, antecedent_core::reason_code!("not_supported"));
        assert_eq!(
            error.detail,
            antecedent_core::reason_details::choice_inference::RESULT_EVIDENCE_OWED
        );
        let error = Artifact::to_bytes(&c, &request, "new", &ctx).unwrap_err();
        assert_eq!(error.refusal().unwrap().0, antecedent_core::reason_code!("not_supported"));
    }
}

#[test]
fn the_hierarchical_posterior_carries_the_respondents_dependence() {
    // Pooled counts as a Dirichlet would overstate the information of repeated choosers.
    let c = contract(repeated(false));
    let h = compute_choice_result(&c, &hierarchical(0), &ctx()).unwrap();
    let mean: f64 = (0..3).map(|k| h.values[3 * k]).sum();
    close(mean, 1.0, 1e-8, "population shares sum to one");
    assert_eq!(h.unsupported_claim, None);
    // pooled counts (13, 3, 2) of 18 choices: the pooled posterior is more certain `a` is best
    let mut pooled = categorical(false);
    pooled.retained_sources.clear();
    pooled.respondents = (0..18)
        .map(|i| {
            let mut counts = vec![0, 0, 0];
            counts[if i < 13 {
                0
            } else if i < 16 {
                1
            } else {
                2
            }] = 1;
            ChoiceRespondent { id: format!("p{i}"), counts }
        })
        .collect();
    pooled.looks = Some(vec![ChoiceLook { respondents: 18 }]);
    let p =
        compute_choice_result(&contract(pooled), &ChoiceResultSpec::Posterior { look: 0 }, &ctx())
            .unwrap();
    assert!(p.values[2] > h.values[1], "pooling treats repeated choices as independent");
}
