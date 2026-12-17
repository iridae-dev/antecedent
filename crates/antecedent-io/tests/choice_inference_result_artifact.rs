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

use antecedent_contract::adaptive_design::InferenceParadigm;
use antecedent_contract::adaptive_design::{
    AssignmentFamily, ChoiceDesignContract, ChoiceDesignDeclaration, ChoiceLook, ChoiceRespondent,
    MonitoringStrategy, OutcomeStructure, ProcedureCell, RetainedChoiceSource,
    StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_core::ExecutionContext;
use antecedent_io::choice_inference_result_artifact::{
    ChoiceInferenceResultArtifact, ChoiceInferenceResultArtifactError,
};
use antecedent_io::choice_inference_result_artifact::{ChoiceResultSpec, compute_choice_result};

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

type Error = ChoiceInferenceResultArtifactError;

/// A two-option repeated-choice study of four respondents: the smallest contract on which the
/// hierarchical quadrature is still a real computation, so a route's sealing and replay do not
/// pay for a production-size fit.
fn repeated_two_options(looks: bool) -> ChoiceDesignDeclaration {
    let mut d = repeated(looks);
    d.option_labels = vec!["a".into(), "b".into()];
    d.initial_prior = vec![1.0; 2];
    d.respondents = [[2, 0], [1, 1], [2, 0], [0, 2]]
        .iter()
        .enumerate()
        .map(|(i, c)| ChoiceRespondent { id: format!("r{i}"), counts: c.to_vec() })
        .collect();
    d.looks = Some(if looks {
        vec![ChoiceLook { respondents: 2 }, ChoiceLook { respondents: 4 }]
    } else {
        vec![ChoiceLook { respondents: 4 }]
    });
    d
}

#[test]
fn the_posterior_is_the_dirichlet_closed_form_on_the_qualified_prior() {
    let c = contract(categorical(false));
    let result = compute_choice_result(&c, &ChoiceResultSpec::Posterior { look: 0 }, &ctx())
        .expect("posterior");
    assert_eq!(result.paradigm, InferenceParadigm::BayesianPosterior);
    // prior 1 + 0.5 * (10, 5, 5) + counts (4, 1, 1)
    let alpha = [10.0, 4.5, 4.5];
    for k in 0..3 {
        close(result.values[4 * k], alpha[k], 1e-12, "alpha");
        close(result.values[4 * k + 1], alpha[k] / 19.0, 1e-12, "mean");
    }
    let pbest: f64 = (0..3).map(|k| result.values[4 * k + 2]).sum();
    close(pbest, 1.0, 1e-9, "probability best sums to one");
    close(result.values[12], 10.0, 1e-12, "borrowed observations");
    close(result.values[13], 0.0, 0.0, "no conflict");
    assert_eq!(result.unsupported_claim, None);
}

#[test]
fn a_symmetric_history_has_equal_probability_best() {
    let mut d = categorical(false);
    d.retained_sources.clear();
    d.respondents.truncate(3);
    d.respondents[0].counts = vec![1, 0, 0];
    d.respondents[1].counts = vec![0, 1, 0];
    d.respondents[2].counts = vec![0, 0, 1];
    d.looks = Some(vec![ChoiceLook { respondents: 3 }]);
    let result =
        compute_choice_result(&contract(d), &ChoiceResultSpec::Posterior { look: 0 }, &ctx())
            .unwrap();
    for k in 0..3 {
        close(result.values[4 * k + 2], 1.0 / 3.0, 1e-9, "probability best");
    }
}

#[test]
fn every_route_seals_and_a_fresh_consumer_replays_it() {
    let cases: Vec<(ChoiceDesignContract, ChoiceResultSpec)> = vec![
        (contract(categorical(false)), ChoiceResultSpec::Posterior { look: 0 }),
        (contract(categorical(true)), ChoiceResultSpec::Posterior { look: 1 }),
        (contract(categorical(true)), ChoiceResultSpec::Stopping { look: 0 }),
        (
            contract(repeated_two_options(false)),
            ChoiceResultSpec::Hierarchical {
                look: 0,
                shapes: vec![1.0; 2],
                log_concentration_mean: 5f64.ln(),
                log_concentration_sd: 1.0,
            },
        ),
        (
            contract(repeated_two_options(true)),
            ChoiceResultSpec::HierarchicalStopping {
                look: 1,
                shapes: vec![1.0; 2],
                log_concentration_mean: 5f64.ln(),
                log_concentration_sd: 1.0,
            },
        ),
    ];
    for (c, spec) in &cases {
        let bytes = Artifact::to_bytes(c, spec, "choice-1", &ctx()).expect("seal");
        let consumed = Artifact::from_bytes(&bytes, None, &ctx()).expect("replay");
        assert_eq!(consumed.spec(), spec);
        assert_eq!(consumed.contract().identity(), c.identity());
        let retained = Artifact::from_bytes(&bytes, Some(consumed.identity()), &ctx());
        assert!(retained.is_ok());
        assert!(matches!(
            Artifact::from_bytes(&bytes, Some("0".repeat(64).as_str()), &ctx()),
            Err(Error::IdentityMismatch { field: "retained_identity" })
        ));
    }
}

#[test]
fn a_stopping_decision_is_the_contracts_rule_on_the_posterior() {
    let c = contract(categorical(true));
    let at_three =
        compute_choice_result(&c, &ChoiceResultSpec::Stopping { look: 0 }, &ctx()).unwrap();
    let at_six =
        compute_choice_result(&c, &ChoiceResultSpec::Stopping { look: 1 }, &ctx()).unwrap();
    assert_eq!(at_three.values[0].abs().to_bits(), 0.0_f64.to_bits());
    assert_eq!(at_six.values[0].abs().to_bits(), 0.0_f64.to_bits());
    // the decision is the declared threshold applied to the posterior expected loss
    for r in [&at_three, &at_six] {
        assert_eq!(r.values[3].to_bits() == 1.0_f64.to_bits(), r.values[2] <= 0.2 + 1e-12);
    }
    assert_eq!(
        at_six.unsupported_claim,
        Some("choice_inference.no_stopping_reliability_procedure")
    );
}

#[test]
fn a_route_is_refused_for_the_wrong_outcome_or_an_unsupported_paradigm() {
    let by_outcome =
        compute_choice_result(&contract(categorical(false)), &hierarchical(0), &ctx()).unwrap_err();
    assert_eq!(
        by_outcome.detail,
        antecedent_core::reason_details::choice_inference::ROUTE_OUTCOME_MISMATCH
    );
    let by_cell = compute_choice_result(
        &contract(categorical(false)),
        &ChoiceResultSpec::Stopping { look: 0 },
        &ctx(),
    )
    .unwrap_err();
    assert_ne!(by_cell.detail, "");
    assert!(
        compute_choice_result(
            &contract(categorical(true)),
            &ChoiceResultSpec::Posterior { look: 9 },
            &ctx()
        )
        .is_err()
    );
}

fn sealed(
    c: &ChoiceDesignContract,
    spec: &ChoiceResultSpec,
) -> antecedent_io::choice_inference_result_artifact::ChoiceResultMeta {
    Artifact::seal(c, spec, &ctx()).unwrap().1
}

#[test]
fn resealed_semantic_edits_are_refused() {
    let c = contract(categorical(true));
    let base = sealed(&c, &ChoiceResultSpec::Stopping { look: 1 });
    assert!(Artifact::from_meta(&base, None, &ctx()).is_ok());

    // a stored value
    let mut m = base.clone();
    m.value_bits[1] = 0.5f64.to_bits();
    Artifact::reseal_identity(&mut m);
    assert!(matches!(Artifact::from_meta(&m, None, &ctx()), Err(Error::ResultMismatch(_))));

    // a respondent's choice: the contract identity moves
    let mut m = base.clone();
    m.declaration.respondents[0].counts = vec![0, 1, 0];
    Artifact::reseal_identity(&mut m);
    assert!(matches!(
        Artifact::from_meta(&m, None, &ctx()),
        Err(Error::IdentityMismatch { field: "contract_identity" })
    ));

    // the stopping rule
    let mut m = base.clone();
    m.declaration.stopping_rule.as_mut().unwrap().parameter_bits = Some(0.3f64.to_bits());
    Artifact::reseal_identity(&mut m);
    assert!(Artifact::from_meta(&m, None, &ctx()).is_err());

    // a retained source's discount
    let mut m = base.clone();
    m.declaration.sources[0].discount_bits = 1.0f64.to_bits();
    Artifact::reseal_identity(&mut m);
    assert!(matches!(
        Artifact::from_meta(&m, None, &ctx()),
        Err(Error::IdentityMismatch { field: "contract_identity" })
    ));

    // the claim and the calibration status
    let mut m = base.clone();
    m.calibration = "measured".into();
    Artifact::reseal_identity(&mut m);
    assert!(matches!(Artifact::from_meta(&m, None, &ctx()), Err(Error::UnsupportedSemantics(_))));

    // an unresealed edit
    let mut m = base;
    m.value_bits[0] = 7.0f64.to_bits();
    assert!(matches!(
        Artifact::from_meta(&m, None, &ctx()),
        Err(Error::ResultMismatch(_) | Error::IdentityMismatch { .. })
    ));
}

#[test]
fn a_source_on_the_respondents_rows_is_refused_at_consumption() {
    let c = contract(categorical(false));
    let base = sealed(&c, &ChoiceResultSpec::Posterior { look: 0 });
    let mut m = base;
    m.declaration.sources[0].observation_ids[0] = "r0#0".into();
    Artifact::reseal_identity(&mut m);
    match Artifact::from_meta(&m, None, &ctx()) {
        Err(Error::Refused { detail, .. }) => {
            assert_eq!(detail, "choice_inference.source_overlaps_respondents");
        }
        other => panic!("expected the ledger's refusal, got {other:?}"),
    }
}

#[test]
fn a_conflicting_source_is_reported_in_the_values_not_hidden() {
    let mut d = categorical(false);
    d.retained_sources[0].counts = vec![1.0, 1.0, 60.0];
    d.retained_sources[0].observation_ids = (0..62).map(|i| format!("old{i}#0")).collect();
    d.retained_sources[0].discount = 1.0;
    let mut other = source();
    other.label = "wave1".into();
    other.counts = vec![60.0, 1.0, 1.0];
    other.discount = 1.0;
    other.observation_ids = (0..62).map(|i| format!("older{i}#0")).collect();
    d.retained_sources.push(other);
    let result =
        compute_choice_result(&contract(d), &ChoiceResultSpec::Posterior { look: 0 }, &ctx())
            .unwrap();
    assert!(result.values[13] >= 1.0, "a conflicting source is counted");
    assert!(result.values[14] > std::f64::consts::LN_10);
}

fn uniform_final_only() -> ChoiceDesignDeclaration {
    let mut d = categorical(false);
    d.retained_sources.clear();
    d
}

#[test]
fn a_study_outside_the_measured_cells_reports_its_interval_as_not_measured() {
    let looked = Artifact::to_bytes(
        &contract(categorical(true)),
        &ChoiceResultSpec::Posterior { look: 1 },
        "choice-looked",
        &ctx(),
    )
    .unwrap();
    let with_source = Artifact::to_bytes(
        &contract(categorical(false)),
        &ChoiceResultSpec::Posterior { look: 0 },
        "choice-source",
        &ctx(),
    )
    .unwrap();
    for bytes in [looked, with_source] {
        let measured =
            Artifact::measure_interval_kernel(&bytes, &ctx()).expect("interval is reported");
        let scalar = &measured.report().scalars[0];
        assert!(scalar.lower < scalar.point && scalar.point < scalar.upper);
        assert_eq!(scalar.calibration.status, "not_measured", "{:?}", scalar.calibration);
    }
    // A stopping decision carries no interval at all.
    let stopping = Artifact::to_bytes(
        &contract(categorical(true)),
        &ChoiceResultSpec::Stopping { look: 1 },
        "choice-stop",
        &ctx(),
    )
    .unwrap();
    let text = format!("{:?}", Artifact::measure_interval_kernel(&stopping, &ctx()).unwrap_err());
    assert!(text.contains("no_interval_of_this_kind"), "{text}");
}

#[test]
fn retained_native_posterior_is_replayed_and_bound_to_its_original_rows() {
    use antecedent_io::choice_inference_result_artifact::{
        retained_choice_source_from_artifact, verify_retained_choice_sources,
    };
    let ctx = ExecutionContext::for_tests(19);
    let mut original = categorical(false);
    original.retained_sources.clear();
    for respondent in &mut original.respondents {
        respondent.id = format!("old-{}", respondent.id);
    }
    let contract = ChoiceDesignContract::new(original).unwrap();
    let bytes = ChoiceInferenceResultArtifact::to_bytes(
        &contract,
        &ChoiceResultSpec::Posterior { look: 0 },
        "source",
        &ctx,
    )
    .unwrap();
    let identity = ChoiceInferenceResultArtifact::decode_unchecked(&bytes).unwrap().identity;
    let retained =
        retained_choice_source_from_artifact(&bytes, &identity, "old", 0.5, &ctx).unwrap();
    assert_eq!(retained.counts, vec![4.0, 1.0, 1.0]);
    let mut target = categorical(false);
    target.retained_sources = vec![retained.clone()];
    let target = ChoiceDesignContract::new(target).unwrap();
    verify_retained_choice_sources(&target, &ctx).unwrap();
    let next = ChoiceInferenceResultArtifact::to_bytes(
        &target,
        &ChoiceResultSpec::Posterior { look: 0 },
        "next",
        &ctx,
    )
    .unwrap();
    ChoiceInferenceResultArtifact::from_bytes(&next, None, &ctx).unwrap();
    let mut altered = target.declaration().clone();
    altered.retained_sources[0].counts = vec![3.0, 2.0, 1.0];
    let altered = ChoiceDesignContract::new(altered).unwrap();
    assert!(verify_retained_choice_sources(&altered, &ctx).is_err());
    let mut wrong_prior = target.declaration().clone();
    wrong_prior.initial_prior[0] = 2.0;
    let wrong_prior = ChoiceDesignContract::new(wrong_prior).unwrap();
    assert!(verify_retained_choice_sources(&wrong_prior, &ctx).is_err());
    assert!(retained_choice_source_from_artifact(&bytes, "wrong", "old", 0.5, &ctx).is_err());
    let nested = retained_choice_source_from_artifact(
        &next,
        &ChoiceInferenceResultArtifact::decode_unchecked(&next).unwrap().identity,
        "nested",
        0.5,
        &ctx,
    )
    .unwrap();
    assert_eq!(nested.counts, vec![6.0, 1.5, 1.5]);
    assert_eq!(nested.observation_ids.len(), 12);
    let mut third = categorical(false);
    for respondent in &mut third.respondents {
        respondent.id = format!("new-{}", respondent.id);
    }
    third.retained_sources = vec![nested];
    let third = ChoiceDesignContract::new(third).unwrap();
    verify_retained_choice_sources(&third, &ctx).unwrap();
}

#[test]
fn a_single_retained_source_is_screened_against_the_current_look() {
    let mut d = categorical(false);
    d.respondents = (0..80)
        .map(|i| ChoiceRespondent { id: format!("now{i}"), counts: vec![1, 0, 0] })
        .collect();
    d.looks = Some(vec![ChoiceLook { respondents: 80 }]);
    d.retained_sources[0].counts = vec![0.0, 80.0, 0.0];
    d.retained_sources[0].observation_ids = (0..80).map(|i| format!("old{i}#0")).collect();
    d.retained_sources[0].discount = 1.0;
    let result =
        compute_choice_result(&contract(d), &ChoiceResultSpec::Posterior { look: 0 }, &ctx())
            .unwrap();
    assert_eq!(result.values[12].to_bits(), 80.0_f64.to_bits());
    assert_eq!(result.values[13].to_bits(), 1.0_f64.to_bits());
    assert!(result.values[14] > std::f64::consts::LN_10);
    assert_eq!(result.values[0].to_bits(), 81.0_f64.to_bits());
    assert_eq!(result.values[4].to_bits(), 81.0_f64.to_bits());
    let mut d = categorical(true);
    d.respondents = (0..80)
        .map(|i| ChoiceRespondent { id: format!("now{i}"), counts: vec![1, 0, 0] })
        .collect();
    d.looks = Some(vec![ChoiceLook { respondents: 40 }, ChoiceLook { respondents: 80 }]);
    d.retained_sources[0].counts = vec![0.0, 80.0, 0.0];
    d.retained_sources[0].observation_ids = (0..80).map(|i| format!("old{i}#0")).collect();
    d.retained_sources[0].discount = 1.0;
    let error =
        compute_choice_result(&contract(d), &ChoiceResultSpec::Stopping { look: 1 }, &ctx())
            .unwrap_err();
    assert_eq!(error.code, "choice_evidence_conflict");
}

#[test]
fn a_measured_interval_is_reported_with_ordered_bounds_at_its_level() {
    let bytes = Artifact::to_bytes(
        &contract(uniform_final_only()),
        &ChoiceResultSpec::Posterior { look: 0 },
        "choice-measured",
        &ctx(),
    )
    .unwrap();
    // Calibration annotates and never withholds: the interval is reported.
    let measured =
        Artifact::measure_interval_kernel(&bytes, &ctx()).expect("the interval is reported");
    let report = measured.report();
    assert_eq!(report.route, "choice_interval");
    assert!(!report.scalars.is_empty());
    for scalar in &report.scalars {
        assert!(scalar.lower < scalar.point && scalar.point < scalar.upper, "{}", scalar.name);
        assert!((scalar.level - 0.95).abs() < 1e-12, "{}", scalar.name);
    }
}

#[test]
fn the_live_hierarchical_interval_matches_independent_replay_byte_for_byte() {
    let contract = contract(repeated(false));
    let spec = hierarchical(0);
    let ctx = ctx();
    let live = Artifact::measure_live_interval(&contract, &spec, "choice-measured", &ctx)
        .expect("live hierarchical interval");
    let bytes =
        Artifact::to_bytes(&contract, &spec, "choice-measured", &ctx).expect("sealed result");
    let replayed =
        Artifact::measure_interval_kernel(&bytes, &ctx).expect("independent hierarchical replay");
    assert_eq!(live.export(), replayed.export());
}

#[test]
fn a_live_seal_and_a_stored_replay_agree_on_every_value_bit() {
    let contract = contract(repeated_two_options(false));
    let spec = ChoiceResultSpec::Hierarchical {
        look: 0,
        shapes: vec![1.0; 2],
        log_concentration_mean: 5f64.ln(),
        log_concentration_sd: 1.0,
    };
    let ctx = ctx();
    let computed = compute_choice_result(&contract, &spec, &ctx).expect("computed");
    let (live, meta) = Artifact::seal(&contract, &spec, &ctx).expect("live seal");
    let stored = Artifact::from_meta(&meta, None, &ctx).expect("stored replay");
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&live.result().values), bits(&computed.values));
    assert_eq!(bits(&live.result().values), bits(&stored.result().values));
    assert_eq!(live.identity(), stored.identity());
}

#[test]
fn admitted_choice_result_identities_bind_request_and_refuse_empty_unsupported_claim() {
    let c = contract(categorical(true));
    let mut cases = Vec::new();
    let mut checked_empty = false;
    for (kind, look, spec) in [
        (0u8, 0u32, ChoiceResultSpec::Posterior { look: 0 }),
        (0, 1, ChoiceResultSpec::Posterior { look: 1 }),
        (1, 0, ChoiceResultSpec::Stopping { look: 0 }),
        (1, 1, ChoiceResultSpec::Stopping { look: 1 }),
    ] {
        let meta = sealed(&c, &spec);
        let bytes = Artifact::to_bytes(&c, &spec, "choice-comparison", &ctx()).unwrap();
        let restored = Artifact::from_bytes(&bytes, None, &ctx()).unwrap();
        assert_eq!(restored.identity(), meta.identity);
        assert!(Artifact::from_meta(&meta, None, &ctx()).is_ok());
        if meta.unsupported_claim.is_none() {
            let mut empty = meta.clone();
            empty.unsupported_claim = Some(String::new());
            Artifact::reseal_identity(&mut empty);
            checked_empty = true;
            // Legacy identity framing maps absent and empty to the same bytes;
            // replay still refuses the distinct, unsupported declaration.
            assert_eq!(empty.identity, meta.identity);
            assert!(matches!(
                Artifact::from_meta(&empty, None, &ctx()),
                Err(Error::ResultMismatch("method or unsupported claim"))
            ));
        }
        cases.push(((kind, look), meta.identity));
    }
    assert!(checked_empty, "fixture needs a result without an unsupported claim");
    for (left_key, left) in &cases {
        for (right_key, right) in &cases {
            assert_eq!(left_key == right_key, left == right, "choice result request identity");
        }
    }
}
