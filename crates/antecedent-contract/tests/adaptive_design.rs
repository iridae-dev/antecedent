//! The adaptive analysis contract and the procedure matrix: completeness,
//! consistency, canonical identity, paradigm authorization and the
//! observation accounting of interim analyses.
//!
//! Expected values are written down independently of the code under test: the
//! matrix counts come from the axis sizes and the delivered cells, the
//! mass accounting from the sizes of nested prefixes, and the refusal
//! vocabulary from the registry.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, AssignmentFamily, BoundarySidedness,
    CellStatus, DelayMechanism, InferenceParadigm, InterimAnalysis, MonitoringStrategy,
    OutcomeAvailability, OutcomeStructure, PolicyEpoch, ProcedureCell, SpendingKind,
    StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec, procedure_cells, procedure_status,
    supported_routes,
};
use antecedent_core::SemanticDigest;

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn cell(
    assignment: AssignmentFamily,
    outcome: OutcomeStructure,
    monitoring: MonitoringStrategy,
    stopping: StoppingRuleKind,
) -> ProcedureCell {
    ProcedureCell { assignment, outcome, monitoring, stopping }
}

fn thompson_cell() -> ProcedureCell {
    cell(
        AssignmentFamily::ThompsonBetaBernoulli,
        OutcomeStructure::SingleOutcome,
        MonitoringStrategy::FixedInterimLooks,
        StoppingRuleKind::Efficacy,
    )
}

fn rule_for(cell: ProcedureCell) -> StoppingRuleDeclaration {
    let spec = match cell.stopping {
        StoppingRuleKind::Efficacy if cell.monitoring == MonitoringStrategy::GroupSequential => {
            StoppingSpec::AlphaSpending {
                spending: SpendingKind::OBrienFlemingType,
                total_alpha: 0.05,
                sidedness: BoundarySidedness::TwoSidedSymmetric,
            }
        }
        StoppingRuleKind::Efficacy => StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
        StoppingRuleKind::DecisionTheoretic => {
            StoppingSpec::PosteriorExpectedLoss { loss_threshold: 0.05 }
        }
        StoppingRuleKind::Resource => StoppingSpec::ResourceCap { max_units: 8 },
        StoppingRuleKind::Futility => {
            StoppingSpec::PosteriorFutility { margin: 0.05, threshold: 0.1 }
        }
        _ => StoppingSpec::NoStopping,
    };
    StoppingRuleDeclaration { kind: cell.stopping, spec, ended_by_rule: false }
}

/// Eight units, two arms, looks after four and eight units.
fn declaration(cell: ProcedureCell) -> AdaptiveDesignDeclaration {
    let assigned_arm = vec![0, 1, 0, 1, 1, 0, 1, 0];
    let varying = cell.assignment != AssignmentFamily::FixedRandomization;
    let probabilities = assigned_arm
        .iter()
        .enumerate()
        .map(|(unit, _)| if varying && unit >= 4 { vec![0.3, 0.7] } else { vec![0.5, 0.5] })
        .collect();
    let final_only = cell.monitoring == MonitoringStrategy::FinalAnalysisOnly;
    let looks = if final_only {
        vec![InterimAnalysis { units_enrolled: 8, information_fraction: 1.0 }]
    } else {
        vec![
            InterimAnalysis { units_enrolled: 4, information_fraction: 0.5 },
            InterimAnalysis { units_enrolled: 8, information_fraction: 1.0 },
        ]
    };
    let available_at_look = (0..8).map(|unit| Some(u32::from(!(final_only || unit < 4)))).collect();
    let repeated = cell.outcome == OutcomeStructure::RepeatedMeasures;
    let outcomes = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
        .iter()
        .map(|&y| if repeated { vec![y, 1.0 - y] } else { vec![y] })
        .collect();
    AdaptiveDesignDeclaration {
        label: "trial".to_owned(),
        cell,
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![
            PolicyEpoch { first_unit: 0, policy_identity: digest(1) },
            PolicyEpoch { first_unit: 4, policy_identity: digest(2) },
        ]),
        assignment_probabilities: Some(probabilities),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look,
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(looks),
        stopping_rule: Some(rule_for(cell)),
        probability_floor: 0.05,
    }
}

fn thompson() -> AdaptiveDesignDeclaration {
    declaration(thompson_cell())
}

fn details(error: &antecedent_contract::adaptive_design::AdaptiveContractError) -> Vec<String> {
    error.refusals.iter().map(|r| r.detail.clone()).collect()
}

// -- the matrix ----------------------------------------------------------------------------

#[test]
fn the_executable_matrix_lists_every_cell_once_and_classifies_each() {
    let cells = procedure_cells();
    assert_eq!(cells.len(), 600, "every combination of the four axes");
    let mut ids: Vec<String> =
        cells.iter().map(antecedent_contract::adaptive_design::ProcedureCell::identifier).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), cells.len(), "no cell is listed twice");
    let (mut supported, mut incoherent, mut pairing, mut delivered) = (0, 0, 0, 0);
    for cell in &cells {
        match procedure_status(cell) {
            CellStatus::Supported { paradigms } => {
                assert!(!paradigms.is_empty(), "{}", cell.identifier());
                supported += 1;
            }
            CellStatus::Incoherent { .. } => incoherent += 1,
            CellStatus::PairingNotSupported { .. } => pairing += 1,
            CellStatus::NotDelivered { owner, .. } => {
                assert!(!owner.is_empty(), "{}", cell.identifier());
                delivered += 1;
            }
            _ => panic!("an unclassified cell"),
        }
    }
    assert_eq!((supported, incoherent, pairing, delivered), (12, 360, 20, 208));
}

#[test]
fn the_matrix_lists_every_combination_once_and_classifies_each() {
    let cells = procedure_cells();
    assert_eq!(cells.len(), 6 * 5 * 4 * 5);
    let identifiers: BTreeSet<String> = cells.iter().map(ProcedureCell::identifier).collect();
    assert_eq!(identifiers.len(), cells.len(), "no cell is listed twice");
    let mut supported = 0;
    let mut incoherent = 0;
    let mut pairing = 0;
    let mut carried = 0;
    for cell in &cells {
        match procedure_status(cell) {
            CellStatus::Supported { paradigms } => {
                assert!(!paradigms.is_empty());
                supported += 1;
            }
            CellStatus::Incoherent { reason } => {
                assert!(!reason.is_empty());
                incoherent += 1;
            }
            CellStatus::PairingNotSupported { reason } => {
                assert!(reason.contains("pairing"));
                pairing += 1;
            }
            CellStatus::NotDelivered { owner, reason } => {
                assert!(owner.starts_with("adaptive_inference/"));
                assert!(!reason.is_empty());
                carried += 1;
            }
            _ => panic!("an unclassified cell"),
        }
    }
    // Incoherent: stopping without looks (4 x 30), looks without a rule
    // (3 x 30 x ... see the axis sizes), alpha spending with a
    // decision-theoretic rule, and a choice outcome under any assignment but fixed
    // presentation (5 x 2 groups, each of the 12 combinations of monitoring and stopping
    // that is coherent). Counted from the axes, not from the code.
    let per_cell_group = 6 * 5; // assignment x outcome
    let stopping_without_looks = per_cell_group * 4; // final-only with one of 4 rules
    let looks_without_rule = per_cell_group * 3; // 3 monitoring strategies with no rule
    let spending_with_decision_theory = per_cell_group; // group sequential x decision theoretic
    assert_eq!(
        incoherent,
        stopping_without_looks
            + looks_without_rule
            + spending_with_decision_theory
            + 5 * 2 * (4 * 5 - 8)
    );
    assert_eq!((supported, pairing, carried), (12, 20, 208));
    assert_eq!(supported + incoherent + pairing + carried, cells.len());
}

#[test]
fn exactly_the_delivered_cells_are_supported_with_their_own_paradigms() {
    use AssignmentFamily as A;
    use InferenceParadigm as P;
    use MonitoringStrategy as M;
    use OutcomeStructure as O;
    use StoppingRuleKind as S;
    let expected = [
        (
            cell(A::ThompsonBetaBernoulli, O::SingleOutcome, M::FixedInterimLooks, S::Efficacy),
            vec![P::BayesianPosterior, P::AnytimeValidFrequentist],
        ),
        (
            cell(
                A::ThompsonBetaBernoulli,
                O::SingleOutcome,
                M::FixedInterimLooks,
                S::DecisionTheoretic,
            ),
            vec![P::BayesianPosterior, P::DecisionTheoreticStopping],
        ),
        (
            cell(
                A::ThompsonBetaBernoulli,
                O::RepeatedMeasures,
                M::FixedInterimLooks,
                S::DecisionTheoretic,
            ),
            vec![P::BayesianPosterior, P::DecisionTheoreticStopping, P::AnytimeValidFrequentist],
        ),
        (
            cell(A::EpsilonGreedy, O::SingleOutcome, M::FixedInterimLooks, S::Efficacy),
            vec![P::FrequentistAdaptiveWeighting, P::AnytimeValidFrequentist],
        ),
        (
            cell(A::EpsilonGreedy, O::RepeatedMeasures, M::FinalAnalysisOnly, S::NoStopping),
            vec![P::FrequentistAdaptiveWeighting],
        ),
        (
            cell(A::FixedRandomization, O::SingleOutcome, M::GroupSequential, S::Efficacy),
            vec![P::FrequentistGroupSequential],
        ),
        (
            cell(A::FixedRandomization, O::SingleOutcome, M::FinalAnalysisOnly, S::NoStopping),
            vec![P::FrequentistFixedSample],
        ),
        (
            cell(A::FixedRandomization, O::CategoricalChoice, M::FinalAnalysisOnly, S::NoStopping),
            vec![P::BayesianPosterior],
        ),
        (
            cell(A::FixedRandomization, O::CategoricalChoice, M::FixedInterimLooks, S::Efficacy),
            vec![P::BayesianPosterior],
        ),
        (
            cell(
                A::FixedRandomization,
                O::CategoricalChoice,
                M::FixedInterimLooks,
                S::DecisionTheoretic,
            ),
            vec![P::BayesianPosterior, P::DecisionTheoreticStopping],
        ),
        (
            cell(A::FixedRandomization, O::RepeatedChoice, M::FinalAnalysisOnly, S::NoStopping),
            vec![P::BayesianPosterior],
        ),
        (
            cell(
                A::FixedRandomization,
                O::RepeatedChoice,
                M::FixedInterimLooks,
                S::DecisionTheoretic,
            ),
            vec![P::BayesianPosterior, P::DecisionTheoreticStopping],
        ),
    ];
    let routes = supported_routes();
    assert_eq!(routes.len(), expected.len());
    for (cell, paradigms) in expected {
        let found = routes.iter().find(|(c, _)| *c == cell).expect("delivered cell is supported");
        assert_eq!(found.1, paradigms.as_slice(), "{}", cell.identifier());
    }
    // A guarantee for two components does not support their pairing: each of
    // these shares an assignment family or a monitoring strategy with a
    // supported cell and is not supported itself.
    for pairing in [
        cell(A::ThompsonBetaBernoulli, O::SingleOutcome, M::GroupSequential, S::Efficacy),
        cell(A::EpsilonGreedy, O::SingleOutcome, M::GroupSequential, S::Efficacy),
        cell(A::EpsilonGreedy, O::RepeatedMeasures, M::GroupSequential, S::Efficacy),
        cell(A::FixedRandomization, O::RepeatedMeasures, M::FixedInterimLooks, S::Efficacy),
        cell(A::FixedRandomization, O::RepeatedChoice, M::FixedInterimLooks, S::Efficacy),
    ] {
        assert!(
            matches!(procedure_status(&pairing), CellStatus::PairingNotSupported { .. }),
            "{}",
            pairing.identifier()
        );
    }
}

#[test]
fn every_cell_is_classified_from_the_analyzer_declarations_with_registered_text() {
    use antecedent_contract::adaptive_design::{
        ADAPTIVE_ANALYZERS, ProcedureComponent, ProcedureRefusal, procedure_refusal,
    };
    for cell in procedure_cells() {
        let handling: Vec<_> = ADAPTIVE_ANALYZERS.iter().filter(|a| a.handles(&cell)).collect();
        match procedure_refusal(&cell) {
            None => {
                assert!(!handling.is_empty(), "{}", cell.identifier());
                let CellStatus::Supported { paradigms } = procedure_status(&cell) else {
                    panic!("{} is handled but not supported", cell.identifier());
                };
                for paradigm in paradigms {
                    assert!(
                        handling.iter().any(|a| a.serves(&cell, *paradigm)),
                        "{} {}",
                        cell.identifier(),
                        paradigm.as_str()
                    );
                }
            }
            Some(refusal) => {
                assert_ne!(
                    refusal.text(),
                    refusal.detail(),
                    "{} has registered text",
                    refusal.detail()
                );
                assert!(antecedent_core::reason_details::codes_of(refusal.detail()).is_some());
                if let ProcedureRefusal::NotDelivered(component) = refusal {
                    assert!(!component.is_delivered());
                    assert!(refusal.owner().is_some_and(|o| o.starts_with("adaptive_inference/")));
                }
                if refusal == ProcedureRefusal::PairingNotSupported {
                    assert!(ProcedureComponent::of(&cell).iter().all(|c| c.is_delivered()));
                    assert!(handling.is_empty());
                }
            }
        }
    }
}

#[test]
fn a_choice_outcome_has_no_assignment_among_arms() {
    for assignment in
        AssignmentFamily::ALL.iter().copied().filter(|a| *a != AssignmentFamily::FixedRandomization)
    {
        let cell = cell(
            assignment,
            OutcomeStructure::CategoricalChoice,
            MonitoringStrategy::FinalAnalysisOnly,
            StoppingRuleKind::NoStopping,
        );
        assert!(matches!(procedure_status(&cell), CellStatus::Incoherent { .. }));
    }
    let mut d = declaration(cell(
        AssignmentFamily::FixedRandomization,
        OutcomeStructure::CategoricalChoice,
        MonitoringStrategy::FinalAnalysisOnly,
        StoppingRuleKind::NoStopping,
    ));
    d.stopping_rule.as_mut().unwrap().spec = StoppingSpec::NoStopping;
    let error =
        AdaptiveDesignContract::new(d).expect_err("an arm contract is not a choice contract");
    assert!(details(&error).iter().any(|d| {
        d == antecedent_core::reason_details::adaptive_inference::CHOICE_OUTCOME_NEEDS_CHOICE_CONTRACT
    }));
}

// -- the futility rule ----------------------------------------------------------------------

fn futility_declaration(margin: f64, threshold: f64) -> AdaptiveDesignDeclaration {
    let mut d = declaration(cell(
        AssignmentFamily::ThompsonBetaBernoulli,
        OutcomeStructure::SingleOutcome,
        MonitoringStrategy::FixedInterimLooks,
        StoppingRuleKind::Futility,
    ));
    d.stopping_rule.as_mut().unwrap().spec = StoppingSpec::PosteriorFutility { margin, threshold };
    d
}

#[test]
fn a_futility_rule_has_its_own_spec_with_parameters_in_range_and_part_of_the_identity() {
    let contract = AdaptiveDesignContract::new(futility_declaration(0.05, 0.1)).expect("complete");
    let other = AdaptiveDesignContract::new(futility_declaration(0.06, 0.1)).expect("complete");
    assert_ne!(contract.identity(), other.identity(), "the margin is part of the identity");
    let other = AdaptiveDesignContract::new(futility_declaration(0.05, 0.2)).expect("complete");
    assert_ne!(contract.identity(), other.identity(), "the threshold is part of the identity");
    for (margin, threshold) in [(1.0, 0.1), (-0.1, 0.1), (0.05, 0.0), (0.05, 0.5), (f64::NAN, 0.1)]
    {
        let error = AdaptiveDesignContract::new(futility_declaration(margin, threshold))
            .expect_err("out of range");
        assert_eq!(
            details(&error),
            [antecedent_core::reason_details::adaptive_inference::RULE_MISMATCH]
        );
    }
    for spec in [
        StoppingSpec::NoStopping,
        StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
        StoppingSpec::PosteriorExpectedLoss { loss_threshold: 0.05 },
        StoppingSpec::ResourceCap { max_units: 1 },
        StoppingSpec::AlphaSpending {
            spending: SpendingKind::PocockType,
            total_alpha: 0.05,
            sidedness: BoundarySidedness::OneSidedUpper,
        },
    ] {
        let mut d = futility_declaration(0.05, 0.1);
        d.stopping_rule.as_mut().unwrap().spec = spec;
        assert_eq!(
            details(&AdaptiveDesignContract::new(d).unwrap_err()),
            [antecedent_core::reason_details::adaptive_inference::RULE_MISMATCH]
        );
    }
    for (margin, threshold) in [(f64::INFINITY, 0.1), (0.05, f64::NAN), (0.05, f64::INFINITY)] {
        assert_eq!(
            details(
                &AdaptiveDesignContract::new(futility_declaration(margin, threshold)).unwrap_err()
            ),
            [antecedent_core::reason_details::adaptive_inference::RULE_MISMATCH]
        );
    }
    // Futility boundaries (error rates) stay carried forward with their owner.
    let refusal = contract.admit_paradigm(InferenceParadigm::BayesianPosterior).unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::adaptive_inference::CELL_NOT_DELIVERED
    );
}

// -- completeness ---------------------------------------------------------------------------

#[test]
fn a_complete_declaration_is_accepted() {
    let contract = AdaptiveDesignContract::new(thompson()).expect("complete");
    assert_eq!(contract.units(), 8);
    assert_eq!(contract.arms(), 2);
    assert_eq!(contract.looks(), 2);
    assert!(contract.is_adaptive());
}

#[test]
fn every_missing_element_is_its_own_typed_refusal() {
    type Strip = fn(&mut AdaptiveDesignDeclaration);
    let cases: [(&str, Strip); 6] = [
        (antecedent_core::reason_details::adaptive_inference::POLICY_HISTORY_MISSING, |d| {
            d.policy_history = None;
        }),
        (
            antecedent_core::reason_details::adaptive_inference::ASSIGNMENT_PROBABILITIES_MISSING,
            |d| {
                d.assignment_probabilities = None;
            },
        ),
        (antecedent_core::reason_details::adaptive_inference::EXPOSURE_HISTORY_MISSING, |d| {
            d.exposure = None;
        }),
        (antecedent_core::reason_details::adaptive_inference::OUTCOME_AVAILABILITY_MISSING, |d| {
            d.availability = None;
        }),
        (antecedent_core::reason_details::adaptive_inference::INTERIM_ANALYSES_MISSING, |d| {
            d.interim_analyses = None;
        }),
        (antecedent_core::reason_details::adaptive_inference::STOPPING_RULE_MISSING, |d| {
            d.stopping_rule = None;
        }),
    ];
    for (detail, strip) in &cases {
        let mut declaration = thompson();
        strip(&mut declaration);
        let error = AdaptiveDesignContract::new(declaration).expect_err("one element missing");
        assert_eq!(details(&error), vec![(*detail).to_owned()], "exactly one detail per element");
        assert_eq!(error.refusals[0].code, "adaptive_contract_incomplete");
        assert!(error.refusals[0].remedy.is_some_and(|r| r.starts_with("retain")));
    }
    let mut stripped = thompson();
    for (_, strip) in &cases {
        strip(&mut stripped);
    }
    let error = AdaptiveDesignContract::new(stripped).expect_err("everything missing");
    let all: BTreeSet<String> = details(&error).into_iter().collect();
    let wanted: BTreeSet<String> = cases.iter().map(|(d, _)| (*d).to_owned()).collect();
    assert_eq!(all, wanted, "one detail per missing element and nothing else");
}

#[test]
fn inconsistent_records_are_refused_with_distinct_details() {
    let mutate = |edit: fn(&mut AdaptiveDesignDeclaration)| {
        let mut declaration = thompson();
        edit(&mut declaration);
        details(&AdaptiveDesignContract::new(declaration).expect_err("inconsistent"))
    };
    assert_eq!(
        mutate(|d| d.assignment_probabilities.as_mut().unwrap()[0] = vec![0.5, 0.6]),
        [antecedent_core::reason_details::adaptive_inference::PROBABILITIES_INVALID]
    );
    assert_eq!(
        mutate(|d| d.assignment_probabilities.as_mut().unwrap()[0] = vec![0.0, 1.0]),
        [antecedent_core::reason_details::adaptive_inference::ASSIGNED_PROBABILITY_ZERO]
    );
    assert_eq!(
        mutate(|d| d.assigned_arm[2] = 7),
        [antecedent_core::reason_details::adaptive_inference::ARM_OUT_OF_RANGE]
    );
    assert_eq!(
        mutate(|d| d.interim_analyses.as_mut().unwrap()[1].units_enrolled = 7),
        [antecedent_core::reason_details::adaptive_inference::LOOKS_NOT_ORDERED]
    );
    assert_eq!(
        mutate(|d| d.interim_analyses.as_mut().unwrap()[0].information_fraction = 1.0),
        [antecedent_core::reason_details::adaptive_inference::LOOKS_NOT_ORDERED]
    );
    assert_eq!(
        mutate(|d| d.availability.as_mut().unwrap().available_at_look[5] = Some(0)),
        [antecedent_core::reason_details::adaptive_inference::SHAPE_MISMATCH],
        "an outcome cannot be available before its unit is enrolled"
    );
    assert_eq!(
        mutate(|d| d.availability.as_mut().unwrap().available_at_look[0] = None),
        [antecedent_core::reason_details::adaptive_inference::SHAPE_MISMATCH],
        "availability and observed outcomes must agree"
    );
    assert_eq!(
        mutate(|d| d.stopping_rule.as_mut().unwrap().kind = StoppingRuleKind::Resource),
        [antecedent_core::reason_details::adaptive_inference::RULE_MISMATCH]
    );
    assert_eq!(
        mutate(|d| d.outcomes[1] = vec![0.5]),
        [antecedent_core::reason_details::adaptive_inference::OUTCOME_INVALID],
        "Beta-Bernoulli is defined for {{0, 1}}"
    );
    assert_eq!(
        mutate(|d| d.policy_history.as_mut().unwrap()[0].first_unit = 1),
        [antecedent_core::reason_details::adaptive_inference::POLICY_HISTORY_INVALID]
    );
    assert_eq!(
        mutate(|d| d.probability_floor = 0.0),
        [antecedent_core::reason_details::adaptive_inference::PROBABILITY_FLOOR_INVALID]
    );
    // A fixed-randomization declaration whose probabilities vary is not one.
    let mut fixed = declaration(cell(
        AssignmentFamily::FixedRandomization,
        OutcomeStructure::SingleOutcome,
        MonitoringStrategy::FinalAnalysisOnly,
        StoppingRuleKind::NoStopping,
    ));
    fixed.assignment_probabilities.as_mut().unwrap()[3] = vec![0.4, 0.6];
    let error = AdaptiveDesignContract::new(fixed).expect_err("probabilities vary");
    assert_eq!(
        details(&error),
        [antecedent_core::reason_details::adaptive_inference::RULE_MISMATCH]
    );
    // The refusals use only registered codes.
    for refusal in &error.refusals {
        assert!(antecedent_core::reason_code::is_runtime_refusal(refusal.code));
    }
}

// -- identity -----------------------------------------------------------------------------------

#[test]
fn identity_is_deterministic_and_sensitive_to_every_element() {
    let base = AdaptiveDesignContract::new(thompson()).unwrap().identity();
    assert_eq!(AdaptiveDesignContract::new(thompson()).unwrap().identity(), base);
    let mutations: [fn(&mut AdaptiveDesignDeclaration); 9] = [
        |d| d.label = "other".to_owned(),
        |d| d.assigned_arm.swap(0, 1),
        |d| d.assignment_probabilities.as_mut().unwrap()[4] = vec![0.3 + 1e-12, 0.7 - 1e-12],
        |d| d.outcomes[3] = vec![0.0],
        |d| d.interim_analyses.as_mut().unwrap()[0].information_fraction = 0.25,
        |d| {
            d.stopping_rule.as_mut().unwrap().spec =
                StoppingSpec::PosteriorProbabilityBest { threshold: 0.975 };
        },
        |d| d.policy_history.as_mut().unwrap()[1].policy_identity = digest(9),
        |d| d.probability_floor = 0.01,
        |d| d.arm_labels.swap(0, 1),
    ];
    let mut seen = BTreeSet::from([base.to_hex()]);
    for (index, edit) in mutations.iter().enumerate() {
        let mut declaration = thompson();
        edit(&mut declaration);
        // Swapping assigned arms 0 and 1 changes exposure consistency only at
        // authorization, so every mutation still constructs.
        let identity = AdaptiveDesignContract::new(declaration)
            .unwrap_or_else(|e| panic!("mutation {index}: {e}"))
            .identity();
        assert!(seen.insert(identity.to_hex()), "mutation {index} did not change the identity");
    }
}

// -- authorization ----------------------------------------------------------------------

#[test]
fn fixed_sample_inference_of_adaptive_data_is_refused() {
    let contract = AdaptiveDesignContract::new(thompson()).unwrap();
    let refusal = contract.admit_paradigm(InferenceParadigm::FrequentistFixedSample).unwrap_err();
    assert_eq!(refusal.code, "adaptive_design_ignored");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::adaptive_inference::FIXED_SAMPLE_ON_ADAPTIVE_DATA
    );
    // Adaptive in any one axis suffices: a fixed assignment with interim looks.
    let looked_at = declaration(cell(
        AssignmentFamily::FixedRandomization,
        OutcomeStructure::SingleOutcome,
        MonitoringStrategy::GroupSequential,
        StoppingRuleKind::Efficacy,
    ));
    let contract = AdaptiveDesignContract::new(looked_at).unwrap();
    let refusal = contract.admit_paradigm(InferenceParadigm::FrequentistFixedSample).unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::adaptive_inference::FIXED_SAMPLE_ON_ADAPTIVE_DATA
    );
    // A design fixed in advance is the one case the paradigm is authorized.
    let fixed = declaration(cell(
        AssignmentFamily::FixedRandomization,
        OutcomeStructure::SingleOutcome,
        MonitoringStrategy::FinalAnalysisOnly,
        StoppingRuleKind::NoStopping,
    ));
    let contract = AdaptiveDesignContract::new(fixed).unwrap();
    assert!(!contract.is_adaptive());
    let granted = contract.admit_paradigm(InferenceParadigm::FrequentistFixedSample).unwrap();
    assert_eq!(granted.contract_identity, contract.identity());
}

#[test]
fn a_paradigm_never_transfers_to_a_cell_it_is_not_supported_for() {
    let contract = AdaptiveDesignContract::new(thompson()).unwrap();
    assert!(contract.admit_paradigm(InferenceParadigm::BayesianPosterior).is_ok());
    assert!(contract.admit_paradigm(InferenceParadigm::AnytimeValidFrequentist).is_ok());
    let refusal =
        contract.admit_paradigm(InferenceParadigm::FrequentistAdaptiveWeighting).unwrap_err();
    assert_eq!(refusal.code, "route_not_supported");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::adaptive_inference::PARADIGM_NOT_SUPPORTED_FOR_CELL
    );
    let refusal =
        contract.admit_paradigm(InferenceParadigm::FrequentistGroupSequential).unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::adaptive_inference::PARADIGM_NOT_SUPPORTED_FOR_CELL
    );
}

#[test]
fn incoherent_undelivered_and_unpaired_cells_are_refused_with_their_own_details() {
    use AssignmentFamily as A;
    use MonitoringStrategy as M;
    use OutcomeStructure as O;
    use StoppingRuleKind as S;
    let refused = |cell: ProcedureCell| {
        let contract = AdaptiveDesignContract::new(declaration(cell)).expect("constructs");
        contract.admit_paradigm(InferenceParadigm::BayesianPosterior).unwrap_err()
    };
    let carried =
        refused(cell(A::UpperConfidenceBound, O::SingleOutcome, M::FixedInterimLooks, S::Efficacy));
    assert_eq!(
        carried.detail,
        antecedent_core::reason_details::adaptive_inference::CELL_NOT_DELIVERED
    );
    assert_eq!(carried.offending.as_deref(), Some("adaptive_inference/upper_confidence_bound"));
    let paired =
        refused(cell(A::ThompsonBetaBernoulli, O::SingleOutcome, M::GroupSequential, S::Efficacy));
    assert_eq!(
        paired.detail,
        antecedent_core::reason_details::adaptive_inference::PAIRING_NOT_SUPPORTED
    );
    let closed = refused(cell(
        A::ThompsonBetaBernoulli,
        O::SingleOutcome,
        M::FinalAnalysisOnly,
        S::Efficacy,
    ));
    assert_eq!(closed.detail, antecedent_core::reason_details::adaptive_inference::CELL_INCOHERENT);
    for refusal in [&carried, &paired, &closed] {
        assert_eq!(refusal.code, "route_not_supported");
    }
}

#[test]
fn noncompliance_and_outcome_dependent_delay_are_refused_before_any_number() {
    let mut declaration = thompson();
    declaration.exposure.as_mut().unwrap()[2] = 1;
    let contract = AdaptiveDesignContract::new(declaration).unwrap();
    let refusal = contract.admit_paradigm(InferenceParadigm::BayesianPosterior).unwrap_err();
    assert_eq!(refusal.code, "adaptive_assumption_violated");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::adaptive_inference::EXPOSURE_DIFFERS_FROM_ASSIGNMENT
    );

    let mut declaration = thompson();
    declaration.availability.as_mut().unwrap().delay = DelayMechanism::OutcomeDependent;
    let contract = AdaptiveDesignContract::new(declaration).unwrap();
    let refusal = contract.admit_paradigm(InferenceParadigm::BayesianPosterior).unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::adaptive_inference::DELAY_NOT_IGNORABLE
    );

    let mut declaration = thompson();
    declaration.availability.as_mut().unwrap().delay = DelayMechanism::IgnorableAdministrative;
    let contract = AdaptiveDesignContract::new(declaration).unwrap();
    assert!(contract.admit_paradigm(InferenceParadigm::BayesianPosterior).is_ok());
}

// -- delayed outcomes and the evidence ledger ---------------------------------------------------------

#[test]
fn delayed_outcomes_enter_the_analysis_only_when_observed() {
    let mut declaration = thompson();
    // Units 1 and 3 report one look late; unit 7 never reports.
    let availability = declaration.availability.as_mut().unwrap();
    availability.available_at_look[1] = Some(1);
    availability.available_at_look[3] = Some(1);
    availability.available_at_look[7] = None;
    declaration.outcomes[7] = Vec::new();
    availability.delay = DelayMechanism::IgnorableAdministrative;
    let contract = AdaptiveDesignContract::new(declaration).unwrap();
    let first = contract.analysis_units(0).unwrap();
    let last = contract.analysis_units(1).unwrap();
    assert_eq!(first, vec![0, 2]);
    assert_eq!(last, vec![0, 1, 2, 3, 4, 5, 6]);
    // Nested: each look's data contain the previous look's.
    assert!(first.iter().all(|u| last.contains(u)));
    for look in [contract.looks(), usize::MAX] {
        let refusal = contract.analysis_units(look).unwrap_err();
        assert_eq!(refusal.code, "invalid_argument");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::adaptive_inference::LOOK_OUT_OF_RANGE
        );
        assert_eq!(refusal.offending.as_deref(), Some(format!("look {look}").as_str()));
    }
}

#[test]
fn interim_looks_count_each_observation_once() {
    let contract = AdaptiveDesignContract::new(thompson()).unwrap();
    let evidence = contract.interim_evidence().unwrap();
    // Looks analyse 4 and 8 units: 12 slots, 8 distinct, 4 counted twice.
    assert_eq!(evidence.mass.declared_slots, 12);
    assert_eq!(evidence.mass.distinct_observations, 8);
    assert_eq!(evidence.mass.repeated_slots, 4);
    assert!(evidence.mass.unknown_sources.is_empty());
    assert_eq!(evidence.look_sources.len(), 2);
    assert!(evidence.ledger.result(evidence.reuse).is_some());
}

#[test]
fn the_looks_are_never_pooled_as_independent_evidence() {
    let contract = AdaptiveDesignContract::new(thompson()).unwrap();
    let evidence = contract.interim_evidence().unwrap();
    let refusal = contract.refuse_independent_pooling_of_looks(&evidence).unwrap_err();
    assert_eq!(refusal.code, "evidence_double_counted");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::adaptive_inference::LOOKS_SHARE_OBSERVATIONS
    );
    // With only a final analysis there is no earlier look to double count.
    let single = declaration(cell(
        AssignmentFamily::FixedRandomization,
        OutcomeStructure::SingleOutcome,
        MonitoringStrategy::FinalAnalysisOnly,
        StoppingRuleKind::NoStopping,
    ));
    let single = AdaptiveDesignContract::new(single).unwrap();
    let evidence = single.interim_evidence().unwrap();
    assert_eq!(evidence.mass.repeated_slots, 0);
    assert!(single.refuse_independent_pooling_of_looks(&evidence).is_ok());
}

#[test]
fn delays_change_the_accounting_by_the_sizes_of_the_nested_looks() {
    let mut declaration = thompson();
    let availability = declaration.availability.as_mut().unwrap();
    availability.available_at_look[1] = Some(1);
    availability.available_at_look[3] = Some(1);
    availability.delay = DelayMechanism::IgnorableAdministrative;
    let contract = AdaptiveDesignContract::new(declaration).unwrap();
    let evidence = contract.interim_evidence().unwrap();
    // Look 0 analyses units {0, 2}; look 1 analyses all eight.
    assert_eq!(evidence.mass.declared_slots, 10);
    assert_eq!(evidence.mass.distinct_observations, 8);
    assert_eq!(evidence.mass.repeated_slots, 2);
}

#[test]
fn observation_identities_are_stable_per_contract_and_unit() {
    let a = AdaptiveDesignContract::new(thompson()).unwrap();
    let mut other = thompson();
    other.label = "another".to_owned();
    let b = AdaptiveDesignContract::new(other).unwrap();
    // Rebuilt from the same declaration, the identity is the same: it is a function of the
    // contract and the unit, not of the instance.
    let rebuilt = AdaptiveDesignContract::new(thompson()).unwrap();
    let id = a.observation_id(3).unwrap();
    assert_eq!(id, rebuilt.observation_id(3).unwrap());
    assert_ne!(id, a.observation_id(4).unwrap());
    assert_ne!(id, b.observation_id(3).unwrap());
    assert_eq!(
        id,
        antecedent_contract::evidence_ledger::ObservationId::from_key(
            &a.identity().to_hex(),
            &3_u32.to_le_bytes(),
        )
    );
    for unit in [a.units(), usize::MAX] {
        let refusal = a.observation_id(unit).unwrap_err();
        assert_eq!(refusal.code, antecedent_core::reason_code!("invalid_argument"));
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::adaptive_inference::UNIT_OUT_OF_RANGE
        );
    }
}
