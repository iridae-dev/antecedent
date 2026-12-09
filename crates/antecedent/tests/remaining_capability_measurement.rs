//! Known-truth assays for capability products that publish a point and had no source assay.
//!
//! Each test calls the product's public route on a law whose value is fixed by enumeration
//! or by the route's own definition, then records that comparison. Interval products whose
//! honest score is a repeated-sampling study are not stubbed here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::sync::Arc;

use antecedent::analysis::adaptive_inference::{
    AdaptiveDesignDeclaration, AdaptiveInferenceSession, AdaptiveRequest, AssignmentFamily,
    DelayMechanism, InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure,
    PolicyEpoch, ProcedureCell, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent::analysis::claim_decision_programs::{
    SuppliedClaimSet, compile_supplied_claim_decision,
};
use antecedent::analysis::effect_constancy::EffectConstancy;
use antecedent::analysis::{TemporalInitialState, TemporalWindow};
use antecedent::{CompiledExecution, InferenceMode, RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    AllocationMethod, CausalQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec,
    RoleHint, SemanticDigest, ShapleyConfig, SmallRoleSet, SupportStatus, SyntheticControlQuery,
    UnitChangeQuery, ValueType, VariableId,
};
use antecedent_data::column::{Float64Column, ValidityBitmap};
use antecedent_data::{OwnedColumn, OwnedColumnarStorage, TabularData};
use antecedent_design::decision_adapters::{AdaptedDecision, ClaimProbability, SuppliedClaim};
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, DeclaredExclusion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_robustness::{AtomSupport, RobustVerdict};
use antecedent_design::decision_structural::{AtomEvidence, StructuralVerdict};
use antecedent_estimate::temporal_dependent_interval::{
    SequenceHistory, TemporalUnitPanel, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    InitialStateLaw, InitialStatePopulation, InitialStateSpec,
};
use antecedent_estimate::temporal_refresh::ObservationPeriod;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io::effect_constancy_artifact::{
    DependenceWire, EffectConstancyRequestWire, EffectEstimandWire, FamilyWire, PartitionWire,
};
use antecedent_io::temporal_initial_state_artifact::TemporalPremisesWire;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-9, "{what}: {got} vs {want}");
}

/// Complementary error function at 1, from the alternating series for `erf`.
fn erfc_one() -> f64 {
    let mut term = 1.0;
    let mut sum = term;
    for n in 1..40 {
        term *= -1.0 / f64::from(u32::try_from(n).expect("series index"));
        sum += term / f64::from(u32::try_from(2 * n + 1).expect("series index"));
    }
    1.0 - (2.0 / PI.sqrt()) * sum
}

fn premises() -> TemporalPremisesWire {
    TemporalPremisesWire {
        initial_state_variable: "s0".into(),
        time_order: vec!["s0".into(), "a1".into(), "l".into(), "a2".into(), "y".into()],
        source_regime: "source".into(),
        target_regime: "target".into(),
        graph_id: "two-step".into(),
        proof_id: "two-step-proof".into(),
    }
}

fn window(period: ObservationPeriod) -> TemporalWindow {
    TemporalWindow {
        horizon: 2,
        lag_alignment: vec![("s0".into(), 0), ("a".into(), 1)],
        intervention_history: vec!["a1=0".into(), "a2=0".into()],
        selection_targets: BTreeSet::new(),
        period,
        graph_id: None,
        proof_id: None,
    }
}

/// Histories of sequence `(0, 0)`. `cells` is `(s0, l, y, count)`.
fn panel(snapshot: &str, time0: u64, cells: &[(u32, u32, f64, u64)]) -> TemporalUnitPanel {
    let mut histories = Vec::new();
    let mut time = time0;
    for &(s0, l, y, count) in cells {
        for _ in 0..count {
            histories.push(SequenceHistory::two_step(time, s0, 0, l, 0, y));
            time += 1;
        }
    }
    TemporalUnitPanel::new(snapshot, Some(vec![UnitHistories { unit_id: 7, histories }])).unwrap()
}

/// `R(s0) = sum_l P(l | s0, a1=0) E[y | s0, a1=0, l, a2=0]`, then the target mixture.
fn marginalized(cells: &[(u32, u32, f64, u64)], p_s1: f64) -> f64 {
    let response = |state: u32| {
        let rows: Vec<_> = cells.iter().filter(|cell| cell.0 == state).collect();
        let total: u64 = rows.iter().map(|cell| cell.3).sum();
        rows.iter().map(|cell| cell.3 as f64 / total as f64 * cell.2).sum::<f64>()
    };
    (1.0 - p_s1) * response(0) + p_s1 * response(1)
}

fn target_law(p_s1: f64) -> InitialStateSpec {
    InitialStateSpec::Law(
        InitialStateLaw::new(
            InitialStatePopulation::Target,
            "target-state",
            vec![(0, 1.0 - p_s1), (1, p_s1)],
        )
        .unwrap(),
    )
}

#[doc = "antecedent-measurement-group 2229 once"]
#[doc = "antecedent-measurement-assay capability:temporal.temporal_uncertain_initial_state uncertain_initial_state.1 cov.uncertain_initial_state.not_applicable.frequentist.none.l95.uncertain_initial_state_matches_the_enumerated_sum.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn uncertain_initial_state_matches_the_enumerated_sum() {
    // Three histories at (s0=0, l=0) pay 0.2 and one at l=1 pays 0.8, so
    // R(0) = 0.75 * 0.2 + 0.25 * 0.8 = 0.35. The two states of s0=1 pay 0 and 1,
    // so R(1) = 0.5. The target law puts mass 0.4 on s0=1.
    let cells = [(0, 0, 0.2, 3), (0, 1, 0.8, 1), (1, 0, 0.0, 1), (1, 1, 1.0, 1)];
    let p_s1 = 0.4;
    let want = marginalized(&cells, p_s1);
    let prepared = TemporalInitialState::prepare_in(
        premises(),
        [0, 0],
        target_law(p_s1),
        None,
        panel("period-1", 0, &cells),
        Some(&window(ObservationPeriod { start: 0, end: 10 })),
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let got = prepared.marginalized().value;
    close(got, want, "marginalized value");
    close(got, 0.41, "enumerated sum");
    score(
        "temporal.temporal_uncertain_initial_state",
        "uncertain_initial_state_matches_the_enumerated_sum",
        "uncertain_initial_state.1",
        "UncertainInitialState",
        &[got],
    );
}

#[doc = "antecedent-measurement-group 2230 once"]
#[doc = "antecedent-measurement-assay capability:temporal.temporal_uncertain_initial_state new_period_refresh.1 cov.new_period_refresh.not_applicable.frequentist.none.l95.new_period_refresh_reevaluates_the_replacement_panel.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn new_period_refresh_reevaluates_the_replacement_panel() {
    let old_cells = [(0, 0, 0.2, 3), (0, 1, 0.8, 1), (1, 0, 0.0, 1), (1, 1, 1.0, 1)];
    let new_cells = [(0, 0, 0.0, 1), (0, 1, 1.0, 1), (1, 0, 0.2, 1), (1, 1, 0.2, 1)];
    let p_s1 = 0.4;
    let old_truth = marginalized(&old_cells, p_s1);
    let new_truth = marginalized(&new_cells, p_s1);
    let prepared = TemporalInitialState::prepare_in(
        premises(),
        [0, 0],
        target_law(p_s1),
        None,
        panel("period-1", 0, &old_cells),
        Some(&window(ObservationPeriod { start: 0, end: 10 })),
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let refreshed = prepared
        .refresh(
            panel("period-2", 10, &new_cells),
            &window(ObservationPeriod { start: 10, end: 20 }),
            true,
        )
        .unwrap();
    let got = refreshed.marginalized().value;
    let previous = refreshed.previous_value().unwrap();
    close(previous, old_truth, "value before refresh");
    close(got, new_truth, "value after refresh");
    close(new_truth, 0.38, "replacement sum");
    assert!(refreshed.interval_invalidated());
    assert_ne!(got.to_bits(), previous.to_bits());
    score(
        "temporal.temporal_uncertain_initial_state",
        "new_period_refresh_reevaluates_the_replacement_panel",
        "new_period_refresh.1",
        "NewPeriodRefresh",
        &[got, previous],
    );
}

#[doc = "antecedent-measurement-group 2231 once"]
#[doc = "antecedent-measurement-assay capability:temporal.effect_constancy_test temporal_effect_constancy.1 cov.effect_constancy.not_applicable.frequentist.none.l95.effect_constancy_matches_cochrans_q.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn effect_constancy_matches_cochrans_q() {
    // Two independent estimates 0 and 2, each with standard error 1.
    // Weights are equal, the pooled effect is 1, and Cochran's Q is 2 on 1 df.
    // The chi-square tail equals erfc(1), and the one pair contrast has the same tail.
    let identity = EffectEstimandWire {
        estimand: "ate_difference".into(),
        units: "outcome".into(),
        regime: "do(a=1)-do(a=0)".into(),
        population: "target".into(),
    };
    let partition = |label: &str, effect: f64| PartitionWire {
        label: label.into(),
        coordinate: label.into(),
        support: "supported".into(),
        estimand: identity.clone(),
        effect,
        standard_error: 1.0,
    };
    let published = EffectConstancy::evaluate_in(
        &EffectConstancyRequestWire {
            partitions: vec![partition("early", 0.0), partition("late", 2.0)],
            dependence: DependenceWire { kind: "independent".into(), covariance: vec![] },
            family: FamilyWire { kind: "all_pairs".into(), reference: None },
            alpha: 0.05,
        },
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let result = published.result();
    let tail = erfc_one();
    close(result.test.statistic, 2.0, "cochran q");
    assert_eq!(result.test.degrees_of_freedom, 1);
    close(result.test.p_value, tail, "heterogeneity tail");
    close(result.pooled_effect.unwrap(), 1.0, "pooled effect");
    let contrast = &result.contrasts[0];
    close(contrast.difference, -2.0, "contrast");
    close(contrast.standard_error, 2.0_f64.sqrt(), "contrast se");
    close(contrast.p_value, tail, "contrast tail");
    close(contrast.p_holm, tail, "holm tail");
    assert!(!contrast.rejected);
    assert!(matches!(
        result.conclusion,
        antecedent_estimate::effect_constancy::ConstancyConclusion::NotRejected
    ));
    let got = [
        result.test.statistic,
        result.test.p_value,
        contrast.standard_error,
        contrast.p_value,
        f64::from(u8::from(contrast.rejected)),
    ];
    score(
        "temporal.effect_constancy_test",
        "effect_constancy_matches_cochrans_q",
        "temporal_effect_constancy.1",
        "EffectConstancy",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2232 once"]
#[doc = "antecedent-measurement-assay capability:temporal.synthetic_control_point quasi.synthetic_control.effect cov.synthetic_control.not_applicable.frequentist.none.l95.synthetic_control_matches_the_convex_combination.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn synthetic_control_matches_the_convex_combination() {
    // Pre-treatment, a = 0.5 b + 0.5 c, and d is outside that affine line, so the
    // zero-residual simplex weights are unique. The post-treatment gap is 5 - 2 = 3.
    let rows: &[(&str, i64, f64)] = &[
        ("a", 1, 0.0),
        ("a", 2, 2.0),
        ("a", 3, 5.0),
        ("b", 1, 0.0),
        ("b", 2, 0.0),
        ("b", 3, 0.0),
        ("c", 1, 0.0),
        ("c", 2, 4.0),
        ("c", 3, 4.0),
        ("d", 1, 2.0),
        ("d", 2, 2.0),
        ("d", 3, 2.0),
    ];
    let outcome: Vec<f64> = rows.iter().map(|row| row.2).collect();
    let units: Vec<_> = rows.iter().map(|row| Arc::<str>::from(row.0)).collect();
    let periods: Vec<_> = rows.iter().map(|row| row.1).collect();
    let query = SyntheticControlQuery::new(
        VariableId::from_raw(0),
        units,
        periods,
        Arc::<str>::from("a"),
        3,
    );
    let data = TabularData::from_f64_columns([("y", outcome.as_slice())]).unwrap();
    let study = Study::tabular(data).query(query).build().unwrap();
    let published = study.run(&ExecutionContext::for_tests(1)).unwrap();
    let fit = published.synthetic_control().expect("published synthetic control");
    close(fit.effect, 3.0, "post gap");
    close(fit.pre_treatment_rmse, 0.0, "pre rmse");
    let weights: Vec<f64> = fit.donor_weights.iter().map(|(_, weight)| *weight).collect();
    let want = [0.5, 0.5, 0.0];
    assert_eq!(
        fit.donor_weights.iter().map(|(unit, _)| unit.as_ref()).collect::<Vec<_>>(),
        ["b", "c", "d"]
    );
    for (got, want) in weights.iter().zip(want) {
        close(*got, want, "donor weight");
    }
    let mut scored = vec![fit.effect];
    scored.extend(weights);
    score(
        "temporal.synthetic_control_point",
        "synthetic_control_matches_the_convex_combination",
        "quasi.synthetic_control.effect",
        "SyntheticControl",
        &scored,
    );
}

fn outcome_quantity(variable: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// Two equally likely rows of a joint law that pays `a` and `b` with certainty.
fn exact_law(a: f64, b: f64) -> Box<DistributionArtifact> {
    let columns = [outcome_quantity("a", "do(a=1)"), outcome_quantity("b", "do(a=0)")];
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "structure".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration".into(),
            causal_contract_id: "checked".into(),
        },
    )
    .unwrap();
    Box::new(
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [2, 2],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            vec![a, b, a, b],
        )
        .unwrap(),
    )
}

fn atom(id: &str, a: f64, b: f64) -> SuppliedClaim {
    SuppliedClaim {
        id: id.into(),
        probability: ClaimProbability::Unspecified,
        evidence: AtomEvidence::Evaluated(exact_law(a, b)),
        support: AtomSupport::supported(),
    }
}

fn decide_scenarios(
    contract: AdmissibleDecisionContract,
    claims: Vec<SuppliedClaim>,
) -> AdaptedDecision {
    let ctx = ExecutionContext::for_tests(1);
    compile_supplied_claim_decision(contract, SuppliedClaimSet::FiniteScenarios(claims), &ctx)
        .unwrap()
        .execute(&ctx)
        .unwrap()
        .decision
}

fn decision_contract(policy: StructuralPolicy) -> DecisionContract {
    let action = |id: &str, variable: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![outcome_quantity(variable, regime)],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("A", "a", "do(a=1)"), action("B", "b", "do(a=0)")],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: policy,
    }
}

#[doc = "antecedent-measurement-group 2233 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_structural_policy structural_decision_policy.1 cov.structural_decision_policy.not_applicable.frequentist.none.l95.structural_policy_picks_the_maximin_action.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn structural_policy_picks_the_maximin_action() {
    // A pays 5 then 3, so its worst case is 3. B pays 4 then 6, so its worst case is 4.
    let contract = AdmissibleDecisionContract {
        contract: decision_contract(StructuralPolicy::Maximin),
        rules: AdmissibilityRules::default(),
    };
    let result =
        decide_scenarios(contract, vec![atom("s1", 5.0, 4.0), atom("s2", 3.0, 6.0)]).structural;
    assert_eq!(result.verdict, StructuralVerdict::WorstCaseChoice("B".into()));
    assert_eq!(result.actions[0].range, Some((3.0, 5.0)));
    assert_eq!(result.actions[1].range, Some((4.0, 6.0)));
    let worst: Vec<f64> =
        result.actions.iter().map(|action| action.range.expect("an evaluated range").0).collect();
    score(
        "propagation_chain.decision_structural_policy",
        "structural_policy_picks_the_maximin_action",
        "structural_decision_policy.1",
        "StructuralDecisionPolicy",
        &worst,
    );
}

#[doc = "antecedent-measurement-group 2234 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_robust_verdicts admissibility_and_support_requirements.1 cov.admissibility_rules.not_applicable.frequentist.none.l95.admissibility_removes_the_declared_action.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn admissibility_removes_the_declared_action() {
    // A is better in both structures (5 and 6 against 3 and 2) but is declared out.
    // The rule removes it and leaves its payoff range unpenalized; B is selected.
    let contract = AdmissibleDecisionContract {
        contract: decision_contract(StructuralPolicy::RequireInvariantBestAction),
        rules: AdmissibilityRules {
            declared_exclusions: vec![DeclaredExclusion {
                action_id: "A".into(),
                reason: "legal".into(),
            }],
            ..AdmissibilityRules::default()
        },
    };
    let robust =
        decide_scenarios(contract, vec![atom("s1", 5.0, 3.0), atom("s2", 6.0, 2.0)]).robust;
    assert_eq!(robust.verdict, RobustVerdict::StructurallyRobust("B".into()));
    assert_eq!(robust.actions[0].declared_exclusion.as_deref(), Some("legal"));
    assert_eq!(robust.actions[0].range, Some((5.0, 6.0)));
    assert_eq!(robust.actions[1].range, Some((2.0, 3.0)));
    let ranges: Vec<f64> = robust
        .actions
        .iter()
        .flat_map(|action| {
            let (low, high) = action.range.expect("an evaluated range");
            [low, high]
        })
        .collect();
    score(
        "propagation_chain.decision_robust_verdicts",
        "admissibility_removes_the_declared_action",
        "admissibility_and_support_requirements.1",
        "AdmissibilityRules",
        &ranges,
    );
}

#[doc = "antecedent-measurement-group 2235 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_robust_verdicts robust_verdicts_and_result_artifact.1 cov.robust_verdict.not_applicable.frequentist.none.l95.robust_verdict_keeps_the_invariant_action.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn robust_verdict_keeps_the_invariant_action() {
    // A leads both supported structures. The envelope is A in {5, 6} and B in {2, 3}.
    let contract = AdmissibleDecisionContract {
        contract: decision_contract(StructuralPolicy::RequireInvariantBestAction),
        rules: AdmissibilityRules {
            default_weakest_support: Some(SupportStatus::Supported),
            ..AdmissibilityRules::default()
        },
    };
    let robust =
        decide_scenarios(contract, vec![atom("s1", 5.0, 3.0), atom("s2", 6.0, 2.0)]).robust;
    assert_eq!(robust.verdict, RobustVerdict::StructurallyRobust("A".into()));
    assert!(robust.shortfalls.is_empty());
    assert_eq!(robust.actions[0].range, Some((5.0, 6.0)));
    assert_eq!(robust.actions[1].range, Some((2.0, 3.0)));
    let ranges: Vec<f64> = robust
        .actions
        .iter()
        .flat_map(|action| {
            let (low, high) = action.range.expect("an evaluated range");
            [low, high]
        })
        .collect();
    score(
        "propagation_chain.decision_robust_verdicts",
        "robust_verdict_keeps_the_invariant_action",
        "robust_verdicts_and_result_artifact.1",
        "RobustVerdict",
        &ranges,
    );
}

#[doc = "antecedent-measurement-group 2236 once"]
#[doc = "antecedent-measurement-assay capability:structural.unit_change_attribution attribution.unit_change.contributions cov.unit_change.not_applicable.frequentist.none.l95.unit_change_matches_the_linear_deviation.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn unit_change_matches_the_linear_deviation() {
    // Y = 2X with one parent. The single-player Shapley value is the outcome's
    // deviation from the parent-mean reference: 2 (x - mean x).
    let x = [0.0, 1.0, 2.0, 3.0, 4.0];
    let mean = 2.0;
    let y: Vec<f64> = x.iter().map(|value| 2.0 * value).collect();
    let want: Vec<f64> = x.iter().map(|value| 2.0 * (value - mean)).collect();
    let n = x.len();
    let mut builder = CausalSchemaBuilder::new();
    builder
        .add_variable(
            "x",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    builder
        .add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    let schema = builder.build().unwrap();
    let validity = ValidityBitmap::all_valid(n);
    let columns = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(x.as_slice()), validity.clone())
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::<[f64]>::from(y), validity).unwrap(),
        ),
    ];
    let data =
        TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap());
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = UnitChangeQuery::new(VariableId::from_raw(1), 20)
        .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
    let study = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::UnitChange(query))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let execution = CompiledExecution::run(&study, &ExecutionContext::for_tests(1)).unwrap();
    let result = execution.result().payload().unit_change().expect("published unit change");
    assert_eq!(result.contributions.len(), want.len());
    for (got, want) in result.contributions.iter().zip(&want) {
        close(*got, *want, "shapley contribution");
    }
    close(result.mean_contributions[0], 0.0, "mean contribution");
    score(
        "structural.unit_change_attribution",
        "unit_change_matches_the_linear_deviation",
        "attribution.unit_change.contributions",
        "UnitChange",
        &result.contributions,
    );
}

#[doc = "antecedent-measurement-group 2237 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_live_repeated_measures_weighting adaptive_inference.repeated_measures_weighting.point.1 cov.repeated_measures_weighting.not_applicable.frequentist.none.l95.repeated_measures_weighting_matches_the_augmented_scores.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn repeated_measures_weighting_matches_the_augmented_scores() {
    // Two subjects. The first has measurements (1, 1) on arm 0; the second has
    // (0, 0, 0) on arm 1. Assignment probability is 1/2 and the prior is one
    // pseudo-observation at 0. The running augmented scores of contrast arm1-arm0
    // are -2 and -0.5, and the measurement counts 2 and 3 are the uniform weights.
    // The estimate is (2 * -2 + 3 * -0.5) / 5 = -1.1 and the plug-in variance is
    // ((2 * -0.9)^2 + (3 * 0.6)^2) / 5^2 = 6.48 / 25 = 0.2592.
    let arms = vec![0, 1];
    let session = AdaptiveInferenceSession::prepare(AdaptiveDesignDeclaration {
        label: "two_weighted_subjects".into(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::EpsilonGreedy,
            outcome: OutcomeStructure::RepeatedMeasures,
            monitoring: MonitoringStrategy::FinalAnalysisOnly,
            stopping: StoppingRuleKind::NoStopping,
        },
        arm_labels: vec!["control".into(), "treatment".into()],
        assigned_arm: arms.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([1; 32]),
        }]),
        assignment_probabilities: Some(vec![vec![0.5, 0.5]; 2]),
        exposure: Some(arms),
        availability: Some(OutcomeAvailability {
            available_at_look: vec![Some(0), Some(0)],
            delay: DelayMechanism::Immediate,
        }),
        outcomes: vec![vec![1.0, 1.0], vec![0.0, 0.0, 0.0]],
        interim_analyses: Some(vec![InterimAnalysis {
            units_enrolled: 2,
            information_fraction: 1.0,
        }]),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::NoStopping,
            spec: StoppingSpec::NoStopping,
            ended_by_rule: false,
        }),
        probability_floor: 0.05,
    })
    .unwrap();
    let published = session
        .analyse(
            &AdaptiveRequest::AdaptiveWeighting {
                look: 0,
                plus_arm: 1,
                minus_arm: Some(0),
                scheme: "uniform".into(),
                prior_mean: 0.0,
                prior_strength: 1.0,
                size_weighted: true,
            },
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
    let values = &published.result.values;
    let contrasts = [-2.0, -0.5];
    let weights = [2.0, 3.0];
    let weight_sum = 5.0;
    let want_estimate =
        weights.iter().zip(contrasts).map(|(weight, value)| weight * value).sum::<f64>()
            / weight_sum;
    let want_variance = weights
        .iter()
        .zip(contrasts)
        .map(|(weight, value)| (weight * (value - want_estimate)).powi(2))
        .sum::<f64>()
        / (weight_sum * weight_sum);
    close(values[0], want_estimate, "weighted contrast");
    close(values[1], want_variance, "plug-in variance");
    close(want_estimate, -1.1, "hand contrast");
    close(want_variance, 0.2592, "hand variance");
    score(
        "propagation_chain.adaptive_live_repeated_measures_weighting",
        "repeated_measures_weighting_matches_the_augmented_scores",
        "adaptive_inference.repeated_measures_weighting.point.1",
        "RepeatedMeasuresWeighting",
        &values[..2],
    );
}
