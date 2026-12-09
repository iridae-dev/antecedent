//! The compiled decisions over supplied scenarios, supplied claims and a preference set,
//! against hand values.
//!
//! * Joint scenarios: two equally likely paired states of `(a, b)`. Under equal states `E[ab]`
//!   is `1/2` and under opposite states `0`, the safe action pays `0.3`, so maximin picks the
//!   pair on equal states and the safe action on opposite states, and on both states the pair
//!   ranges over `(0, 1/2)` and maximin picks the safe action; nothing is best in every state.
//! * Supplied claims: A pays 5 and 6 and B pays 3 and 2 under two structures, so A leads in both
//!   and keeps the spread `(5, 6)`, never averaged; with A paying 2 and -1 and B paying 0 and 1
//!   the worst cases are -1 and 0, so maximin picks B.
//! * Preference set: `v_A = 10 - 4w`, `v_B = 5.5 - w` for `w` in `[0, 1]` have the ranges
//!   `[6, 10]` and `[4.5, 5.5]`; under a second structure scaling every benefit by 0.9 they are
//!   `[5, 9]` and `[3.95, 4.95]`, and A leads by at least `1.05` in both.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
mod common;

use antecedent::analysis::claim_decision_programs::{
    SuppliedClaimSet, compile_supplied_claim_decision,
};
use antecedent::analysis::tradeoff_decision_programs::compile_tradeoff_structural_decision;
use antecedent_core::ExecutionContext;
use antecedent_design::decision_adapters::ClaimProbability;
use antecedent_design::decision_contract::{DecisionCriterion, StructuralPolicy};
use antecedent_design::decision_robustness::RobustVerdict;
use antecedent_design::decision_structural::StructuralVerdict;
use antecedent_design::preference_certified::{
    CertifiedAtomStatus, CertifiedVerdict, StructuralCertifiedVerdict,
};
use antecedent_design::preference_contract::PreferencePolicy;
use antecedent_design::preference_decision::{
    PreferenceAtomStatus, PreferenceVerdict, StructuralPreferenceVerdict,
};
use antecedent_design::preference_evaluation::{PreferenceRoute, StructuralPreferenceEvaluation};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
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

mod scenario {
    #![allow(
        unused_imports,
        reason = "the fixture keeps the imports of the suite it was lifted from"
    )]
    use antecedent::{
        BoundDecisionContract, JointScenarioCarrier, PreparedStudy, RefuteSuite, Study,
    };
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_core::{AverageEffectQuery, ExecutionContext, SearchStop, VariableId};
    use antecedent_data::TabularData;
    use antecedent_design::decision_adapters::{
        ClaimProbability, SuppliedClaim, adapt_finite_scenarios,
    };
    use antecedent_design::decision_contract::{
        ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction,
        DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
    };
    use antecedent_design::decision_robustness::AtomSupport;
    use antecedent_design::decision_structural::AtomEvidence;
    use antecedent_estimate::LinearAdjustmentAte;
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_io::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_io::quantity_wire::DistributionMeaningWire;

    pub fn prepared(ctx: &ExecutionContext) -> PreparedStudy {
        let t = [0., 1., 0., 1., 0., 1., 0., 1.];
        let z = [0., 0., 1., 1., 0., 0., 1., 1.];
        let y = [0., 2., 1., 3., 1., 3., 2., 4.];
        let data = TabularData::from_f64_columns(vec![
            ("t", t.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ])
        .unwrap();
        let mut graph = Dag::with_variables(3);
        for (a, b) in [(2, 0), (2, 1), (0, 1)] {
            graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        Study::tabular(data)
            .graph(graph)
            .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
            .estimator(LinearAdjustmentAte::new().with_bootstrap_replicates(0))
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
            .prepare(ctx)
            .unwrap()
    }
    pub fn q(name: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: name.into(),
            variable_name: name.into(),
            role: QuantityRole::Outcome,
            units: "units".into(),
            population_id: "target".into(),
            regime_id: "do(joint)".into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }
    pub fn law(positive: bool, alignment: DrawAlignment) -> Box<DistributionArtifact> {
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::InterventionalPredictive,
            &[q("a"), q("b")],
            alignment,
            DistributionProvenance {
                source_id: "declared".into(),
                provider_id: "enumeration".into(),
                rng_id: "none".into(),
                snapshot_id: "fixture".into(),
                causal_contract_id: "conditional".into(),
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
                if positive { vec![0., 0., 1., 1.] } else { vec![0., 1., 1., 0.] },
            )
            .unwrap(),
        )
    }
    pub fn contract(policy: StructuralPolicy) -> AdmissibleDecisionContract {
        AdmissibleDecisionContract {
            contract: DecisionContract {
                actions: vec![
                    DecisionAction {
                        id: "pair".into(),
                        kind: ActionKind::Intervention,
                        inputs: vec![q("a"), q("b")],
                        utility: UtilityExpr::Mul(
                            Box::new(UtilityExpr::Input(0)),
                            Box::new(UtilityExpr::Input(1)),
                        ),
                    },
                    DecisionAction {
                        id: "safe".into(),
                        kind: ActionKind::Intervention,
                        inputs: vec![q("a")],
                        utility: UtilityExpr::sum(
                            UtilityExpr::product(UtilityExpr::Const(0.), UtilityExpr::Input(0)),
                            UtilityExpr::Const(0.3),
                        ),
                    },
                ],
                utility_units: "units".into(),
                criterion: DecisionCriterion::PosteriorExpectedUtility,
                constraints: vec![],
                target_population: "target".into(),
                horizon: 0,
                structural_policy: policy,
            },
            rules: AdmissibilityRules::default(),
        }
    }
    pub fn evaluated(id: &str, positive: bool, p: ClaimProbability) -> SuppliedClaim {
        SuppliedClaim {
            id: id.into(),
            probability: p,
            evidence: AtomEvidence::Evaluated(law(positive, DrawAlignment::Joint)),
            support: AtomSupport::supported(),
        }
    }
    pub fn source(
        p: &PreparedStudy,
        claims: Vec<SuppliedClaim>,
        exhaustive: bool,
        stop: Option<SearchStop>,
        ctx: &ExecutionContext,
    ) -> JointScenarioCarrier {
        let c = p.contract().unwrap();
        JointScenarioCarrier::checked(
            &c.identities.target.to_hex(),
            &c.identities.identification.to_hex(),
            "common paired states across actions",
            exhaustive,
            stop,
            adapt_finite_scenarios(claims, StructuralPolicy::ReportOnly).unwrap(),
            ctx,
        )
        .unwrap()
    }
    pub fn compile(
        p: &PreparedStudy,
        s: JointScenarioCarrier,
        policy: StructuralPolicy,
        ctx: &ExecutionContext,
    ) -> antecedent::CompiledRobustDecision {
        let c = p.contract().unwrap();
        p.compile_for_robust_decision(
            BoundDecisionContract::bind(&c, contract(policy)).unwrap(),
            s,
            ctx,
        )
        .unwrap()
    }
}

mod claims {
    #![allow(
        unused_imports,
        reason = "the fixture keeps the imports of the suite it was lifted from"
    )]
    use antecedent::analysis::claim_decision_programs::{
        ContractSource, IdentifiedAction, IdentifiedSetCarrier, SuppliedClaimSet,
        compile_contract_decision, compile_decision_functional, compile_identified_set_decision,
        compile_supplied_claim_decision,
    };
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_core::ExecutionContext;
    use antecedent_core::IdentifiedSet;
    use antecedent_design::DecisionFunctional;
    use antecedent_design::decision_adapters::{
        ClaimProbability, IdentifiedUtility, IdentifiedVerdict, SuppliedClaim,
        adapt_finite_scenarios, adapt_graph_dependent_claims, adapt_point_claim,
        adapt_weighted_graph_atoms, evaluate_adapted, evaluate_identified_sets, utility_interval,
    };
    use antecedent_design::decision_contract::{
        ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction,
        DecisionContract, DecisionCriterion, DeclaredExclusion, StructuralPolicy, UtilityExpr,
    };
    use antecedent_design::decision_eval::{
        DecisionResult, MeanEstimate, MeanSource, Verdict, evaluate_contract,
        evaluate_contract_on_means, evaluate_functional,
    };
    use antecedent_design::decision_robustness::{AtomSupport, RobustVerdict};
    use antecedent_design::decision_structural::{AtomEvidence, StructuralVerdict};
    use antecedent_io::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_io::quantity_wire::DistributionMeaningWire;

    pub fn quantity(variable: &str, regime: &str, functional: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: QuantityRole::Outcome,
            units: "units".into(),
            population_id: "target".into(),
            regime_id: regime.into(),
            horizon: 0,
            functional_id: functional.into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    /// An exact law over `columns` with equally likely `rows`.
    pub fn law(columns: &[ScientificQuantity], rows: &[&[f64]]) -> DistributionArtifact {
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::InterventionalPredictive,
            columns,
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
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [rows.len(), columns.len()],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            rows.iter().flat_map(|row| row.iter().copied()).collect(),
        )
        .unwrap()
    }

    pub fn action(
        id: &str,
        inputs: Vec<ScientificQuantity>,
        utility: UtilityExpr,
    ) -> DecisionAction {
        DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
    }

    pub fn contract_of(
        actions: Vec<DecisionAction>,
        criterion: DecisionCriterion,
        policy: StructuralPolicy,
    ) -> DecisionContract {
        DecisionContract {
            actions,
            utility_units: "units".into(),
            criterion,
            constraints: vec![],
            target_population: "target".into(),
            horizon: 0,
            structural_policy: policy,
        }
    }

    /// Two actions whose payoffs are the two columns of a structure's law.
    pub fn ab_columns() -> [ScientificQuantity; 2] {
        [quantity("a", "do(a=1)", "outcome"), quantity("b", "do(a=0)", "outcome")]
    }

    pub fn ab_contract(
        criterion: DecisionCriterion,
        policy: StructuralPolicy,
    ) -> AdmissibleDecisionContract {
        let [a, b] = ab_columns();
        AdmissibleDecisionContract {
            contract: contract_of(
                vec![
                    action("A", vec![a], UtilityExpr::Input(0)),
                    action("B", vec![b], UtilityExpr::Input(0)),
                ],
                criterion,
                policy,
            ),
            rules: AdmissibilityRules::default(),
        }
    }

    /// One structure's exact law: A pays `a` and B pays `b` on both of two equally likely rows.
    pub fn exact(id: &str, probability: ClaimProbability, a: f64, b: f64) -> SuppliedClaim {
        SuppliedClaim {
            id: id.into(),
            probability,
            evidence: AtomEvidence::Evaluated(Box::new(law(&ab_columns(), &[&[a, b], &[a, b]]))),
            support: AtomSupport::supported(),
        }
    }
}

mod tradeoff {
    #![allow(
        unused_imports,
        reason = "the fixture keeps the imports of the suite it was lifted from"
    )]
    use antecedent::analysis::claim_decision_programs::{ContractSource, SuppliedClaimSet};
    use antecedent::analysis::preference_learning_programs::{
        TerminalError as LearningError, compile_choice_model, compile_choice_model_relearn,
        compile_compatible_set, compile_compatible_set_relearn,
    };
    use antecedent::analysis::tradeoff_decision_programs::{
        CompiledTradeoffDecision, TerminalError, TradeoffStructuralError,
        compile_tradeoff_decision, compile_tradeoff_decision_with_accepted,
        compile_tradeoff_structural_decision,
    };
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_core::ExecutionContext;
    use antecedent_design::accepted_preferences::{
        AcceptedPreferences, PreferenceContractParts, decide_with_accepted_with_context,
        estimate_accepted_with_context, learn_compatible_set_accepted_with_context,
    };
    use antecedent_design::choice_record::{
        BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief, Pooling,
    };
    use antecedent_design::decision_adapters::{
        ClaimProbability, SuppliedClaim, adapt_graph_dependent_claims,
    };
    use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
    use antecedent_design::decision_eval::{MeanEstimate, MeanSource};
    use antecedent_design::decision_robustness::AtomSupport;
    use antecedent_design::decision_structural::AtomEvidence;
    use antecedent_design::preference_artifact::PreferenceDecisionArtifact;
    use antecedent_design::preference_choice_model::{
        CALIBRATION_QUERY, ChoiceModelOptions, estimate_choice_model_with_context,
    };
    use antecedent_design::preference_contract::{
        ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
    };
    use antecedent_design::preference_decision::{
        MeasureOrigin, PreferenceMeasure, PreferenceVerdict,
    };
    use antecedent_design::preference_evaluation::{
        PreferenceEvaluationOptions, PreferenceRoute, decide_preferences_on_means_with_context,
        decide_preferences_structural_with_context, decide_preferences_with_context,
    };
    use antecedent_design::preference_model::{
        Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel, shape,
    };
    use antecedent_design::preference_set_learning::{
        SetLearningOptions, SetOutcome, learn_compatible_set_with_context,
    };
    use antecedent_io::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_io::quantity_wire::DistributionMeaningWire;

    pub fn quantity(
        variable: &str,
        regime: &str,
        units: &str,
        functional: &str,
    ) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: QuantityRole::Outcome,
            units: units.into(),
            population_id: "target".into(),
            regime_id: regime.into(),
            horizon: 0,
            functional_id: functional.into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    pub fn regime(action: usize) -> String {
        format!("do(a={action})")
    }

    pub fn attributes() -> Vec<Attribute> {
        vec![
            Attribute { id: "benefit".into(), units: "events".into() },
            Attribute { id: "cost".into(), units: "usd".into() },
        ]
    }

    /// `benefit - w * cost`, `w` in `[lower, upper]`.
    pub fn model(lower: f64, upper: f64) -> ValueModel {
        ValueModel {
            attributes: attributes(),
            preferences: PreferenceSet::new(
                vec![PreferenceParameter {
                    id: "w".into(),
                    units: "events/usd".into(),
                    lower,
                    upper,
                    assumption_id: "w-judgment".into(),
                }],
                vec![],
            ),
            value: P::difference(shape::rate(0), P::product(P::Parameter(0), shape::rate(1))),
            utility_units: "events".into(),
        }
    }

    pub fn actions(model: &ValueModel, functional: &str) -> Vec<PreferenceAction> {
        ["A", "B"]
            .iter()
            .enumerate()
            .map(|(a, id)| PreferenceAction {
                id: (*id).into(),
                kind: ActionKind::Intervention,
                inputs: model
                    .attributes
                    .iter()
                    .map(|attribute| {
                        ActionInput::Quantity(quantity(
                            &attribute.id,
                            &regime(a),
                            &attribute.units,
                            functional,
                        ))
                    })
                    .collect(),
            })
            .collect()
    }

    pub fn contract(
        lower: f64,
        upper: f64,
        functional: &str,
        criterion: DecisionCriterion,
        policy: PreferencePolicy,
    ) -> PreferenceContract {
        let model = model(lower, upper);
        PreferenceContract {
            actions: actions(&model, functional),
            model,
            criterion,
            constraints: vec![],
            target_population: "target".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::ReportOnly,
            preference_policy: policy,
        }
    }

    pub fn eu() -> DecisionCriterion {
        DecisionCriterion::PosteriorExpectedUtility
    }

    /// `A` and `B` on three weighted draws (weights 1, 1, 2); `E[benefit, cost]` is `(10, 4)` and
    /// `(5.5, 1)`. `scale` multiplies every benefit draw.
    pub fn law_scaled(scale: f64) -> DistributionArtifact {
        let arms = [[[8.0, 12.0, 10.0], [3.0, 5.0, 4.0]], [[9.0, 5.0, 4.0], [1.0, 1.0, 1.0]]];
        let mut columns = Vec::new();
        for (a, _) in arms.iter().enumerate() {
            for attribute in attributes() {
                columns.push(quantity(&attribute.id, &regime(a), &attribute.units, "outcome"));
            }
        }
        let mut draws = Vec::new();
        for i in 0..3 {
            for arm in &arms {
                draws.push(arm[0][i] * scale);
                draws.push(arm[1][i]);
            }
        }
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::InterventionalPredictive,
            &columns,
            DrawAlignment::Joint,
            DistributionProvenance {
                source_id: "enumerated".into(),
                provider_id: "exact-law".into(),
                rng_id: "deterministic_exact".into(),
                snapshot_id: "enumeration-1".into(),
                causal_contract_id: "checked-contract".into(),
            },
        )
        .unwrap();
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [3, columns.len()],
                weights: Some(vec![1.0, 1.0, 2.0]),
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            draws,
        )
        .unwrap()
    }

    pub fn structure(id: &str, scale: f64) -> SuppliedClaim {
        SuppliedClaim {
            id: id.into(),
            probability: ClaimProbability::Unspecified,
            evidence: AtomEvidence::Evaluated(Box::new(law_scaled(scale))),
            support: AtomSupport::supported(),
        }
    }

    pub fn structures() -> Vec<SuppliedClaim> {
        vec![structure("g1", 1.0), structure("g2", 0.9)]
    }

    pub fn options() -> PreferenceEvaluationOptions {
        PreferenceEvaluationOptions::default()
    }
}

/// The bits of a value, with either zero reading as the same zero: a computed zero may carry
/// either sign, every other value is compared exactly.
fn value_bits(value: f64) -> u64 {
    if value.abs().to_bits() == 0 { 0 } else { value.to_bits() }
}

/// The bits of a value range, so a hand value is compared exactly.
fn range_bits(range: Option<(f64, f64)>) -> Option<(u64, u64)> {
    range.map(|(low, high)| (value_bits(low), value_bits(high)))
}

/// The bits of the per-atom values of an action, so a hand value is compared exactly.
fn atom_bits(values: &[Option<f64>]) -> Vec<Option<u64>> {
    values.iter().map(|value| value.map(value_bits)).collect()
}

fn flag(hit: bool) -> f64 {
    f64::from(u8::from(hit))
}

#[doc = "antecedent-measurement-group 2540 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_scenario_attached_decision chain_measurement.joint_scenario_attached_decision.1 cov.joint_scenario_attached_decision.not_applicable.frequentist.none.l95.joint_scenario_decision_matches_the_enumerated_pair_values.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_scenario_decision_matches_the_enumerated_pair_values() {
    antecedent::evidence_unit!("capability", "propagation_chain.joint_scenario_attached_decision");
    let ctx = ExecutionContext::for_tests(41);
    let p = scenario::prepared(&ctx);
    let mut values = Vec::new();
    // Identical Bernoulli(1/2) marginals: E[ab] is 1/2 under equal states and 0 under opposite
    // states; the safe action pays 0.3 either way.
    for (positive, expected, pair_value) in [(true, "pair", 0.5), (false, "safe", 0.0)] {
        let s = scenario::source(
            &p,
            vec![scenario::evaluated("s", positive, ClaimProbability::Unspecified)],
            true,
            None,
            &ctx,
        );
        let r = scenario::compile(&p, s, StructuralPolicy::Maximin, &ctx).execute(&ctx).unwrap();
        assert_eq!(r.decision().robust.verdict.selected_action(), Some(expected));
        let pair = r.decision().structural.actions.iter().find(|a| a.id == "pair").unwrap();
        assert_eq!(range_bits(pair.range), range_bits(Some((pair_value, pair_value))));
        let safe = r.decision().structural.actions.iter().find(|a| a.id == "safe").unwrap();
        assert_eq!(range_bits(safe.range), range_bits(Some((0.3, 0.3))));
        values.extend([pair_value, flag(expected == "pair")]);
    }
    // Both states: the pair ranges over (0, 1/2), the worst cases are 0 and 0.3, so maximin
    // picks the safe action, and no action is best in every state.
    let s = scenario::source(
        &p,
        vec![
            scenario::evaluated("positive", true, ClaimProbability::Unspecified),
            scenario::evaluated("negative", false, ClaimProbability::Unspecified),
        ],
        true,
        None,
        &ctx,
    );
    let both =
        scenario::compile(&p, s.clone(), StructuralPolicy::Maximin, &ctx).execute(&ctx).unwrap();
    assert_eq!(both.decision().robust.verdict.selected_action(), Some("safe"));
    let pair = both.decision().structural.actions.iter().find(|a| a.id == "pair").unwrap();
    assert_eq!(range_bits(pair.range), range_bits(Some((0.0, 0.5))));
    let invariant = scenario::compile(&p, s, StructuralPolicy::RequireInvariantBestAction, &ctx)
        .execute(&ctx)
        .unwrap();
    assert!(invariant.decision().robust.verdict.selected_action().is_none());
    values.extend([0.0, 0.5, 0.3]);
    score(
        "propagation_chain.joint_scenario_attached_decision",
        "joint_scenario_decision_matches_the_enumerated_pair_values",
        "chain_measurement.joint_scenario_attached_decision.1",
        "JointScenarioAttachedDecision",
        &values,
    );
}

#[doc = "antecedent-measurement-group 2556 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.supplied_claim_decision chain_measurement.supplied_claim_decision.1 cov.supplied_claim_decision.not_applicable.frequentist.none.l95.supplied_claim_decision_matches_the_hand_payoffs.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn supplied_claim_decision_matches_the_hand_payoffs() {
    antecedent::evidence_unit!("capability", "propagation_chain.supplied_claim_decision");
    let ctx = ExecutionContext::for_tests(7);
    let mut values = Vec::new();

    // A pays 5 and 6, B pays 3 and 2: A leads under both structures and its spread is kept.
    let policy = StructuralPolicy::RequireInvariantBestAction;
    let contract = claims::ab_contract(DecisionCriterion::PosteriorExpectedUtility, policy);
    let graphs = vec![
        claims::exact("g1", ClaimProbability::Unspecified, 5.0, 3.0),
        claims::exact("g2", ClaimProbability::Unspecified, 6.0, 2.0),
    ];
    let compiled =
        compile_supplied_claim_decision(contract, SuppliedClaimSet::GraphDependent(graphs), &ctx)
            .unwrap()
            .execute(&ctx)
            .unwrap();
    assert_eq!(compiled.decision.structural.verdict, StructuralVerdict::InvariantBest("A".into()));
    assert_eq!(compiled.decision.robust.verdict, RobustVerdict::StructurallyRobust("A".into()));
    assert_eq!(
        range_bits(compiled.decision.structural.actions[0].range),
        range_bits(Some((5.0, 6.0)))
    );
    assert_eq!(
        range_bits(compiled.decision.structural.actions[1].range),
        range_bits(Some((2.0, 3.0)))
    );
    values.extend([5.0, 6.0, 2.0, 3.0]);

    // A pays 2 and -1, B pays 0 and 1: the worst cases are -1 and 0, so maximin picks B.
    let contract =
        claims::ab_contract(DecisionCriterion::PosteriorExpectedUtility, StructuralPolicy::Maximin);
    let graphs = vec![
        claims::exact("s1", ClaimProbability::Unspecified, 2.0, 0.0),
        claims::exact("s2", ClaimProbability::Unspecified, -1.0, 1.0),
    ];
    let compiled =
        compile_supplied_claim_decision(contract, SuppliedClaimSet::GraphDependent(graphs), &ctx)
            .unwrap()
            .execute(&ctx)
            .unwrap();
    let structural = &compiled.decision.structural;
    assert_eq!(structural.verdict, StructuralVerdict::WorstCaseChoice("B".into()));
    assert_eq!(atom_bits(&structural.actions[0].per_atom), atom_bits(&[Some(2.0), Some(-1.0)]));
    assert_eq!(atom_bits(&structural.actions[1].per_atom), atom_bits(&[Some(0.0), Some(1.0)]));
    assert_eq!(range_bits(structural.actions[0].range), range_bits(Some((-1.0, 2.0))));
    assert_eq!(range_bits(structural.actions[1].range), range_bits(Some((0.0, 1.0))));
    values.extend([-1.0, 2.0, 0.0, 1.0]);
    score(
        "propagation_chain.supplied_claim_decision",
        "supplied_claim_decision_matches_the_hand_payoffs",
        "chain_measurement.supplied_claim_decision.1",
        "SuppliedClaimDecision",
        &values,
    );
}

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-9
}

#[doc = "antecedent-measurement-group 2558 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.tradeoff_structural_decision chain_measurement.tradeoff_structural_decision.1 cov.tradeoff_structural_decision.not_applicable.frequentist.none.l95.tradeoff_structural_decision_matches_the_hand_value_ranges.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn tradeoff_structural_decision_matches_the_hand_value_ranges() {
    antecedent::evidence_unit!("capability", "propagation_chain.tradeoff_structural_decision");
    let ctx = ExecutionContext::for_tests(17);
    let mut declared = tradeoff::contract(
        0.0,
        1.0,
        "outcome",
        tradeoff::eu(),
        PreferencePolicy::RequireInvariantBestAction,
    );
    declared.structural_policy = StructuralPolicy::RequireInvariantBestAction;
    let evaluation = compile_tradeoff_structural_decision(
        declared,
        None,
        tradeoff::options(),
        SuppliedClaimSet::GraphDependent(tradeoff::structures()),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let StructuralPreferenceEvaluation::Exact(result) = evaluation else {
        panic!("the affine criterion is answered by the exact route");
    };
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::NecessarilyBest("A".into()))
    );
    // v_A = 10 - 4w and v_B = 5.5 - w on [0, 1]; the second structure scales every benefit by
    // 0.9, so v_A = 9 - 4w and v_B = 4.95 - w.
    let want = [[(6.0, 10.0), (4.5, 5.5)], [(5.0, 9.0), (3.95, 4.95)]];
    let mut values = Vec::new();
    for (atom, hand) in result.atoms.iter().zip(want) {
        let PreferenceAtomStatus::Evaluated(own) = &atom.status else {
            panic!("every structure is evaluated");
        };
        assert_eq!(own.verdict, PreferenceVerdict::NecessarilyBest("A".into()));
        for (action, (low, high)) in own.actions.iter().zip(hand) {
            let (got_low, got_high) = action.value_range.unwrap();
            assert!(
                close(got_low, low) && close(got_high, high),
                "{}: ({got_low}, {got_high}) against ({low}, {high})",
                action.id
            );
            values.extend([got_low, got_high]);
        }
    }
    score(
        "propagation_chain.tradeoff_structural_decision",
        "tradeoff_structural_decision_matches_the_hand_value_ranges",
        "chain_measurement.tradeoff_structural_decision.1",
        "TradeoffStructuralDecision",
        &values,
    );
}

#[doc = "antecedent-measurement-group 2557 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.tradeoff_certified_structural_decision chain_measurement.tradeoff_certified_structural_decision.1 cov.tradeoff_certified_structural_decision.not_applicable.frequentist.none.l95.tradeoff_certified_structural_decision_chooses_the_dominant_action.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn tradeoff_certified_structural_decision_chooses_the_dominant_action() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.tradeoff_certified_structural_decision"
    );
    let ctx = ExecutionContext::for_tests(17);
    let mut declared = tradeoff::contract(
        0.0,
        1.0,
        "outcome",
        tradeoff::eu(),
        PreferencePolicy::RequireInvariantBestAction,
    );
    // Expected regret is not affine in the parameters' joint law, so the certified route
    // answers. A beats B by `4.5 - 3w >= 1.5` under the first structure and by
    // `4.05 - 3w >= 1.05` under the second, so A is best at every parameter point in both.
    declared.structural_policy = StructuralPolicy::Maximin;
    declared.criterion = DecisionCriterion::ExpectedRegret;
    let evaluation = compile_tradeoff_structural_decision(
        declared,
        None,
        tradeoff::options(),
        SuppliedClaimSet::GraphDependent(tradeoff::structures()),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    assert_eq!(evaluation.route(), PreferenceRoute::Certified);
    let StructuralPreferenceEvaluation::Certified(result) = evaluation else {
        panic!("expected regret is answered by the certified route");
    };
    assert_eq!(
        result.verdict,
        StructuralCertifiedVerdict::Combined(CertifiedVerdict::NecessarilyBest("A".into()))
    );
    let mut values = Vec::new();
    for atom in &result.atoms {
        let CertifiedAtomStatus::Evaluated(own) = &atom.status else {
            panic!("every structure is evaluated");
        };
        assert_eq!(own.verdict, CertifiedVerdict::NecessarilyBest("A".into()));
        values.push(own.actions[0].best_fraction);
        values.push(own.actions[1].best_fraction);
        assert!(
            close(own.actions[0].best_fraction, 1.0) && close(own.actions[1].best_fraction, 0.0)
        );
    }
    score(
        "propagation_chain.tradeoff_certified_structural_decision",
        "tradeoff_certified_structural_decision_chooses_the_dominant_action",
        "chain_measurement.tradeoff_certified_structural_decision.1",
        "TradeoffCertifiedStructuralDecision",
        &values,
    );
}
