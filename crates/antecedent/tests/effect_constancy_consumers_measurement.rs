//! Source ranking and affine policy of an original effect-constancy artifact.
//!
//! Target partition effect 2.1. A source at 2.0 scores `-0.1` and a source at
//! 1.0 scores `-1.1`; the incompatible source is not ranked. Baseline utility
//! is 0 and treatment utility is the partition effect, so effects `-1` and `2`
//! share no leader, equal effects `0` share both, and effects `1` and `2`
//! share treatment.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::effect_constancy::{
    DependenceWire, EffectConstancy, EffectConstancyRequestWire, EffectEstimandWire, FamilyWire,
    PartitionWire,
};
use antecedent::analysis::effect_constancy_consumers::{
    ConstancyConsumers, PriorPartitionBinding, published_policy_review, published_prior_ranking,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io::prior_bank::{
    DesignVariableRole, DesignVariableSummary, EstimandFingerprint, PriorCatalog, PriorSourceMeta,
    PriorSourceRef, TargetDesign,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn original(effects: &[f64]) -> EffectConstancy {
    EffectConstancy::evaluate_in(
        &EffectConstancyRequestWire {
            partitions: effects
                .iter()
                .enumerate()
                .map(|(i, &effect)| PartitionWire {
                    label: format!("p{i}"),
                    coordinate: format!("region:{i}"),
                    support: "supported".into(),
                    estimand: EffectEstimandWire {
                        estimand: "ate_difference".into(),
                        units: "outcome_units".into(),
                        regime: "treat_vs_control".into(),
                        population: "all_observed_h2".into(),
                    },
                    effect,
                    standard_error: 0.5,
                })
                .collect(),
            dependence: DependenceWire { kind: "independent".into(), covariance: vec![] },
            family: FamilyWire { kind: "all_pairs".into(), reference: None },
            alpha: 0.05,
        },
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap()
}

fn consumer(original: &EffectConstancy) -> ConstancyConsumers {
    ConstancyConsumers::consume(
        &original.export("constancy-downstream").unwrap(),
        original.identity(),
    )
    .unwrap()
}

fn effect() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y_effect".into(),
        variable_name: "Y effect".into(),
        role: QuantityRole::Outcome,
        units: "outcome_units".into(),
        population_id: "all_observed_h2".into(),
        regime_id: "treat_vs_control".into(),
        horizon: 0,
        functional_id: "ate_difference".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn contract() -> DecisionContract {
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "baseline".into(),
                kind: ActionKind::Regime,
                inputs: vec![effect()],
                utility: UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
            },
            DecisionAction {
                id: "treat".into(),
                kind: ActionKind::Intervention,
                inputs: vec![effect()],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "outcome_units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "all_observed_h2".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn leaders(effects: &[f64], ctx: &ExecutionContext) -> f64 {
    let review =
        published_policy_review(&consumer(&original(effects)), &contract(), &effect(), ctx)
            .unwrap();
    let names: Vec<&str> = review.common_leaders.iter().map(String::as_str).collect();
    match names.as_slice() {
        [] => 0.0,
        ["treat"] => 1.0,
        ["baseline", "treat"] => 2.0,
        other => panic!("unexpected leaders {other:?}"),
    }
}

#[doc = "antecedent-measurement-group 2150 once"]
#[doc = "antecedent-measurement-assay capability:temporal.effect_constancy_consumers effect_constancy_consumers.2 cov.constancy_consumers.not_applicable.frequentist.none.l95.source_scores_and_policy_leaders_match_the_hand_values.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn source_scores_and_policy_leaders_match_the_hand_values() {
    let ctx = ExecutionContext::for_tests(3);
    let fingerprint = EstimandFingerprint::new("ate", "A", "Y");
    let sources = ["far", "near", "wrong"].map(|id| {
        let mut meta = PriorSourceMeta::new(
            id,
            if id == "wrong" {
                EstimandFingerprint::new("ate", "A", "Z")
            } else {
                fingerprint.clone()
            },
            "nonparametrically_identified",
        );
        meta.design = vec![
            DesignVariableSummary::new("A", DesignVariableRole::Treatment),
            DesignVariableSummary::new(
                if id == "wrong" { "Z" } else { "Y" },
                DesignVariableRole::Outcome,
            ),
        ];
        PriorSourceRef::from_meta(meta)
    });
    let bank = PriorCatalog::from_sources(sources.into());
    let target = TargetDesign::new(fingerprint, Vec::<String>::new());
    let bindings = vec![
        PriorPartitionBinding { artifact_id: "far".into(), partition: "p0".into() },
        PriorPartitionBinding { artifact_id: "near".into(), partition: "p1".into() },
        PriorPartitionBinding { artifact_id: "wrong".into(), partition: "p2".into() },
    ];
    let ranking = published_prior_ranking(
        &consumer(&original(&[1.0, 2.0, 2.1])),
        &bank,
        &target,
        "p2",
        &bindings,
        &ctx,
    )
    .unwrap();
    let by_id: std::collections::BTreeMap<_, _> = ranking.scores.iter().cloned().collect();
    let scores: Vec<f64> =
        ranking.ranked.iter().map(|report| by_id[report.artifact_id()]).collect();
    let disagreement =
        published_policy_review(&consumer(&original(&[-1.0, 2.0])), &contract(), &effect(), &ctx)
            .unwrap();
    let got = vec![
        scores[0],
        scores[1],
        disagreement.partitions[0].result.actions[1].value,
        disagreement.partitions[1].result.actions[1].value,
        leaders(&[-1.0, 2.0], &ctx),
        leaders(&[0.0, 0.0], &ctx),
        leaders(&[1.0, 2.0], &ctx),
    ];
    let want = [-0.1, -1.1, -1.0, 2.0, 0.0, 2.0, 1.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "source_scores_and_policy_leaders_match_the_hand_values",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "temporal.effect_constancy_consumers")
    .for_product("effect_constancy_consumers.2");
    tally.bind_validation(
        &Construction {
            query: "ConstancyConsumers".into(),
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
            unit: Some("capability\ttemporal.effect_constancy_consumers".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
