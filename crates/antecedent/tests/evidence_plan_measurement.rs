//! Fixed evidence plan.
//!
//! `t -> w -> y` with `t <-> y` and `w <-> y` is a hedge. An experiment on `t`
//! closes it. A survey of `t`, `w` and `y`, which are already measured, does not.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::evidence_plan::{EvidencePlanRequest, PlanOutcome, STUDY_POPULATION};
use antecedent::{RefuteSuite, Study};
use antecedent_core::{
    AverageEffectQuery, DistributionAvailability, ExecutionContext, SearchLimits, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::{
    DurableStudyCandidate, ExpectedEvidence, RepairClassification, RepairLimits, RepairObjective,
    StudyCostDeclaration, StudyKind, UnitRules,
};
use antecedent_graph::{Admg, DenseNodeId};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;
const ROWS: usize = 160;

fn flag(matched: bool) -> f64 {
    if matched { 1.0 } else { 0.0 }
}

fn hedge() -> Admg {
    let mut graph = Admg::with_variables(3);
    for (from, to) in [(0, 1), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    for (a, b) in [(0, 2), (1, 2)] {
        graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph
}

fn table() -> TabularData {
    let noise = |i: usize| ((i as f64 * 12.9898).sin() * 43758.5453).fract().abs() - 0.5;
    let t: Vec<f64> = (0..ROWS).map(|i| f64::from(u8::from(noise(i) > 0.0))).collect();
    let w: Vec<f64> = (0..ROWS).map(|i| f64::from(u8::from(t[i] + noise(i + 300) > 0.4))).collect();
    let y: Vec<f64> = (0..ROWS).map(|i| 0.5 + 1.5 * w[i] + noise(i + 700)).collect();
    TabularData::from_f64_columns([("t", &t[..]), ("w", &w[..]), ("y", &y[..])]).unwrap()
}

fn candidate(
    label: &str,
    kind: StudyKind,
    interventions: &[u32],
    measured: &[u32],
    cost: u64,
) -> DurableStudyCandidate {
    let ids =
        |raw: &[u32]| raw.iter().copied().map(VariableId::from_raw).collect::<Arc<[VariableId]>>();
    DurableStudyCandidate {
        label: Arc::from(label),
        kind,
        population: Arc::from(STUDY_POPULATION),
        interventions: ids(interventions),
        measured: ids(measured),
        joint_measurement: true,
        sample_size: 100,
        recruitment: Arc::from("consecutive recruitment"),
        timing: Arc::from("baseline"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration {
            units: cost,
            unit_label: Arc::from("usd"),
            sample_budget: 100,
        },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from(STUDY_POPULATION),
            interventions: ids(interventions),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: ids(measured),
            distribution: DistributionAvailability::Joint,
        }]),
        external_provider: None,
    }
}

#[doc = "antecedent-measurement-group 2026 once"]
#[doc = "antecedent-measurement-assay capability:planning.evidence_plan_over_routes evidence_plan.1 cov.evidence_plan.not_applicable.frequentist.none.l95.hedge_plan_matches_the_fixture.v2_validation_not_applicable.hand"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn hedge_plan_matches_the_fixture() {
    let test = "hedge_plan_matches_the_fixture";
    let unit = "planning.evidence_plan_over_routes";
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hedge", interval: "none" }, LEVEL)
            .labelled("hand")
            .measures("capability", unit)
            .for_product("evidence_plan.1");
    let construction = Construction {
        query: "EvidencePlan".into(),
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
    };
    let scope = ScopeFacts {
        row_count: u64::try_from(ROWS).unwrap(),
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let study = Study::tabular(table())
        .graph(hedge())
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(2)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let request = EvidencePlanRequest {
        candidates: vec![
            candidate("randomized trial", StudyKind::Experiment, &[0], &[2], 9),
            candidate("bigger survey", StudyKind::Observation, &[], &[0, 1, 2], 1),
        ],
        objective: RepairObjective::MinimizeCost,
        limits: RepairLimits {
            search: SearchLimits { operations: 1000, depth: 2 },
            memory_limit_bytes: 16 * 1024 * 1024,
        },
        sensitivity: None,
        value: None,
    };
    for returned in map_replicates(1, |_| -> Vec<f64> {
        let result = study.evidence_plan(&request, &ExecutionContext::for_tests(1)).unwrap();
        let best = &result.plan.options[0];
        let survey = result
            .plan
            .options
            .iter()
            .find(|option| option.labels[0].as_ref() == "bigger survey")
            .unwrap();
        vec![
            flag(best.labels[0].as_ref() == "randomized trial"),
            flag(best.gate == RepairClassification::VerifiedSufficient),
            flag(survey.gate != RepairClassification::VerifiedSufficient),
            flag(result.plan.outcome == PlanOutcome::Closing),
        ]
    }) {
        let matched = returned == [1.0, 1.0, 1.0, 1.0];
        assert!(matched, "hedge plan: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("the_experiment_closes_the_hedge_and_the_survey_does_not");
}
