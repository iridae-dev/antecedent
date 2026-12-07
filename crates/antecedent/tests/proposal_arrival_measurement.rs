//! Fixed proposal arrival.
//!
//! Delivered counts are the expected counts of unequal arms: control 120
//! (84, 36) and treated 80 (36, 44). Each world keeps its own proportion,
//! 0.3 and 0.55, so the contrast is 0.25.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent::analysis::proposal_arrival::{ArrivalLimits, ArrivalRequest, execute_with_limits};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    DependenceGroup, Environment, EvidenceCatalog, EvidenceKind, ExecutionContext, RegimeBinding,
    SamplingDesign, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_design::{
    DurableStudyCandidate, ExpectedEvidence, RepairFamily, RepairFamilyRef, RepairLimits,
    RepairObjective, RepairReportArtifact, StudyCostDeclaration, StudyKind, TransportRepairFamily,
    UnitRules, repair,
};
use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, LawTolerance};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{ClassicalTransportQuery, SidLimits};
use antecedent_io::exact_law_wire::ExactLawWire;
use antecedent_io::query_wire::ValueWire;
use antecedent_io::transport_catalog_wire::EvidenceCatalogWire;
use serde_json::json;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

fn variable(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn candidate() -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: "arrive-experiment".into(),
        kind: StudyKind::Experiment,
        population: "source".into(),
        interventions: Arc::from([variable(0)]),
        measured: Arc::from([variable(1)]),
        joint_measurement: true,
        sample_size: 200,
        recruitment: "independent patients".into(),
        timing: "baseline".into(),
        unit_rules: UnitRules {
            unit: "patient".into(),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration { units: 1, unit_label: "utility".into(), sample_budget: 200 },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: "source".into(),
            interventions: Arc::from([variable(0)]),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: Arc::from([variable(1)]),
            distribution: antecedent_core::DistributionAvailability::Joint,
        }]),
        external_provider: None,
    }
}

fn ranking(id: &str) -> antecedent::analysis::design_ranking::DesignRankingEvaluation {
    let quantity = ScientificQuantity {
        variable_id: "theta".into(),
        variable_name: "theta".into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "decision-state".into(),
        horizon: 0,
        functional_id: "state".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let quantity = antecedent_io::quantity_wire::ScientificQuantityWire::from(&quantity);
    let rank: DesignRankingRequestWire = serde_json::from_value(json!({
        "decision":{"contract_identity":"arrival-ranking","utility_unit":"utility","action_ids":["wait","act"],"intercepts":[0.,-0.5],"slopes":[0.,1.],"prior":{"kind":"draws","states":[0.25,0.75]}},
        "candidates":[{"semantic_id":id,"sample_size":200,"cost":{"amount":1.,"unit":"utility"},"signal":{"prior_id":"decision-prior","state_quantity":quantity,"observation_quantity":quantity,"rng_seed":3,"evidence_lineage":["original-study-proposal"],"conditional_independence":"iid_given_state"},"provider":{"kind":"binomial"}}],"rng_seed":3,"source_digests":["original-prior"]
    }))
    .unwrap();
    evaluate(rank, &ExecutionContext::production_default(0)).unwrap()
}

fn law(regime: antecedent_core::RegimeId, active: bool) -> ExactLawWire {
    let counts: Vec<u64> = if active { vec![36, 44] } else { vec![84, 36] };
    let total = counts.iter().sum::<u64>() as f64;
    ExactLawWire::from_law(
        &ExactDiscreteLaw::try_empirical(
            "source",
            regime,
            vec![antecedent_expr::InterventionAssignment {
                variable: variable(0),
                value: antecedent_core::Value::Int64(i64::from(active)),
            }],
            vec![DiscreteAxis {
                variable: variable(1),
                values: Arc::from([
                    antecedent_core::Value::Int64(0),
                    antecedent_core::Value::Int64(1),
                ]),
            }],
            counts.iter().map(|count| *count as f64 / total).collect::<Vec<_>>(),
            "arrived-1",
            LawTolerance::default(),
        )
        .unwrap()
        .with_empirical_counts(counts)
        .unwrap(),
    )
}

fn request(confounded: bool) -> ArrivalRequest {
    let coordinate = |index| VariableCoordinate {
        variable: variable(index),
        domain: VariableDomain::Binary,
        unit: None,
    };
    let source =
        Environment::try_new("source", [coordinate(0), coordinate(1)], [variable(0)]).unwrap();
    let target = Environment::try_new("target", [coordinate(0), coordinate(1)], []).unwrap();
    let base = EvidenceCatalog::try_new([source, target], [], [], None).unwrap();
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    if confounded {
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, [variable(0)]).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([variable(1)]),
        treatments: Arc::from([variable(0)]),
        source: "source".into(),
        target: "target".into(),
    };
    let ctx = ExecutionContext::for_tests(3);
    let family =
        TransportRepairFamily::try_new(diagram, query, base.clone(), SidLimits::default(), &ctx)
            .unwrap();
    let study = candidate();
    let z_query = antecedent_identify::ZTransportQuery {
        outcomes: Arc::from([variable(1)]),
        treatments: Arc::from([variable(0)]),
        controllable: Arc::from([variable(0)]),
        experiment_assignment: Arc::from([]),
        source: "source".into(),
        target: "target".into(),
    };
    let z_family = if confounded {
        let snapshot = antecedent_design::snapshot_z_transport_failure(
            family.diagram(),
            &z_query,
            &base,
            SidLimits::default(),
            &ctx,
        )
        .unwrap();
        Some(
            antecedent_design::ZTransportRepairFamily::try_new(snapshot, SidLimits::default())
                .unwrap(),
        )
    } else {
        None
    };
    let actual: &dyn antecedent_design::RepairFamily =
        z_family.as_ref().map_or(&family as &dyn antecedent_design::RepairFamily, |family| family);
    let reference =
        z_family.as_ref().map_or(RepairFamilyRef::Transport(&family), RepairFamilyRef::ZTransport);
    let report = repair(
        actual,
        std::slice::from_ref(&study),
        RepairObjective::MinimizeCost,
        RepairLimits::default(),
        &ctx,
    )
    .unwrap();
    let artifact =
        RepairReportArtifact::build(reference, std::slice::from_ref(&study), &report).unwrap();
    let id = study.semantic_id().to_string();
    let ranked = ranking(&id);
    let mut regimes = family.hypothetical_regimes(&[&study]).unwrap();
    regimes[0].evidence_kind = EvidenceKind::Available;
    let regime = regimes[0].id;
    let catalog = EvidenceCatalog::try_new(
        base.environments.clone(),
        regimes,
        [RegimeBinding {
            dataset_identity: Some("arrived-dataset".into()),
            regime,
            snapshot_identity: "arrived-1".into(),
            schema_names: Arc::from(["y".into()]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap();
    ArrivalRequest {
        repair_artifact: artifact.to_bytes("repair").unwrap(),
        ranking_artifact: ranked.export("rank").unwrap(),
        candidate_id: id,
        catalog: EvidenceCatalogWire::from_catalog(&catalog),
        base_laws: vec![],
        arrived_laws: vec![law(regime, false), law(regime, true)],
        assignment: vec![(0, ValueWire::Int64(1))],
        operations: 100_000,
        depth: 128,
        independent_fixed_assignment: false,
        support_rows: 1024,
    }
}

fn arrived(confounded: bool, treated: bool) -> (u64, f64, f64, f64) {
    let mut request = request(confounded);
    request.assignment[0].1 = ValueWire::Int64(i64::from(treated));
    let point =
        execute_with_limits(&request, &ExecutionContext::for_tests(3), ArrivalLimits::default())
            .unwrap();
    (
        point.sample_size,
        point.mean.unwrap(),
        point.point.probabilities[0],
        point.point.probabilities[1],
    )
}

#[doc = "antecedent-measurement-group 2034 once"]
#[doc = "antecedent-measurement-assay capability:design_based.proposal_arrival proposal_arrival.1 cov.proposal_arrival.not_applicable.frequentist.none.l95.unequal_arms_match_the_generating_model.v2_validation_not_applicable.arm_proportions"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn unequal_arms_match_the_generating_model() {
    let test = "unequal_arms_match_the_generating_model";
    let unit = "design_based.proposal_arrival";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "unequal_delivered_arms", interval: "none" },
        LEVEL,
    )
    .labelled("arm_proportions")
    .measures("capability", unit)
    .for_product("proposal_arrival.1");
    let construction = Construction {
        query: "ProposalArrival".into(),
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
        row_count: 200,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| {
        let mut values = Vec::new();
        for confounded in [false, true] {
            let (size, mean, absent, present) = arrived(confounded, true);
            values.extend([size as f64, mean, absent, present]);
            let (control_size, control_mean, _, _) = arrived(confounded, false);
            values.extend([control_size as f64, control_mean, mean - control_mean]);
        }
        values
    }) {
        let expected = [200.0, 0.55, 0.45, 0.55, 200.0, 0.3, 0.25];
        let matched = returned.len() == expected.len() * 2
            && returned.chunks(expected.len()).all(|world| {
                world.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 1e-12)
            });
        assert!(matched, "arm proportions: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_1e-12_of_the_arm_proportions");
}
