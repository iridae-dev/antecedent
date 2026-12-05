//! Two source-fixed decision publishers.
//!
//! Four equiprobable rows make the action means 1/4, 2/4 and 3/4.
//! Four states with one three-way tie give best-action shares 7/12, 1/3 and 1/12.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::input_decision_programs::{
    compile_decision_draws_ranking, compile_inverse_query,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_reliability::{
    BatchPlan, CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment,
    RankingRequest, SourceParadigm, StreamId, StreamPurpose, WithinStreamDependence,
};
use antecedent_design::inverse_query::{
    Comparison, ForwardClaim, ForwardEvidence, GridScope, InverseConstraint, InverseQuery,
    SelectionRule,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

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

fn quantity(regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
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

fn law(columns: &[(ScientificQuantity, Vec<f64>)]) -> DistributionArtifact {
    let quantities: Vec<ScientificQuantity> = columns.iter().map(|(q, _)| q.clone()).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-snap-n".into(),
            provider_id: "engine".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snap-n".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    let rows = columns[0].1.len();
    let mut draws = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for (_, values) in columns {
            draws.push(values[row]);
        }
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, columns.len()],
            weights: None,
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

fn action(id: &str, regime: &str) -> DecisionAction {
    DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![quantity(regime)],
        utility: UtilityExpr::Input(0),
    }
}

#[doc = "antecedent-measurement-group 2138 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.inverse_query_decision functional_inverse_query.1 cov.inverse_mean.not_applicable.frequentist.none.l95.inverse_means_match_the_bernoulli_rows.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn inverse_means_match_the_bernoulli_rows() {
    let regimes = ["do(a=0)", "do(a=1)", "do(a=2)"];
    let ids = ["a0", "a1", "a2"];
    let declared = law(&[
        (quantity(regimes[0]), vec![1.0, 0.0, 0.0, 0.0]),
        (quantity(regimes[1]), vec![1.0, 1.0, 0.0, 0.0]),
        (quantity(regimes[2]), vec![1.0, 1.0, 1.0, 0.0]),
    ]);
    let query = InverseQuery {
        contract: DecisionContract {
            actions: ids.iter().zip(regimes).map(|(id, regime)| action(id, regime)).collect(),
            utility_units: "utility".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: vec![],
            target_population: "target".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::ReportOnly,
        },
        grid_order: ids.iter().map(|id| (*id).to_owned()).collect(),
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![InverseConstraint::TargetMean {
            target: 0.5,
            comparison: Comparison::AtLeast,
        }],
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    };
    let evidence = ForwardEvidence {
        point: Some(ForwardClaim::Law(Box::new(declared))),
        ..ForwardEvidence::default()
    };
    let ctx = ExecutionContext::for_tests(7);
    let decided = compile_inverse_query(query, evidence, &ctx).unwrap().execute(&ctx).unwrap();
    let got: Vec<f64> =
        decided.actions.iter().map(|action| action.point_values[0].value.unwrap()).collect();
    let want = [0.25, 0.5, 0.75];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?}");
    score(
        "propagation_chain.inverse_query_decision",
        "inverse_means_match_the_bernoulli_rows",
        "functional_inverse_query.1",
        "InverseMean",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2139 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_draws_ranking decision_reliability.ranking_statement.1 cov.ranking.not_applicable.frequentist.none.l95.ranking_probability_matches_the_tie_share.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn ranking_probability_matches_the_tie_share() {
    let columns = [
        ("A", vec![3.0, 3.0, 2.0, 2.0]),
        ("B", vec![2.0, 1.0, 3.0, 2.0]),
        ("C", vec![1.0, 2.0, 1.0, 2.0]),
    ];
    let n = columns[0].1.len();
    let shared =
        DrawSegment::whole(StreamId::new(20_240, StreamPurpose::Selection, 0, "test_stream"), n);
    let draws = DecisionDraws {
        utility_unit: "utility".into(),
        producer: "test".into(),
        source: SourceParadigm::KnownLaw,
        coupling: CandidateCoupling::SharedSimulation,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: columns
            .iter()
            .map(|(id, utilities)| CandidateDraws {
                id: (*id).to_owned(),
                utilities: utilities.clone(),
                segment: shared.clone(),
            })
            .collect(),
    };
    let ctx = ExecutionContext::for_tests(7);
    let ranked = compile_decision_draws_ranking(
        draws,
        RankingRequest {
            baseline: Some("B".into()),
            top_k: vec![2],
            batch_plan: BatchPlan::SquareRoot,
        },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let probability = |id: &str| {
        ranked
            .statements
            .iter()
            .find(|statement| statement.id == id)
            .unwrap()
            .probability_best
            .value
    };
    let got = vec![probability("A"), probability("B"), probability("C")];
    let want = [7.0 / 12.0, 1.0 / 3.0, 1.0 / 12.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?}");
    score(
        "propagation_chain.decision_draws_ranking",
        "ranking_probability_matches_the_tie_share",
        "decision_reliability.ranking_statement.1",
        "Ranking",
        &got,
    );
}
