//! Fixed compiled design-planning fixtures.
//!
//! Two equally weighted structures, `T -> Y` and the same edge plus `T <-> Y`.
//! The bidirected edge blocks `P(Y | do(T))`. Setting `T` removes that edge, so
//! both mutilated structures are identified. Half the posterior mass is
//! identified before the experiment and all of it after, so the identified-mass
//! gain is `1/2`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::analysis::design_planning_programs::{
    compile_design_ranking, compile_structure_identification,
};
use antecedent_core::{ExecutionContext, QueryId, VariableId};
use antecedent_design::structure_identification::{GraphIdentFlag, GraphPosteriorSample};
use antecedent_design::{
    CandidateDesign, DesignCost, DesignEvaluationContext, DesignObjective, DesignRankConfig,
    DesignRanker, ExperimentPlan,
};
use antecedent_graph::{Admg, DenseNodeId};
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const T: u32 = 0;
const Y: u32 = 1;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn samples() -> Vec<GraphPosteriorSample> {
    let mut plain = Admg::with_variables(2);
    plain.insert_directed(DenseNodeId::from_raw(T), DenseNodeId::from_raw(Y)).unwrap();
    let mut confounded = plain.clone();
    confounded.insert_bidirected(DenseNodeId::from_raw(T), DenseNodeId::from_raw(Y)).unwrap();
    vec![
        GraphPosteriorSample { weight: 1.0, key: 1, graph: plain },
        GraphPosteriorSample { weight: 1.0, key: 2, graph: confounded },
    ]
}

fn score(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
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
    };
    let scope = ScopeFacts {
        row_count: 2,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(n_sim(), |_| compute()) {
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("every_component_within_the_fixture_tolerance");
}

fn flag(value: GraphIdentFlag, want: GraphIdentFlag) -> f64 {
    f64::from(u8::from(value == want))
}

#[doc = "antecedent-calibration-group 2017 once"]
#[doc = "antecedent-calibration-assay capability:design.structure_identification design.structure_identification.product.1 cov.structure_identification.not_applicable.frequentist.none.l95.structure_identification_matches_the_fixture.v2_validation_not_applicable.bidirected"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn structure_identification_matches_the_fixture() {
    let truth = [(1.0, 0.0); 4];
    score(
        "structure_identification_matches_the_fixture",
        "bidirected",
        "design.structure_identification",
        "design.structure_identification.product.1",
        "plain_edge_and_bidirected_edge",
        "StructureIdentification",
        || {
            let ctx = ExecutionContext::for_tests(1);
            let readout =
                compile_structure_identification(samples(), v(T), v(Y), Some(vec![v(T)]), &ctx)
                    .unwrap()
                    .execute(&ctx)
                    .unwrap();
            let identified = readout.posterior.identified.as_ref();
            let intervened = readout.under_intervention.as_deref().unwrap();
            vec![
                flag(identified[0], GraphIdentFlag::Identified),
                flag(identified[1], GraphIdentFlag::Unidentified),
                flag(intervened[0], GraphIdentFlag::Identified),
                flag(intervened[1], GraphIdentFlag::Identified),
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-calibration-group 2018 once"]
#[doc = "antecedent-calibration-assay capability:design.objective_ranking design.objective_ranking.product.1 cov.objective_ranking.not_applicable.frequentist.none.l95.objective_ranking_matches_the_fixture.v2_validation_not_applicable.mass_gain"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn objective_ranking_matches_the_fixture() {
    let truth = [(0.5, 1e-12), (1.0, 0.0)];
    score(
        "objective_ranking_matches_the_fixture",
        "mass_gain",
        "design.objective_ranking",
        "design.objective_ranking.product.1",
        "half_identified_until_treatment_is_set",
        "ObjectiveRanking",
        || {
            let ctx = ExecutionContext::for_tests(3);
            let readout =
                compile_structure_identification(samples(), v(T), v(Y), Some(vec![v(T)]), &ctx)
                    .unwrap()
                    .execute(&ctx)
                    .unwrap();
            let graphs = readout.posterior;
            let flags = readout.under_intervention.unwrap();
            let query = QueryId::from_raw(0);
            let candidates = vec![CandidateDesign::Intervene(ExperimentPlan {
                targets: Arc::from([v(T)]),
                cost: DesignCost::zero(),
                tag: 1,
            })];
            let eval = DesignEvaluationContext::<(), ()> {
                graphs: &graphs,
                effect_width: None,
                model_loglik: None,
                decisions: None,
                query_id_unlock: None,
                env_id_unlock: None,
                identified_under_intervention: Some(&flags),
                graph_features: None,
            };
            let ranker = DesignRanker::new().with_config(DesignRankConfig {
                min_batches: 2,
                max_batches: 4,
                batch_size: 4,
                rank_uncertainty_threshold: 1.0,
            });
            let ranking = compile_design_ranking(
                &ranker,
                DesignObjective::IncreaseIdentificationProbability { query },
                candidates,
                &eval,
                &ctx,
            )
            .unwrap()
            .execute(&eval, &ctx)
            .unwrap();
            vec![ranking.ranked[0].score, ranking.ranked.len() as f64]
        },
        &truth,
    );
}
