//! The compiled planning and ranking programs and the direct kernel entries they replace give
//! the same results on the kernels' own fixtures.
//!
//! Each compiled program calls the same kernel with the same inputs, so every report, plan,
//! ranking and flag is compared whole (`PartialEq` where the type has it, and the `Debug`
//! rendering, which distinguishes every `f64` bit pattern but NaN payloads). Each family also
//! reaches a hand-derived or independently computed value through the compiled route, and
//! names its route and support unit.
//!
//! These results carry no sampling interval, so there is no calibration basis to compare.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "the bits are compared exactly")]

#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod common;

use std::sync::Arc;

use antecedent::analysis::design_planning_programs::{
    compile_design_ranking, compile_graph_identification, compile_structure_identification,
};
use antecedent_core::{ExecutionContext, QueryId, VariableId};
use antecedent_design::structure_identification::{
    GraphIdentFlag, GraphPosteriorSample, identified_under_intervention, identifies,
    structure_posterior,
};
use antecedent_design::{
    CandidateDesign, DesignCost, DesignEvaluationContext, DesignObjective, DesignRankConfig,
    DesignRanker, ExperimentPlan,
};
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_prob::WeightedGraphSamples;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

/// The compiled program names its family as its route and reads the support decision of the
/// family's unit.
macro_rules! assert_route {
    ($plan:expr, $route:literal, $unit:literal) => {{
        assert_eq!($plan.lowered().route(), $route);
        let support = $plan.plan_view().unit_support().expect("the route is bound to a unit");
        assert_eq!(support.unit(), $unit);
    }};
}

// --- identification repair (repair_facade.rs back-door fixture) ------------------------------

const T: u32 = 0;
const Y: u32 = 1;

// --- study addition planning (study_planning_lifecycle.rs R-443 Figure 1(c,d)) ---------------

// --- z-transport evidence planning (z_transport_planner.rs measuring fixture) ----------------

// --- structure identification and design ranking ---------------------------------------------

/// Two structures over T -> Y: without confounding (identified) and with T <-> Y (not
/// identified until an experiment sets T).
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

#[test]
fn compiled_structure_identification_equals_the_id_algorithm_on_each_structure() {
    antecedent::evidence_unit!("capability", "planning.structure_identification");
    let ctx = ctx();
    let samples = samples();
    let single = compile_graph_identification(samples[1].graph.clone(), v(T), v(Y), &ctx).unwrap();
    assert_route!(single, "StructureIdentification", "planning.structure_identification");
    assert_eq!(single.execute(&ctx).unwrap(), identifies(&samples[1].graph, v(T), v(Y)).unwrap());

    let plan =
        compile_structure_identification(samples.clone(), v(T), v(Y), Some(vec![v(T)]), &ctx)
            .unwrap();
    assert_route!(plan, "StructureIdentification", "planning.structure_identification");
    let compiled = plan.execute(&ctx).unwrap();
    assert_eq!(compiled.posterior, structure_posterior(&samples, v(T), v(Y)).unwrap());
    assert_eq!(
        compiled.under_intervention.as_deref(),
        Some(identified_under_intervention(&samples, v(T), v(Y), &[v(T)]).unwrap().as_slice())
    );
    // Hand derivation: T <-> Y blocks identification of P(Y | do(T)); setting T removes the
    // bidirected edge at T, so both mutilated structures identify.
    assert_eq!(
        compiled.posterior.identified.as_ref(),
        [GraphIdentFlag::Identified, GraphIdentFlag::Unidentified]
    );
    assert_eq!(
        compiled.under_intervention.as_deref(),
        Some([GraphIdentFlag::Identified, GraphIdentFlag::Identified].as_slice())
    );
}

#[test]
fn compiled_design_ranking_equals_the_direct_ranker_and_scores_the_identified_mass_gain() {
    antecedent::evidence_unit!("capability", "planning.design_ranking");
    let ctx = ExecutionContext::for_tests(3);
    let readout = compile_structure_identification(samples(), v(T), v(Y), Some(vec![v(T)]), &ctx)
        .unwrap()
        .execute(&ctx)
        .unwrap();
    let graphs: WeightedGraphSamples = readout.posterior;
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
    let objective = DesignObjective::IncreaseIdentificationProbability { query };
    let direct = ranker.rank_kernel(&objective, &candidates, &eval, &ctx).unwrap();
    let plan = compile_design_ranking(&ranker, objective, candidates, &eval, &ctx).unwrap();
    assert_route!(plan, "DesignRanking", "planning.design_ranking");
    let compiled = plan.execute(&eval, &ctx).unwrap();
    assert_eq!(format!("{compiled:?}"), format!("{direct:?}"));
    // Hand derivation: half the posterior mass is identified today; the experiment on T
    // identifies both structures, so the identified mass rises from 1/2 to 1.
    assert!((compiled.ranked[0].score - 0.5).abs() < 1e-12);

    // A ranking compiled for one posterior is not executed under another.
    let other = WeightedGraphSamples::new(
        vec![1.0, 3.0],
        vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
        vec![1, 2],
    )
    .unwrap();
    let changed = DesignEvaluationContext::<(), ()> { graphs: &other, ..eval };
    assert!(plan.execute(&changed, &ctx).is_err());
}

// --- choice study ranking --------------------------------------------------------------------

// --- program identities ----------------------------------------------------------------------
