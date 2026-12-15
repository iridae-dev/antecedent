//! Lower the permutation falsification of a study's DAG against its retained table into the
//! common six-layer program.
//!
//! The question is a test of the declared structure, not an estimate: the graph's local Markov
//! implications are tested on the rows and their violation count compared with that of random
//! relabellings of the graph's nodes. Nothing is fitted, so the identification layer is the
//! declared graph itself, held as the specified model the verdict is conditional on.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::DataClassification;
use antecedent_core::{
    ByteEstimates, CanonicalWriter, PhysicalEffect, PhysicalOperator, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::Dag;
use antecedent_model::GraphFalsificationConfig;

use crate::analysis::supplied_identity::Canonical;
use crate::error::CausalError;
use crate::planner::lowered::{
    ClaimDemand, Composition, DesignShape, EvidenceDecisionProgram, EvidenceRole,
    EvidenceSourceRef, FunctionalKind, GraphFalsificationLoweredParts, IdentificationLayer,
    LoweredProgram, NonGraphicalIdentification, PhysicalLayer, ProblemTarget, ProgramIdentityScope,
    ScientificProblem, UncertaintyReading,
};
use crate::planner::statistical::{Realization, StatisticalProgram};

/// Domain tag of the declared graph's digest.
const GRAPH_TAG: &str = "antecedent.graph_falsification.graph.v2";
/// Domain tag of the falsification question's digest.
const QUERY_TAG: &str = "antecedent.graph_falsification.query";
/// Plan id and evaluator of the route.
const PLAN_ID: &str = "gcm.graph_falsification";

fn error(message: impl std::fmt::Display) -> CausalError {
    crate::compile_reason!(
        "invalid_argument",
        "{}: {message}",
        antecedent_core::reason_details::graph_falsification::LOWERING
    )
}

/// Digest of the declared DAG: its node count, sorted directed edges and the label of every
/// dense node in dense order (the edges index dense nodes; the labels name the variables).
fn graph_digest(graph: &Dag) -> [u8; 32] {
    let mut writer = CanonicalWriter::new(GRAPH_TAG);
    writer.word(graph.node_count() as u64);
    let edges = graph.directed_edge_pairs_sorted();
    writer.word(edges.len() as u64);
    for (from, to) in edges {
        writer.word(u64::from(from)).word(u64::from(to));
    }
    Canonical::encode(graph.nodes(), &mut writer);
    writer.finish()
}

/// Digest of the question: the declared graph and every control of the test.
fn query_digest(graph: [u8; 32], config: &GraphFalsificationConfig) -> [u8; 32] {
    let mut writer = CanonicalWriter::new(QUERY_TAG);
    writer.bytes(&graph);
    writer
        .text(&config.ci_test)
        .real(config.alpha)
        .real(config.significance)
        .word(config.n_permutations as u64)
        .word(config.min_permutations as u64)
        .word(config.max_ci_tests as u64)
        .word(u64::from(config.ci_replicates));
    match config.max_equivalent_share {
        Some(share) => {
            writer.word(1).real(share);
        }
        None => {
            writer.word(0);
        }
    }
    match config.seed {
        Some(seed) => {
            writer.word(1).word(seed);
        }
        None => {
            writer.word(0);
        }
    }
    writer.finish()
}

/// Lower the falsification of `graph` against `data` under `config`.
///
/// # Errors
///
/// A table whose size overflows the read quote.
pub(crate) fn lower(
    graph: &Dag,
    data: &TabularData,
    config: &GraphFalsificationConfig,
) -> Result<LoweredProgram, CausalError> {
    let graph_id = graph_digest(graph);
    let query = query_digest(graph_id, config);
    let nodes = u32::try_from(graph.node_count()).map_err(|_| error("too many nodes"))?;
    let variables: Vec<VariableId> = (0..nodes).map(VariableId::from_raw).collect();
    let scientific = ScientificProblem {
        runtime_query: None,
        identity_scope: ProgramIdentityScope::Semantic,
        target: ProblemTarget::QueryFunctional {
            kind: FunctionalKind::StructureSearch,
            outcome: None,
            query,
        },
        plan_id: Arc::from(PLAN_ID),
        data: DataClassification::Tabular,
        graph_class: "Dag",
        query_variables: Arc::from(variables),
        source_digest: None,
        support_coordinate: None,
        supported: false,
        support_status: None,
    };
    let identification = IdentificationLayer::NonGraphical(Arc::new(
        NonGraphicalIdentification::SpecifiedModelConditional { model: graph_id },
    ));
    let design = DesignShape::not_design_based(
        "declared DAG; its local Markov implications tested against node relabellings",
    );
    let statistical = StatisticalProgram {
        identifier: None,
        estimator: None,
        realization: Realization::ExactPoint { evaluator: Arc::from(PLAN_ID) },
        models: Arc::from(Vec::new()),
        folds: None,
        resampling: None,
        posterior: None,
        design,
        operators: Arc::from(Vec::new()),
    };
    let evidence = EvidenceDecisionProgram {
        sources: Arc::from(vec![EvidenceSourceRef {
            role: EvidenceRole::Observations,
            digest: None,
        }]),
        composition: Composition::Single,
        decision: None,
        planning: None,
        chain: None,
    };
    let output = (data.row_count() as u64)
        .checked_mul(graph.node_count() as u64)
        .and_then(|cells| cells.checked_mul(8))
        .ok_or_else(|| error("table size overflow"))?;
    let read = PhysicalOperator::declare(PhysicalEffect::Read)
        .estimates(ByteEstimates::absent().with_output(output))
        .build()
        .map_err(error)?;
    let physical = PhysicalLayer { operators: Arc::from(vec![read]), design };
    let claim = ClaimDemand { uncertainty: UncertaintyReading::None, kind: None };
    Ok(GraphFalsificationLoweredParts {
        scientific,
        identification,
        statistical,
        evidence,
        physical,
        claim,
    }
    .finish())
}

#[cfg(test)]
mod identity_tests {
    use std::sync::Arc;

    use antecedent_core::{NodeRef, VariableId};
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_model::GraphFalsificationConfig;

    use super::{graph_digest, query_digest};
    use crate::identity_laws::{bit_exact, injective, ordered_laws, set_laws};

    fn dag(labels: &[u32], edges: &[(u32, u32)]) -> Dag {
        let mut dag = Dag::empty();
        for &label in labels {
            dag.add_node(NodeRef::Static(VariableId::from_raw(label))).unwrap();
        }
        for &(from, to) in edges {
            dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        dag
    }

    #[test]
    fn the_graph_identity_is_its_sorted_edges_and_its_node_labels() {
        let base = graph_digest(&dag(&[0, 1, 2], &[(0, 1), (1, 2)]));
        assert_eq!(base, graph_digest(&dag(&[0, 1, 2], &[(1, 2), (0, 1)])), "edge order");
        assert_ne!(base, graph_digest(&dag(&[0, 1, 2], &[(0, 2), (1, 2)])), "a changed edge");
        assert_ne!(base, graph_digest(&dag(&[0, 1, 7], &[(0, 1), (1, 2)])), "a changed label");
    }

    #[test]
    fn the_query_identity_reads_every_control_by_its_bits() {
        let graph = graph_digest(&dag(&[0, 1], &[(0, 1)]));
        let config = |alpha: f64| GraphFalsificationConfig { alpha, ..Default::default() };
        assert_eq!(query_digest(graph, &config(0.05)), query_digest(graph, &config(0.05)));
        assert_ne!(query_digest(graph, &config(0.05)), query_digest(graph, &config(0.1)));
        assert_ne!(query_digest(graph, &config(0.0)), query_digest(graph, &config(-0.0)));
    }

    /// The DAG of `labels` and `edges`, `None` when the graph refuses an edge (a repeat or a
    /// cycle).
    fn try_dag(labels: &[u32], edges: &[(u32, u32)]) -> Option<Dag> {
        let mut dag = Dag::empty();
        for &label in labels {
            dag.add_node(NodeRef::Static(VariableId::from_raw(label))).ok()?;
        }
        for &(from, to) in edges {
            dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).ok()?;
        }
        Some(dag)
    }

    #[test]
    fn site_graph_falsification_edges_are_a_set_and_labels_are_ordered() {
        // The tested implications read the edge set; the edges index dense nodes, whose labels
        // name the variables in dense order.
        set_laws(&[(0_u32, 1_u32), (1, 2), (0, 2)], |edges| {
            try_dag(&[0, 1, 2], edges).map(|graph| graph_digest(&graph))
        });
        ordered_laws(&[0_u32, 1, 7], |labels| {
            try_dag(labels, &[(0, 1), (1, 2)]).map(|graph| graph_digest(&graph))
        });
    }

    #[test]
    fn site_graph_falsification_query_reads_reals_by_bits_and_options_by_presence() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Key {
            share: Option<u64>,
            seed: Option<u64>,
            empty_graph: bool,
            gcm: bool,
        }

        let graph = graph_digest(&dag(&[0, 1], &[(0, 1)]));
        bit_exact(|alpha| {
            Some(query_digest(graph, &GraphFalsificationConfig { alpha, ..Default::default() }))
        });
        bit_exact(|significance| {
            Some(query_digest(
                graph,
                &GraphFalsificationConfig { significance, ..Default::default() },
            ))
        });
        bit_exact(|share| {
            Some(query_digest(
                graph,
                &GraphFalsificationConfig {
                    max_equivalent_share: Some(share),
                    ..Default::default()
                },
            ))
        });
        let base = Key { share: None, seed: None, empty_graph: false, gcm: false };
        let cases = [
            base,
            base,
            Key { share: Some(0.0_f64.to_bits()), ..base },
            Key { seed: Some(0), ..base },
            Key { share: Some(0.0_f64.to_bits()), seed: Some(0), ..base },
            Key { empty_graph: true, ..base },
            Key { gcm: true, ..base },
        ];
        injective(
            &cases,
            |key| *key,
            |key| {
                if key.empty_graph {
                    return Some(query_digest(
                        graph_digest(&dag(&[0, 1], &[])),
                        &GraphFalsificationConfig::default(),
                    ));
                }
                Some(query_digest(
                    graph,
                    &GraphFalsificationConfig {
                        max_equivalent_share: key.share.map(f64::from_bits),
                        seed: key.seed,
                        ci_test: if key.gcm {
                            Arc::from("gcm")
                        } else {
                            GraphFalsificationConfig::default().ci_test
                        },
                        ..Default::default()
                    },
                ))
            },
        );
    }
}
