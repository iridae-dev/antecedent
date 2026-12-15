//! Lower a fitted-model operation of a prepared study into the common six-layer program.
//!
//! The operation reads the mechanisms the study's mechanism program fits on the study's own
//! graph and table. Its program is keyed by the study's own lowered program, the mechanism
//! program's label and the operation's canonical encoding, so two operations, or one operation
//! on two studies, have different identities while the study's own program is unchanged. Edge
//! strengths and the do-contrast lower to the attribution family (`FittedModelAttribution`,
//! unit `structural.fitted_model_attribution`); the do-samplers, the evaluation and the nested
//! counterfactual to the simulation family (`FittedModelSimulation`, unit
//! `structural.fitted_model_simulation`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::DataClassification;
use antecedent_core::{
    ByteEstimates, CanonicalEncode, CanonicalWriter, ModelOperation, PhysicalEffect,
    PhysicalOperator, SemanticDigest,
};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::Dag;

use crate::analysis::supplied_identity::Canonical;
use crate::error::CausalError;
use crate::planner::lowered::{
    ClaimDemand, Composition, DesignShape, EvidenceDecisionProgram, EvidenceRole,
    EvidenceSourceRef, FunctionalKind, IdentificationLayer, LoweredProgram,
    ModelOperationLoweredParts, NonGraphicalIdentification, PhysicalLayer, ProblemTarget,
    ProgramIdentityScope, ScientificProblem, UncertaintyReading,
};
use crate::planner::statistical::{Realization, StatisticalProgram};

/// Domain tag of an operation's question digest.
const QUERY_TAG: &str = "antecedent.model_operation.query";
/// Domain tag of the fitted model's digest.
const MODEL_TAG: &str = "antecedent.model_operation.model.v2";

fn error(message: impl std::fmt::Display) -> CausalError {
    crate::compile_reason!("invalid_argument", "model_operation.lowering: {message}")
}

/// What the operation is lowered under: the study it reads and the mechanism program it fits.
pub(crate) struct OperationSource<'a> {
    /// The study's own lowered program, when it has one.
    pub(crate) study_program: Option<SemanticDigest>,
    /// Label of the mechanism program fitted on the study's graph.
    pub(crate) mechanism_program: &'a str,
    /// The study's graph.
    pub(crate) graph: &'a Dag,
    /// The study's table.
    pub(crate) data: &'a TabularData,
}

fn model_digest(source: &OperationSource<'_>) -> [u8; 32] {
    let mut writer = CanonicalWriter::new(MODEL_TAG);
    writer.text(source.mechanism_program);
    writer.word(source.graph.node_count() as u64);
    let edges = source.graph.directed_edge_pairs_sorted();
    writer.word(edges.len() as u64);
    for (from, to) in edges {
        writer.word(u64::from(from)).word(u64::from(to));
    }
    // The edges index dense nodes; each dense node's label names the variable it fits.
    Canonical::encode(source.graph.nodes(), &mut writer);
    writer.finish()
}

fn query_digest(source: &OperationSource<'_>, operation: &ModelOperation) -> [u8; 32] {
    let mut writer = CanonicalWriter::new(QUERY_TAG);
    match source.study_program {
        Some(program) => {
            writer.word(1).bytes(program.as_bytes());
        }
        None => {
            writer.word(0);
        }
    }
    writer.text(source.mechanism_program);
    operation.encode(&mut writer);
    writer.finish()
}

/// Lower `operation` on the study `source` describes.
///
/// # Errors
///
/// A table whose size overflows the read quote.
pub(crate) fn lower(
    source: &OperationSource<'_>,
    operation: &ModelOperation,
) -> Result<LoweredProgram, CausalError> {
    let attribution = operation.is_attribution();
    let model = model_digest(source);
    let scientific = ScientificProblem {
        runtime_query: None,
        identity_scope: ProgramIdentityScope::Semantic,
        target: ProblemTarget::QueryFunctional {
            kind: if attribution {
                FunctionalKind::Attribution
            } else {
                FunctionalKind::Simulation
            },
            outcome: None,
            query: query_digest(source, operation),
        },
        plan_id: Arc::from(format!("gcm.model_operation.{}", operation.as_str())),
        data: DataClassification::Tabular,
        graph_class: "Dag",
        query_variables: Arc::from(operation.variables()),
        source_digest: None,
        support_coordinate: None,
        supported: false,
        support_status: None,
    };
    let identification = IdentificationLayer::NonGraphical(Arc::new(
        NonGraphicalIdentification::SpecifiedModelConditional { model },
    ));
    let design = DesignShape::not_design_based(
        "mechanisms fitted on the study's declared DAG; the answer is a statement about them",
    );
    let statistical = StatisticalProgram {
        identifier: None,
        estimator: None,
        realization: Realization::ExactPoint {
            evaluator: Arc::from(format!("gcm.model_operation.{}", operation.as_str())),
        },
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
    let output = (source.data.row_count() as u64)
        .checked_mul(source.graph.node_count() as u64)
        .and_then(|cells| cells.checked_mul(8))
        .ok_or_else(|| error("table size overflow"))?;
    let read = PhysicalOperator::declare(PhysicalEffect::Read)
        .estimates(ByteEstimates::absent().with_output(output))
        .build()
        .map_err(error)?;
    let physical = PhysicalLayer { operators: Arc::from(vec![read]), design };
    let claim = ClaimDemand { uncertainty: UncertaintyReading::None, kind: None };
    Ok(ModelOperationLoweredParts {
        attribution,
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
mod site_tests {
    use antecedent_core::{
        ArrowStrengthsTarget, ModelOperation, NodeRef, PopulationDoContrastTarget, SemanticDigest,
        VariableId,
    };
    use antecedent_data::TabularData;
    use antecedent_graph::{Dag, DenseNodeId};

    use super::{OperationSource, model_digest, query_digest};
    use crate::identity_laws::{injective, ordered_laws, set_laws};

    /// The DAG of `labels` and `edges`, `None` when the graph refuses an edge.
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

    fn table() -> TabularData {
        TabularData::from_f64_columns([("a", &[0.0, 1.0][..])]).expect("a one-column table")
    }

    fn model(mechanisms: &str, graph: &Dag) -> [u8; 32] {
        let data = table();
        model_digest(&OperationSource {
            study_program: None,
            mechanism_program: mechanisms,
            graph,
            data: &data,
        })
    }

    #[test]
    fn site_model_operation_model_edges_are_a_set_and_labels_are_ordered() {
        // The mechanisms are fitted on the edge set; the edges index dense nodes, whose labels
        // name the fitted variables in dense order.
        set_laws(&[(0_u32, 1_u32), (1, 2), (0, 2)], |edges| {
            try_dag(&[0, 1, 2], edges).map(|graph| model("gcm", &graph))
        });
        ordered_laws(&[0_u32, 1, 7], |labels| {
            try_dag(labels, &[(0, 1), (1, 2)]).map(|graph| model("gcm", &graph))
        });
    }

    #[test]
    fn site_model_operation_query_frames_the_study_the_label_and_the_operation() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Key {
            program: Option<u8>,
            label: &'static str,
            delta: Option<u64>,
        }

        let graph = try_dag(&[0, 1], &[(0, 1)]).expect("a two-node DAG");
        let data = table();
        let query =
            |program: Option<SemanticDigest>, mechanisms: &str, operation: &ModelOperation| {
                query_digest(
                    &OperationSource {
                        study_program: program,
                        mechanism_program: mechanisms,
                        graph: &graph,
                        data: &data,
                    },
                    operation,
                )
            };
        let contrast = |delta: f64| {
            ModelOperation::PopulationDoContrast(PopulationDoContrastTarget {
                parent: VariableId::from_raw(0),
                child: VariableId::from_raw(1),
                delta,
                max_units: None,
                seed: 7,
            })
        };
        let base = Key { program: Some(1), label: "gcm", delta: None };
        let cases = [
            base,
            base,
            Key { program: None, ..base },
            Key { program: Some(2), ..base },
            Key { label: "gcm.v2", ..base },
            Key { delta: Some(1.0_f64.to_bits()), ..base },
            Key { delta: Some(0.5_f64.to_bits()), ..base },
        ];
        injective(
            &cases,
            |key| *key,
            |key| {
                let operation = match key.delta {
                    Some(bits) => contrast(f64::from_bits(bits)),
                    None => ModelOperation::ArrowStrengths(ArrowStrengthsTarget),
                };
                Some(query(
                    key.program.map(|byte| SemanticDigest::from_bytes([byte; 32])),
                    key.label,
                    &operation,
                ))
            },
        );
    }
}
