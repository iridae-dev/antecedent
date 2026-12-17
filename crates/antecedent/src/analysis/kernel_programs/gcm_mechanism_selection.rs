//! Mechanism selection of a graphical causal model as a compiled program family.
//!
//! A DAG, the candidate families and the selection options (per-node constraints and the
//! validation-split design) are everything the selection reads besides the rows. Compiling
//! them binds their digest into a six-layer program under the `GcmMechanismSelection` route.
//! Running passes the support gate of the route's unit and then selects and fits each node's
//! mechanism with `MechanismRegistry::assign_and_fit_with_in_kernel` under the caller's execution
//! context, the call the direct entry makes, so the fitted model and the selection record are
//! the direct path's.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::DataClassification;
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_data::TabularData;
use antecedent_graph::Dag;
use antecedent_model::{MechanismFamily, MechanismRegistry, SelectionOptions, ValidationSplits};

use super::{KernelProgram, KernelProgramShape, KernelRealization};
use crate::analysis::Study;
use crate::analysis::supplied_identity::{Canonical, Digest};
use crate::analysis::supplied_terminal::table_identity;
use crate::error::CausalError;
use crate::gcm::FittedGcm;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, FunctionalKind, LoweredProgram, ProgramCell, UncertaintyReading,
};

const MECHANISM_SELECTION: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::GcmMechanismSelection,
    plan_id: "gcm.mechanism_selection",
    functional: FunctionalKind::PropagatedChain,
    evaluator: "gcm_mechanism_selection_held_out_score",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::Observations,
    graph_class: "dag",
    data: DataClassification::Tabular,
    design: "each node's candidate families scored on the same held-out folds of one table",
};

/// The declared selection: the graph, the registry and the options, over the rows it reads.
#[derive(Clone, Debug)]
struct SelectionInput<'a> {
    graph: Dag,
    data: &'a TabularData,
    registry: MechanismRegistry,
    options: SelectionOptions,
    /// Whether the caller declared its own registry and options.
    custom: bool,
}

/// A compiled mechanism selection: the declaration and the program that binds it.
#[derive(Clone, Debug)]
pub struct CompiledGcmMechanismSelection<'a> {
    program: KernelProgram<SelectionInput<'a>>,
}

/// Write the families of a candidate list by their registry ids, in listing order.
fn encode_families(writer: &mut CanonicalWriter, families: &[MechanismFamily]) {
    writer.word(families.len() as u64);
    for family in families {
        writer.text(family.id());
    }
}

/// The canonical bytes of the declared selection: the node labels and sorted directed edges
/// of the graph, the identity of the rows it reads, the candidate families of each node type
/// in their listing order (ties keep it), then the options: the per-node constraints in
/// variable order and the validation-split design.
fn canonical(
    graph: &Dag,
    data: &TabularData,
    registry: &MechanismRegistry,
    options: &SelectionOptions,
    custom: bool,
) -> Vec<u8> {
    let mut writer = CanonicalWriter::new("antecedent.gcm.mechanism_selection.v2");
    writer.word(u64::from(custom));
    writer.word(graph.node_count() as u64);
    let edges = graph.directed_edge_pairs_sorted();
    writer.word(edges.len() as u64);
    for (from, to) in edges {
        writer.word(u64::from(from)).word(u64::from(to));
    }
    Canonical::encode(graph.nodes(), &mut writer);
    // The rows the selection scores candidates on: a different table is a different program.
    Canonical::encode(&Digest(table_identity(data)), &mut writer);
    for families in [&registry.continuous, &registry.discrete] {
        encode_families(&mut writer, families);
    }
    // The constraints are keyed by variable (a repeat is refused when the selection runs); each
    // keeps the listing order of its families.
    let constraints: Vec<_> = options
        .constraints
        .iter()
        .map(|(variable, constraint)| {
            (
                *variable,
                constraint
                    .allowed
                    .as_ref()
                    .map(|allowed| allowed.iter().map(|family| family.id()).collect::<Vec<&str>>()),
                constraint.excluded.iter().map(|family| family.id()).collect::<Vec<&str>>(),
                constraint.required.map(MechanismFamily::id),
            )
        })
        .collect();
    writer.sorted_set(constraints, |writer, (variable, allowed, excluded, required)| {
        Canonical::encode(variable, writer);
        match allowed {
            Some(allowed) => {
                writer.word(1).texts(allowed);
            }
            None => {
                writer.word(0);
            }
        }
        writer.texts(excluded);
        match required {
            Some(family) => {
                writer.word(1).text(family);
            }
            None => {
                writer.word(0);
            }
        }
    });
    match options.splits {
        ValidationSplits::Shuffled | ValidationSplits::Clustered => {
            writer.text(options.splits.id());
        }
        ValidationSplits::TimeOrdered { purge } => {
            writer.text(options.splits.id()).word(purge as u64);
        }
    }
    writer.finish().to_vec()
}

impl Study {
    /// Compile the selection and fit of one mechanism per node of `graph` on `data` under the
    /// `GcmMechanismSelection` route. `selection` names the registry and options when the
    /// caller declared its own, and otherwise the standard registry and the default options
    /// are declared. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_gcm_mechanism_selection<'a>(
        graph: Dag,
        data: &'a TabularData,
        selection: Option<(&MechanismRegistry, &SelectionOptions)>,
        ctx: &ExecutionContext,
    ) -> Result<CompiledGcmMechanismSelection<'a>, CausalError> {
        let custom = selection.is_some();
        let (registry, options) = match selection {
            Some((registry, options)) => (registry.clone(), options.clone()),
            None => (MechanismRegistry::standard(), SelectionOptions::default()),
        };
        let bytes = canonical(&graph, data, &registry, &options, custom);
        let program = KernelProgram::compile(
            &MECHANISM_SELECTION,
            SelectionInput { graph, data, registry, options, custom },
            &bytes,
            ctx,
        )?;
        Ok(CompiledGcmMechanismSelection { program })
    }
}

impl CompiledGcmMechanismSelection<'_> {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate, select and fit each node's mechanism on the declared graph and
    /// rows, polling the caller's cancellation, as `fit_gcm_polled` does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the unit is not
    /// supported, the fitting failures of the selection, and cancellation before a node,
    /// candidate or validation fold.
    pub fn fit(&self, ctx: &ExecutionContext) -> Result<FittedGcm, CausalError> {
        let publication = self.program.gate(ctx).map_err(CausalError::from)?;
        let input = self.program.input();
        publication.finish(crate::gcm::fit_declared_selection(
            input.graph.clone(),
            input.data,
            &input.registry,
            &input.options,
            input.custom,
            ctx,
        ))
    }
}

#[cfg(test)]
mod fa7_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn fa7_family_lists_keep_order_multiplicity_and_registry_roles() {
        let a = MechanismFamily::LinearGaussian;
        let b = MechanismFamily::Constant;
        let cases = [
            (vec![a, b], vec![a]),
            (vec![b, a], vec![a]),
            (vec![a, b], vec![b]),
            (vec![a], vec![a, b]),
            (vec![a, a], vec![a]),
            (vec![], vec![a]),
        ];
        let graph = Dag::with_variables(1);
        let data = TabularData::from_f64_columns([("x", &[0.0, 1.0][..])]).unwrap();
        let options = SelectionOptions::default();
        let key = |(continuous, discrete): &(Vec<MechanismFamily>, Vec<MechanismFamily>)| {
            (
                continuous.iter().map(|x| x.id()).collect::<Vec<_>>(),
                discrete.iter().map(|x| x.id()).collect::<Vec<_>>(),
            )
        };
        let digest = |(continuous, discrete): &(Vec<MechanismFamily>, Vec<MechanismFamily>)| {
            let registry = MechanismRegistry {
                continuous: Arc::from(continuous.clone()),
                discrete: Arc::from(discrete.clone()),
            };
            canonical(&graph, &data, &registry, &options, true)
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }

        let constraint = |allowed: bool| SelectionOptions {
            constraints: vec![(
                antecedent_core::VariableId::from_raw(0),
                antecedent_model::NodeFamilyConstraint {
                    allowed: allowed.then(|| Arc::<[MechanismFamily]>::from([a])),
                    excluded: if allowed {
                        Arc::<[MechanismFamily]>::from([])
                    } else {
                        Arc::<[MechanismFamily]>::from([a])
                    },
                    required: None,
                },
            )],
            ..SelectionOptions::default()
        };
        let registry = MechanismRegistry::standard();
        assert_ne!(
            canonical(&graph, &data, &registry, &constraint(true), true),
            canonical(&graph, &data, &registry, &constraint(false), true)
        );
    }

    #[test]
    fn constraints_of_one_variable_do_not_take_the_listed_order() {
        // A repeated variable is refused when the selection runs, but the refused program's
        // identity is the same whichever constraint was listed first.
        let a = MechanismFamily::LinearGaussian;
        let graph = Dag::with_variables(1);
        let data = TabularData::from_f64_columns([("x", &[0.0, 1.0][..])]).unwrap();
        let registry = MechanismRegistry::standard();
        let variable = antecedent_core::VariableId::from_raw(0);
        let required = |family| antecedent_model::NodeFamilyConstraint {
            allowed: None,
            excluded: Arc::<[MechanismFamily]>::from([]),
            required: family,
        };
        let digest = |constraints: Vec<_>| {
            let options = SelectionOptions { constraints, ..SelectionOptions::default() };
            canonical(&graph, &data, &registry, &options, true)
        };
        let forward = digest(vec![(variable, required(Some(a))), (variable, required(None))]);
        let backward = digest(vec![(variable, required(None)), (variable, required(Some(a)))]);
        assert_eq!(forward, backward);
        assert_ne!(forward, digest(vec![(variable, required(None))]));
    }
}
