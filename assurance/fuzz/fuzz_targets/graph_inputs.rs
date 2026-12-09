//! Fuzz graph construction from byte-decoded edge lists over a small node set: ADMGs, DAGs,
//! temporal DAGs, graph selection diagrams and the transported-policy selection diagram.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

#[path = "../common/invariants.rs"]
mod invariants;

use antecedent_core::{Lag, NodeRef, VariableId};
use antecedent_design::transported_policy::{self, MechanismStatus, ModelMechanism};
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram, TemporalDag};
use libfuzzer_sys::fuzz_target;

const MAX_NODES: u32 = 16;
const MAX_EDGES: usize = 64;

fuzz_target!(|data: &[u8]| {
    let Some((&first, rest)) = data.split_first() else {
        return;
    };
    let n = u32::from(first) % MAX_NODES + 1;
    let pairs: Vec<(u32, u32, u8)> = rest
        .chunks(3)
        .take(MAX_EDGES)
        .filter(|c| c.len() == 3)
        .map(|c| (u32::from(c[0]) % (n + 1), u32::from(c[1]) % (n + 1), c[2]))
        .collect();

    let mut admg = Admg::with_variables(n);
    let mut dag = Dag::with_variables(n);
    for &(a, b, kind) in &pairs {
        let (a, b) = (DenseNodeId::from_raw(a), DenseNodeId::from_raw(b));
        let _ = dag.insert_directed(a, b);
        if kind % 2 == 0 {
            let _ = admg.insert_directed(a, b);
        } else {
            let _ = admg.insert_bidirected(a, b);
        }
    }
    let _ = admg.validate();
    let _ = dag.validate();
    let _ = Admg::from_dag(&dag);
    let _ = admg.directed_part();

    let mut temporal = TemporalDag::empty();
    let mut ids = Vec::new();
    for v in 0..n.min(8) {
        for lag in 0..2usize {
            if let Ok(id) = temporal.add_lagged(VariableId::from_raw(v), Lag::from_raw(lag as u32))
            {
                ids.push(id);
            }
        }
    }
    for &(a, b, _) in &pairs {
        if let (Some(&from), Some(&to)) = (ids.get(a as usize), ids.get(b as usize)) {
            let _ = temporal.insert_directed(from, to);
        }
    }
    let _ = temporal.edges().count();

    let targets: Vec<VariableId> =
        rest.iter().take(8).map(|&b| VariableId::from_raw(u32::from(b) % (n + 1))).collect();
    if let Ok(diagram) = SelectionDiagram::try_new(admg, targets) {
        let _ = diagram.mechanism_may_differ(VariableId::from_raw(0));
    }
    let _ = SelectionDiagram::try_new(
        Admg::from_nodes(&[NodeRef::Static(VariableId::from_raw(0))])
            .unwrap_or_else(|_| Admg::empty()),
        Vec::<VariableId>::new(),
    );

    let mechanisms: Vec<(ModelMechanism, MechanismStatus)> = rest
        .iter()
        .take(8)
        .map(|&b| {
            let mechanism = match b % 4 {
                0 => ModelMechanism::InitialState,
                1 => ModelMechanism::Transition { action: usize::from(b >> 2) },
                2 => ModelMechanism::Observation { action: usize::from(b >> 2) },
                _ => ModelMechanism::Utility,
            };
            let status =
                if b & 0x80 == 0 { MechanismStatus::Invariant } else { MechanismStatus::Shifted };
            (mechanism, status)
        })
        .collect();
    let design_diagram = transported_policy::SelectionDiagram {
        source_population: "source".to_owned(),
        target_population: "target".to_owned(),
        mechanisms,
    };
    invariants::checked_hex(&design_diagram.identity_hex());
});
