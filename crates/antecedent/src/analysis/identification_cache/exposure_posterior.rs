//! Identification caches of the transport and interference queries over a graph posterior.
//!
//! A `TransportQuery` reads a selection diagram, so every atom of a Dag, Admg or `TemporalAdmg`
//! posterior is run through sID on its own graph with the declared selection targets: the
//! atom is identified when sID certifies a formula, and it is unidentified mass when sID
//! does not. An atom of a Cpdag or Pag posterior names a class of selection diagrams, so it
//! is run through the class envelope of sID (every DAG completion of a Cpdag, every ADMG
//! sharing the m-separation model of a MAG completion of a Pag): the atom is identified when
//! some member certifies a formula, and the members the class leaves uncertified are
//! disclosed on the atom. An `InterferenceQuery` is identified by the known assignment mechanism and the
//! exposure mapping, so no edge of any atom enters the identification: every atom that is a
//! member of the posterior's graph class carries the one design identification, and an atom
//! that is not a member (a cyclic mask, an unreadable mark) is unidentified mass.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{ExecutionContext, InterferenceQuery, TransportQuery, VariableId};
use antecedent_discovery::adjacency_mask::{
    admg_from_adjacency_mask, cpdag_from_adjacency_mask, dag_from_adjacency_mask,
    pag_from_adjacency_mask,
};
use antecedent_discovery::{AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind};
use antecedent_expr::IdentifiedEstimand;
use antecedent_graph::{Admg, SelectionDiagram};
use antecedent_identify::{
    ClassTransportEnvelope, IdentificationResult, TransportIdentification, TransportIdentifier,
};
use antecedent_prob::GraphIdentFlag;

use super::{
    CachedGraphPosteriorAtomIdentification, CachedGraphPosteriorIdentification,
    collect_graph_posterior_atoms, identify_unique_adjacency_masks, map_posterior_graphs,
};
use crate::error::CausalError;

/// Refuse a posterior that carries DBN lag structure: a static exposure query reads the
/// contemporaneous masks alone, which would drop every lagged parent.
fn refuse_lagged_atoms(posterior: &GraphPosterior) -> Result<(), CausalError> {
    if posterior.lag_masks().is_some() || posterior.max_lag().is_some() {
        return Err(CausalError::Unsupported {
            message: "a static transport or interference query over a graph posterior requires \
                      static atoms; this posterior carries DBN lag structure",
        });
    }
    Ok(())
}

/// The selection-diagram carrier of one atom: the atom's ADMG, with a DAG atom read as the
/// ADMG with no bidirected edge.
fn atom_admg(mask: &AdjacencyMask, n_vars: usize, kind: GraphPosteriorAtomKind) -> Option<Admg> {
    match kind {
        GraphPosteriorAtomKind::Dag => {
            let dag = dag_from_adjacency_mask(mask, n_vars).ok()?;
            Admg::from_dag(&dag).ok()
        }
        GraphPosteriorAtomKind::Admg | GraphPosteriorAtomKind::TemporalAdmg => {
            admg_from_adjacency_mask(mask, n_vars).ok()
        }
        _ => None,
    }
}

/// One atom's sID proof: the certified formula and the identification it states.
type TransportAtom = (IdentifiedEstimand, IdentificationResult, Arc<TransportIdentification>);

/// Run sID on the selection diagram of one atom. `None` when the atom is not a member of
/// the graph class, the diagram does not build, or no formula is certified. Errors propagate.
fn transport_atom(
    mask: &AdjacencyMask,
    n_vars: usize,
    kind: GraphPosteriorAtomKind,
    query: &TransportQuery,
    selection_targets: &[VariableId],
    ctx: &ExecutionContext,
) -> Result<Option<TransportAtom>, CausalError> {
    let Some(admg) = atom_admg(mask, n_vars, kind) else { return Ok(None) };
    let Ok(diagram) = SelectionDiagram::try_new(admg, selection_targets.to_vec()) else {
        return Ok(None);
    };
    let identified =
        TransportIdentifier::new().identify_with_context_kernel(&diagram, query, ctx)?;
    if !matches!(identified, TransportIdentification::Transportable { .. }) {
        return Ok(None);
    }
    let Some((identification, estimand)) =
        crate::Study::transport_posterior_atom(query, &identified)
    else {
        return Ok(None);
    };
    Ok(Some((estimand, identification, Arc::new(identified))))
}

/// Stable code of the disclosure a class atom carries about the members of its class.
pub(crate) const TRANSPORT_CLASS_ATOM_CODE: &str = "identify.graph_posterior.transport_class_atom";

/// The atom a class envelope of sID outcomes states: the first member that certifies a formula
/// the trial-to-target weighting can evaluate stands for the atom (every evaluable member
/// reads the one transported contrast), else the first certified member, else nothing. The
/// members the class leaves uncertified are disclosed on the atom's identification.
fn class_envelope_atom<G>(
    class: &ClassTransportEnvelope<G>,
    query: &TransportQuery,
) -> Option<TransportAtom> {
    let envelope = &class.envelope;
    let certified = |index: usize| {
        crate::analysis::execute::identification_status_ok_for_case(
            envelope.cases[index].result.status,
        ) && matches!(class.proofs[index], TransportIdentification::Transportable { .. })
    };
    if class.proofs.len() != envelope.cases.len() {
        return None;
    }
    let representative = (0..class.proofs.len())
        .find(|&index| {
            certified(index) && crate::analysis::execute::ipw_estimable(&class.proofs[index])
        })
        .or_else(|| (0..class.proofs.len()).find(|&index| certified(index)))?;
    let proof = &class.proofs[representative];
    let (mut identification, estimand) = crate::Study::transport_posterior_atom(query, proof)?;
    // Members that certify different formulas leave the class partially identified, as they
    // do on a supplied class; the weighting reads each formula through its certificate, so the
    // identified set over the evaluated members is the one transported contrast.
    if envelope.status == antecedent_identify::IdentificationStatus::PartiallyIdentified {
        identification.status = antecedent_identify::IdentificationStatus::PartiallyIdentified;
    }
    let evaluable = (0..class.proofs.len())
        .filter(|&index| {
            certified(index) && crate::analysis::execute::ipw_estimable(&class.proofs[index])
        })
        .count();
    identification.diagnostics.push(
        antecedent_core::Diagnostic::new(
            TRANSPORT_CLASS_ATOM_CODE,
            antecedent_core::DiagnosticKind::Scientific,
            antecedent_core::DiagnosticSeverity::Info,
            format!(
                "this atom stands for a class of selection diagrams: {} case(s), {} certified \
                 and {} evaluable by the trial-to-target weighting; identified_weight={}, \
                 unidentified_weight={}; completion weights are enumeration weights, not \
                 posterior probabilities",
                envelope.cases.len(),
                (0..class.proofs.len()).filter(|&index| certified(index)).count(),
                evaluable,
                envelope.identified_weight.0,
                envelope.unidentified_weight.0,
            ),
        )
        .with_fields([
            ("cases", envelope.cases.len().to_string()),
            ("identified_weight", envelope.identified_weight.0.to_string()),
            ("unidentified_weight", envelope.unidentified_weight.0.to_string()),
        ]),
    );
    Some((estimand, identification, Arc::new(proof.clone())))
}

/// Run sID on the class of selection diagrams one Cpdag or Pag atom stands for. `None` when
/// the atom is not a member of the class, the class does not build, or no member certifies a
/// formula.
fn class_transport_atom(
    posterior: &GraphPosterior,
    index: usize,
    query: &TransportQuery,
    selection_targets: &[VariableId],
    ctx: &ExecutionContext,
) -> Result<Option<TransportAtom>, CausalError> {
    let mask = &posterior.atoms()[index];
    let n_vars = posterior.n_vars();
    let identifier = crate::strategy_table::class_identifier_in_context(Some(ctx));
    match posterior.atom_kind() {
        GraphPosteriorAtomKind::Cpdag => {
            let Ok(cpdag) = cpdag_from_adjacency_mask(mask, n_vars) else { return Ok(None) };
            let class =
                identifier.identify_cpdag_transport_envelope(&cpdag, selection_targets, query)?;
            Ok(class_envelope_atom(&class, query))
        }
        GraphPosteriorAtomKind::Pag => {
            let mark = posterior.mark_atom(index);
            let Ok(pag) = pag_from_adjacency_mask(mask, &mark, n_vars) else { return Ok(None) };
            let class =
                identifier.identify_pag_transport_envelope(&pag, selection_targets, query)?;
            Ok(class_envelope_atom(&class, query))
        }
        _ => Ok(None),
    }
}

/// Identify every atom of a transport posterior with sID on its own selection diagram.
///
/// An atom with a certified formula is an identified atom that retains the formula; an atom
/// sID does not certify (a population-varying outcome ancestor in a graph that needs general
/// c-component recursion, or a missing source experiment) stays in the samples as
/// unidentified mass. An atom of a Cpdag or Pag posterior is identified through the class
/// envelope of its selection diagrams, as above.
///
/// # Errors
///
/// A posterior whose lag template cannot be bound to the named trial columns, or cancellation.
pub(crate) fn build_transport_graph_posterior_identification_cache(
    posterior: &GraphPosterior,
    query: &TransportQuery,
    selection_targets: &[VariableId],
    ctx: &ExecutionContext,
) -> Result<CachedGraphPosteriorIdentification, CausalError> {
    let projected;
    let posterior = if let Some(max_lag) = posterior.max_lag() {
        projected = project_temporal_transport_posterior(posterior, max_lag, ctx)?;
        &projected
    } else {
        posterior
    };
    refuse_lagged_atoms(posterior)?;
    let kind = posterior.atom_kind();
    if matches!(kind, GraphPosteriorAtomKind::Cpdag | GraphPosteriorAtomKind::Pag) {
        return build_class_transport_cache(posterior, query, selection_targets, ctx);
    }
    if !matches!(
        kind,
        GraphPosteriorAtomKind::Dag
            | GraphPosteriorAtomKind::Admg
            | GraphPosteriorAtomKind::TemporalAdmg
    ) {
        return Err(CausalError::Unsupported {
            message: "TransportQuery over a graph posterior reads a selection diagram per atom, \
                      so its atoms must be Dag, Admg, TemporalAdmg, Cpdag or Pag graphs",
        });
    }
    crate::analysis::execute::report_identify_compute(ctx);
    let n_vars = posterior.n_vars();
    let by_mask = identify_unique_adjacency_masks(posterior, ctx, |mask, inner| {
        transport_atom(mask, n_vars, kind, query, selection_targets, inner)
    })?;
    let (graphs, atoms) = collect_graph_posterior_atoms(posterior, ctx, |i, first_for_key| {
        let Some(Some((estimand, identification, transport))) = by_mask.get(&posterior.atoms()[i])
        else {
            return Ok((GraphIdentFlag::Unidentified, None));
        };
        let atom = first_for_key.then(|| CachedGraphPosteriorAtomIdentification {
            key: posterior.graph_keys()[i],
            estimand: estimand.clone(),
            identification: identification.clone(),
            transport: Some(Arc::clone(transport)),
        });
        Ok((GraphIdentFlag::Identified, atom))
    })?;
    Ok(CachedGraphPosteriorIdentification {
        graphs,
        atoms: Arc::from(atoms),
        class_atoms: Arc::from([]),
    })
}

/// Read each atom as a finite selection diagram over the table's aligned columns. A variable
/// must refer to the same temporal occurrence across every atom that uses it. Keep every edge
/// whose endpoints have distinct columns, including an oriented lagged edge in a class atom.
fn project_temporal_transport_posterior(
    posterior: &GraphPosterior,
    max_lag: u32,
    ctx: &ExecutionContext,
) -> Result<GraphPosterior, CausalError> {
    let lag_masks = posterior.lag_masks().ok_or(CausalError::Unsupported {
        message: "temporal transport requires a complete lag template for each atom",
    })?;
    if posterior
        .lag_bidirected_masks()
        .is_some_and(|masks| masks.iter().any(|mask| !mask.words().is_empty()))
    {
        return Err(CausalError::Unsupported {
            message: "lagged latent confounding in a transport posterior requires an explicitly materialized selection diagram",
        });
    }
    if lag_masks.iter().all(|mask| mask.words().is_empty()) {
        return Ok(posterior.clone().without_lag_template());
    }
    let mut budget = antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits());
    let n = posterior.n_vars();
    let width = n.checked_mul(n).filter(|width| *width != 0).ok_or_else(|| {
        CausalError::Resource { message: "temporal selection diagram width overflow".into() }
    })?;
    let conflict = || CausalError::Unsupported {
        message: "TransportQuery needs one named column per temporal variable occurrence; \
                  use a materialized selection diagram when atoms use one variable at several lags",
    };
    let mut columns = vec![None; n];
    let mut bind = |variable: usize, lag: usize| {
        let column = &mut columns[variable];
        if column.is_some_and(|previous| previous != lag) {
            return Err(conflict());
        }
        *column = Some(lag);
        Ok(())
    };
    let mut atoms = Vec::with_capacity(posterior.n_graphs());
    for (instantaneous, lagged) in posterior.atoms().iter().zip(lag_masks.iter()) {
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: crate::analysis::stage::STAGE_IDENTIFY });
        }
        let words = instantaneous.words().len().saturating_add(lagged.words().len());
        budget
            .charge_work((words as u64).saturating_mul(64))
            .map_err(|error| CausalError::Resource { message: error.to_string() })?;
        for bit in instantaneous.set_bits() {
            let bit = bit as usize;
            if bit >= width {
                return Err(conflict());
            }
            bind(bit / n, 0)?;
            bind(bit % n, 0)?;
        }
        let mut atom = instantaneous.clone();
        for bit in lagged.set_bits() {
            let bit = bit as usize;
            let (lag, edge) = (bit / width + 1, bit % width);
            let (from, to) = (edge / n, edge % n);
            if lag > max_lag as usize {
                return Err(conflict());
            }
            bind(from, lag)?;
            bind(to, 0)?;
            atom.set_bit(u32::try_from(edge).map_err(|_| conflict())?, true);
        }
        atoms.push(atom);
    }
    let sampling = antecedent_discovery::SamplingSummary {
        ess: posterior.ess(),
        diagnostics: posterior.diagnostics().clone(),
        rejected_invalid: posterior.rejected_invalid(),
    };
    let projected = GraphPosterior::from_atoms(
        n,
        Arc::clone(posterior.weights()),
        atoms,
        Arc::clone(posterior.edge_marginals()),
        Arc::clone(posterior.orientation_marginals()),
        sampling,
    )?
    .with_atom_kind(posterior.atom_kind());
    if let Some(marks) = posterior.mark_atoms() {
        return Ok(projected.with_mark_atoms(marks.iter().cloned())?);
    }
    Ok(projected)
}

/// The transport identification of a Cpdag or Pag posterior: one class envelope of sID outcomes
/// per distinct graph key, the first sample of each key standing for it.
fn build_class_transport_cache(
    posterior: &GraphPosterior,
    query: &TransportQuery,
    selection_targets: &[VariableId],
    ctx: &ExecutionContext,
) -> Result<CachedGraphPosteriorIdentification, CausalError> {
    crate::analysis::execute::report_identify_compute(ctx);
    let mut first_of_key: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let mut firsts = Vec::new();
    for index in 0..posterior.n_graphs() {
        if let std::collections::hash_map::Entry::Vacant(slot) =
            first_of_key.entry(posterior.graph_keys()[index])
        {
            slot.insert(index);
            firsts.push(index);
        }
    }
    let solved = ctx.map_indexed(firsts.len(), |position, inner| {
        if inner.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: crate::analysis::stage::STAGE_IDENTIFY });
        }
        class_transport_atom(posterior, firsts[position], query, selection_targets, inner)
    })?;
    let by_key: std::collections::HashMap<u64, Option<TransportAtom>> =
        firsts.iter().map(|&index| posterior.graph_keys()[index]).zip(solved).collect();
    let (graphs, atoms) = collect_graph_posterior_atoms(posterior, ctx, |i, first_for_key| {
        let Some(Some((estimand, identification, transport))) =
            by_key.get(&posterior.graph_keys()[i])
        else {
            return Ok((GraphIdentFlag::Unidentified, None));
        };
        let atom = first_for_key.then(|| CachedGraphPosteriorAtomIdentification {
            key: posterior.graph_keys()[i],
            estimand: estimand.clone(),
            identification: identification.clone(),
            transport: Some(Arc::clone(transport)),
        });
        Ok((GraphIdentFlag::Identified, atom))
    })?;
    Ok(CachedGraphPosteriorIdentification {
        graphs,
        atoms: Arc::from(atoms),
        class_atoms: Arc::from([]),
    })
}

/// Whether sample `index` of `posterior` is a member of the posterior's graph class: a DAG
/// mask that is acyclic, an ADMG mask, a CPDAG mask, or a PAG mask with its marks.
fn atom_is_member(posterior: &GraphPosterior, index: usize) -> bool {
    let mask = &posterior.atoms()[index];
    let n_vars = posterior.n_vars();
    match posterior.atom_kind() {
        GraphPosteriorAtomKind::Dag => dag_from_adjacency_mask(mask, n_vars).is_ok(),
        GraphPosteriorAtomKind::Admg | GraphPosteriorAtomKind::TemporalAdmg => {
            admg_from_adjacency_mask(mask, n_vars).is_ok()
        }
        GraphPosteriorAtomKind::Cpdag => cpdag_from_adjacency_mask(mask, n_vars).is_ok(),
        GraphPosteriorAtomKind::Pag => {
            let mark = posterior.mark_atom(index);
            pag_from_adjacency_mask(mask, &mark, n_vars).is_ok()
        }
        _ => false,
    }
}

/// The interference design identification for every member atom of the posterior.
///
/// The exposure contrast is identified by the known assignment mechanism and the exposure
/// mapping on the fixed network, so the identification is the same for every atom: the
/// posterior moves no edge into it. An atom that is not a member of the graph class is
/// unidentified mass.
///
/// # Errors
///
/// An unsupported temporal atom kind, a missing temporal template, resource refusal or
/// cancellation.
pub(crate) fn build_interference_graph_posterior_identification_cache(
    posterior: &GraphPosterior,
    query: &InterferenceQuery,
    inference: &crate::InferenceMode,
    ctx: &ExecutionContext,
) -> Result<CachedGraphPosteriorIdentification, CausalError> {
    let (identification, estimand) =
        crate::analysis::execute::CheckedInterferenceOperation::design_identification(
            query, inference,
        );
    if posterior.max_lag().is_some() {
        return identify_temporal_interference_atoms(posterior, &identification, &estimand, ctx);
    }
    refuse_lagged_atoms(posterior)?;
    crate::analysis::execute::report_identify_compute(ctx);
    let member = map_posterior_graphs(posterior, ctx, |index, _inner| {
        Ok::<_, CausalError>(atom_is_member(posterior, index))
    })?;
    let (graphs, atoms) = collect_graph_posterior_atoms(posterior, ctx, |i, first_for_key| {
        if !member[i] {
            return Ok((GraphIdentFlag::Unidentified, None));
        }
        let atom = first_for_key.then(|| CachedGraphPosteriorAtomIdentification {
            key: posterior.graph_keys()[i],
            estimand: estimand.clone(),
            identification: identification.clone(),
            transport: None,
        });
        Ok((GraphIdentFlag::Identified, atom))
    })?;
    Ok(CachedGraphPosteriorIdentification {
        graphs,
        atoms: Arc::from(atoms),
        class_atoms: Arc::from([]),
    })
}

/// The lagged template is checked for membership even though the assignment, exposure map
/// and marginal endpoint do not read its edges. A pair with the same instantaneous masks
/// and different lags must keep two keys, as on the other temporal posterior routes.
fn identify_temporal_interference_atoms(
    posterior: &GraphPosterior,
    identification: &IdentificationResult,
    estimand: &IdentifiedEstimand,
    ctx: &ExecutionContext,
) -> Result<CachedGraphPosteriorIdentification, CausalError> {
    use super::{admitted_temporal_class_atom, admitted_temporal_dag_atom, dbn_envelope_key};

    let n = u32::try_from(posterior.n_vars()).map_err(|_| CausalError::Compile {
        message: "too many variables for the temporal interference template".into(),
    })?;
    let variables: Vec<_> = (0..n).map(VariableId::from_raw).collect();
    crate::analysis::execute::report_identify_compute(ctx);
    let membership = map_posterior_graphs(posterior, ctx, |index, inner| {
        let mut budget =
            antecedent_core::TemporalBudget::new(inner.temporal_materialization_limits());
        match posterior.atom_kind() {
            GraphPosteriorAtomKind::Dag => {
                Ok(admitted_temporal_dag_atom(posterior, index, &variables, &mut budget, inner)?
                    .is_some())
            }
            GraphPosteriorAtomKind::Cpdag | GraphPosteriorAtomKind::Pag => {
                Ok(admitted_temporal_class_atom(posterior, index, &variables, &mut budget, inner)?
                    .is_some())
            }
            _ => Err(CausalError::Unsupported {
                message: "lagged interference context requires TemporalDag, TemporalCpdag or TemporalPag atoms",
            }),
        }
    })?;
    let keys = (0..membership.len()).map(dbn_envelope_key).collect::<Result<Vec<_>, _>>()?;
    let mut flags = Vec::with_capacity(membership.len());
    let mut atoms = Vec::new();
    for (&key, is_member) in keys.iter().zip(membership) {
        if is_member {
            flags.push(GraphIdentFlag::Identified);
            atoms.push(CachedGraphPosteriorAtomIdentification {
                key,
                estimand: estimand.clone(),
                identification: identification.clone(),
                transport: None,
            });
        } else {
            flags.push(GraphIdentFlag::Unidentified);
        }
    }
    Ok(CachedGraphPosteriorIdentification {
        graphs: antecedent_prob::WeightedGraphSamples::new(
            posterior.weights().to_vec(),
            flags,
            keys,
        )?,
        atoms: Arc::from(atoms),
        class_atoms: Arc::from([]),
    })
}
