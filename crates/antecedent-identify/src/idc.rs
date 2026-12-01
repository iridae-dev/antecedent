//! Shpitser & Pearl (2006) IDC for conditional interventional distributions.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, CausalQuery, Intervention, InterventionalDistributionQuery, Value, VariableId,
};
use antecedent_expr::{CausalExprArena, EstimandMethod, ExprNode, IdentifiedEstimand};
use antecedent_graph::{Admg, BitSet, DSeparationWorkspace, Dag, DenseNodeId};

use crate::error::IdentificationError;
use crate::id::IdIdentifier;
use crate::identifier::IdentificationWorkspace;
use crate::prepared::PreparedAdmg;
use crate::result::{
    DerivationTrace, IdentificationPerformanceRecord, IdentificationResult, IdentificationStatus,
};

/// Identifier for conditional interventional distributions via IDC.
#[derive(Clone, Debug, Default)]
pub struct IdcIdentifier {
    /// Underlying unconditional ID engine.
    pub inner: IdIdentifier,
}

impl IdcIdentifier {
    /// Create the identifier.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Prepare an ADMG.
    ///
    /// # Errors
    ///
    /// Graph validation failure.
    pub fn prepare(&self, graph: &Admg) -> Result<PreparedAdmg, IdentificationError> {
        self.inner.prepare(graph)
    }

    /// Prepare from a DAG (no bidirected edges).
    ///
    /// # Errors
    ///
    /// Graph construction failure.
    pub fn prepare_dag(&self, graph: &Dag) -> Result<PreparedAdmg, IdentificationError> {
        self.inner.prepare_dag(graph)
    }

    /// Prepare with assumptions.
    ///
    /// # Errors
    ///
    /// Graph validation failure.
    pub fn prepare_with_assumptions(
        &self,
        graph: &Admg,
        assumptions: AssumptionSet,
    ) -> Result<PreparedAdmg, IdentificationError> {
        self.inner.prepare_with_assumptions(graph, assumptions)
    }

    /// Identify a distribution query. Empty conditioning delegates to ID;
    /// nonempty conditioning runs IDC.
    ///
    /// # Errors
    ///
    /// Unsupported query or unknown variables.
    pub fn identify(
        &self,
        prepared: &PreparedAdmg,
        query: &CausalQuery,
        workspace: &mut IdentificationWorkspace,
    ) -> Result<IdentificationResult, IdentificationError> {
        match query {
            CausalQuery::Distribution(q) => {
                crate::id::validate_distribution_query(q)?;
                if q.conditioning.is_empty() {
                    return self.inner.identify(prepared, query, workspace);
                }
                crate::intervention_support::require_hard_set_interventions(
                    q.interventions.iter(),
                    "IDC",
                )?;
                let mut result = self.identify_conditional(
                    prepared,
                    q.outcomes.as_ref(),
                    q.interventions.as_ref(),
                    q.conditioning.as_ref(),
                    workspace,
                )?;
                // Preserve the caller's query (values + conditioning) on success.
                result.query = query.clone();
                Ok(result)
            }
            CausalQuery::AverageEffect(_) => self.inner.identify(prepared, query, workspace),
            _ => Err(IdentificationError::unsupported(
                "IdcIdentifier supports Distribution and AverageEffect queries",
            )),
        }
    }

    /// Identify `P(Y | do(X), Z)` via IDC.
    ///
    /// The intervened variables stay symbolic: the emitted functional reads their
    /// level from the evaluation environment.
    ///
    /// # Errors
    ///
    /// Unknown variables or ID failure plumbing.
    pub fn identify_conditional(
        &self,
        prepared: &PreparedAdmg,
        outcomes: &[VariableId],
        interventions: &[Intervention],
        conditioning: &[VariableId],
        workspace: &mut IdentificationWorkspace,
    ) -> Result<IdentificationResult, IdentificationError> {
        self.identify_conditional_with(
            prepared,
            ConditionalRequest { outcomes, interventions, conditioning, bake_levels: false },
            workspace,
        )
    }

    /// Identify `P(Y | do(X = x), Z)` with the hard-set levels of `interventions` baked
    /// into the emitted factors, so two calls at different levels give two different
    /// functionals of the same observed law (the arms of a conditional contrast).
    ///
    /// A conditioning variable that rule 2 moves into the intervention set keeps no
    /// level: it stays a free variable of the functional, bound to each observed value
    /// of that variable by the evaluator, never to a stand-in constant.
    ///
    /// # Errors
    ///
    /// Unknown variables or ID failure plumbing.
    pub fn identify_conditional_at_levels(
        &self,
        prepared: &PreparedAdmg,
        outcomes: &[VariableId],
        interventions: &[Intervention],
        conditioning: &[VariableId],
        workspace: &mut IdentificationWorkspace,
    ) -> Result<IdentificationResult, IdentificationError> {
        self.identify_conditional_with(
            prepared,
            ConditionalRequest { outcomes, interventions, conditioning, bake_levels: true },
            workspace,
        )
    }

    fn identify_conditional_with(
        &self,
        prepared: &PreparedAdmg,
        request: ConditionalRequest<'_>,
        workspace: &mut IdentificationWorkspace,
    ) -> Result<IdentificationResult, IdentificationError> {
        let ConditionalRequest { outcomes, interventions, conditioning, bake_levels } = request;
        crate::intervention_support::require_hard_set_interventions(interventions, "IDC")?;
        // Y, X and Z must be pairwise disjoint: an overlap is not a
        // conditional interventional law and the rule-2 search below would
        // silently treat the shared node as two different variables.
        crate::id::validate_distribution_query(&InterventionalDistributionQuery {
            outcomes: Arc::from(outcomes.to_vec()),
            interventions: Arc::from(interventions.to_vec()),
            conditioning: Arc::from(conditioning.to_vec()),
            target_population: antecedent_core::TargetPopulation::AllObserved,
        })?;
        let n = prepared.admg().node_count();
        let mut y = BitSet::with_len(n);
        for &v in outcomes {
            y.insert(prepared.var_to_dense(v)?);
        }
        let mut x = BitSet::with_len(n);
        let mut known_values = std::collections::BTreeMap::<VariableId, Value>::new();
        for iv in interventions {
            let v = iv
                .primary_variable()
                .ok_or(IdentificationError::unsupported("intervention missing primary variable"))?;
            x.insert(prepared.var_to_dense(v)?);
            if let Intervention::Set { value, .. } = iv {
                known_values.insert(v, value.clone());
            }
        }
        let mut z = BitSet::with_len(n);
        for &v in conditioning {
            z.insert(prepared.var_to_dense(v)?);
        }

        let mut derivation = DerivationTrace::default();
        derivation.push("general.idc", "Shpitser–Pearl IDC");
        let mut perf = IdentificationPerformanceRecord::default();

        let problem =
            IdcProblem { id: &self.inner, prepared, known_values: &known_values, bake_levels };
        let surgical = mutilate_bar_x(prepared.admg(), &x)?;
        let expr_result = idc_recurse(
            &problem,
            &y,
            &x,
            &z,
            &surgical,
            &mut IdcRun { workspace, derivation: &mut derivation, perf: &mut perf },
        )?;

        match expr_result {
            IdcOk::Identified { functional, arena } => {
                let estimand = IdentifiedEstimand::new(
                    Arc::from(EstimandMethod::GeneralId.as_str()),
                    Arc::from([]),
                    Arc::from([]),
                    Arc::from([]),
                    functional,
                    None,
                );
                Ok(IdentificationResult::identified(
                    CausalQuery::Distribution(InterventionalDistributionQuery {
                        outcomes: Arc::from(outcomes.to_vec()),
                        interventions: Arc::from(interventions.to_vec()),
                        conditioning: Arc::from(conditioning.to_vec()),
                        target_population: antecedent_core::TargetPopulation::AllObserved,
                    }),
                    vec![estimand],
                    arena,
                    derivation,
                    crate::id::with_causal_markov(prepared, "general.idc"),
                    perf,
                ))
            }
            IdcOk::NotIdentified(res) => {
                let mut out = res;
                out.derivation.steps.splice(0..0, derivation.steps);
                out.performance.candidates_examined =
                    out.performance.candidates_examined.saturating_add(perf.candidates_examined);
                Ok(out)
            }
        }
    }
}

#[allow(clippy::large_enum_variant, reason = "built once per call and moved, never stored in bulk")]
enum IdcOk {
    Identified { functional: antecedent_expr::ExprId, arena: CausalExprArena },
    NotIdentified(IdentificationResult),
}

/// One conditional interventional law to identify.
#[derive(Clone, Copy)]
struct ConditionalRequest<'a> {
    outcomes: &'a [VariableId],
    interventions: &'a [Intervention],
    conditioning: &'a [VariableId],
    /// Bake the caller's hard-set levels into the emitted factors.
    bake_levels: bool,
}

/// The ID engine, prepared graph and caller-supplied intervention levels an IDC recursion
/// reads.
struct IdcProblem<'a> {
    id: &'a IdIdentifier,
    prepared: &'a PreparedAdmg,
    known_values: &'a std::collections::BTreeMap<VariableId, Value>,
    bake_levels: bool,
}

/// Mutable workspaces and diagnostics shared by every step of one IDC search.
struct IdcRun<'a> {
    workspace: &'a mut IdentificationWorkspace,
    derivation: &'a mut DerivationTrace,
    perf: &'a mut IdentificationPerformanceRecord,
}

fn idc_recurse(
    problem: &IdcProblem<'_>,
    y: &BitSet,
    x: &BitSet,
    z: &BitSet,
    surgical: &Admg,
    run: &mut IdcRun<'_>,
) -> Result<IdcOk, IdentificationError> {
    let IdcProblem { id, prepared, known_values, bake_levels } = *problem;
    run.perf.candidates_examined = run.perf.candidates_examined.saturating_add(1);

    // Line 1: move Z∈Z into intervention when Y ⊥ Z | X, Z\{Z} in G_{\bar X \underline Z}.
    // `surgical` is G_{\bar X}. A candidate whose node has no outgoing edge in that
    // graph is already G_{\bar X \underline Z}; the others drop that one node's
    // outgoing edges. Both match rebuilding the surgical graph for the candidate.
    for z_node in z.iter() {
        let mut z_rest = z.clone();
        z_rest.remove(z_node);
        let mut cond = x.clone();
        cond.union_with(&z_rest);
        let candidate;
        let graph = if surgical.children(z_node).is_empty() {
            surgical
        } else {
            candidate = drop_outgoing_from(surgical, z_node)?;
            &candidate
        };
        if y_separated_from(graph, y, z_node, &cond, &mut run.workspace.dsep)? {
            run.derivation.push(
                "general.idc.line1",
                format!("insert Z={} into intervention (rule 2)", z_node.raw()),
            );
            let mut x2 = x.clone();
            x2.insert(z_node);
            let surgical = mutilate_bar_x(prepared.admg(), &x2)?;
            return idc_recurse(problem, y, &x2, &z_rest, &surgical, run);
        }
    }

    // Line 2: P' = ID(Y∪Z, X); return P'/∑_Y P'
    run.derivation.push("general.idc.line2", "reduce to ID on Y∪Z");
    let mut yz = y.clone();
    yz.union_with(z);
    let q = distribution_query_from_sets(prepared, &yz, x, known_values)?;
    let id_res = if bake_levels {
        // Only the caller's own interventions have a level. A conditioning variable moved
        // into the intervention set by line 1 has none and stays free.
        let mut assignments = Vec::new();
        for dense in x.iter() {
            let variable = prepared.dense_to_var(dense)?;
            if let Some(value) = known_values.get(&variable) {
                assignments.push((dense, value.clone()));
            }
        }
        IdIdentifier::identify_sets(prepared, &yz, x, q, run.workspace, Arc::from(assignments))?
    } else {
        id.identify(prepared, &q, run.workspace)?
    };
    if id_res.status != IdentificationStatus::NonparametricallyIdentified {
        return Ok(IdcOk::NotIdentified(id_res));
    }
    let functional = id_res.estimands[0].functional;
    let mut arena = id_res.arena;
    let y_vars = intern_bitset_vars(prepared, y, &mut arena)?;
    let denom = arena.intern(ExprNode::SumOut { variables: y_vars, expr: functional });
    let ratio = arena.intern(ExprNode::Ratio { numerator: functional, denominator: denom });
    let functional = arena.simplify(ratio).map_err(IdentificationError::expression)?;
    Ok(IdcOk::Identified { functional, arena })
}

fn distribution_query_from_sets(
    prepared: &PreparedAdmg,
    y: &BitSet,
    x: &BitSet,
    known_values: &std::collections::BTreeMap<VariableId, Value>,
) -> Result<CausalQuery, IdentificationError> {
    let outcomes: Result<Vec<_>, _> = y.iter().map(|d| prepared.dense_to_var(d)).collect();
    let interventions: Result<Vec<_>, _> = x
        .iter()
        .map(|d| {
            prepared.dense_to_var(d).map(|variable| {
                // Prefer caller Set values; for IDC-moved conditioning vars use a finite
                // structure-only placeholder (ID cares about variable sets, not levels).
                let value = known_values.get(&variable).cloned().unwrap_or(Value::Int64(0));
                Intervention::set(variable, value)
            })
        })
        .collect();
    Ok(CausalQuery::Distribution(InterventionalDistributionQuery {
        outcomes: Arc::from(outcomes?),
        interventions: Arc::from(interventions?),
        conditioning: Arc::from([]),
        target_population: antecedent_core::TargetPopulation::AllObserved,
    }))
}

fn intern_bitset_vars(
    prepared: &PreparedAdmg,
    nodes: &BitSet,
    arena: &mut CausalExprArena,
) -> Result<antecedent_expr::VarSetId, IdentificationError> {
    let vars: Result<Vec<_>, _> = nodes.iter().map(|d| prepared.dense_to_var(d)).collect();
    Ok(arena.intern_var_set(vars?))
}

/// Y ⊥ `z_node` | cond in `G_{\overline{x_nodes} \underline{z_node}}`.
#[cfg(test)]
fn independent_in_mutilated(
    admg: &Admg,
    y: &BitSet,
    z_node: DenseNodeId,
    cond: &BitSet,
    x_nodes: &BitSet,
    dsep: &mut DSeparationWorkspace,
) -> Result<bool, IdentificationError> {
    let surgical = mutilate_bar_x(admg, x_nodes)?;
    let candidate;
    let graph = if surgical.children(z_node).is_empty() {
        &surgical
    } else {
        candidate = drop_outgoing_from(&surgical, z_node)?;
        &candidate
    };
    y_separated_from(graph, y, z_node, cond, dsep)
}

fn y_separated_from(
    mutilated: &Admg,
    y: &BitSet,
    z_node: DenseNodeId,
    cond: &BitSet,
    dsep: &mut DSeparationWorkspace,
) -> Result<bool, IdentificationError> {
    let cond_ids = cond.to_dense_ids();
    // Y may be a set — require every y ∈ Y independent of z_node.
    for y_node in y.iter() {
        if !mutilated
            .is_m_separated(y_node, z_node, &cond_ids, dsep)
            .map_err(IdentificationError::from)?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `G_{\bar X}`: drop edges into `X` and latent arrows at `X`.
fn mutilate_bar_x(admg: &Admg, x_nodes: &BitSet) -> Result<Admg, IdentificationError> {
    admg.copy_filtered(
        antecedent_graph::CopyLabels::Preserve,
        |_from, to| !x_nodes.contains(to),
        |a, b| !x_nodes.contains(a) && !x_nodes.contains(b),
    )
    .map_err(IdentificationError::from)
}

/// `G_{\underline{z}}` of a graph that is already `G_{\bar X}`.
fn drop_outgoing_from(admg: &Admg, z_node: DenseNodeId) -> Result<Admg, IdentificationError> {
    admg.copy_filtered(
        antecedent_graph::CopyLabels::Preserve,
        |from, _to| from != z_node,
        |_, _| true,
    )
    .map_err(IdentificationError::from)
}

/// The graph IDC line 1 separates in, rebuilt in one pass.
#[cfg(test)]
fn mutilate_bar_x_underline_z(
    admg: &Admg,
    x_nodes: &BitSet,
    z_nodes: &BitSet,
) -> Result<Admg, IdentificationError> {
    admg.copy_filtered(
        antecedent_graph::CopyLabels::Preserve,
        |from, to| !z_nodes.contains(from) && !x_nodes.contains(to),
        // Intervention removes latent arrows at X. This is not the keep-all rule.
        |a, b| !x_nodes.contains(a) && !x_nodes.contains(b),
    )
    .map_err(IdentificationError::from)
}

#[cfg(test)]
mod tests {
    use antecedent_core::VariableId;
    use antecedent_graph::Dag;

    use super::*;
    use crate::identifier::IdentificationWorkspace;

    #[test]
    fn review_three_node_surgery_matches_explicit_latent_dags() {
        let pairs = [(0_u32, 1_u32), (0, 2), (1, 2)];
        // All 64 directed/bidirected graphs in this topological ordering,
        // with all six assignments of intervention, conditioning and outcome.
        for directed in 0..8 {
            for bidirected in 0..8 {
                let mut mixed = Admg::empty();
                for i in 0..3 {
                    mixed
                        .add_node(antecedent_core::NodeRef::Static(VariableId::from_raw(i)))
                        .unwrap();
                }
                for (bit, &(a, b)) in pairs.iter().enumerate() {
                    if directed & (1 << bit) != 0 {
                        mixed
                            .insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
                            .unwrap();
                    }
                    if bidirected & (1 << bit) != 0 {
                        mixed
                            .insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
                            .unwrap();
                    }
                }
                for x in 0..3 {
                    for z in 0..3 {
                        if x == z {
                            continue;
                        }
                        let y = 3 - x - z;
                        let mut latent = Dag::with_variables(6);
                        for (bit, &(a, b)) in pairs.iter().enumerate() {
                            if directed & (1 << bit) != 0 && b != x && a != z {
                                latent
                                    .insert_directed(
                                        DenseNodeId::from_raw(a),
                                        DenseNodeId::from_raw(b),
                                    )
                                    .unwrap();
                            }
                            if bidirected & (1 << bit) != 0 {
                                let u = DenseNodeId::from_raw(3 + u32::try_from(bit).unwrap());
                                for child in [a, b] {
                                    if child != x {
                                        latent
                                            .insert_directed(u, DenseNodeId::from_raw(child))
                                            .unwrap();
                                    }
                                }
                            }
                        }
                        let (x, z, y) = (
                            DenseNodeId::from_raw(x),
                            DenseNodeId::from_raw(z),
                            DenseNodeId::from_raw(y),
                        );
                        let mut xs = BitSet::with_len(3);
                        xs.insert(x);
                        let mut ys = BitSet::with_len(3);
                        ys.insert(y);
                        let mut ws = DSeparationWorkspace::default();
                        let actual =
                            independent_in_mutilated(&mixed, &ys, z, &xs, &xs, &mut ws).unwrap();
                        let expected = latent.is_d_separated(y, z, &[x], &mut ws).unwrap();
                        assert_eq!(
                            actual, expected,
                            "directed={directed} bidirected={bidirected} x={x:?} z={z:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn review_intervention_cuts_latent_parent_arrowheads() {
        // Z <-> X <-> Y: conditioning on X opens the collider before surgery;
        // do(X) removes both latent-parent arrows into X and closes that path.
        let mut graph = Admg::empty();
        for i in 0..3 {
            graph.add_node(antecedent_core::NodeRef::Static(VariableId::from_raw(i))).unwrap();
        }
        let z = DenseNodeId::from_raw(0);
        let x = DenseNodeId::from_raw(1);
        let y = DenseNodeId::from_raw(2);
        graph.insert_bidirected(z, x).unwrap();
        graph.insert_bidirected(x, y).unwrap();
        let mut xs = BitSet::with_len(3);
        xs.insert(x);
        let mut ys = BitSet::with_len(3);
        ys.insert(y);
        let mut ws = DSeparationWorkspace::default();
        assert!(!graph.is_m_separated(z, y, &[x], &mut ws).unwrap());
        assert!(independent_in_mutilated(&graph, &ys, z, &xs, &xs, &mut ws).unwrap());

        // Independent explicit-latent DAG oracle: U -> Z, U -> X,
        // V -> X, V -> Y. After do(X), only U -> Z and V -> Y remain.
        let mut latent = Dag::with_variables(5);
        latent.insert_directed(DenseNodeId::from_raw(3), z).unwrap();
        latent.insert_directed(DenseNodeId::from_raw(4), y).unwrap();
        assert!(latent.is_d_separated(z, y, &[x], &mut ws).unwrap());

        // Intervening elsewhere must not erase remaining latent confounding.
        graph.insert_bidirected(z, y).unwrap();
        assert!(!independent_in_mutilated(&graph, &ys, z, &xs, &xs, &mut ws).unwrap());
    }

    #[test]
    fn unconditional_matches_id() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/identify/idc/expected.json"
        ))
        .unwrap();
        assert_eq!(fixture["cases"][0]["status"].as_str(), Some("identified"));
        let mut dag = Dag::with_variables(3);
        dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        dag.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let idc = IdcIdentifier::new();
        let prep = idc.prepare_dag(&dag).unwrap();
        let mut ws = IdentificationWorkspace::default();
        let res = idc
            .identify_conditional(
                &prep,
                &[VariableId::from_raw(2)],
                &[Intervention::set(VariableId::from_raw(1), Value::f64(1.0))],
                &[],
                &mut ws,
            )
            .unwrap();
        assert_eq!(res.status, IdentificationStatus::NonparametricallyIdentified);
        if let CausalQuery::Distribution(q) = &res.query {
            for iv in q.interventions.iter() {
                if let Intervention::Set { value, .. } = iv {
                    assert!(
                        !value.is_symbolic_intervention()
                            && value.as_f64().is_none_or(f64::is_finite),
                        "IDC must not invent symbolic or non-finite Set values"
                    );
                }
            }
        }
    }

    /// Every case of the retained fixture drives the identifier: the graph, outcomes,
    /// `do(.)` interventions and conditioning set are read from the fixture's strings and the
    /// reported status is compared with the fixture's, so the second (conditioned) case is
    /// exercised and a fixture/graph disagreement cannot pass unnoticed.
    #[test]
    fn idc_fixture_cases_drive_the_identifier() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/identify/idc/expected.json"
        ))
        .unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 2);
        for case in cases {
            let id = case["id"].as_str().unwrap();
            let strings = |key: &str| -> Vec<String> {
                case[key].as_array().unwrap().iter().map(|v| v.as_str().unwrap().into()).collect()
            };
            let edges = strings("edges");
            let mut names: Vec<String> = Vec::new();
            let mut index = |name: &str| -> u32 {
                let position = names.iter().position(|n| n == name).unwrap_or_else(|| {
                    names.push(name.into());
                    names.len() - 1
                });
                u32::try_from(position).unwrap()
            };
            let pairs: Vec<(u32, u32)> = edges
                .iter()
                .map(|e| {
                    let (parent, child) = e.split_once("->").unwrap();
                    (index(parent), index(child))
                })
                .collect();
            let mut dag = Dag::with_variables(u32::try_from(names.len()).unwrap());
            for (parent, child) in pairs {
                dag.insert_directed(DenseNodeId::from_raw(parent), DenseNodeId::from_raw(child))
                    .unwrap();
            }
            let var = |name: &str| {
                let position = names.iter().position(|n| n == name).unwrap();
                VariableId::from_raw(u32::try_from(position).unwrap())
            };
            let outcomes: Vec<VariableId> = strings("outcomes").iter().map(|n| var(n)).collect();
            let conditioning: Vec<VariableId> =
                strings("conditioning").iter().map(|n| var(n)).collect();
            let interventions: Vec<Intervention> = strings("interventions")
                .iter()
                .map(|text| {
                    let body = text.strip_prefix("do(").unwrap().strip_suffix(')').unwrap();
                    let (name, value) = body.split_once('=').unwrap();
                    Intervention::set(var(name), Value::f64(value.parse().unwrap()))
                })
                .collect();
            let idc = IdcIdentifier::new();
            let prep = idc.prepare_dag(&dag).unwrap();
            let mut ws = IdentificationWorkspace::default();
            let res = idc
                .identify_conditional(&prep, &outcomes, &interventions, &conditioning, &mut ws)
                .unwrap();
            let expected = case["status"].as_str().unwrap();
            assert_eq!(expected, "identified", "{id}: the fixture's positive cases");
            assert_eq!(res.status, IdentificationStatus::NonparametricallyIdentified, "{id}");
        }
    }

    #[test]
    fn conditional_records_causal_markov() {
        // IDC's rule-2 reduction and the underlying ID calls both depend on
        // the Causal Markov condition; it must appear in the returned
        // assumption set, not just in the unconditional ID path.
        let mut dag = Dag::with_variables(3);
        dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        dag.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let idc = IdcIdentifier::new();
        let prep = idc.prepare_dag(&dag).unwrap();
        let mut ws = IdentificationWorkspace::default();
        let res = idc
            .identify_conditional(
                &prep,
                &[VariableId::from_raw(2)],
                &[Intervention::set(VariableId::from_raw(1), Value::f64(1.0))],
                &[VariableId::from_raw(0)],
                &mut ws,
            )
            .unwrap();
        assert_eq!(res.status, IdentificationStatus::NonparametricallyIdentified);
        assert!(
            res.required_assumptions
                .entries
                .iter()
                .any(|r| matches!(r.assumption, antecedent_core::Assumption::CausalMarkov)),
            "IDC must record the Causal Markov assumption it relies on"
        );
    }

    #[test]
    fn surgical_candidate_matches_rebuilding_it() {
        // 0 -> 1 -> 2, 0 -> 2, and 1 <-> 2. X = {1}. Z candidates are 0 (has an
        // outgoing edge in G_bar_X) and 2 (does not).
        let mut graph = Admg::with_variables(3);
        for (from, to) in [(0, 1), (1, 2), (0, 2)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        graph.insert_bidirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let mut x = BitSet::with_len(3);
        x.insert(DenseNodeId::from_raw(1));
        let base = mutilate_bar_x(&graph, &x).unwrap();
        for z_raw in [0_u32, 2] {
            let z_node = DenseNodeId::from_raw(z_raw);
            let mut z_nodes = BitSet::with_len(3);
            z_nodes.insert(z_node);
            let rebuilt = mutilate_bar_x_underline_z(&graph, &x, &z_nodes).unwrap();
            let owned;
            let candidate = if base.children(z_node).is_empty() {
                &base
            } else {
                owned = drop_outgoing_from(&base, z_node).unwrap();
                &owned
            };
            assert_eq!(candidate, &rebuilt, "z={z_raw}");
            let mut ws = DSeparationWorkspace::default();
            let y = DenseNodeId::from_raw(2);
            let cond = [DenseNodeId::from_raw(1)];
            assert_eq!(
                candidate.is_m_separated(y, z_node, &cond, &mut ws).unwrap(),
                rebuilt.is_m_separated(y, z_node, &cond, &mut ws).unwrap(),
                "z={z_raw}"
            );
        }
    }
}
