//! Acceptance and provenance for discovered structures.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    AcceptedGraph, Arc, CanonicalWriter, CausalError, CausalQuery, ClaimEnvelope, DiscoverQuery,
    DiscoveredStructure, DiscoverySpec, GraphPosterior, MechanismProgram, StructureProvenance,
    StudyResult,
};

fn bounds_label(query: &DiscoverQuery) -> String {
    let bounds = &query.bounds;
    let schedule = bounds.schedule.map_or_else(
        || "none".to_owned(),
        |s| format!("{}x{}+{}/{}", s.chains, s.draws, s.warmup, s.thin),
    );
    format!(
        "alpha={};max_cond_size={};max_lag={};schedule={schedule}",
        bounds.alpha, bounds.max_cond_size, bounds.max_lag
    )
}

/// The statement of the per-edge prior and soft tiers the search declared, if it declared any.
fn prior_statement(query: &DiscoverQuery) -> Option<Arc<str>> {
    query.method.structure_prior().map(|prior| Arc::from(prior.statement()))
}

/// Canonical digest of a discovery query.
fn query_digest(query: &DiscoverQuery) -> [u8; 32] {
    use antecedent_core::CanonicalEncode;
    let mut writer = CanonicalWriter::new("antecedent.discover_query");
    query.encode(&mut writer);
    writer.finish()
}

/// The question of one pooled posterior: the search by its query digest, the identity of every
/// completed table in order, the searched variables in order and the declared source.
fn pooled_question(
    search: [u8; 32],
    tables: &[[u8; 32]],
    variables: &[antecedent_core::VariableId],
    source: Option<&str>,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::{Declaration, Digest};
    let tables: Vec<Digest> = tables.iter().map(|table| Digest(*table)).collect();
    let mut declaration = Declaration::new("antecedent.discovery.pooled_posterior.v2");
    declaration
        .field("search", &Digest(search))
        .field("tables", &tables)
        .field("variables", variables)
        .field("source", &source);
    declaration.finish()
}

/// Accept the structure an executed discovery returned through its review
/// gate, and record where it came from.
///
/// `result` must be the stamped result of a prepared discovery handle and
/// `claim` the claim sealed over it. The accepted graph carries a
/// [`StructureProvenance`]: the method, its declared inference and returned
/// class, the query digest and search bounds, the data snapshot, the lowered
/// program and the claim, and how the review accepted it. A study prepared on
/// the graph carries that record in its contract.
///
/// # Errors
///
/// A result that is not an executed discovery, that no prepared handle
/// stamped, or whose claim seals another execution; and the review-gate
/// refusals of [`DiscoveredStructure::accept`].
pub fn accept_discovered(
    result: &StudyResult,
    claim: &ClaimEnvelope,
    accept_discovered: bool,
) -> Result<AcceptedGraph, CausalError> {
    let payload = result.discovery().ok_or(CausalError::Conflict {
        what: "result",
        detail: "the result is not an executed structure search",
    })?;
    let executed = result.executed_contract.as_ref().ok_or(CausalError::Conflict {
        what: "result",
        detail: "the discovery result carries no execution stamp; accept the result of a \
                 prepared discovery handle",
    })?;
    if executed.identities != claim.identities {
        return Err(CausalError::Conflict {
            what: "claim",
            detail: "the claim seals another execution than this discovery result",
        });
    }
    let program = result.lowered_identity.ok_or(CausalError::Conflict {
        what: "result",
        detail: "the discovery result carries no lowered program identity",
    })?;
    let pending = payload.structure.pending_marks();
    let accepted = payload.structure.accept(accept_discovered)?;
    let provenance = StructureProvenance {
        method: Arc::from(payload.query.method.id()),
        inference: Arc::from(payload.query.inference().as_str()),
        discovered_class: Arc::from(payload.query.output().as_str()),
        query: query_digest(&payload.query),
        search_bounds: Arc::from(bounds_label(&payload.query)),
        data_snapshot: *executed.identities.data_snapshot.as_bytes(),
        program: *program.as_bytes(),
        claim: *claim.claim_id.as_bytes(),
        review: Arc::from(if pending == 0 { "accepted" } else { "accepted_after_review" }),
        resolved_marks: pending,
        structure_prior: prior_statement(&payload.query),
        pooling: None,
    };
    Ok(accepted.with_provenance(Arc::new(provenance)))
}

/// A structure posterior accepted from a compiled discovery, with the search's
/// provenance.
///
/// A study takes it through [`crate::StudyBuilder::accepted_graph_posterior`]:
/// the posterior's atoms and weights become the study's graph posterior and
/// the provenance enters its contract and program identity.
/// [`Self::map_dag`] instead keeps the single most probable DAG as an
/// accepted graph.
#[derive(Clone, Debug)]
pub struct AcceptedPosterior {
    posterior: GraphPosterior,
    provenance: Arc<StructureProvenance>,
    temporal: bool,
}

impl AcceptedPosterior {
    /// The posterior over structures.
    #[must_use]
    pub const fn posterior(&self) -> &GraphPosterior {
        &self.posterior
    }

    /// The search and acceptance this posterior came from.
    #[must_use]
    pub fn provenance(&self) -> &StructureProvenance {
        &self.provenance
    }

    /// The posterior and its provenance.
    pub(crate) fn into_parts(self) -> (GraphPosterior, Arc<StructureProvenance>) {
        (self.posterior, self.provenance)
    }

    /// The most probable DAG atom as an accepted static graph, carrying the
    /// posterior's provenance with the review recorded as `posterior_map`.
    /// Ties go to the first atom in the posterior's order.
    ///
    /// # Errors
    ///
    /// `route_not_supported` for a temporal posterior, for atoms that are not
    /// DAGs, or for a search over a variable list that is not the schema's
    /// columns in order (the atoms index the searched variables by position);
    /// the posterior's own refusals for an atom that is not acyclic.
    pub fn map_dag(&self) -> Result<AcceptedGraph, CausalError> {
        if self.temporal {
            return Err(crate::compile_reason!(
                "route_not_supported",
                "a temporal structure posterior has no single static DAG; supply it as a graph \
                 posterior instead"
            ));
        }
        if self.posterior.atom_kind() != antecedent_discovery::GraphPosteriorAtomKind::Dag {
            return Err(crate::compile_reason!(
                "route_not_supported",
                "the posterior's atoms are not DAGs; supply it as a graph posterior instead"
            ));
        }
        let best = self
            .posterior
            .weights()
            .iter()
            .enumerate()
            .fold(None::<(usize, f64)>, |best, (index, &weight)| match best {
                Some((_, top)) if top >= weight => best,
                _ => Some((index, weight)),
            })
            .map(|(index, _)| index)
            .ok_or_else(|| {
                crate::compile_reason!("invalid_argument", "the structure posterior has no atoms")
            })?;
        let mask = self.posterior.atoms()[best].clone();
        let dag = antecedent_discovery::adjacency_mask::dag_from_adjacency_mask(
            mask,
            self.posterior.n_vars(),
        )?;
        let mut provenance = (*self.provenance).clone();
        provenance.review = Arc::from("posterior_map");
        let mut accepted = AcceptedGraph::dag(dag);
        if let Some(algorithm) = self.posterior.algorithm().map(|algorithm| &**algorithm) {
            accepted = accepted.with_discovery_algorithm(algorithm);
        }
        Ok(accepted.with_provenance(Arc::new(provenance)))
    }
}

/// Accept the structure posterior an executed discovery returned, recording
/// where it came from.
///
/// `result` must be the stamped result of a prepared discovery handle whose
/// method samples or enumerates a posterior, and `claim` the claim sealed over
/// it. A posterior has no pending marks, so the review is recorded as
/// `posterior`.
///
/// # Errors
///
/// A result that is not an executed structure posterior, that no prepared
/// handle stamped, or whose claim seals another execution; and a searched
/// variable list that is not the schema's columns in order.
pub fn accept_discovered_posterior(
    result: &StudyResult,
    claim: &ClaimEnvelope,
) -> Result<AcceptedPosterior, CausalError> {
    let payload = result.discovery().ok_or(CausalError::Conflict {
        what: "result",
        detail: "the result is not an executed structure search",
    })?;
    let DiscoveredStructure::Posterior(posterior) = &payload.structure else {
        return Err(crate::compile_reason!(
            "route_not_supported",
            "the {} search returned no structure posterior; accept it with accept_discovered",
            payload.query.method.id()
        ));
    };
    let executed = result.executed_contract.as_ref().ok_or(CausalError::Conflict {
        what: "result",
        detail: "the discovery result carries no execution stamp; accept the result of a \
                 prepared discovery handle",
    })?;
    if executed.identities != claim.identities {
        return Err(CausalError::Conflict {
            what: "claim",
            detail: "the claim seals another execution than this discovery result",
        });
    }
    let program = result.lowered_identity.ok_or(CausalError::Conflict {
        what: "result",
        detail: "the discovery result carries no lowered program identity",
    })?;
    let positional = payload
        .query
        .variables
        .iter()
        .enumerate()
        .all(|(index, variable)| variable.raw() as usize == index);
    if !positional {
        return Err(crate::compile_reason!(
            "route_not_supported",
            "the posterior's atoms index the searched variables by position; search the \
             schema's columns in order to accept the posterior as the study's structure"
        ));
    }
    let mut bounds = bounds_label(&payload.query);
    if matches!(
        posterior.algorithm().map(AsRef::as_ref),
        Some(
            "exact_dag_posterior.gaussian_signed_uniform"
                | "class_posterior(exact_dag_posterior.gaussian_signed_uniform)"
        )
    ) {
        bounds.push_str("; graph_score=");
        bounds.push_str(super::SIGNED_UNIFORM_SCORE);
    }
    let provenance = StructureProvenance {
        method: Arc::from(payload.query.method.id()),
        inference: Arc::from(payload.query.inference().as_str()),
        discovered_class: Arc::from(payload.query.output().as_str()),
        query: query_digest(&payload.query),
        search_bounds: Arc::from(bounds),
        data_snapshot: *executed.identities.data_snapshot.as_bytes(),
        program: *program.as_bytes(),
        claim: *claim.claim_id.as_bytes(),
        review: Arc::from("posterior"),
        resolved_marks: 0,
        structure_prior: prior_statement(&payload.query),
        pooling: None,
    };
    Ok(AcceptedPosterior {
        posterior: posterior.clone(),
        provenance: Arc::new(provenance),
        temporal: payload.query.method.is_temporal(),
    })
}

/// The pooling rule of the engine: the equal-weight mixture of the per-imputation posteriors.
pub const POOLING_METHOD: &str = "equal_weight_mixture_of_per_imputation_posteriors";

impl AcceptedPosterior {
    /// A structure posterior the engine pooled over completed tables, with the search's and the
    /// pooling's provenance.
    ///
    /// `query` states the search that ran on every table; `source` names what produced the
    /// tables (a measurement or missing-data declaration and the data it read) and defaults to
    /// the digest of the tables themselves. The pooled run goes through the engine rather than a
    /// compiled handle, so its program and claim fields are the digests of the pooled run
    /// (query, pooling rule, table count and table contents).
    ///
    /// # Errors
    ///
    /// A searched variable list that is not the schema's columns in order, or no table.
    pub fn pooled(
        query: &DiscoverQuery,
        posterior: GraphPosterior,
        tables: &[antecedent_data::TabularData],
        source: Option<&str>,
    ) -> Result<Self, CausalError> {
        if tables.is_empty() {
            return Err(crate::compile_reason!(
                "invalid_argument",
                "a pooled structure posterior needs at least one completed table"
            ));
        }
        let positional = query
            .variables
            .iter()
            .enumerate()
            .all(|(index, variable)| variable.raw() as usize == index);
        if !positional {
            return Err(crate::compile_reason!(
                "route_not_supported",
                "the posterior's atoms index the searched variables by position; search the \
                 schema's columns in order to accept the posterior as the study's structure"
            ));
        }
        let mut data = CanonicalWriter::new("antecedent.pooled_imputations.data");
        data.word(tables.len() as u64);
        for table in tables {
            data.bytes(&table.storage().content_digest());
        }
        let snapshot = data.finish();
        let query_id = query_digest(query);
        let source_text: Arc<str> = Arc::from(match source {
            Some(label) => label.to_owned(),
            None => format!("completed tables blake3:{}", crate::accepted::digest_hex(&snapshot)),
        });
        let mut program = CanonicalWriter::new("antecedent.pooled_imputations.program");
        program.bytes(&query_id).text(POOLING_METHOD).word(tables.len() as u64);
        let program = program.finish();
        let mut claim = CanonicalWriter::new("antecedent.pooled_imputations.claim");
        claim.bytes(&program).bytes(&snapshot).text(&source_text);
        let claim = claim.finish();
        let provenance = StructureProvenance {
            method: Arc::from(query.method.id()),
            inference: Arc::from(query.inference().as_str()),
            discovered_class: Arc::from(query.output().as_str()),
            query: query_id,
            search_bounds: Arc::from(bounds_label(query)),
            data_snapshot: snapshot,
            program,
            claim,
            review: Arc::from("posterior"),
            resolved_marks: 0,
            structure_prior: prior_statement(query),
            pooling: Some(crate::accepted::StructurePooling {
                method: Arc::from(POOLING_METHOD),
                imputations: tables.len() as u64,
                source: source_text,
            }),
        };
        Ok(Self {
            posterior,
            provenance: Arc::new(provenance),
            temporal: query.method.is_temporal(),
        })
    }
}

impl super::DiscoverySpec {
    /// Run this posterior search on every completed table, pool the posteriors in the engine
    /// and accept the pooled posterior with its provenance: the search and its declared
    /// structure prior, the pooling rule, the number of imputations and `source`, what produced
    /// them. The result is used exactly like a single compiled run's [`AcceptedPosterior`]
    /// ([`crate::StudyBuilder::accepted_graph_posterior`]).
    ///
    /// # Errors
    ///
    /// A method that does not list graphs (only the exact, order-MCMC, structure-MCMC and
    /// CI-screened posteriors pool), a missing schedule, a discovery failure on any table, or
    /// the refusals of [`AcceptedPosterior::pooled`].
    pub fn pooled_posterior(
        &self,
        tables: &[antecedent_data::TabularData],
        variables: &[antecedent_core::VariableId],
        source: Option<&str>,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<AcceptedPosterior, CausalError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::PooledImputationPosterior,
            "DiscoverySpec::pooled_posterior",
            {
                // The search as the query it states, unvalidated: an invalid declaration
                // refuses when the pooled posterior is evaluated, under this same question.
                let mut query =
                    DiscoverQuery::new(variables.to_vec(), self.method.clone(), self.bounds());
                query.bounds.configuration = self.configuration();
                pooled_question(
                    query_digest(&query),
                    &tables
                        .iter()
                        .map(crate::analysis::supplied_terminal::table_identity)
                        .collect::<Vec<_>>(),
                    variables,
                    source,
                )
            },
        )?;
        publication.finish(self.evaluate_pooled_posterior(tables, variables, source, &scoped))
    }

    pub(in crate::analysis) fn evaluate_pooled_posterior(
        &self,
        tables: &[antecedent_data::TabularData],
        variables: &[antecedent_core::VariableId],
        source: Option<&str>,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<AcceptedPosterior, CausalError> {
        use crate::discovery::CiSoftWeight;
        use crate::discovery::engines::{
            discover_pooled_ci_screened_posterior, discover_pooled_exact_dag_posterior,
            discover_pooled_order_mcmc, discover_pooled_structure_mcmc,
        };
        use antecedent_core::{DiscoveryMethod, ScreenWeight};

        let no_schedule = || {
            crate::compile_reason!(
                "required_option_missing",
                "a sampled structure posterior declares its schedule before it pools"
            )
        };
        let posterior = match (&self.method, &self.search) {
            (DiscoveryMethod::ExactDagPosterior { .. }, super::SearchParams::Bayesian(params)) => {
                discover_pooled_exact_dag_posterior(tables, variables, params, ctx)?
            }
            (
                DiscoveryMethod::OrderMcmc { diagnostics_gate, .. },
                super::SearchParams::Bayesian(params),
            ) => {
                let schedule = self.schedule.as_ref().ok_or_else(no_schedule)?;
                discover_pooled_order_mcmc(
                    tables,
                    variables,
                    params,
                    schedule,
                    *diagnostics_gate,
                    ctx,
                )?
            }
            (DiscoveryMethod::StructureMcmc { .. }, super::SearchParams::Bayesian(params)) => {
                let schedule = self.schedule.as_ref().ok_or_else(no_schedule)?;
                discover_pooled_structure_mcmc(tables, variables, params, schedule, ctx)?
            }
            (
                DiscoveryMethod::CiScreenedPosterior { weight, .. },
                super::SearchParams::Screened { bayesian, screen },
            ) => {
                let schedule = self.schedule.as_ref().ok_or_else(no_schedule)?;
                let soft = match weight {
                    ScreenWeight::None => CiSoftWeight::None,
                    ScreenWeight::BayesFactor => CiSoftWeight::BayesFactor,
                    ScreenWeight::PosteriorDependence => CiSoftWeight::PosteriorDependence,
                };
                discover_pooled_ci_screened_posterior(
                    tables, variables, bayesian, screen, schedule, soft, ctx,
                )?
            }
            _ => {
                return Err(crate::compile_reason!(
                    "route_not_supported",
                    "only the exact, order-MCMC, structure-MCMC and CI-screened posteriors pool \
                     across imputations"
                ));
            }
        };
        let query = self.query(variables.to_vec())?;
        AcceptedPosterior::pooled(&query, posterior, tables, source)
    }
}

impl crate::Study {
    /// Provenance of the structure this study reads, when it was accepted
    /// from a compiled discovery: on its accepted graph, or on its accepted
    /// graph posterior.
    pub(crate) fn structure_provenance(&self) -> Option<&StructureProvenance> {
        self.graph.provenance().or(self.config.posterior_provenance.as_deref())
    }

    /// Shared handle of [`Self::structure_provenance`].
    pub(crate) fn structure_provenance_shared(&self) -> Option<Arc<StructureProvenance>> {
        self.graph.provenance_shared().or_else(|| self.config.posterior_provenance.clone())
    }
}

/// Attach the executable specifications a builder carried to the study it built.
///
/// # Errors
///
/// A specification beside a query it does not execute, a discovery query
/// without its specification (unless only inspecting), or a specification
/// that does not state the study's query.
pub(crate) fn attach_specifications(
    study: &mut crate::Study,
    discovery: Option<Arc<DiscoverySpec>>,
    mechanisms: Option<Arc<MechanismProgram>>,
    inspect_only: bool,
) -> Result<(), CausalError> {
    match (&study.query, &discovery) {
        (CausalQuery::Discover(query), Some(spec)) => spec.check_query(query)?,
        (CausalQuery::Discover(_), None) if !inspect_only => {
            return Err(crate::compile_reason!(
                "required_option_missing",
                "a structure-discovery study needs its executable search; build it with \
                 StudyBuilder::discovery"
            ));
        }
        (_, Some(_)) => {
            return Err(crate::compile_reason!(
                "option_not_applicable",
                "a discovery specification applies to a structure-discovery query only"
            ));
        }
        (_, None) => {}
    }
    if mechanisms.is_some()
        && !matches!(study.query, CausalQuery::Attribute(_) | CausalQuery::Simulate(_))
    {
        return Err(crate::compile_reason!(
            "option_not_applicable",
            "a mechanism program applies to an attribution or simulation query only"
        ));
    }
    if discovery.is_some() || mechanisms.is_some() {
        let config = Arc::make_mut(&mut study.config);
        config.discovery = discovery;
        config.mechanisms = mechanisms;
    }
    Ok(())
}

#[cfg(test)]
mod pooled_question_tests {
    use super::*;
    use antecedent_core::VariableId;

    #[test]
    fn the_pooled_question_reads_every_input() {
        let vars = [VariableId::from_raw(0), VariableId::from_raw(1)];
        let base = pooled_question([1; 32], &[[2; 32], [3; 32]], &vars, Some("run"));
        assert_eq!(base, pooled_question([1; 32], &[[2; 32], [3; 32]], &vars, Some("run")));
        assert_ne!(base, pooled_question([9; 32], &[[2; 32], [3; 32]], &vars, Some("run")));
        assert_ne!(base, pooled_question([1; 32], &[[3; 32], [2; 32]], &vars, Some("run")));
        assert_ne!(base, pooled_question([1; 32], &[[2; 32]], &vars, Some("run")));
        assert_ne!(base, pooled_question([1; 32], &[[2; 32], [3; 32]], &vars[..1], Some("run")));
        assert_ne!(base, pooled_question([1; 32], &[[2; 32], [3; 32]], &vars, None));
    }
}
