//! Graph prior / posterior types and Bayesian discovery engine trait.
//!
//! Scoring uses [`antecedent_state::GraphScoreFamily`] (Gaussian BIC) rather than
//! `antecedent-model::MechanismFamily`, keeping discovery above the model crate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use std::sync::Arc;

use antecedent_core::{ExecutionContext, Lag, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, Pag};
use antecedent_prob::{
    GraphIdentFlag, HessianFactorization, InferenceDiagnostics, WeightedGraphSamples,
    parameter_mcmc_diagnostics,
};
use antecedent_state::GraphScoreFamily;

use crate::adjacency_mask::{AdjacencyMask, LagMask, edge_bits_fit, parent_bits};
use crate::constraints::DiscoveryConstraints;
use crate::edge_prior::{EdgePriors, SoftTiers};
use crate::error::DiscoveryError;
use crate::result::LaggedLink;

/// Default width of an exact DAG listing (~3.8M DAGs at 6).
///
/// [`crate::ExactDagPosterior::new`] enumerates up to this width and, above it, samples with
/// order MCMC. A caller who declares a wider listing with [`crate::ExactDagPosterior::with_max_nodes`]
/// is admitted by the execution pool's byte quote, not by this constant.
pub const EXACT_ENUM_MAX_NODES: usize = 6;

/// Prior over DAG structures for Bayesian discovery.
#[derive(Clone)]
pub struct GraphPrior {
    /// Discovery constraints (forbidden / required / max-parents / tiers).
    pub constraints: DiscoveryConstraints,
    /// Independent Bernoulli edge-inclusion probability (`None` = uniform over valid DAGs).
    pub edge_inclusion: Option<f64>,
    /// Sparse per-edge inclusion probabilities (`None` = every edge uses `edge_inclusion`).
    pub edge_priors: Option<EdgePriors>,
    /// A prior penalty on edges against a declared tier order, short of forbidding them
    /// (`None` = none). Hard tiers in `constraints` win over it.
    pub soft_tiers: Option<SoftTiers>,
}

/// The `Debug` text is part of the configuration digest of a discovery query, so a prior that
/// sets neither per-edge factor prints exactly as it did before those fields existed.
impl std::fmt::Debug for GraphPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("GraphPrior");
        debug.field("constraints", &self.constraints).field("edge_inclusion", &self.edge_inclusion);
        if self.edge_priors.is_some() {
            debug.field("edge_priors", &self.edge_priors);
        }
        if self.soft_tiers.is_some() {
            debug.field("soft_tiers", &self.soft_tiers);
        }
        debug.finish()
    }
}

impl Default for GraphPrior {
    fn default() -> Self {
        Self::uniform()
    }
}

impl GraphPrior {
    /// Uniform prior over constraint-valid DAGs.
    #[must_use]
    pub fn uniform() -> Self {
        Self {
            constraints: DiscoveryConstraints {
                temporal: crate::constraints::TemporalConstraints {
                    max_lag: Lag::CONTEMPORANEOUS,
                    min_lag: Lag::CONTEMPORANEOUS,
                },
                ..DiscoveryConstraints::default()
            },
            edge_inclusion: None,
            edge_priors: None,
            soft_tiers: None,
        }
    }

    /// Independent Bernoulli(`p`) edge prior (plus constraints).
    ///
    /// # Errors
    ///
    /// `p` outside `(0, 1)`.
    pub fn bernoulli_edges(p: f64) -> Result<Self, DiscoveryError> {
        if !(p > 0.0 && p < 1.0) {
            return Err(DiscoveryError::Refused {
                code: antecedent_core::reason_code!("invalid_argument"),
                message: format!(
                    "{}: the Bernoulli edge prior requires p in (0, 1)",
                    antecedent_core::reason_details::structure_posterior::EDGE_PRIOR_PROBABILITY
                ),
            });
        }
        Ok(Self {
            constraints: DiscoveryConstraints {
                temporal: crate::constraints::TemporalConstraints {
                    max_lag: Lag::CONTEMPORANEOUS,
                    min_lag: Lag::CONTEMPORANEOUS,
                },
                ..DiscoveryConstraints::default()
            },
            edge_inclusion: Some(p),
            edge_priors: None,
            soft_tiers: None,
        })
    }

    /// Validate the public edge-inclusion field with the constructor's probability contract.
    pub(crate) fn validate_edge_inclusion(&self) -> Result<(), DiscoveryError> {
        if self.edge_inclusion.is_some_and(|p| !(p > 0.0 && p < 1.0)) {
            return Err(DiscoveryError::Refused {
                code: antecedent_core::reason_code!("invalid_argument"),
                message: format!(
                    "{}: the Bernoulli edge prior requires p in (0, 1)",
                    antecedent_core::reason_details::structure_posterior::EDGE_PRIOR_PROBABILITY
                ),
            });
        }
        Ok(())
    }

    /// Validate the edge-inclusion probability and, against `variables`, the per-edge map and
    /// soft tiers: probabilities in `(0, 1)`, known variables, no repeated or self edge, no
    /// listed edge the hard constraints forbid, a finite non-negative soft-tier penalty.
    pub(crate) fn validate_for(&self, variables: &[VariableId]) -> Result<(), DiscoveryError> {
        self.validate_edge_inclusion()?;
        if self.edge_priors.is_none() && self.soft_tiers.is_none() {
            return Ok(());
        }
        let index = crate::constraints::ConstraintIndex::compile(&self.constraints);
        crate::edge_prior::validate(
            self.edge_priors.as_ref(),
            self.soft_tiers.as_ref(),
            variables,
            |i, j| index.is_forbidden(&self.constraints, static_link(variables, i, j)),
        )
    }

    /// Attach constraints.
    #[must_use]
    pub fn with_constraints(mut self, constraints: DiscoveryConstraints) -> Self {
        self.constraints = constraints;
        self
    }

    /// Attach a sparse per-edge inclusion map (with the default for unlisted edges).
    #[must_use]
    pub fn with_edge_priors(mut self, edge_priors: EdgePriors) -> Self {
        self.edge_priors = Some(edge_priors);
        self
    }

    /// Attach a soft tier order: a prior penalty on edges against it, short of forbidding them.
    #[must_use]
    pub fn with_soft_tiers(mut self, soft_tiers: SoftTiers) -> Self {
        self.soft_tiers = Some(soft_tiers);
        self
    }
}

/// Graph class of each [`GraphPosterior`] atom.
///
/// DAG is the default constructor shape. CPDAG/PAG/ADMG atoms are packed into
/// the same [`AdjacencyMask`]s (undirected / bidirected = both directed bits) and
/// optional [`GraphPosterior::mark_masks`] for PAG circle marks. ADMG packing
/// is bidirected-edge semantics, not PAG circle marks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum GraphPosteriorAtomKind {
    /// Directed acyclic atoms. The historical constructor default.
    #[default]
    Dag,
    /// Completed partial DAG atoms. Both directed bits encode an undirected edge.
    Cpdag,
    /// Partial ancestral graph atoms. Both directed bits encode a bidirected
    /// edge; [`GraphPosterior::mark_masks`] flags circle endpoints.
    Pag,
    /// Acyclic directed mixed graph atoms. Both directed bits encode a
    /// bidirected (latent-confounder) edge. Circle marks are unused: this is
    /// ADMG semantics, not PAG.
    Admg,
    /// Contemporaneous temporal ADMG atoms. Packing matches [`Self::Admg`]:
    /// both directed bits are a bidirected edge. Each variable is one lag-0
    /// node, so general identification is the static ADMG functional.
    TemporalAdmg,
}

impl GraphPosteriorAtomKind {
    /// Wire / matrix name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dag => "Dag",
            Self::Cpdag => "Cpdag",
            Self::Pag => "Pag",
            Self::Admg => "Admg",
            Self::TemporalAdmg => "TemporalAdmg",
        }
    }
}

/// Columnar graph posterior.
///
/// Edge marginals are packed length `n_vars * n_vars` (row-major `from * n_vars + to`; diagonal
/// unused / zero). Adjacency samples are packed directed-edge sets ([`AdjacencyMask`], bit
/// layout [`edge_bit`]) over any number of variables whose edge bits a `u32` addresses.
///
/// The fields are private: [`Self::from_atoms`] validates that every per-atom and per-cell
/// column agrees in length with the atoms and the variable count, and the builder methods keep
/// that true, so a posterior that exists is consistent. The atoms are the one canonical
/// description of the graphs; the keys, the single-word packings and the orientation
/// marginals are derived from them or from the edge marginals.
///
/// When the search was restricted to a candidate set (for example
/// [`crate::CiScreenedPosterior`], which proposes only pairs its CI screen kept), the
/// marginals are conditional on that restriction: a pair outside it is never sampled, so
/// its marginal reflects the screen, not the data. Such runs name the excluded pairs in
/// [`InferenceDiagnostics::notes`].
#[derive(Clone, Debug)]
pub struct GraphPosterior {
    n_vars: usize,
    weights: Arc<[f64]>,
    atoms: Arc<[AdjacencyMask]>,
    graph_keys: Arc<[u64]>,
    edge_marginals: Arc<[f64]>,
    ess: f64,
    diagnostics: InferenceDiagnostics,
    rejected_invalid: u64,
    edge_mcse: Option<Arc<[f64]>>,
    edge_rhat: Option<Arc<[f64]>>,
    edge_ess: Option<Arc<[f64]>>,
    lagged_edge_mcse: Option<Arc<[f64]>>,
    lagged_edge_marginals: Option<Arc<[f64]>>,
    max_lag: Option<u32>,
    lag_masks: Option<Arc<[LagMask]>>,
    lag_bidirected_masks: Option<Arc<[LagMask]>>,
    atom_kind: GraphPosteriorAtomKind,
    mark_atoms: Option<Arc<[AdjacencyMask]>>,
    algorithm: Option<Arc<str>>,
}

/// How a posterior's atoms were produced: the sampler's effective sample size, its
/// convergence diagnostics and the count of proposals rejected as invalid.
#[derive(Clone, Debug)]
pub struct SamplingSummary {
    /// Effective sample size of the weighted atoms; finite and positive.
    pub ess: f64,
    /// Inference diagnostics of the run that produced the atoms.
    pub diagnostics: InferenceDiagnostics,
    /// Proposals rejected as invalid (cyclic or constraint-violating) during sampling.
    pub rejected_invalid: u64,
}

impl GraphPosterior {
    /// Fail-closed constructor over single-word adjacency bitmasks.
    ///
    /// The earlier constructor: [`Self::from_atoms`] with each `u64` read as the packing of a
    /// graph on at most eight nodes. Use [`Self::from_atoms`] for [`AdjacencyMask`]s.
    ///
    /// # Errors
    ///
    /// Those of [`Self::from_atoms`].
    pub fn new(
        n_vars: usize,
        weights: impl Into<Arc<[f64]>>,
        adjacency: impl Into<Arc<[u64]>>,
        edge_marginals: impl Into<Arc<[f64]>>,
        orientation_marginals: impl Into<Arc<[f64]>>,
        sampling: SamplingSummary,
    ) -> Result<Self, DiscoveryError> {
        let adjacency = adjacency.into();
        Self::from_atoms(
            n_vars,
            weights,
            adjacency.iter().copied(),
            edge_marginals,
            orientation_marginals,
            sampling,
        )
    }

    /// Fail-closed constructor.
    ///
    /// Entries may repeat an adjacency mask (one entry per sample). They are
    /// kept as given, so `ess` and per-entry lag masks stay aligned; effect
    /// consumers treat repeated entries as one graph carrying their combined
    /// weight. `atoms` takes [`AdjacencyMask`]s or the single-word `u64` packing of a graph on
    /// at most eight nodes.
    ///
    /// `orientation_marginals` is the same directed-edge inclusion as `edge_marginals` (a DAG
    /// mask has no separate undirected bit); it is accepted for the call shape of the earlier
    /// constructor and refused when it differs, so a caller cannot believe two distinct
    /// quantities were stored.
    ///
    /// # Errors
    ///
    /// Empty ensemble, length mismatch, non-finite weights, non-positive or non-finite total
    /// mass, a variable count whose edge bits a `u32` does not address, orientation marginals
    /// that differ from the edge marginals, or two distinct adjacency sets with one key.
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    pub fn from_atoms(
        n_vars: usize,
        weights: impl Into<Arc<[f64]>>,
        atoms: impl IntoIterator<Item = impl Into<AdjacencyMask>>,
        edge_marginals: impl Into<Arc<[f64]>>,
        orientation_marginals: impl Into<Arc<[f64]>>,
        sampling: SamplingSummary,
    ) -> Result<Self, DiscoveryError> {
        let SamplingSummary { ess, diagnostics, rejected_invalid } = sampling;
        let weights = weights.into();
        let atoms: Arc<[AdjacencyMask]> = atoms.into_iter().map(Into::into).collect();
        let edge_marginals = edge_marginals.into();
        let orientation_marginals = orientation_marginals.into();
        let n_graphs = weights.len();
        if n_graphs == 0 {
            return Err(DiscoveryError::unsupported("empty graph posterior"));
        }
        if atoms.len() != n_graphs {
            return Err(DiscoveryError::unsupported("adjacency/weights length mismatch"));
        }
        if !edge_bits_fit(n_vars) {
            return Err(DiscoveryError::unsupported(
                "graph posterior has more edge bits than a u32 bit index addresses",
            ));
        }
        let cell = n_vars.saturating_mul(n_vars);
        if edge_marginals.len() != cell || orientation_marginals.len() != cell {
            return Err(DiscoveryError::unsupported("edge/orientation marginal length mismatch"));
        }
        if edge_marginals
            .iter()
            .zip(orientation_marginals.iter())
            .any(|(edge, orientation)| edge.to_bits() != orientation.to_bits())
        {
            return Err(DiscoveryError::unsupported(
                "orientation marginals are the directed-edge marginals and must equal them",
            ));
        }
        let mut total = 0.0;
        for &w in weights.iter() {
            if !w.is_finite() || w < 0.0 {
                return Err(DiscoveryError::unsupported("non-finite or negative posterior weight"));
            }
            total += w;
        }
        if !(total.is_finite() && total > 0.0) {
            return Err(DiscoveryError::unsupported(
                "posterior mass must have a finite positive total",
            ));
        }
        if !ess.is_finite() || ess <= 0.0 {
            return Err(DiscoveryError::unsupported("invalid ESS"));
        }
        let graph_keys = distinct_graph_keys(&atoms)?;
        Ok(Self {
            n_vars,
            weights,
            atoms,
            graph_keys,
            edge_marginals,
            ess,
            diagnostics,
            rejected_invalid,
            edge_mcse: None,
            edge_rhat: None,
            edge_ess: None,
            lagged_edge_mcse: None,
            lagged_edge_marginals: None,
            max_lag: None,
            lag_masks: None,
            lag_bidirected_masks: None,
            atom_kind: GraphPosteriorAtomKind::Dag,
            mark_atoms: None,
            algorithm: None,
        })
    }

    /// Number of variables.
    #[must_use]
    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// Number of retained graph atoms (unique DAGs or MCMC samples).
    #[must_use]
    pub fn n_graphs(&self) -> usize {
        self.weights.len()
    }

    /// Normalized posterior weights (length [`Self::n_graphs`]).
    #[must_use]
    pub fn weights(&self) -> &Arc<[f64]> {
        &self.weights
    }

    /// Packed adjacency sets (length [`Self::n_graphs`]); see [`edge_bit`]. The canonical
    /// description of the graphs.
    #[must_use]
    pub fn atoms(&self) -> &Arc<[AdjacencyMask]> {
        &self.atoms
    }

    /// The single-word packing of [`Self::atoms`], the earlier representation: `None` unless
    /// every atom fits one word (a graph on at most eight nodes).
    #[must_use]
    pub fn adjacency_words(&self) -> Option<Vec<u64>> {
        self.atoms.iter().map(AdjacencyMask::to_word).collect()
    }

    /// Opaque keys: [`AdjacencyMask::key`] of each adjacency set (the single-word mask itself
    /// for a graph on at most eight nodes). Distinct sets always carry distinct keys.
    #[must_use]
    pub fn graph_keys(&self) -> &Arc<[u64]> {
        &self.graph_keys
    }

    /// Directed-edge inclusion, length `n_vars * n_vars`.
    ///
    /// For a DAG mask this is `P(i → j)`. It is the same event as
    /// [`Self::orientation_marginals`]: the mask has no separate undirected bit.
    #[must_use]
    pub fn edge_marginals(&self) -> &Arc<[f64]> {
        &self.edge_marginals
    }

    /// `P(i → j)`: the same values as [`Self::edge_marginals`]. A PAG atom's circle marks live
    /// in [`Self::mark_atoms`], not here.
    #[must_use]
    pub fn orientation_marginals(&self) -> &Arc<[f64]> {
        &self.edge_marginals
    }

    /// Kish effective number of graphs, `(Σw)² / Σw²`, of the weight vector.
    ///
    /// A measure of how concentrated the posterior is over graphs (1 = a single graph),
    /// **not** a sampling effective sample size: a sharply identified exact posterior has a
    /// value near 1. Sampling accuracy of MCMC posteriors is in
    /// [`InferenceDiagnostics::ess_bulk_min`] and [`Self::edge_mcse`].
    #[must_use]
    pub fn ess(&self) -> f64 {
        self.ess
    }

    /// Chain / analytic diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> &InferenceDiagnostics {
        &self.diagnostics
    }

    /// Graphs rejected as cyclic / constraint-invalid during search.
    #[must_use]
    pub fn rejected_invalid(&self) -> u64 {
        self.rejected_invalid
    }

    /// Monte-Carlo standard error of each entry of [`Self::edge_marginals`] (same packing),
    /// `sqrt(p(1-p) / ESS)` from the chains' bulk ESS. `None` for exact posteriors, whose
    /// marginals carry no sampling error; `0` for an indicator that never varied.
    #[must_use]
    pub fn edge_mcse(&self) -> Option<&Arc<[f64]>> {
        self.edge_mcse.as_ref()
    }

    /// Split R-hat of each entry of [`Self::edge_marginals`]'s indicator across the chains
    /// (same packing). `None` for exact posteriors. A cell whose indicator never varied, or was
    /// not sampled, reports `1`; an indicator the chains disagree on without moving reports `∞`.
    #[must_use]
    pub fn edge_rhat(&self) -> Option<&Arc<[f64]>> {
        self.edge_rhat.as_ref()
    }

    /// Bulk effective sample size of each entry of [`Self::edge_marginals`]'s indicator across
    /// the chains (same packing). `None` for exact posteriors. A cell whose indicator never
    /// varied, or was not sampled, reports the total retained draw count.
    #[must_use]
    pub fn edge_ess(&self) -> Option<&Arc<[f64]>> {
        self.edge_ess.as_ref()
    }

    /// Monte-Carlo standard error of each entry of [`Self::lagged_edge_marginals`].
    #[must_use]
    pub fn lagged_edge_mcse(&self) -> Option<&Arc<[f64]>> {
        self.lagged_edge_mcse.as_ref()
    }

    /// Optional lagged-edge marginals for DBN templates
    /// (packing `(lag - 1) * n_vars * n_vars + from * n_vars + to`, lag ≥ 1).
    #[must_use]
    pub fn lagged_edge_marginals(&self) -> Option<&Arc<[f64]>> {
        self.lagged_edge_marginals.as_ref()
    }

    /// Max lag encoded in [`Self::lagged_edge_marginals`] (`None` if static).
    #[must_use]
    pub fn max_lag(&self) -> Option<u32> {
        self.max_lag
    }

    /// Optional per-atom lag-edge sets (DBN templates; same length as [`Self::atoms`]); bit
    /// `(lag - 1) * n_vars² + from * n_vars + to` is the edge `from(t - lag) → to(t)`.
    #[must_use]
    pub fn lag_masks(&self) -> Option<&Arc<[LagMask]>> {
        self.lag_masks.as_ref()
    }

    /// Optional per-atom lagged latent-confounder sets (same length and bit layout as
    /// [`Self::lag_masks`]): bit `(lag - 1) * n_vars² + from * n_vars + to` is
    /// `from(t - lag) ↔ to(t)`. Present only for lagged [`GraphPosteriorAtomKind::TemporalAdmg`]
    /// atoms, whose directed lagged edges are [`Self::lag_masks`].
    #[must_use]
    pub fn lag_bidirected_masks(&self) -> Option<&Arc<[LagMask]>> {
        self.lag_bidirected_masks.as_ref()
    }

    /// Class of every atom. [`GraphPosterior::from_atoms`] leaves this as
    /// [`GraphPosteriorAtomKind::Dag`].
    #[must_use]
    pub fn atom_kind(&self) -> GraphPosteriorAtomKind {
        self.atom_kind
    }

    /// Optional PAG circle-endpoint sets, same length as [`Self::atoms`]. Bit `(from, to)`
    /// means the `from` endpoint of that ordered pair is a circle. Unused for DAG and CPDAG
    /// atoms.
    #[must_use]
    pub fn mark_atoms(&self) -> Option<&Arc<[AdjacencyMask]>> {
        self.mark_atoms.as_ref()
    }

    /// The single-word packing of [`Self::mark_atoms`]: `None` unless there are marks and every
    /// one fits one word.
    #[must_use]
    pub fn mark_words(&self) -> Option<Vec<u64>> {
        self.mark_atoms.as_ref()?.iter().map(AdjacencyMask::to_word).collect()
    }

    /// The circle-endpoint set of atom `index`: empty when the posterior carries no marks.
    #[must_use]
    pub fn mark_atom(&self, index: usize) -> AdjacencyMask {
        self.mark_atoms
            .as_ref()
            .and_then(|marks| marks.get(index))
            .cloned()
            .unwrap_or(AdjacencyMask::EMPTY)
    }

    /// Which structure-learning algorithm produced this posterior.
    ///
    /// `None` when the producer did not tag it. Carried so downstream plan records and
    /// artifacts can name the real algorithm rather than a generic label — a posterior
    /// handed to a study no longer arrives with that provenance implied by the call.
    #[must_use]
    pub fn algorithm(&self) -> Option<&Arc<str>> {
        self.algorithm.as_ref()
    }

    /// Replace the edge marginals (the orientation marginals follow), keeping their length.
    ///
    /// For a producer that floors or otherwise adjusts the marginals after the fact; the
    /// per-edge Monte-Carlo columns are untouched.
    ///
    /// # Errors
    ///
    /// Length differs from `n_vars²`.
    pub(crate) fn replace_edge_marginals(
        &mut self,
        marginals: impl Into<Arc<[f64]>>,
    ) -> Result<(), DiscoveryError> {
        let marginals = marginals.into();
        if marginals.len() != self.edge_marginals.len() {
            return Err(DiscoveryError::unsupported("edge marginal length mismatch"));
        }
        self.edge_marginals = marginals;
        Ok(())
    }

    /// Record a note in the diagnostics of the run.
    pub(crate) fn push_note(&mut self, note: impl Into<Arc<str>>) {
        self.diagnostics.notes.push(note.into());
    }

    /// Attach Monte-Carlo standard errors of the edge marginals (`n_vars²` packing).
    ///
    /// # Errors
    ///
    /// Length differs from the edge marginals.
    pub fn with_edge_mcse(mut self, mcse: Vec<f64>) -> Result<Self, DiscoveryError> {
        if mcse.len() != self.edge_marginals.len() {
            return Err(DiscoveryError::unsupported("edge MCSE length mismatch"));
        }
        self.edge_mcse = Some(Arc::from(mcse));
        Ok(self)
    }

    /// Attach the per-edge split R-hat and bulk ESS across chains (`n_vars²` packing).
    ///
    /// # Errors
    ///
    /// Either length differs from the edge marginals.
    pub fn with_edge_chain_diagnostics(
        mut self,
        rhat: Vec<f64>,
        ess: Vec<f64>,
    ) -> Result<Self, DiscoveryError> {
        if rhat.len() != self.edge_marginals.len() || ess.len() != self.edge_marginals.len() {
            return Err(DiscoveryError::unsupported("edge R-hat/ESS length mismatch"));
        }
        self.edge_rhat = Some(Arc::from(rhat));
        self.edge_ess = Some(Arc::from(ess));
        Ok(self)
    }

    /// Attach Monte-Carlo standard errors of the lagged-edge marginals.
    ///
    /// # Errors
    ///
    /// Length differs from the lagged marginals, or the posterior has none.
    pub fn with_lagged_edge_mcse(mut self, mcse: Vec<f64>) -> Result<Self, DiscoveryError> {
        match &self.lagged_edge_marginals {
            Some(m) if m.len() == mcse.len() => {
                self.lagged_edge_mcse = Some(Arc::from(mcse));
                Ok(self)
            }
            _ => Err(DiscoveryError::unsupported("lagged edge MCSE length mismatch")),
        }
    }

    /// Declare that every adjacency mask is a CPDAG, PAG, or ADMG atom, not a DAG.
    #[must_use]
    pub fn with_atom_kind(mut self, kind: GraphPosteriorAtomKind) -> Self {
        self.atom_kind = kind;
        self
    }

    /// Attach PAG circle-endpoint masks (same length as [`Self::atoms`]), single-word
    /// bitmasks: [`Self::with_mark_atoms`] takes them too.
    ///
    /// # Errors
    ///
    /// Length mismatch.
    pub fn with_mark_masks(self, masks: impl Into<Arc<[u64]>>) -> Result<Self, DiscoveryError> {
        let masks = masks.into();
        self.with_mark_atoms(masks.iter().copied())
    }

    /// Attach PAG circle-endpoint sets (same length as [`Self::atoms`]).
    ///
    /// # Errors
    ///
    /// Length mismatch.
    pub fn with_mark_atoms(
        mut self,
        marks: impl IntoIterator<Item = impl Into<AdjacencyMask>>,
    ) -> Result<Self, DiscoveryError> {
        let marks: Arc<[AdjacencyMask]> = marks.into_iter().map(Into::into).collect();
        if marks.len() != self.n_graphs() {
            return Err(DiscoveryError::unsupported("mark_masks/adjacency length mismatch"));
        }
        self.mark_atoms = Some(marks);
        Ok(self)
    }

    /// Tag this posterior with the algorithm that produced it.
    #[must_use]
    pub fn with_algorithm(mut self, algorithm: impl Into<Arc<str>>) -> Self {
        self.algorithm = Some(algorithm.into());
        self
    }

    /// Attach lagged-edge marginals (DBN).
    ///
    /// # Errors
    ///
    /// Length mismatch vs `max_lag * n_vars²`.
    pub fn with_lagged_marginals(
        mut self,
        max_lag: u32,
        lagged: impl Into<Arc<[f64]>>,
    ) -> Result<Self, DiscoveryError> {
        let lagged = lagged.into();
        let expect = (max_lag as usize).saturating_mul(self.n_vars.saturating_mul(self.n_vars));
        if lagged.len() != expect {
            return Err(DiscoveryError::unsupported("lagged edge marginal length mismatch"));
        }
        self.lagged_edge_marginals.replace(lagged);
        self.max_lag = Some(max_lag);
        Ok(self)
    }

    /// Attach per-atom lag-edge sets (same length as the atoms): single-word `u64` packings or
    /// [`LagMask`]s of any width.
    ///
    /// # Errors
    ///
    /// Length mismatch.
    pub fn with_lag_masks(
        mut self,
        masks: impl IntoIterator<Item = impl Into<LagMask>>,
    ) -> Result<Self, DiscoveryError> {
        let masks: Arc<[LagMask]> = masks.into_iter().map(Into::into).collect();
        if masks.len() != self.n_graphs() {
            return Err(DiscoveryError::unsupported("lag_masks/adjacency length mismatch"));
        }
        self.lag_masks = Some(masks);
        Ok(self)
    }

    /// Drop the lag template (lag masks, latent-confounder lag masks, lagged marginals and
    /// their errors, `max_lag`), leaving the contemporaneous atoms.
    #[must_use]
    pub fn without_lag_template(mut self) -> Self {
        self.lag_masks = None;
        self.lag_bidirected_masks = None;
        self.lagged_edge_marginals = None;
        self.lagged_edge_mcse = None;
        self.max_lag = None;
        self
    }

    /// Attach per-atom lagged latent-confounder sets to a lagged temporal-ADMG posterior.
    ///
    /// The directed lagged edges are [`Self::lag_masks`] and the contemporaneous ADMG is
    /// [`Self::atoms`]; with this the atom of position `i` is
    /// [`Self::temporal_admg_atom`]`(i)`.
    ///
    /// # Errors
    ///
    /// The posterior is not [`GraphPosteriorAtomKind::TemporalAdmg`], carries no lag masks or
    /// `max_lag` yet, or the masks differ in length from the atoms.
    pub fn with_lag_bidirected_masks(
        mut self,
        masks: impl IntoIterator<Item = impl Into<LagMask>>,
    ) -> Result<Self, DiscoveryError> {
        let masks: Arc<[LagMask]> = masks.into_iter().map(Into::into).collect();
        if self.atom_kind != GraphPosteriorAtomKind::TemporalAdmg {
            return Err(DiscoveryError::unsupported(
                "lagged latent-confounder masks belong to TemporalAdmg atoms",
            ));
        }
        if self.lag_masks.is_none() || self.max_lag.is_none() {
            return Err(DiscoveryError::unsupported(
                "lagged latent-confounder masks require the directed lag masks and max_lag first",
            ));
        }
        if masks.len() != self.n_graphs() {
            return Err(DiscoveryError::unsupported(
                "lag_bidirected_masks/adjacency length mismatch",
            ));
        }
        self.lag_bidirected_masks = Some(masks);
        Ok(self)
    }

    /// Whether the atoms are lagged temporal-ADMG templates: [`GraphPosteriorAtomKind::TemporalAdmg`]
    /// atoms that carry per-atom lag masks and a `max_lag`.
    #[must_use]
    pub fn is_lagged_temporal_admg(&self) -> bool {
        self.atom_kind == GraphPosteriorAtomKind::TemporalAdmg
            && self.lag_masks.is_some()
            && self.max_lag.is_some()
    }

    /// Atom `index` of a lagged temporal-ADMG posterior; `None` for any other posterior or an
    /// index outside it.
    #[must_use]
    pub fn temporal_admg_atom(&self, index: usize) -> Option<crate::TemporalAdmgAtom> {
        if !self.is_lagged_temporal_admg() || index >= self.n_graphs() {
            return None;
        }
        let directed = self.lag_masks.as_ref()?.get(index)?.clone();
        let bidirected = match self.lag_bidirected_masks.as_ref() {
            Some(masks) => masks.get(index)?.clone(),
            None => LagMask::EMPTY,
        };
        Some(crate::TemporalAdmgAtom {
            contemporaneous: self.atoms.get(index)?.clone(),
            lagged_directed: directed,
            lagged_bidirected: bidirected,
        })
    }

    /// Convert to envelope ensemble (all graphs marked identified).
    ///
    /// # Errors
    ///
    /// Shape failures from [`WeightedGraphSamples`].
    pub fn to_weighted_samples(&self) -> Result<WeightedGraphSamples, DiscoveryError> {
        if self.atom_kind == GraphPosteriorAtomKind::Dag {
            for atom in self.atoms.iter() {
                if !crate::adjacency_mask::mask_is_dag(atom, self.n_vars) {
                    let refusal = antecedent_graph::error::CyclicDagRefusal::unsupported(
                        antecedent_graph::error::DagOperation::GraphPosterior,
                        "graph_posterior",
                        "a DAG-atom posterior does not drop a cyclic atom or mark it \
                         identified; hold the directed edges as a CyclicDigraph and read \
                         condensation, or ask sigma_separates for a conditional-independence \
                         question",
                    );
                    return Err(DiscoveryError::data_msg(refusal.to_string()));
                }
            }
        }
        let identified = Arc::from(vec![GraphIdentFlag::Identified; self.n_graphs()]);
        let mut g = WeightedGraphSamples::new(
            Arc::clone(&self.weights),
            identified,
            Arc::clone(&self.graph_keys),
        )?;
        g.edge_marginals = Some(Arc::clone(&self.edge_marginals));
        g.orientation_marginals = Some(Arc::clone(&self.edge_marginals));
        Ok(g)
    }

    /// The posterior over Markov equivalence classes this DAG posterior induces.
    ///
    /// Every DAG atom is replaced by its CPDAG (the essential graph: its skeleton, its
    /// v-structures and the edges Meek's rules compel) and the posterior mass of the DAGs
    /// that share a CPDAG is summed, so the class probabilities are exact functions of the
    /// DAG posterior and a class the DAG posterior favours is not split across its members.
    /// The atoms keep first-seen order and carry [`GraphPosteriorAtomKind::Cpdag`]: both
    /// directed bits of an unordered pair mark an undirected edge. The edge marginals are the
    /// class posterior's bit inclusion, so an undirected edge counts in both directions.
    ///
    /// The chain diagnostics of a sampled posterior describe the DAG draws; the Monte-Carlo
    /// standard errors, split R-hat and bulk ESS of the per-edge DAG indicators do not carry
    /// over to class bit indicators and are dropped. The Kish count is recomputed on the
    /// class weights, and a note records the collapse.
    ///
    /// # Errors
    ///
    /// A posterior whose atoms are not DAGs, a lagged template posterior, or an atom that is
    /// not acyclic.
    pub fn to_equivalence_classes(&self) -> Result<Self, DiscoveryError> {
        if self.atom_kind != GraphPosteriorAtomKind::Dag {
            return Err(DiscoveryError::unsupported(
                "only a posterior over DAG atoms collapses to equivalence classes",
            ));
        }
        if self.max_lag.is_some() || self.lag_masks.is_some() {
            return self.to_temporal_equivalence_classes();
        }
        let n = self.n_vars;
        let mut slot: std::collections::HashMap<AdjacencyMask, usize> =
            std::collections::HashMap::with_capacity(self.atoms.len());
        let mut classes: Vec<AdjacencyMask> = Vec::new();
        let mut mass: Vec<f64> = Vec::new();
        for (atom, &weight) in self.atoms.iter().zip(self.weights.iter()) {
            let dag = crate::adjacency_mask::dag_from_adjacency_mask(atom, n)?;
            let cpdag = crate::ges::dag_to_cpdag(&dag)?;
            let class = crate::adjacency_mask::adjacency_mask_from_cpdag(&cpdag)?;
            let at = *slot.entry(class.clone()).or_insert_with(|| {
                classes.push(class);
                mass.push(0.0);
                classes.len() - 1
            });
            mass[at] += weight;
        }
        let total: f64 = mass.iter().sum();
        let weights: Vec<f64> = mass.iter().map(|m| m / total).collect();
        let square: f64 = weights.iter().map(|w| w * w).sum();
        let ess = if square > 0.0 { 1.0 / square } else { 1.0 };
        let (edge, orientation) = accumulate_marginals(n, &weights, &classes);
        let mut diagnostics = self.diagnostics.clone();
        diagnostics.notes.push(Arc::from(format!(
            "equivalence_class_collapse dag_atoms={} classes={} effective_class_count={ess:.4}",
            self.n_graphs(),
            classes.len()
        )));
        let collapsed = Self::from_atoms(
            n,
            weights,
            classes,
            edge,
            orientation,
            SamplingSummary { ess, diagnostics, rejected_invalid: self.rejected_invalid },
        )?
        .with_atom_kind(GraphPosteriorAtomKind::Cpdag);
        Ok(match &self.algorithm {
            Some(algorithm) => collapsed.with_algorithm(format!("class_posterior({algorithm})")),
            None => collapsed.with_algorithm("class_posterior"),
        })
    }
}

impl GraphPosterior {
    /// The posterior pooled across imputations of the data: the equal-weight mixture over the
    /// imputations of each imputation's own structure posterior (its draw set, for a sampled
    /// posterior).
    ///
    /// Structure is selected afresh on every imputed table, so the pooled mass of a graph is
    /// `(1/K) * sum_k w_k(graph)`, and the pooled edge marginals (and, for a bounded-lag
    /// template posterior, the lagged marginals) are the means of the per-imputation ones. The
    /// mixture is what widens the structure uncertainty by the uncertainty in the data itself.
    ///
    /// The Monte-Carlo accounting of each run is kept, not dropped: the diagnostics notes state,
    /// per imputation, whether it converged, its effective sample size, its largest split R-hat
    /// and edge Monte-Carlo error and its rejected proposals; the pooled edge errors combine the
    /// independent runs (`sqrt(sum mcse_k^2) / K`) and the pooled effective sample size is
    /// `K^2 / sum (1 / ess_k)`, the equal-weight mixture's. Every posterior must be over the
    /// same variables, in the same order, with DAG atoms; lagged template posteriors must share
    /// one maximum lag.
    ///
    /// # Errors
    ///
    /// No posterior, a posterior over another variable count, over atoms that are not DAGs, a
    /// mixture of lagged and static posteriors or of different lag windows, or a posterior with
    /// latent-confounder lag masks.
    #[allow(
        clippy::too_many_lines,
        reason = "one pooling pass over DAG and lagged template posteriors"
    )]
    pub fn pooled_over_imputations(posteriors: &[Self]) -> Result<Self, DiscoveryError> {
        type Key = (AdjacencyMask, Option<AdjacencyMask>);
        let first = posteriors.first().ok_or_else(|| {
            DiscoveryError::unsupported("pooling over imputations needs at least one posterior")
        })?;
        let n = first.n_vars;
        for posterior in posteriors {
            if posterior.n_vars != n {
                return Err(DiscoveryError::unsupported(
                    "the imputations' posteriors are over different variable counts",
                ));
            }
            if posterior.atom_kind != GraphPosteriorAtomKind::Dag {
                return Err(DiscoveryError::unsupported(
                    "only posteriors over DAG atoms pool across imputations",
                ));
            }
            if posterior.max_lag != first.max_lag
                || posterior.lag_masks.is_some() != first.lag_masks.is_some()
                || posterior.lagged_edge_marginals.is_some()
                    != first.lagged_edge_marginals.is_some()
            {
                return Err(DiscoveryError::unsupported(
                    "the imputations' posteriors do not share one lag template",
                ));
            }
            if posterior.lag_bidirected_masks.is_some() {
                return Err(DiscoveryError::unsupported(
                    "a posterior with latent-confounder lag masks does not pool across imputations",
                ));
            }
        }
        let count = posteriors.len() as f64;
        let share = 1.0 / count;
        let mut slot: std::collections::HashMap<Key, usize> = std::collections::HashMap::new();
        let mut atoms: Vec<AdjacencyMask> = Vec::new();
        let mut lags: Vec<AdjacencyMask> = Vec::new();
        let mut mass: Vec<f64> = Vec::new();
        for posterior in posteriors {
            let total: f64 = posterior.weights.iter().sum();
            for (index, (atom, &weight)) in
                posterior.atoms.iter().zip(posterior.weights.iter()).enumerate()
            {
                let lag = posterior.lag_masks.as_ref().map(|masks| masks[index].clone());
                let at = *slot.entry((atom.clone(), lag.clone())).or_insert_with(|| {
                    atoms.push(atom.clone());
                    if let Some(lag) = lag {
                        lags.push(lag);
                    }
                    mass.push(0.0);
                    atoms.len() - 1
                });
                mass[at] += share * weight / total;
            }
        }
        let total: f64 = mass.iter().sum();
        let weights: Vec<f64> = mass.iter().map(|m| m / total).collect();
        let (edge, orientation) = accumulate_marginals(n, &weights, &atoms);
        // Mean of per-imputation vectors (marginals), and the independent-run combination of
        // per-imputation Monte-Carlo errors.
        let mean_of = |pick: &dyn Fn(&Self) -> Option<&Arc<[f64]>>| -> Option<Vec<f64>> {
            let first_cells = pick(first)?;
            let mut out = vec![0.0; first_cells.len()];
            for posterior in posteriors {
                for (cell, value) in out.iter_mut().zip(pick(posterior)?.iter()) {
                    *cell += share * value;
                }
            }
            Some(out)
        };
        let combined_error = |pick: &dyn Fn(&Self) -> Option<&Arc<[f64]>>| -> Option<Vec<f64>> {
            let first_cells = pick(first)?;
            let mut out = vec![0.0; first_cells.len()];
            for posterior in posteriors {
                for (cell, value) in out.iter_mut().zip(pick(posterior)?.iter()) {
                    *cell += value * value;
                }
            }
            Some(out.into_iter().map(|sum| sum.sqrt() / count).collect())
        };
        let ess = count * count / posteriors.iter().map(|p| 1.0 / p.ess).sum::<f64>();
        let mut diagnostics = first.diagnostics.clone();
        diagnostics.converged = posteriors.iter().all(|p| p.diagnostics.converged);
        let largest = |cells: Option<&Arc<[f64]>>| -> String {
            cells.map_or_else(
                || "none".to_owned(),
                |cells| format!("{:.4}", cells.iter().copied().fold(0.0_f64, f64::max)),
            )
        };
        diagnostics.notes.push(Arc::from(format!(
            "pooled_over_imputations imputations={} \
             method=equal_weight_mixture_of_per_imputation_draw_sets atoms={}",
            posteriors.len(),
            atoms.len()
        )));
        for (index, posterior) in posteriors.iter().enumerate() {
            diagnostics.notes.push(Arc::from(format!(
                "imputation {index}: converged={} ess={:.2} max_edge_rhat={} max_edge_mcse={} \
                 rejected_invalid={}",
                posterior.diagnostics.converged,
                posterior.ess,
                largest(posterior.edge_rhat.as_ref()),
                largest(posterior.edge_mcse.as_ref()),
                posterior.rejected_invalid
            )));
        }
        let rejected_invalid = posteriors.iter().map(|p| p.rejected_invalid).sum();
        let mut pooled = Self::from_atoms(
            n,
            weights,
            atoms,
            edge,
            orientation,
            SamplingSummary { ess, diagnostics, rejected_invalid },
        )?;
        if let Some(mcse) = combined_error(&|p| p.edge_mcse.as_ref()) {
            pooled = pooled.with_edge_mcse(mcse)?;
        }
        if let (Some(max_lag), Some(lagged)) =
            (first.max_lag, mean_of(&|p| p.lagged_edge_marginals.as_ref()))
        {
            pooled = pooled.with_lagged_marginals(max_lag, lagged)?;
            if let Some(mcse) = combined_error(&|p| p.lagged_edge_mcse.as_ref()) {
                pooled = pooled.with_lagged_edge_mcse(mcse)?;
            }
        }
        if first.lag_masks.is_some() {
            pooled = pooled.with_lag_masks(lags)?;
        }
        let shared = first
            .algorithm
            .as_ref()
            .filter(|label| posteriors.iter().all(|p| p.algorithm.as_ref() == Some(*label)));
        Ok(match shared {
            Some(algorithm) => pooled.with_algorithm(format!("pooled_imputations({algorithm})")),
            None => pooled.with_algorithm("pooled_imputations"),
        })
    }
}

impl GraphPosterior {
    /// The posterior over temporal equivalence classes a bounded-lag template posterior induces.
    ///
    /// Each template is unrolled to a window of `2L + 1` time slots of the `p` variables
    /// (`L` the maximum lag): the contemporaneous edges are repeated in slots `0..=L` and every
    /// lagged edge from slot `t + l` to slot `t` for `t` in `0..=L`, so each node of slots
    /// `0..=L` has its full parent set and the earliest slots are roots. Edges between slots
    /// are oriented by time, so they start directed; the unshielded colliders of the window and
    /// Meek's rules R1 to R4 then compel what they can, and the class is read off the
    /// contemporaneous edges of slot 0 (undirected edges carry both bits). Templates that share a
    /// lag mask and a contemporaneous class pool their mass.
    fn to_temporal_equivalence_classes(&self) -> Result<Self, DiscoveryError> {
        let (Some(max_lag), Some(lag_masks)) = (self.max_lag, self.lag_masks.as_ref()) else {
            return Err(DiscoveryError::unsupported(
                "a temporal collapse needs the lag masks of the template atoms",
            ));
        };
        let p = self.n_vars;
        let lags = max_lag as usize;
        let cell = lags * p * p;
        let slots = 2 * lags + 1;
        if slots * p > 255 {
            return Err(DiscoveryError::unsupported("the unrolled window is too wide to collapse"));
        }
        let mut slot: std::collections::HashMap<(AdjacencyMask, LagMask), usize> =
            std::collections::HashMap::with_capacity(self.atoms.len());
        let mut classes: Vec<AdjacencyMask> = Vec::new();
        let mut lag_keys: Vec<LagMask> = Vec::new();
        let mut mass: Vec<f64> = Vec::new();
        let node = |index: usize| DenseNodeId::from_raw(crate::indexing::dense_u32(index));
        for ((atom, lag_mask), &weight) in
            self.atoms.iter().zip(lag_masks.iter()).zip(self.weights.iter())
        {
            let mut window = Dag::with_variables(crate::indexing::dense_u32(slots * p));
            for slot in 0..=lags {
                for i in 0..p {
                    for j in 0..p {
                        if i != j && atom.has_edge(p, i, j) {
                            window.insert_directed(node(slot * p + i), node(slot * p + j))?;
                        }
                    }
                }
                for b in lag_mask.set_bits().map(|b| b as usize).filter(|&b| b < cell) {
                    let lag = b / (p * p) + 1;
                    let from = (b % (p * p)) / p;
                    let to = b % p;
                    window.insert_directed(node((slot + lag) * p + from), node(slot * p + to))?;
                }
            }
            let cpdag = crate::ges::dag_to_cpdag_with_known(&window, |from, to| {
                from.as_usize() / p != to.as_usize() / p
            })?;
            let mut class = AdjacencyMask::EMPTY;
            for edge in cpdag.edges() {
                let (i, j) = (edge.a.as_usize(), edge.b.as_usize());
                if i >= p || j >= p {
                    continue;
                }
                if edge.is_undirected() {
                    class.set_edge(p, i, j, true);
                    class.set_edge(p, j, i, true);
                } else if let Some((from, to)) = edge.parent_child() {
                    class.set_edge(p, from.as_usize(), to.as_usize(), true);
                }
            }
            let at = *slot.entry((class.clone(), lag_mask.clone())).or_insert_with(|| {
                classes.push(class);
                lag_keys.push(lag_mask.clone());
                mass.push(0.0);
                classes.len() - 1
            });
            mass[at] += weight;
        }
        let total: f64 = mass.iter().sum();
        let weights: Vec<f64> = mass.iter().map(|m| m / total).collect();
        let square: f64 = weights.iter().map(|w| w * w).sum();
        let ess = if square > 0.0 { 1.0 / square } else { 1.0 };
        let (edge, orientation) = accumulate_marginals(p, &weights, &classes);
        let mut diagnostics = self.diagnostics.clone();
        diagnostics.notes.push(Arc::from(format!(
            "temporal_equivalence_class_collapse template_atoms={} classes={} \
             window_slots={slots}",
            self.n_graphs(),
            classes.len()
        )));
        let mut collapsed = Self::from_atoms(
            p,
            weights,
            classes,
            edge,
            orientation,
            SamplingSummary { ess, diagnostics, rejected_invalid: self.rejected_invalid },
        )?
        .with_atom_kind(GraphPosteriorAtomKind::Cpdag)
        .with_lag_masks(lag_keys)?;
        if let Some(lagged) = &self.lagged_edge_marginals {
            collapsed = collapsed.with_lagged_marginals(max_lag, Arc::clone(lagged))?;
        }
        Ok(match &self.algorithm {
            Some(algorithm) => collapsed.with_algorithm(format!("class_posterior({algorithm})")),
            None => collapsed.with_algorithm("class_posterior"),
        })
    }
}

/// Bayesian DAG / DBN posterior search engine.
pub trait GraphPosteriorEngine {
    /// Infer a graph posterior from tabular data.
    ///
    /// # Errors
    ///
    /// Data, score, constraint, budget, or convergence failures.
    fn infer_graphs(
        &self,
        data: &TabularData,
        variables: &[VariableId],
        prior: &GraphPrior,
        score_family: GraphScoreFamily,
        ctx: &ExecutionContext,
    ) -> Result<GraphPosterior, DiscoveryError>;
}

/// Bit index for directed edge `from → to` among `n` labeled nodes (`from != to`).
#[must_use]
pub fn edge_bit(n: usize, from: usize, to: usize) -> u32 {
    debug_assert_ne!(from, to);
    debug_assert!(from < n && to < n);
    let idx = from * (n - 1) + if to < from { to } else { to - 1 };
    crate::indexing::dense_u32(idx)
}

/// Number of possible directed edges on `n` labeled nodes.
#[must_use]
pub const fn n_directed_edges(n: usize) -> usize {
    n.saturating_mul(n.saturating_sub(1))
}

/// Refuse a node count whose edge bits a `u32` bit index does not address.
///
/// `message` stays the caller's: order MCMC, structure MCMC and the DBN posterior each name
/// their own engine.
///
/// # Errors
///
/// [`DiscoveryError::Unsupported`] with `message` when `n * (n - 1)` exceeds `u32::MAX`.
pub(crate) fn ensure_nodes_fit(n: usize, message: &'static str) -> Result<(), DiscoveryError> {
    if edge_bits_fit(n) { Ok(()) } else { Err(DiscoveryError::unsupported(message)) }
}

// The single-word functions below are the earlier `u64` API, kept for graphs on at most eight
// nodes (`n * (n - 1) <= 64` edge bits). The same operations over [`AdjacencyMask`], for any
// node count, live in `crate::adjacency_mask`.

/// Refuse a node count whose directed edges do not fit one `u64` (`n * (n - 1) > 64`).
///
/// This is the width of the `u64` adapter. A wider graph converts through [`AdjacencyMask`];
/// the bytes of that mask are what the execution pool admits.
fn require_word_capacity(n_vars: usize, what: &str) -> Result<(), DiscoveryError> {
    if n_directed_edges(n_vars) > 64 {
        return Err(DiscoveryError::data_msg(format!(
            "{what}: n_vars={n_vars} exceeds u64 adjacency packing"
        )));
    }
    Ok(())
}

/// The single word of a mask built from single-word inputs on at most eight nodes.
#[allow(clippy::needless_pass_by_value, reason = "conversion consumes the temporary mask")]
fn into_word(mask: AdjacencyMask, what: &str) -> Result<u64, DiscoveryError> {
    mask.to_word().ok_or_else(|| {
        DiscoveryError::data_msg(format!("{what}: the adjacency set does not fit one u64"))
    })
}

/// Whether bit `from → to` is set.
#[must_use]
pub fn has_edge(mask: u64, n: usize, from: usize, to: usize) -> bool {
    crate::adjacency_mask::has_edge(mask, n, from, to)
}

/// Set or clear directed edge `from → to`.
///
/// # Panics
///
/// When the edge's bit lies past bit 63 (a graph on more than eight nodes); use
/// [`crate::adjacency_mask::set_edge`] for those.
#[must_use]
pub fn set_edge(mask: u64, n: usize, from: usize, to: usize, present: bool) -> u64 {
    crate::adjacency_mask::set_edge(mask, n, from, to, present).to_word().expect(
        "edge bit past bit 63: use adjacency_mask::set_edge for graphs on more than eight nodes",
    )
}

/// Parent indices of `node` under `mask`, in increasing parent index.
#[must_use]
pub fn parents_of(mask: u64, n: usize, node: usize) -> Vec<u32> {
    crate::adjacency_mask::parents_of(mask, n, node)
}

/// Whether `mask` encodes a DAG on `n` nodes.
#[must_use]
pub fn mask_is_dag(mask: u64, n: usize) -> bool {
    crate::adjacency_mask::mask_is_dag(mask, n)
}

/// Build a [`Dag`] from a packed adjacency bitmask.
///
/// # Errors
///
/// When `mask` is not a DAG on `n_vars` nodes, or `n_vars` exceeds packing capacity.
pub fn dag_from_adjacency_mask(mask: u64, n_vars: usize) -> Result<Dag, DiscoveryError> {
    require_word_capacity(n_vars, "dag_from_adjacency_mask")?;
    crate::adjacency_mask::dag_from_adjacency_mask(mask, n_vars)
}

/// Build a [`Cpdag`] from a packed adjacency bitmask.
///
/// Both directed bits of an unordered pair encode an undirected edge.
///
/// # Errors
///
/// Packing overflow, or an insert the CPDAG rejects.
pub fn cpdag_from_adjacency_mask(mask: u64, n_vars: usize) -> Result<Cpdag, DiscoveryError> {
    require_word_capacity(n_vars, "cpdag_from_adjacency_mask")?;
    crate::adjacency_mask::cpdag_from_adjacency_mask(mask, n_vars)
}

/// Pack a [`Cpdag`] into a directed-edge bitmask (undirected = both bits).
///
/// # Errors
///
/// Packing overflow.
pub fn adjacency_mask_from_cpdag(cpdag: &Cpdag) -> Result<u64, DiscoveryError> {
    require_word_capacity(cpdag.node_count(), "adjacency_mask_from_cpdag")?;
    into_word(crate::adjacency_mask::adjacency_mask_from_cpdag(cpdag)?, "adjacency_mask_from_cpdag")
}

/// Build a [`Pag`] from packed adjacency and optional circle-endpoint bitmasks.
///
/// Both directed bits encode a bidirected edge when neither end is circled.
/// A circle bit on `(from, to)` marks the `from` endpoint as a circle.
///
/// # Errors
///
/// Packing overflow, or an insert the PAG rejects.
pub fn pag_from_adjacency_mask(
    mask: u64,
    mark_mask: u64,
    n_vars: usize,
) -> Result<Pag, DiscoveryError> {
    require_word_capacity(n_vars, "pag_from_adjacency_mask")?;
    crate::adjacency_mask::pag_from_adjacency_mask(mask, mark_mask, n_vars)
}

/// Pack a [`Pag`] into adjacency and circle-endpoint bitmasks.
///
/// # Errors
///
/// Packing overflow.
pub fn adjacency_masks_from_pag(pag: &Pag) -> Result<(u64, u64), DiscoveryError> {
    require_word_capacity(pag.node_count(), "adjacency_masks_from_pag")?;
    let (adjacency, marks) = crate::adjacency_mask::adjacency_masks_from_pag(pag)?;
    Ok((
        into_word(adjacency, "adjacency_masks_from_pag")?,
        into_word(marks, "adjacency_masks_from_pag")?,
    ))
}

/// Build an [`Admg`] from a packed adjacency bitmask.
///
/// Both directed bits of an unordered pair encode a bidirected edge; a single directed bit
/// encodes a directed edge. Circle marks are ignored: this is ADMG semantics, not PAG.
///
/// # Errors
///
/// Packing overflow, a directed cycle, or an insert the ADMG rejects.
pub fn admg_from_adjacency_mask(mask: u64, n_vars: usize) -> Result<Admg, DiscoveryError> {
    require_word_capacity(n_vars, "admg_from_adjacency_mask")?;
    crate::adjacency_mask::admg_from_adjacency_mask(mask, n_vars)
}

/// Pack an [`Admg`] into a directed-edge bitmask (bidirected = both bits).
///
/// # Errors
///
/// Packing overflow or a bow, which cannot be encoded without dropping an edge.
pub fn adjacency_mask_from_admg(admg: &Admg) -> Result<u64, DiscoveryError> {
    require_word_capacity(admg.node_count(), "adjacency_mask_from_admg")?;
    into_word(crate::adjacency_mask::adjacency_mask_from_admg(admg)?, "adjacency_mask_from_admg")
}

/// One key per adjacency set, in atom order.
///
/// A key is the set itself on at most eight nodes and a 64-bit digest beyond, so two distinct
/// sets could in principle share one. Downstream caches index atoms by key; a shared key would
/// merge two graphs, so it is refused instead.
fn distinct_graph_keys(adjacency: &[AdjacencyMask]) -> Result<Arc<[u64]>, DiscoveryError> {
    // In single-word storage the key is the mask itself, so collisions are impossible.
    if adjacency.iter().all(|mask| mask.to_word().is_some()) {
        return Ok(adjacency.iter().map(AdjacencyMask::key).collect());
    }
    let mut owner: std::collections::HashMap<u64, &AdjacencyMask> =
        std::collections::HashMap::with_capacity(adjacency.len());
    let mut keys = Vec::with_capacity(adjacency.len());
    for mask in adjacency {
        let key = mask.key();
        if owner.insert(key, mask).is_some_and(|other| other != mask) {
            return Err(DiscoveryError::unsupported(
                "two distinct adjacency sets share one graph key",
            ));
        }
        keys.push(key);
    }
    Ok(Arc::from(keys))
}

#[path = "graph_posterior_constraints.rs"]
mod constraints;
pub use constraints::lagged_link;
#[cfg(doc)]
pub(crate) use constraints::{edge_forbidden, lagged_edge_forbidden};
pub(crate) use constraints::{edge_required, lagged_edge_required, log_prior_mask, static_link};

/// Constraint and edge-prior facts of one `(n, prior, variables)` triple, resolved once so that
/// scoring many masks does not re-derive them per mask.
pub(crate) struct GraphPriorTable {
    n: usize,
    forbidden: AdjacencyMask,
    required: AdjacencyMask,
    /// Per node: the parents constraints forbid / require, as node bitsets.
    forbidden_parents: Vec<AdjacencyMask>,
    required_parents: Vec<AdjacencyMask>,
    max_parents: usize,
    /// `(ln p, ln (1 - p))` of the Bernoulli edge prior, when one is set.
    edge_logs: Option<(f64, f64)>,
    /// `(ln p, ln (1 - p))` of every ordered pair, row-major, when a per-edge map or soft tiers
    /// are set. Present, it replaces `edge_logs`; absent, the global-probability arithmetic runs
    /// unchanged.
    pair_logs: Option<Vec<(f64, f64)>>,
}

/// The fixed inputs of one parent-set enumeration.
struct ParentSetSearch<'a> {
    node: usize,
    /// Candidate parents that are neither forbidden nor required, in increasing order.
    free: &'a [usize],
    required: &'a AdjacencyMask,
    limit: usize,
}

impl GraphPriorTable {
    pub(crate) fn new(n: usize, prior: &GraphPrior, variables: &[VariableId]) -> Self {
        let mut forbidden = AdjacencyMask::EMPTY;
        let mut required = AdjacencyMask::EMPTY;
        let index = crate::constraints::ConstraintIndex::compile(&prior.constraints);
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let b = edge_bit(n, i, j);
                if index.is_forbidden(&prior.constraints, static_link(variables, i, j)) {
                    forbidden = forbidden.with_bit(b, true);
                }
                if edge_required(&prior.constraints, variables, i, j) {
                    required = required.with_bit(b, true);
                }
            }
        }
        let node_sets = |mask: &AdjacencyMask| -> Vec<AdjacencyMask> {
            (0..n).map(|node| parent_bits(mask, n, node)).collect()
        };
        Self {
            n,
            forbidden_parents: node_sets(&forbidden),
            required_parents: node_sets(&required),
            forbidden,
            required,
            max_parents: prior.constraints.max_parents.unwrap_or(n.saturating_sub(1)),
            edge_logs: prior.edge_inclusion.map(|p| (p.ln(), (1.0 - p).ln())),
            pair_logs: (prior.edge_priors.is_some() || prior.soft_tiers.is_some()).then(|| {
                crate::edge_prior::pair_logs(
                    n,
                    variables,
                    prior.edge_inclusion,
                    prior.edge_priors.as_ref(),
                    prior.soft_tiers.as_ref(),
                )
            }),
        }
    }

    /// Number of nodes.
    pub(crate) fn n(&self) -> usize {
        self.n
    }

    /// Log prior of `node` having exactly the parent set `parents`, `None` when constraints
    /// forbid it (a forbidden parent, a missing required parent, too many parents).
    ///
    /// The sum of this over the nodes is [`Self::log_prior`] of the graph they form (before the
    /// acyclicity test), term for term: a Bernoulli edge prior factorises over parent sets.
    pub(crate) fn node_log_prior(&self, node: usize, parents: &AdjacencyMask) -> Option<f64> {
        if parents.intersects(&self.forbidden_parents[node])
            || !parents.contains_all(&self.required_parents[node])
            || parents.count_ones() > self.max_parents
        {
            return None;
        }
        if let Some(pairs) = &self.pair_logs {
            let mut total = 0.0;
            for from in 0..self.n {
                if from == node
                    || self.forbidden_parents[node].bit(crate::indexing::dense_u32(from))
                {
                    continue;
                }
                let (present, absent) = pairs[from * self.n + node];
                total +=
                    if parents.bit(crate::indexing::dense_u32(from)) { present } else { absent };
            }
            return Some(total);
        }
        let Some((lp, lq)) = self.edge_logs else {
            return Some(0.0);
        };
        let candidates = self.n - 1 - self.forbidden_parents[node].count_ones();
        let present = parents.count_ones();
        Some(present as f64 * lp + (candidates - present) as f64 * lq)
    }

    /// Every parent set constraints allow for `node`, as node bitsets in increasing numeric
    /// order of the set (node `p` is bit `p`), or `None` when there are more than `limit` of
    /// them. Only as many sets as the limit are ever generated.
    pub(crate) fn allowed_parent_sets(
        &self,
        node: usize,
        limit: usize,
    ) -> Option<Vec<AdjacencyMask>> {
        let required = &self.required_parents[node];
        let free: Vec<usize> = (0..self.n)
            .filter(|&p| {
                p != node
                    && !self.forbidden_parents[node].bit(crate::indexing::dense_u32(p))
                    && !required.bit(crate::indexing::dense_u32(p))
            })
            .collect();
        let Some(spare) = self.max_parents.checked_sub(required.count_ones()) else {
            return Some(Vec::new());
        };
        let mut out = Vec::new();
        let mut chosen = Vec::new();
        let complete = self.extend_parent_sets(
            &ParentSetSearch { node, free: &free, required, limit },
            free.len(),
            spare,
            &mut chosen,
            &mut out,
        );
        complete.then_some(out)
    }

    /// Emit, in increasing numeric order, the allowed sets made of `required` plus at most
    /// `spare` of the first `upto` free nodes, `chosen` holding the higher nodes already taken.
    /// `false` once more than `search.limit` sets exist.
    fn extend_parent_sets(
        &self,
        search: &ParentSetSearch<'_>,
        upto: usize,
        spare: usize,
        chosen: &mut Vec<usize>,
        out: &mut Vec<AdjacencyMask>,
    ) -> bool {
        if upto == 0 {
            let mut set = search.required.clone();
            for &p in chosen.iter() {
                set.set_bit(crate::indexing::dense_u32(p), true);
            }
            if self.node_log_prior(search.node, &set).is_none() {
                return true;
            }
            if out.len() == search.limit {
                return false;
            }
            out.push(set);
            return true;
        }
        // Sets without the highest remaining node are numerically smaller than those with it.
        if !self.extend_parent_sets(search, upto - 1, spare, chosen, out) {
            return false;
        }
        if spare == 0 {
            return true;
        }
        chosen.push(search.free[upto - 1]);
        let complete = self.extend_parent_sets(search, upto - 1, spare - 1, chosen, out);
        chosen.pop();
        complete
    }

    /// Log prior of `mask`, `None` when it violates a constraint or is cyclic.
    pub(crate) fn log_prior(&self, mask: &AdjacencyMask) -> Option<f64> {
        self.log_prior_checked(mask, true)
    }

    /// [`Self::log_prior`] of a mask the caller has already established is a DAG (a one-edge
    /// move checked by reachability, or a mask consistent with a node order), without the Kahn
    /// peel. The same value, bit for bit, for every DAG.
    pub(crate) fn log_prior_of_dag(&self, mask: &AdjacencyMask) -> Option<f64> {
        debug_assert!(crate::adjacency_mask::mask_is_dag(mask, self.n));
        self.log_prior_checked(mask, false)
    }

    fn log_prior_checked(&self, mask: &AdjacencyMask, check_acyclic: bool) -> Option<f64> {
        let n = self.n;
        if mask.intersects(&self.forbidden) || !mask.contains_all(&self.required) {
            return None;
        }
        if self.max_parents < n.saturating_sub(1) {
            let mut in_degree = vec![0usize; n];
            for (_, to) in mask.edges(n) {
                in_degree[to] += 1;
            }
            if in_degree.iter().any(|&d| d > self.max_parents) {
                return None;
            }
        }
        if check_acyclic && !crate::adjacency_mask::mask_is_dag(mask, n) {
            return None;
        }
        if let Some(pairs) = &self.pair_logs {
            let mut s = 0.0;
            for i in 0..n {
                for j in 0..n {
                    if i == j || self.forbidden.bit(edge_bit(n, i, j)) {
                        continue;
                    }
                    let (present, absent) = pairs[i * n + j];
                    s += if mask.bit(edge_bit(n, i, j)) { present } else { absent };
                }
            }
            return Some(s);
        }
        let Some((lp, lq)) = self.edge_logs else {
            return Some(0.0);
        };
        let mut s = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let b = edge_bit(n, i, j);
                if self.forbidden.bit(b) {
                    continue;
                }
                s += if mask.bit(b) { lp } else { lq };
            }
        }
        Some(s)
    }
}

pub use antecedent_prob::kish_ess;

/// Normalize log-weights with log-sum-exp; returns normalized weights. A `-inf` log-weight is
/// a zero-mass graph; `NaN` or `+inf` is refused rather than silently dropped.
///
/// # Errors
///
/// Empty, invalid (`NaN`/`+inf`) or all `-inf` log-weights.
pub fn normalize_log_weights(log_w: &[f64]) -> Result<Vec<f64>, DiscoveryError> {
    antecedent_kernels::normalize_log_weights(log_w).map_err(|why| match why {
        antecedent_kernels::LogWeightError::Empty => {
            DiscoveryError::unsupported("no valid graphs to normalize")
        }
        antecedent_kernels::LogWeightError::Invalid => {
            DiscoveryError::unsupported("graph log-weights contain NaN or +infinity")
        }
        antecedent_kernels::LogWeightError::NoMass => {
            DiscoveryError::unsupported("no finite graph log-weights")
        }
    })
}

/// Directed-edge inclusion from weighted adjacency masks.
///
/// Both vectors are that probability. DAG masks do not record a separate orientation,
/// so splitting "skeleton" from "direction" here would change the serialized marginals.
/// The second vector is a clone so a later floor can edit one field without aliasing.
#[must_use]
pub(crate) fn accumulate_marginals(
    n: usize,
    weights: &[f64],
    masks: &[AdjacencyMask],
) -> (Vec<f64>, Vec<f64>) {
    let mut edge = vec![0.0; n * n];
    for (&w, mask) in weights.iter().zip(masks.iter()) {
        // Only the set bits: a sparse graph costs its edge count, not `n²`.
        for (from, to) in mask.edges(n) {
            edge[from * n + to] += w;
        }
    }
    let orient = edge.clone();
    (edge, orient)
}

#[path = "graph_posterior_diagnostics.rs"]
mod diagnostics;
pub use diagnostics::{GraphMcmcRun, mcmc_graph_diagnostics};
pub(crate) use diagnostics::{MAX_EDGE_MCSE, analytic_graph_diagnostics, publish_graph_posterior};

#[cfg(any(test, doc))]
pub(crate) use diagnostics::allows_graph_posterior;

#[cfg(test)]
use diagnostics::{AGREEMENT_BATCHES, FALSE_REFUSAL_RATE, MAX_CHAIN_DEVIATION_Z, deviation_limit};
pub(crate) use diagnostics::{
    ChainAgreement, GraphChainSummary, graph_chain_agreement, graph_chain_summary,
};

#[cfg(test)]
mod tests {
    use antecedent_graph::{DenseNodeId, Endpoint};

    use super::*;
    use crate::adjacency_mask::{
        adjacency_mask_from_admg, adjacency_mask_from_cpdag, adjacency_masks_from_pag,
        admg_from_adjacency_mask, cpdag_from_adjacency_mask, dag_from_adjacency_mask, has_edge,
        mask_is_dag, pag_from_adjacency_mask, parents_of, set_edge,
    };

    #[test]
    fn posterior_rejects_overflowed_total_of_finite_weights() {
        let make = |weights: Vec<f64>| {
            GraphPosterior::from_atoms(
                2,
                weights,
                [AdjacencyMask::EMPTY, set_edge(&AdjacencyMask::EMPTY, 2, 0, 1, true)],
                vec![0.0; 4],
                vec![0.0; 4],
                SamplingSummary {
                    ess: 1.0,
                    diagnostics: InferenceDiagnostics::analytic("weight total"),
                    rejected_invalid: 0,
                },
            )
        };
        assert!(make(vec![f64::MAX, f64::MAX]).is_err());
        assert!(make(vec![f64::MAX / 2.0, f64::MAX / 2.0]).is_ok());
        assert!(make(vec![f64::MIN_POSITIVE, f64::MIN_POSITIVE]).is_ok());
    }

    #[test]
    fn dags_of_one_equivalence_class_pool_their_mass() {
        let n = 3;
        let graph = |edges: &[(usize, usize)]| {
            edges.iter().fold(AdjacencyMask::EMPTY, |mask, &(a, b)| set_edge(&mask, n, a, b, true))
        };
        // The three orientations of a chain without a collider share one class; the
        // collider is its own class.
        let atoms = [
            graph(&[(0, 1), (1, 2)]),
            graph(&[(2, 1), (1, 0)]),
            graph(&[(1, 0), (1, 2)]),
            graph(&[(0, 1), (2, 1)]),
        ];
        let weights = [0.1, 0.2, 0.3, 0.4];
        let (edge, orientation) = accumulate_marginals(n, &weights, &atoms);
        let posterior = GraphPosterior::from_atoms(
            n,
            weights.to_vec(),
            atoms,
            edge,
            orientation,
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("test"),
                rejected_invalid: 0,
            },
        )
        .unwrap();
        let classes = posterior.to_equivalence_classes().unwrap();
        assert_eq!(classes.atom_kind(), GraphPosteriorAtomKind::Cpdag);
        assert_eq!(classes.n_graphs(), 2);
        assert!((classes.weights()[0] - 0.6).abs() < 1e-12);
        assert!((classes.weights()[1] - 0.4).abs() < 1e-12);
        // The chain class leaves both edges undirected (both bits); the collider is directed.
        assert!(has_edge(&classes.atoms()[0], n, 0, 1) && has_edge(&classes.atoms()[0], n, 1, 0));
        assert!(has_edge(&classes.atoms()[0], n, 1, 2) && has_edge(&classes.atoms()[0], n, 2, 1));
        assert!(has_edge(&classes.atoms()[1], n, 0, 1) && !has_edge(&classes.atoms()[1], n, 1, 0));
        assert!(has_edge(&classes.atoms()[1], n, 2, 1) && !has_edge(&classes.atoms()[1], n, 1, 2));
        assert!((classes.ess() - 1.0 / (0.6 * 0.6 + 0.4 * 0.4)).abs() < 1e-12);
        assert_eq!(classes.algorithm().map(|a| &**a), Some("class_posterior"));
        assert!(classes.edge_mcse().is_none());
        // Collapsing is not repeated on classes.
        assert!(classes.to_equivalence_classes().is_err());
    }

    #[test]
    fn lagged_parents_compel_the_contemporaneous_edges_they_shield() {
        let p = 2;
        let forward = set_edge(AdjacencyMask::EMPTY, p, 0, 1, true);
        let backward = set_edge(AdjacencyMask::EMPTY, p, 1, 0, true);
        // Bit 0 is the lag-1 edge from variable 0 to variable 0.
        let atoms = [forward.clone(), backward.clone(), forward, backward];
        let lags = [0_u64, 0, 1, 1];
        let weights = [0.1, 0.2, 0.3, 0.4];
        let (edge, orientation) = accumulate_marginals(p, &weights, &atoms);
        let posterior = GraphPosterior::from_atoms(
            p,
            weights.to_vec(),
            atoms,
            edge,
            orientation,
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("test"),
                rejected_invalid: 0,
            },
        )
        .unwrap()
        .with_lagged_marginals(1, vec![0.0; 4])
        .unwrap()
        .with_lag_masks(lags.to_vec())
        .unwrap();
        let classes = posterior.to_equivalence_classes().unwrap();
        assert_eq!(classes.atom_kind(), GraphPosteriorAtomKind::Cpdag);
        // Without the lagged parent the two orientations are one undirected class; with it
        // each is compelled.
        assert_eq!(classes.n_graphs(), 3);
        assert!((classes.weights()[0] - 0.3).abs() < 1e-12);
        assert!(has_edge(&classes.atoms()[0], p, 0, 1) && has_edge(&classes.atoms()[0], p, 1, 0));
        assert!(has_edge(&classes.atoms()[1], p, 0, 1) && !has_edge(&classes.atoms()[1], p, 1, 0));
        assert!(has_edge(&classes.atoms()[2], p, 1, 0) && !has_edge(&classes.atoms()[2], p, 0, 1));
        assert_eq!(classes.max_lag(), Some(1));
        assert_eq!(
            classes.lag_masks().map(|m| m.iter().map(|x| x.to_word().unwrap()).collect::<Vec<_>>()),
            Some(vec![0_u64, 1, 1])
        );
    }

    #[test]
    fn directed_masks_report_one_inclusion_probability() {
        let n = 2;
        let mask = set_edge(0, n, 0, 1, true);
        let (edge, orient) = accumulate_marginals(n, &[0.25, 0.75], &[AdjacencyMask::EMPTY, mask]);
        assert_eq!(edge, orient);
        assert_eq!(edge[1].to_bits(), 0.75_f64.to_bits());
        assert_eq!(edge[n].to_bits(), 0.0_f64.to_bits());
    }

    /// A chain that never moved must not publish, however good its other diagnostics look.
    ///
    /// When every edge indicator is constant across every chain and draw,
    /// the chain diagnostics report R̂ = 1.0 and ESS = `n_chains·n_draws` — flawless
    /// numbers that mean "nothing varied", not "everything converged". `all_chains_moved` is
    /// the only field that separates the two cases, so the gate has to consult it.
    #[test]
    fn stuck_chain_is_refused_despite_perfect_rhat_and_ess() {
        let stuck = InferenceDiagnostics {
            converged: true,
            factorization: HessianFactorization::Mcmc,
            rhat_max: Some(1.0),
            ess_bulk_min: Some(8_000.0),
            ess_tail_min: Some(8_000.0),
            n_postwarmup_divergences: Some(0),
            all_chains_moved: Some(false),
            ..InferenceDiagnostics::analytic("test")
        };
        assert!(
            !allows_graph_posterior(&stuck),
            "a sampler that never accepted a move must not be published"
        );

        let moved = InferenceDiagnostics { all_chains_moved: Some(true), ..stuck.clone() };
        assert!(allows_graph_posterior(&moved), "an otherwise-clean moving chain must publish");

        // Absent (None) is not evidence of movement either.
        let unknown = InferenceDiagnostics { all_chains_moved: None, ..stuck };
        assert!(!allows_graph_posterior(&unknown));
    }

    /// `mcmc_graph_diagnostics` has no accept/reject counts available to it, so it must not
    /// invent a Metropolis acceptance rate. A caller reading `mean_accept_prob` for
    /// reporting/debugging should see an honest "unknown" (`None`), not a fabricated
    /// `Some(1.0)` that would misreport every real chain (which rejects some proposals) as
    /// having accepted every move.
    #[test]
    fn mcmc_graph_diagnostics_does_not_fabricate_accept_prob() {
        let d = mcmc_graph_diagnostics(&GraphMcmcRun {
            n_chains: 4,
            n_warmup: 100,
            n_draws: 500,
            ess_bulk_min: 200.0,
            ess_tail_min: 150.0,
            rhat_max: 1.01,
            n_divergences: 0,
            converged: true,
            chains_moved: true,
        });
        assert_eq!(
            d.mean_accept_prob, None,
            "mean_accept_prob must be None, not a fabricated constant: {:?}",
            d.mean_accept_prob
        );
    }

    #[test]
    fn edge_bit_roundtrip_unique() {
        let n = 4;
        let mut seen = std::collections::HashSet::new();
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let b = edge_bit(n, i, j);
                assert!(seen.insert(b));
                assert!(b < n_directed_edges(n) as u32);
            }
        }
        assert_eq!(seen.len(), n_directed_edges(n));
    }

    #[test]
    fn cycle_not_dag() {
        let n = 3;
        let mut m = AdjacencyMask::EMPTY;
        m = set_edge(m, n, 0, 1, true);
        m = set_edge(m, n, 1, 2, true);
        m = set_edge(m, n, 2, 0, true);
        assert!(!mask_is_dag(m, n));
    }

    #[test]
    fn cpdag_mask_roundtrips_undirected_and_directed() {
        let mut g = Cpdag::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_undirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let mask = adjacency_mask_from_cpdag(&g).unwrap();
        assert!(!mask_is_dag(&mask, 3));
        let back = cpdag_from_adjacency_mask(&mask, 3).unwrap();
        assert_eq!(back.edges().len(), g.edges().len());
        assert!(
            back.edge_between(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2))
                .is_some_and(antecedent_graph::MarkedEdge::is_undirected)
        );
    }

    #[test]
    fn pag_mask_roundtrips_directed_and_bidirected() {
        let mut g = Pag::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_bidirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let (adj, marks) = adjacency_masks_from_pag(&g).unwrap();
        let back = pag_from_adjacency_mask(adj, marks, 3).unwrap();
        assert!(
            back.edge_between(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1))
                .is_some_and(antecedent_graph::MarkedEdge::is_dag_directed)
        );
        assert!(
            back.edge_between(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2))
                .is_some_and(antecedent_graph::MarkedEdge::is_bidirected)
        );
    }

    /// A tail–tail edge is a real adjacency. Packing used to drop it and return `Ok`,
    /// so the mask round-trip deleted the edge.
    #[test]
    fn pag_mask_refuses_a_tail_tail_edge() {
        let mut g = Pag::with_variables(2);
        g.insert_marked(antecedent_graph::MarkedEdge::undirected(
            DenseNodeId::from_raw(0),
            DenseNodeId::from_raw(1),
        ))
        .unwrap();
        let err = adjacency_masks_from_pag(&g).unwrap_err();
        assert!(
            matches!(err, DiscoveryError::Unsupported { message } if message.contains("tail-tail")),
            "{err}"
        );
    }

    #[test]
    fn pag_mask_refuses_a_conflict_endpoint() {
        let mut g = Pag::with_variables(2);
        g.insert_marked(antecedent_graph::MarkedEdge {
            a: DenseNodeId::from_raw(0),
            b: DenseNodeId::from_raw(1),
            at_a: Endpoint::Conflict,
            at_b: Endpoint::Arrow,
            middle: antecedent_graph::MiddleMark::Empty,
        })
        .unwrap();
        let err = adjacency_masks_from_pag(&g).unwrap_err();
        assert!(
            matches!(err, DiscoveryError::Unsupported { message } if message.contains("conflict")),
            "{err}"
        );
    }

    #[test]
    fn admg_mask_roundtrips_directed_and_bidirected() {
        let mut g = Admg::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        g.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        let mask = adjacency_mask_from_admg(&g).unwrap();
        assert!(!mask_is_dag(&mask, 3), "bidirected both-bits must not look like a DAG");
        assert!(dag_from_adjacency_mask(&mask, 3).is_err(), "ADMG bidirected packing is not a Dag");
        let back = admg_from_adjacency_mask(&mask, 3).unwrap();
        assert!(back.has_bidirected());
        assert!(back.children(DenseNodeId::from_raw(0)).contains(&DenseNodeId::from_raw(1)));
        assert!(back.children(DenseNodeId::from_raw(1)).contains(&DenseNodeId::from_raw(2)));
        assert!(
            back.bidirected_neighbors(DenseNodeId::from_raw(0)).contains(&DenseNodeId::from_raw(2))
        );
    }

    #[test]
    fn cpdag_pag_and_admg_masks_roundtrip() {
        // CPDAG: undirected and directed edges.
        let mut g = Cpdag::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_undirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let mask = adjacency_mask_from_cpdag(&g).unwrap();
        assert!(!mask_is_dag(&mask, 3), "cpdag");
        let back = cpdag_from_adjacency_mask(&mask, 3).unwrap();
        assert_eq!(back.edges().len(), g.edges().len(), "cpdag");
        assert!(
            back.edge_between(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2))
                .is_some_and(antecedent_graph::MarkedEdge::is_undirected),
            "cpdag"
        );

        // PAG: directed and bidirected edges.
        let mut g = Pag::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_bidirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let (adj, marks) = adjacency_masks_from_pag(&g).unwrap();
        let back = pag_from_adjacency_mask(adj, marks, 3).unwrap();
        assert!(
            back.edge_between(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1))
                .is_some_and(antecedent_graph::MarkedEdge::is_dag_directed),
            "pag"
        );
        assert!(
            back.edge_between(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2))
                .is_some_and(antecedent_graph::MarkedEdge::is_bidirected),
            "pag"
        );

        // ADMG: directed and bidirected edges.
        let mut g = Admg::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        g.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        let mask = adjacency_mask_from_admg(&g).unwrap();
        assert!(!mask_is_dag(&mask, 3), "admg: bidirected both-bits must not look like a DAG");
        assert!(
            dag_from_adjacency_mask(&mask, 3).is_err(),
            "admg: bidirected packing is not a Dag"
        );
        let back = admg_from_adjacency_mask(&mask, 3).unwrap();
        assert!(back.has_bidirected(), "admg");
        assert!(back.children(DenseNodeId::from_raw(0)).contains(&DenseNodeId::from_raw(1)));
        assert!(back.children(DenseNodeId::from_raw(1)).contains(&DenseNodeId::from_raw(2)));
        assert!(
            back.bidirected_neighbors(DenseNodeId::from_raw(0)).contains(&DenseNodeId::from_raw(2))
        );
    }

    /// An edge with a tail at both ends is a real adjacency. Packing used to drop it and return
    /// `Ok`, so the mask round-trip deleted the edge. A conflict endpoint is likewise unsupported.
    #[test]
    fn pag_mask_refuses_unsupported_edge_endpoints() {
        let node = DenseNodeId::from_raw;
        let cases = [
            ("tail-tail", antecedent_graph::MarkedEdge::undirected(node(0), node(1))),
            (
                "conflict",
                antecedent_graph::MarkedEdge {
                    a: node(0),
                    b: node(1),
                    at_a: Endpoint::Conflict,
                    at_b: Endpoint::Arrow,
                    middle: antecedent_graph::MiddleMark::Empty,
                },
            ),
        ];
        for (expected_text, edge) in cases {
            let mut g = Pag::with_variables(2);
            g.insert_marked(edge).unwrap();
            let err = adjacency_masks_from_pag(&g).unwrap_err();
            assert!(
                matches!(err, DiscoveryError::Unsupported { message } if message.contains(expected_text)),
                "{expected_text}: {err}"
            );
        }
    }

    /// A two-state trace of `n_draws` draws with marginal `p` that changes value at random
    /// (geometric run lengths), from a fixed seed.
    fn blinking(n_draws: usize, p: f64, mut state: u64) -> Vec<f64> {
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut on = next() < p;
        (0..n_draws)
            .map(|_| {
                // Independent redraw with probability 1/2 keeps the marginal at `p`.
                if next() < 0.5 {
                    on = next() < p;
                }
                f64::from(u8::from(on))
            })
            .collect()
    }

    #[test]
    fn the_deviation_limit_holds_the_false_refusal_rate_over_all_comparisons() {
        // The family-wise two-sided tail of the limit is the declared rate, whatever the
        // number of comparisons, once it exceeds the floor.
        for comparisons in [400usize, 1_000, 10_000] {
            let limit = deviation_limit(comparisons, AGREEMENT_BATCHES);
            assert!(limit >= MAX_CHAIN_DEVIATION_Z);
            let family = 2.0
                * antecedent_stats::special::student_t_sf(limit, AGREEMENT_BATCHES as f64 - 1.0)
                * comparisons as f64;
            if limit > MAX_CHAIN_DEVIATION_Z {
                assert!(
                    (family - FALSE_REFUSAL_RATE).abs() < 1e-6 * FALSE_REFUSAL_RATE,
                    "{family}"
                );
            }
        }
        // More comparisons never lower the limit, and the floor holds when none are made.
        assert!(
            deviation_limit(1_000, AGREEMENT_BATCHES) > deviation_limit(100, AGREEMENT_BATCHES)
        );
        assert_eq!(
            deviation_limit(0, AGREEMENT_BATCHES).to_bits(),
            MAX_CHAIN_DEVIATION_Z.to_bits()
        );
        assert_eq!(deviation_limit(500, 1).to_bits(), MAX_CHAIN_DEVIATION_Z.to_bits());
    }

    fn agreement_of(chains: &[Vec<f64>], scores: &[Vec<f64>]) -> ChainAgreement {
        let (n_chains, n_draws) = (chains.len(), chains[0].len());
        let indicator = |c: usize, d: usize, _: usize| chains[c][d] > 0.0;
        graph_chain_agreement(&indicator, &scores.concat(), n_chains, n_draws, 1)
    }

    #[test]
    fn chains_drawing_one_marginal_agree() {
        let chains: Vec<Vec<f64>> = (0..4).map(|c| blinking(4000, 0.3, 11 + c)).collect();
        let scores: Vec<Vec<f64>> = (0..4).map(|c| blinking(4000, 0.5, 91 + c)).collect();
        let a = agreement_of(&chains, &scores);
        assert!(a.agrees(), "{a:?}");
    }

    /// Chains that change their indicator freely but at different marginals disagree, however
    /// well each chain mixes; R̂ of a binary trace with this much within-chain variance is mild.
    #[test]
    fn chains_with_different_marginals_are_refused() {
        let chains: Vec<Vec<f64>> = [0.30, 0.30, 0.30, 0.60]
            .iter()
            .zip(0u64..)
            .map(|(&p, c)| blinking(4000, p, 5 + c))
            .collect();
        let scores: Vec<Vec<f64>> = (0..4).map(|c| blinking(4000, 0.5, 91 + c)).collect();
        let a = agreement_of(&chains, &scores);
        assert!(!a.deviation_ok(), "{a:?}");
    }

    /// A chain that never changes an indicator the others change cannot be judged, and the
    /// pooled marginal is far from 0 or 1: publication is blocked.
    #[test]
    fn a_chain_that_never_flips_a_contested_edge_blocks_publication() {
        let mut chains: Vec<Vec<f64>> = (0..3).map(|c| blinking(4000, 0.3, 21 + c)).collect();
        chains.push(vec![0.0; 4000]);
        let scores: Vec<Vec<f64>> = (0..4).map(|c| blinking(4000, 0.5, 91 + c)).collect();
        let a = agreement_of(&chains, &scores);
        assert!(!a.resolved(), "{a:?}");
    }

    /// An edge no chain ever includes, or that only a handful of draws include, is settled at
    /// the pooled count and does not block.
    #[test]
    fn a_rare_edge_does_not_block_publication() {
        let mut chains: Vec<Vec<f64>> = vec![vec![0.0; 4000]; 4];
        for d in 0..3 {
            chains[1][100 + d] = 1.0;
        }
        let scores: Vec<Vec<f64>> = (0..4).map(|c| blinking(4000, 0.5, 91 + c)).collect();
        let a = agreement_of(&chains, &scores);
        assert!(a.resolved(), "{a:?}");
    }

    /// Chains whose log targets sit at different levels have not found the same region.
    #[test]
    fn chains_at_different_log_target_levels_are_refused() {
        let chains: Vec<Vec<f64>> = (0..4).map(|c| blinking(4000, 0.3, 11 + c)).collect();
        let scores: Vec<Vec<f64>> = (0..4)
            .map(|c| blinking(4000, 0.5, 91 + c).iter().map(|v| v + 3.0 * (c % 2) as f64).collect())
            .collect();
        let a = agreement_of(&chains, &scores);
        assert!(!a.score_ok(), "{a:?}");
    }

    /// Two chains, each constant but at a different value, are the clearest
    /// non-convergence there is: R̂ must stay infinite instead of being replaced by the largest
    /// finite R̂ of some other indicator.
    #[test]
    fn disagreeing_constant_chains_keep_infinite_rhat() {
        let (n_chains, n_draws, n_params) = (2usize, 40usize, 2usize);
        let mut traces = vec![0.0; n_chains * n_draws * n_params];
        for c in 0..n_chains {
            for d in 0..n_draws {
                // Param 0: chain 0 stuck at 0, chain 1 stuck at 1.
                traces[(c * n_draws + d) * n_params] = c as f64;
                // Param 1: a well-mixed alternating indicator in both chains.
                traces[(c * n_draws + d) * n_params + 1] = ((d + c) % 2) as f64;
            }
        }
        let indicator =
            |c: usize, d: usize, p: usize| traces[(c * n_draws + d) * n_params + p] > 0.0;
        let s = graph_chain_summary(&indicator, n_chains, n_draws, n_params);
        assert!(s.rhat_max.is_infinite(), "rhat_max={}", s.rhat_max);
    }

    /// The MCSE of an indicator is `sqrt(p(1-p)/ESS)`; a constant indicator has none.
    #[test]
    fn mcse_is_zero_for_constant_and_positive_for_varying_indicators() {
        let (n_chains, n_draws, n_params) = (2usize, 64usize, 2usize);
        let mut traces = vec![0.0; n_chains * n_draws * n_params];
        for c in 0..n_chains {
            for d in 0..n_draws {
                traces[(c * n_draws + d) * n_params] = 1.0;
                traces[(c * n_draws + d) * n_params + 1] =
                    f64::from(u8::from((d * 7 + c * 3) % 5 < 2));
            }
        }
        let indicator =
            |c: usize, d: usize, p: usize| traces[(c * n_draws + d) * n_params + p] > 0.0;
        let s = graph_chain_summary(&indicator, n_chains, n_draws, n_params);
        assert_eq!(s.mcse[0].abs().to_bits(), 0.0_f64.to_bits());
        assert!(s.mcse[1] > 0.0 && s.mcse[1] < 0.5, "mcse={}", s.mcse[1]);
    }

    #[test]
    fn exact_posterior_reports_no_sampling_ess() {
        let d = analytic_graph_diagnostics(25, 1.0);
        assert_eq!(d.ess_bulk_min, None);
    }

    /// Chains that change their indicator freely but at different marginals disagree, however
    /// well each chain mixes; R-hat of a binary trace with this much within-chain variance is
    /// mild. A chain that never changes an indicator the others change cannot be judged, and
    /// the pooled marginal is far from 0 or 1: publication is blocked. An edge no chain ever
    /// includes, or that only a handful of draws include, is settled at the pooled count and
    /// does not block. Chains whose log targets sit at different levels have not found the same
    /// region.
    #[test]
    #[allow(clippy::type_complexity, reason = "a case table of checkers")]
    fn the_chain_agreement_gate_judges_marginals_flips_rare_edges_and_log_target_levels() {
        let blink = |p: f64, seed: u64| blinking(4000, p, seed);
        let same_scores = || -> Vec<Vec<f64>> { (0..4).map(|c| blink(0.5, 91 + c)).collect() };
        let same_marginal: Vec<Vec<f64>> = (0..4).map(|c| blink(0.3, 11 + c)).collect();
        let different_marginals: Vec<Vec<f64>> =
            [0.30, 0.30, 0.30, 0.60].iter().zip(0u64..).map(|(&p, c)| blink(p, 5 + c)).collect();
        let mut never_flips: Vec<Vec<f64>> = (0..3).map(|c| blink(0.3, 21 + c)).collect();
        never_flips.push(vec![0.0; 4000]);
        let mut rare_edge: Vec<Vec<f64>> = vec![vec![0.0; 4000]; 4];
        for d in 0..3 {
            rare_edge[1][100 + d] = 1.0;
        }
        let shifted_scores: Vec<Vec<f64>> = (0..4)
            .map(|c| blink(0.5, 91 + c).iter().map(|v| v + 3.0 * (c % 2) as f64).collect())
            .collect();

        let cases: [(&str, &Vec<Vec<f64>>, Vec<Vec<f64>>, fn(&ChainAgreement) -> bool, bool); 5] = [
            (
                "chains drawing one marginal agree",
                &same_marginal,
                same_scores(),
                ChainAgreement::agrees,
                true,
            ),
            (
                "chains with different marginals are refused",
                &different_marginals,
                same_scores(),
                ChainAgreement::deviation_ok,
                false,
            ),
            (
                "a chain that never flips a contested edge blocks publication",
                &never_flips,
                same_scores(),
                ChainAgreement::resolved,
                false,
            ),
            (
                "a rare edge does not block publication",
                &rare_edge,
                same_scores(),
                ChainAgreement::resolved,
                true,
            ),
            (
                "chains at different log target levels are refused",
                &same_marginal,
                shifted_scores,
                ChainAgreement::score_ok,
                false,
            ),
        ];
        for (label, chains, scores, verdict, expected) in cases {
            let a = agreement_of(chains, &scores);
            assert_eq!(verdict(&a), expected, "{label}: {a:?}");
        }
    }

    /// Per-edge diagnostics of `graph_chain_summary`:
    /// - Two chains, each constant but at a different value, are the clearest non-convergence
    ///   there is: R-hat must stay infinite instead of being replaced by the largest finite
    ///   R-hat of some other indicator.
    /// - The MCSE of an indicator is `sqrt(p(1-p)/ESS)`; a constant indicator has none.
    /// - Per-edge R-hat and ESS follow the summary: constant indicators report a perfect score
    ///   and the well-mixed one a finite pair.
    #[test]
    fn chain_summary_reports_infinite_rhat_mcse_and_per_edge_scores() {
        let (n_chains, n_params) = (2usize, 2usize);
        let traces_of = |n_draws: usize, value: &dyn Fn(usize, usize) -> [f64; 2]| {
            let mut traces = vec![0.0; n_chains * n_draws * n_params];
            for c in 0..n_chains {
                for d in 0..n_draws {
                    let at = (c * n_draws + d) * n_params;
                    traces[at..at + n_params].copy_from_slice(&value(c, d));
                }
            }
            traces
        };
        let mixed = |c: usize, d: usize| f64::from(u8::from((d * 7 + c * 3) % 5 < 2));

        // Param 0: chain 0 stuck at 0, chain 1 stuck at 1. Param 1: a well-mixed alternating
        // indicator in both chains.
        let n_draws = 40;
        let traces = traces_of(n_draws, &|c, d| [c as f64, ((d + c) % 2) as f64]);
        let indicator =
            |c: usize, d: usize, p: usize| traces[(c * n_draws + d) * n_params + p] > 0.0;
        let s = graph_chain_summary(&indicator, n_chains, n_draws, n_params);
        assert!(s.rhat_max.is_infinite(), "rhat_max={}", s.rhat_max);

        // Param 0 constant at one: no Monte-Carlo error; param 1 varies.
        let n_draws = 64;
        let traces = traces_of(n_draws, &|c, d| [1.0, mixed(c, d)]);
        let indicator =
            |c: usize, d: usize, p: usize| traces[(c * n_draws + d) * n_params + p] > 0.0;
        let s = graph_chain_summary(&indicator, n_chains, n_draws, n_params);
        assert_eq!(s.mcse[0].abs().to_bits(), 0.0_f64.to_bits());
        assert!(s.mcse[1] > 0.0 && s.mcse[1] < 0.5, "mcse={}", s.mcse[1]);

        // Param 0 constant at zero: a perfect score; param 1 a finite pair.
        let traces = traces_of(n_draws, &|c, d| [0.0, mixed(c, d)]);
        let indicator =
            |c: usize, d: usize, p: usize| traces[(c * n_draws + d) * n_params + p] > 0.0;
        let s = graph_chain_summary(&indicator, n_chains, n_draws, n_params);
        assert_eq!(s.rhat[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(s.ess_bulk[0].to_bits(), ((n_chains * n_draws) as f64).to_bits());
        assert!(s.rhat[1].is_finite() && s.rhat[1] < 1.2, "rhat={}", s.rhat[1]);
        assert!(s.ess_bulk[1] > 0.0, "ess={}", s.ess_bulk[1]);
        assert!((s.rhat_max - s.rhat[1]).abs() < 1e-12);
        assert!((s.ess_bulk_min - s.ess_bulk[1]).abs() < 1e-12);
    }

    /// The packing has no node limit but the `u32` edge bit index; the message is the caller's.
    #[test]
    fn adjacency_is_limited_only_by_the_edge_bit_index() {
        assert!(ensure_nodes_fit(16, "order MCMC").is_ok());
        assert!(ensure_nodes_fit(1000, "order MCMC").is_ok());
        let err = ensure_nodes_fit(70_000, "structure MCMC edge bits").unwrap_err();
        assert!(
            matches!(err, DiscoveryError::Unsupported { message } if message == "structure MCMC edge bits"),
            "{err}"
        );
        assert_eq!(n_directed_edges(16), 240);
        assert_eq!(edge_bit(16, 15, 14), 239);
    }

    /// A stored single-word adjacency decodes to the same edges, DAG verdict and key as before.
    #[test]
    fn single_word_adjacency_decodes_unchanged() {
        let n = 4;
        let legacy: u64 =
            (1 << edge_bit(n, 0, 1)) | (1 << edge_bit(n, 1, 3)) | (1 << edge_bit(n, 3, 2));
        let mask = AdjacencyMask::from(legacy);
        assert!(has_edge(&mask, n, 0, 1) && has_edge(&mask, n, 1, 3) && has_edge(&mask, n, 3, 2));
        assert!(!has_edge(&mask, n, 1, 0) && !has_edge(&mask, n, 2, 3));
        assert_eq!(parents_of(legacy, n, 3), vec![1]);
        assert!(mask_is_dag(legacy, n));
        assert_eq!(mask.key(), legacy);
        assert_eq!(mask, legacy);
        assert_eq!(set_edge(0, n, 0, 1, true), AdjacencyMask::from(1 << edge_bit(n, 0, 1)));
    }

    /// Edge bits past word 0 (nine or more nodes) round-trip and the DAG test sees them.
    #[test]
    fn sixteen_node_masks_detect_cycles_and_parents() {
        let n = 16;
        let mut chain = AdjacencyMask::EMPTY;
        for i in 0..n - 1 {
            chain = set_edge(&chain, n, i, i + 1, true);
        }
        assert!(mask_is_dag(&chain, n));
        assert_eq!(chain.to_word(), None);
        assert_eq!(parents_of(&chain, n, 15), vec![14]);
        assert!(has_edge(&chain, n, 14, 15) && !has_edge(&chain, n, 15, 14));
        let cyclic = set_edge(&chain, n, 15, 0, true);
        assert!(!mask_is_dag(&cyclic, n));
        let dag = dag_from_adjacency_mask(&chain, n).unwrap();
        assert_eq!(dag.edges().count(), 15);
        assert_eq!(
            dag.topological_order().unwrap().first().map(|id| id.raw()),
            Some(0),
            "an acyclic chain still receives a topological order"
        );
        let err = dag_from_adjacency_mask(&cyclic, n).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("is not a DAG"), "{text}");
        assert!(text.contains("condensation"), "{text}");
        assert!(text.contains("not passed to Dag::insert_directed"), "{text}");
        assert!(
            super::dag_from_adjacency_mask(0, 17).is_err(),
            "the legacy u64 adapter still rejects wider graphs"
        );
    }

    /// Wide masks (nine or more nodes, past word 0): edge bits round-trip and the DAG test sees
    /// them; a posterior over seventeen variables keeps every edge; and wide masks key by
    /// digest, so distinct ones keep distinct keys and repeats share one.
    #[test]
    fn wide_masks_detect_cycles_parents_and_keys_beyond_one_word() {
        {
            let n = 16;
            let mut chain = AdjacencyMask::EMPTY;
            for i in 0..n - 1 {
                chain = set_edge(&chain, n, i, i + 1, true);
            }
            assert!(mask_is_dag(&chain, n));
            assert_eq!(chain.to_word(), None);
            assert_eq!(parents_of(&chain, n, 15), vec![14]);
            assert!(has_edge(&chain, n, 14, 15) && !has_edge(&chain, n, 15, 14));
            let cyclic = set_edge(&chain, n, 15, 0, true);
            assert!(!mask_is_dag(&cyclic, n));
            let dag = dag_from_adjacency_mask(&chain, n).unwrap();
            assert_eq!(dag.edges().count(), 15);
            assert_eq!(
                dag.topological_order().unwrap().first().map(|id| id.raw()),
                Some(0),
                "an acyclic chain still receives a topological order"
            );
            let err = dag_from_adjacency_mask(&cyclic, n).unwrap_err();
            let text = err.to_string();
            assert!(text.contains("is not a DAG"), "{text}");
            assert!(text.contains("condensation"), "{text}");
            assert!(text.contains("not passed to Dag::insert_directed"), "{text}");
            assert!(
                super::dag_from_adjacency_mask(0, 17).is_err(),
                "the legacy u64 adapter still rejects wider graphs"
            );
        }
        {
            let n = 17;
            let chain =
                (0..n - 1).fold(AdjacencyMask::EMPTY, |mask, i| set_edge(mask, n, i, i + 1, true));
            let posterior = GraphPosterior::from_atoms(
                n,
                vec![1.0],
                vec![chain.clone()],
                vec![0.0; n * n],
                vec![0.0; n * n],
                SamplingSummary {
                    ess: 1.0,
                    diagnostics: InferenceDiagnostics::analytic("test"),
                    rejected_invalid: 0,
                },
            )
            .unwrap();
            assert_eq!(posterior.atoms()[0], chain);
            let dag = dag_from_adjacency_mask(&posterior.atoms()[0], n).unwrap();
            assert_eq!(dag.node_count(), n);
            assert_eq!(dag.edges().count(), n - 1);
            assert_eq!(parents_of(&posterior.atoms()[0], n, 16), vec![15]);
        }
        {
            let n = 12;
            let a = set_edge(AdjacencyMask::EMPTY, n, 0, 11, true);
            let b = set_edge(AdjacencyMask::EMPTY, n, 11, 0, true);
            let sampling = SamplingSummary {
                ess: 2.0,
                diagnostics: InferenceDiagnostics::analytic("test"),
                rejected_invalid: 0,
            };
            let post = GraphPosterior::from_atoms(
                n,
                vec![0.25, 0.25, 0.5],
                vec![a.clone(), b, a.clone()],
                vec![0.0; n * n],
                vec![0.0; n * n],
                sampling,
            )
            .unwrap();
            assert_ne!(post.graph_keys()[0], post.graph_keys()[1]);
            assert_eq!(post.graph_keys()[0], post.graph_keys()[2]);
            assert_eq!(post.atoms()[0], a);
            assert!(post.adjacency_words().is_none(), "a wide atom has no single-word packing");
        }
    }

    #[test]
    fn a_dag_posterior_does_not_mark_a_two_cycle_identified() {
        let n = 2;
        let chain = set_edge(AdjacencyMask::EMPTY, n, 0, 1, true);
        let cycle = set_edge(&chain, n, 1, 0, true);
        let sampling = || SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("test"),
            rejected_invalid: 0,
        };
        let acyclic = GraphPosterior::from_atoms(
            n,
            vec![1.0],
            vec![chain],
            vec![0.0; n * n],
            vec![0.0; n * n],
            sampling(),
        )
        .unwrap();
        assert!(acyclic.to_weighted_samples().is_ok());
        let cyclic = GraphPosterior::from_atoms(
            n,
            vec![1.0],
            vec![cycle],
            vec![0.0; n * n],
            vec![0.0; n * n],
            sampling(),
        )
        .unwrap();
        let err = cyclic.to_weighted_samples().unwrap_err();
        let text = err.to_string();
        assert!(text.contains("graph posterior"), "{text}");
        assert!(text.contains("condensation"), "{text}");
        assert!(text.contains("sigma_separates"), "{text}");
    }

    #[test]
    fn graph_posterior_accepts_seventeen_variables_without_truncating_edges() {
        let n = 17;
        let chain =
            (0..n - 1).fold(AdjacencyMask::EMPTY, |mask, i| set_edge(mask, n, i, i + 1, true));
        let posterior = GraphPosterior::from_atoms(
            n,
            vec![1.0],
            vec![chain.clone()],
            vec![0.0; n * n],
            vec![0.0; n * n],
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("test"),
                rejected_invalid: 0,
            },
        )
        .unwrap();
        assert_eq!(posterior.atoms()[0], chain);
        let dag = dag_from_adjacency_mask(&posterior.atoms()[0], n).unwrap();
        assert_eq!(dag.node_count(), n);
        assert_eq!(dag.edges().count(), n - 1);
        assert_eq!(parents_of(&posterior.atoms()[0], n, 16), vec![15]);
    }

    /// Wide masks key by digest; distinct ones keep distinct keys and repeats share one.
    #[test]
    fn graph_keys_are_distinct_per_adjacency_set() {
        let n = 12;
        let a = set_edge(AdjacencyMask::EMPTY, n, 0, 11, true);
        let b = set_edge(AdjacencyMask::EMPTY, n, 11, 0, true);
        let sampling = SamplingSummary {
            ess: 2.0,
            diagnostics: InferenceDiagnostics::analytic("test"),
            rejected_invalid: 0,
        };
        let post = GraphPosterior::from_atoms(
            n,
            vec![0.25, 0.25, 0.5],
            vec![a.clone(), b, a.clone()],
            vec![0.0; n * n],
            vec![0.0; n * n],
            sampling,
        )
        .unwrap();
        assert_ne!(post.graph_keys()[0], post.graph_keys()[1]);
        assert_eq!(post.graph_keys()[0], post.graph_keys()[2]);
        assert_eq!(post.atoms()[0], a);
        assert!(post.adjacency_words().is_none(), "a wide atom has no single-word packing");
    }

    /// Per-edge R̂ and ESS follow the summary: constant indicators report a perfect score and
    /// the well-mixed one a finite pair.
    #[test]
    fn chain_summary_reports_per_edge_rhat_and_ess() {
        let (n_chains, n_draws, n_params) = (2usize, 64usize, 2usize);
        let mut traces = vec![0.0; n_chains * n_draws * n_params];
        for c in 0..n_chains {
            for d in 0..n_draws {
                traces[(c * n_draws + d) * n_params + 1] =
                    f64::from(u8::from((d * 7 + c * 3) % 5 < 2));
            }
        }
        let indicator =
            |c: usize, d: usize, p: usize| traces[(c * n_draws + d) * n_params + p] > 0.0;
        let s = graph_chain_summary(&indicator, n_chains, n_draws, n_params);
        assert_eq!(s.rhat[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(s.ess_bulk[0].to_bits(), ((n_chains * n_draws) as f64).to_bits());
        assert!(s.rhat[1].is_finite() && s.rhat[1] < 1.2, "rhat={}", s.rhat[1]);
        assert!(s.ess_bulk[1] > 0.0, "ess={}", s.ess_bulk[1]);
        assert!((s.rhat_max - s.rhat[1]).abs() < 1e-12);
        assert!((s.ess_bulk_min - s.ess_bulk[1]).abs() < 1e-12);
    }
}
