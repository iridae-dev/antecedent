//! Environments, evidence regimes, and supplied transport catalogs.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::fault::TransportFault;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::canonical_encode::{CanonicalEncode, encode_option, encode_set, encode_variable_set};
use crate::identity::CanonicalWriter;
use crate::ids::{RegimeId, VariableId};
use crate::value::Value;

use super::error::QueryError;

/// Per variable, the merged domain and unit its environments declare it with.
type DeclaredDomains<'a> = BTreeMap<u32, (&'a VariableDomain, Option<&'a Arc<str>>)>;

/// Most levels a declared categorical coordinate may have. Experiment-family and world
/// enumeration materialise one entry per level, so this is the per-coordinate allocation bound.
pub const MAX_CATEGORICAL_CARDINALITY: u32 = 4096;

/// Shared variable coordinate used by source and target environments.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VariableCoordinate {
    /// Dense variable id shared across environments.
    pub variable: VariableId,
    /// Value domain. Incompatible domains for the same id are rejected.
    pub domain: VariableDomain,
    /// Optional physical unit. Differing units for the same id are rejected.
    pub unit: Option<Arc<str>>,
}

/// Domain declared on a transport variable coordinate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VariableDomain {
    /// Unspecified; compatible with any later specified domain for the same id.
    Unspecified,
    /// Real-valued continuous measurement.
    Continuous,
    /// Two-level encoding.
    Binary,
    /// Non-negative integer counts.
    Count,
    /// Unordered categorical with a known cardinality.
    Categorical {
        /// Number of levels.
        cardinality: u32,
    },
}

impl CanonicalEncode for VariableCoordinate {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.variable.encode(writer);
        self.domain.encode(writer);
        writer.opt_text(self.unit.as_deref());
    }
}

impl CanonicalEncode for VariableDomain {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Unspecified => {
                writer.word(1);
            }
            Self::Continuous => {
                writer.word(2);
            }
            Self::Binary => {
                writer.word(3);
            }
            Self::Count => {
                writer.word(4);
            }
            Self::Categorical { cardinality } => {
                writer.word(5).word(u64::from(*cardinality));
            }
        }
    }
}

impl VariableDomain {
    fn accepts(&self, value: &Value) -> bool {
        let value = value.as_f64();
        match self {
            Self::Unspecified => true,
            Self::Continuous => value.is_some_and(f64::is_finite),
            Self::Binary => value.is_some_and(|v| v == 0.0 || v.to_bits() == 1.0_f64.to_bits()),
            Self::Count => value.is_some_and(|v| v >= 0.0 && v.fract() == 0.0),
            Self::Categorical { cardinality } => {
                value.is_some_and(|v| v >= 0.0 && v < f64::from(*cardinality) && v.fract() == 0.0)
            }
        }
    }

    fn compatible_with(&self, other: &Self) -> bool {
        matches!(
            (self, other),
            (Self::Unspecified, _)
                | (_, Self::Unspecified)
                | (Self::Continuous, Self::Continuous)
                | (Self::Binary, Self::Binary)
                | (Self::Count, Self::Count)
        ) || matches!(
            (self, other),
            (Self::Categorical { cardinality: a }, Self::Categorical { cardinality: b }) if a == b
        )
    }
}

/// One population in a transport problem.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Environment {
    /// Population identity. Duplicate identities in one catalog are rejected.
    pub identity: Arc<str>,
    /// Shared variable coordinates.
    pub variables: Arc<[VariableCoordinate]>,
    /// Source-to-target mechanism-selection targets declared on this environment.
    pub selection_targets: Arc<[VariableId]>,
}

/// As [`EvidenceCatalog::canonicalized`]: the coordinates and the selection
/// targets are sets, encoded without regard to their listed order.
impl CanonicalEncode for Environment {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(&self.identity);
        encode_set(writer, &self.variables);
        encode_variable_set(writer, &self.selection_targets);
    }
}

impl Environment {
    /// Construct an environment after rejecting empty identity and duplicate coordinates.
    ///
    /// # Errors
    ///
    /// [`QueryError::InvalidTransport`] when the identity is empty or a variable
    /// is listed twice.
    pub fn try_new(
        identity: impl Into<Arc<str>>,
        variables: impl Into<Arc<[VariableCoordinate]>>,
        selection_targets: impl Into<Arc<[VariableId]>>,
    ) -> Result<Self, QueryError> {
        let identity = identity.into();
        if identity.trim().is_empty() {
            return Err(QueryError::InvalidTransport(TransportFault::EnvironmentIdentityEmpty));
        }
        let variables = variables.into();
        let mut seen = BTreeSet::new();
        for coordinate in variables.iter() {
            if matches!(
                coordinate.domain,
                VariableDomain::Categorical { cardinality }
                    if cardinality == 0 || cardinality > MAX_CATEGORICAL_CARDINALITY
            ) {
                return Err(QueryError::InvalidTransport(TransportFault::CategoricalCardinality));
            }
            if !seen.insert(coordinate.variable.raw()) {
                return Err(QueryError::InvalidTransport(TransportFault::CoordinatesNotUnique));
            }
        }
        let selection_targets = unique_variables(selection_targets.into(), "selection targets")?;
        Ok(Self { identity, variables, selection_targets })
    }
}

/// Whether a regime's results exist, or it is only proposed / manipulable.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EvidenceKind {
    /// Results exist and may satisfy an executable factor.
    Available,
    /// The variables are manipulable but no results exist.
    Manipulable,
    /// A proposed future experiment. Not available evidence.
    Proposed,
}

impl CanonicalEncode for EvidenceKind {
    fn encode(&self, writer: &mut CanonicalWriter) {
        let tag = match self {
            Self::Available => 1,
            Self::Manipulable => 2,
            Self::Proposed => 3,
        };
        writer.word(tag);
    }
}

impl EvidenceKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Manipulable => "manipulable",
            Self::Proposed => "proposed",
        }
    }

    /// Whether this kind can satisfy an executable factor.
    #[must_use]
    pub const fn can_satisfy_factor(self) -> bool {
        matches!(self, Self::Available)
    }
}

/// Observational versus experimental regime.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RegimeKind {
    /// No hard intervention.
    Observational,
    /// Hard intervention on a declared set. `do(A)` never implies `do(A,B)`.
    Experimental,
}

impl CanonicalEncode for RegimeKind {
    fn encode(&self, writer: &mut CanonicalWriter) {
        let tag = match self {
            Self::Observational => 1,
            Self::Experimental => 2,
        };
        writer.word(tag);
    }
}

impl RegimeKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Observational => "observational",
            Self::Experimental => "experimental",
        }
    }
}

/// How a regime's measured law is available.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DistributionAvailability {
    /// Joint over the measured variables.
    Joint,
    /// Separate marginals. Never imply a joint measurement.
    SeparateMarginals {
        /// Variables whose marginals exist.
        variables: Arc<[VariableId]>,
    },
}

/// Sampling selection under which a regime's law was collected.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum SamplingSelection {
    /// A law of the named population itself (the historical meaning of every regime).
    Population,
    /// A law of the selected subpopulation `P(· | S = 1)`, where inclusion depends on
    /// these variables. It never stands in for the population law.
    SelectedOn {
        /// Variables the inclusion mechanism depends on.
        variables: Arc<[VariableId]>,
    },
}

/// Whether a regime's law was measured or is the output of a model.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum LawOrigin {
    /// Measured (exact supplied or empirical) law of the regime.
    Measured,
    /// A posterior or other fitted-model artifact. It is not an experimental or
    /// observational law and never satisfies an identification factor.
    ModelArtifact {
        /// Identity of the artifact that produced it.
        artifact: Arc<str>,
    },
    /// A law derived by graph-supported observation recovery from an
    /// observed pattern law: a derived law with provenance, never an observed
    /// table. It never supplies a population law (by `origin == Measured` in
    /// [`EvidenceRegime::supplies_population_law`]), so it satisfies no
    /// identification factor of the catalog routes (tested in
    /// `a_recovered_law_never_supplies_a_factor_and_keeps_its_own_identity`);
    /// the mixed-source search excludes it as `recovered_law`. Only the
    /// recovery handoff, after checking population, variables, factorization and
    /// support, feeds it onward. On the catalog wire it is its own additive field.
    Recovered {
        /// Digest of the checked recovery derivation that produced it.
        derivation: Arc<str>,
    },
}

/// One available intervention assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct InterventionAssignment {
    /// Intervened variable.
    pub variable: VariableId,
    /// Assigned value.
    pub value: Value,
}

/// Separate marginals are a variable set.
impl CanonicalEncode for DistributionAvailability {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Joint => {
                writer.word(1);
            }
            Self::SeparateMarginals { variables } => {
                writer.word(2);
                encode_variable_set(writer, variables);
            }
        }
    }
}

/// Selection variables are a variable set.
impl CanonicalEncode for SamplingSelection {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Population => {
                writer.word(1);
            }
            Self::SelectedOn { variables } => {
                writer.word(2);
                encode_variable_set(writer, variables);
            }
        }
    }
}

impl CanonicalEncode for LawOrigin {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Measured => {
                writer.word(1);
            }
            Self::ModelArtifact { artifact } => {
                writer.word(2).text(artifact);
            }
            Self::Recovered { derivation } => {
                writer.word(3).text(derivation);
            }
        }
    }
}

impl CanonicalEncode for InterventionAssignment {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.variable.encode(writer);
        self.value.encode(writer);
    }
}

/// What one executable factor needs from a supplied regime.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FactorNeed<'a> {
    /// Population the factor is a law of.
    pub population: &'a str,
    /// Variables whose (conditional) law is required.
    pub variables: &'a [VariableId],
    /// Conditioning variables of the law.
    pub conditioned_on: &'a [VariableId],
    /// Variables experimentally intervened on. The regime must match this set exactly.
    pub interventions: &'a [VariableId],
}

impl FactorNeed<'_> {
    /// Variables the factor reads: its own and its conditioning coordinates.
    #[must_use]
    pub fn needed_variables(&self) -> BTreeSet<VariableId> {
        self.variables.iter().chain(self.conditioned_on.iter()).copied().collect()
    }
}

/// One evidence regime. Two single-variable experiments never imply a joint.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceRegime {
    /// Stable regime handle.
    pub id: RegimeId,
    /// Optional external regime name, retained in durable catalog identity.
    pub label: Option<Arc<str>>,
    /// Observational or experimental.
    pub kind: RegimeKind,
    /// Whether results exist.
    pub evidence_kind: EvidenceKind,
    /// Intervention set. Empty for observational regimes.
    pub interventions: Arc<[VariableId]>,
    /// Available intervention values. Empty means the domain is unrestricted.
    pub intervention_values: Arc<[InterventionAssignment]>,
    /// Measured variables.
    pub measured: Arc<[VariableId]>,
    /// Coordinates already conditioned on by an admissible projection.
    pub conditioned_on: Arc<[VariableId]>,
    /// Population this regime was collected in.
    pub population: Arc<str>,
    /// Joint versus separate-marginal availability.
    pub distribution: DistributionAvailability,
    /// Study that produced this regime. `None` means the population is the only
    /// study identity supplied; several regimes may share one study.
    pub study: Option<Arc<str>>,
    /// Sampling selection under which the law was collected.
    pub selection: SamplingSelection,
    /// Measured law versus model artifact.
    pub origin: LawOrigin,
}

/// Every field is written, the label included (it is retained in durable
/// catalog identity). As [`EvidenceCatalog::canonicalized`], the intervention,
/// assignment, measured and conditioning collections are sets.
impl CanonicalEncode for EvidenceRegime {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.word(u64::from(self.id.raw())).opt_text(self.label.as_deref());
        self.kind.encode(writer);
        self.evidence_kind.encode(writer);
        encode_variable_set(writer, &self.interventions);
        encode_set(writer, &self.intervention_values);
        encode_variable_set(writer, &self.measured);
        encode_variable_set(writer, &self.conditioned_on);
        writer.text(&self.population);
        self.distribution.encode(writer);
        writer.opt_text(self.study.as_deref());
        self.selection.encode(writer);
        self.origin.encode(writer);
    }
}

impl EvidenceRegime {
    /// Construct a regime after checking intervention / measurement consistency.
    ///
    /// # Errors
    ///
    /// [`QueryError::InvalidTransport`] for empty population, observational
    /// interventions, or experimental regimes with an empty intervention set.
    #[allow(
        clippy::too_many_arguments,
        reason = "validating constructor over the regime record fields; each argument is a distinct component of the regime"
    )]
    pub fn try_new(
        id: RegimeId,
        kind: RegimeKind,
        evidence_kind: EvidenceKind,
        interventions: impl Into<Arc<[VariableId]>>,
        intervention_values: impl Into<Arc<[InterventionAssignment]>>,
        measured: impl Into<Arc<[VariableId]>>,
        population: impl Into<Arc<str>>,
        distribution: DistributionAvailability,
    ) -> Result<Self, QueryError> {
        let population = population.into();
        if population.trim().is_empty() {
            return Err(QueryError::InvalidTransport(TransportFault::RegimePopulationEmpty));
        }
        let interventions = unique_variables(interventions.into(), "regime interventions")?;
        let measured = unique_variables(measured.into(), "regime measured variables")?;
        match kind {
            RegimeKind::Observational if !interventions.is_empty() => {
                return Err(QueryError::InvalidTransport(
                    TransportFault::ObservationalWithInterventions,
                ));
            }
            RegimeKind::Experimental if interventions.is_empty() => {
                return Err(QueryError::InvalidTransport(
                    TransportFault::ExperimentalWithoutInterventions,
                ));
            }
            _ => {}
        }
        if let DistributionAvailability::SeparateMarginals { variables } = &distribution {
            unique_variables(Arc::clone(variables), "marginal variables")?;
            if variables.iter().any(|v| !measured.contains(v)) {
                return Err(QueryError::InvalidTransport(TransportFault::MarginalsNeedMeasured));
            }
        }
        let intervention_values = intervention_values.into();
        let mut assigned = BTreeSet::new();
        for assignment in intervention_values.iter() {
            if !interventions.contains(&assignment.variable)
                || !assigned.insert(assignment.variable)
                || assignment.value.as_f64().is_some_and(|v| !v.is_finite())
            {
                return Err(QueryError::InvalidTransport(TransportFault::InterventionAssignment));
            }
        }
        Ok(Self {
            id,
            label: None,
            kind,
            evidence_kind,
            interventions,
            intervention_values,
            measured,
            conditioned_on: Arc::from([]),
            population,
            distribution,
            study: None,
            selection: SamplingSelection::Population,
            origin: LawOrigin::Measured,
        })
    }

    /// Whether this regime supplies a measured law of its whole population: results
    /// exist, it is not a model artifact, and it is not a selected-sample law.
    #[must_use]
    pub fn supplies_population_law(&self) -> bool {
        self.evidence_kind.can_satisfy_factor()
            && self.origin == LawOrigin::Measured
            && self.selection == SamplingSelection::Population
    }

    /// Whether this regime is an available experimental assignment of `variables`.
    ///
    /// The intervention set must match exactly. `do(A)` and `do(B)` never
    /// jointly satisfy `do(A,B)`.
    #[must_use]
    pub fn available_experiment_on(&self, population: &str, variables: &[VariableId]) -> bool {
        self.supplies_population_law()
            && self.kind == RegimeKind::Experimental
            && self.population.as_ref() == population
            && same_variable_set(&self.interventions, variables)
    }

    /// Whether this regime can supply the factor `need`: a measured population law
    /// (not a model artifact or selected-sample law), same population, exactly the needed intervention set, every needed variable
    /// measured (or intervened), a joint law when more than one variable is
    /// needed, only conditioning the factor itself conditions on, and an
    /// unrestricted intervention domain (a restricted assignment cannot supply
    /// an unrestricted symbolic response).
    ///
    /// This is the single owner of factor satisfaction: the identifier and the
    /// public unmet-dependency report both call it.
    #[must_use]
    pub fn satisfies(&self, need: &FactorNeed<'_>) -> bool {
        let needed = need.needed_variables();
        let separate_marginals = match &self.distribution {
            DistributionAvailability::Joint => None,
            DistributionAvailability::SeparateMarginals { variables } => Some(variables),
        };
        self.supplies_population_law()
            && self.population.as_ref() == need.population
            && self
                .conditioned_on
                .iter()
                .all(|v| need.conditioned_on.contains(v) && !need.variables.contains(v))
            && same_variable_set(&self.interventions, need.interventions)
            && needed.iter().all(|v| self.measured.contains(v) || self.interventions.contains(v))
            && separate_marginals.is_none_or(|marginals| {
                needed.len() <= 1
                    && needed
                        .iter()
                        .all(|v| marginals.contains(v) || self.interventions.contains(v))
            })
            && self.intervention_values.is_empty()
    }

    /// Reject an empty study or artifact identity and a malformed selection set.
    ///
    /// # Errors
    ///
    /// [`QueryError::InvalidTransport`].
    pub fn validate_descriptor(&self) -> Result<(), QueryError> {
        if self.study.as_ref().is_some_and(|study| study.trim().is_empty()) {
            return Err(QueryError::InvalidTransport(TransportFault::StudyIdentityEmpty));
        }
        if let LawOrigin::ModelArtifact { artifact } = &self.origin
            && artifact.trim().is_empty()
        {
            return Err(QueryError::InvalidTransport(TransportFault::ModelArtifactIdentityEmpty));
        }
        if let LawOrigin::Recovered { derivation } = &self.origin
            && derivation.trim().is_empty()
        {
            return Err(QueryError::InvalidTransport(TransportFault::DerivationIdentityEmpty));
        }
        if let SamplingSelection::SelectedOn { variables } = &self.selection {
            if variables.is_empty() {
                return Err(QueryError::InvalidTransport(TransportFault::SelectedSampleVariables));
            }
            unique_variables(Arc::clone(variables), "selection variables")?;
        }
        Ok(())
    }

    /// Admissible projection: marginalize or condition within a measured regime.
    ///
    /// Removing a hard intervention and treating the law as observational is
    /// refused. Support obligations stay with the caller.
    ///
    /// # Errors
    ///
    /// [`QueryError::InvalidTransport`] when the projection is not supported.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "Stable public signature; the projection is read, not stored"
    )]
    pub fn project(&self, projection: EvidenceProjection) -> Result<Self, QueryError> {
        let law =
            project_law(&self.measured, &self.conditioned_on, &self.distribution, &projection)?;
        let mut out = self.clone();
        out.measured = law.measured;
        out.conditioned_on = law.conditioned_on;
        out.distribution = law.distribution;
        Ok(out)
    }
}

/// Measured set, conditioning set and availability after a supported projection.
pub(crate) struct ProjectedLaw {
    pub(crate) measured: Arc<[VariableId]>,
    pub(crate) conditioned_on: Arc<[VariableId]>,
    pub(crate) distribution: DistributionAvailability,
}

/// The one owner of supported projection semantics, shared by regimes and catalog
/// distribution descriptors.
pub(crate) fn project_law(
    measured: &Arc<[VariableId]>,
    conditioned_on: &Arc<[VariableId]>,
    distribution: &DistributionAvailability,
    projection: &EvidenceProjection,
) -> Result<ProjectedLaw, QueryError> {
    match projection {
        EvidenceProjection::Deintervene { .. } => {
            Err(QueryError::InvalidTransport(TransportFault::DeinterventionNotSupported))
        }
        EvidenceProjection::Marginalize { drop } => {
            if drop.iter().any(|v| !measured.contains(v) || conditioned_on.contains(v)) {
                return Err(QueryError::InvalidTransport(TransportFault::MarginalizeUnmeasured));
            }
            let kept = |v: &&VariableId| !drop.contains(v);
            let mut distribution = distribution.clone();
            if let DistributionAvailability::SeparateMarginals { variables } = &mut distribution {
                *variables = variables.iter().filter(kept).copied().collect::<Vec<_>>().into();
            }
            Ok(ProjectedLaw {
                measured: measured.iter().filter(kept).copied().collect::<Vec<_>>().into(),
                conditioned_on: Arc::clone(conditioned_on),
                distribution,
            })
        }
        EvidenceProjection::Condition { on } => {
            if !on.is_empty()
                && matches!(distribution, DistributionAvailability::SeparateMarginals { .. })
            {
                return Err(QueryError::InvalidTransport(
                    TransportFault::ConditioningNeedsJointLaw,
                ));
            }
            if on.iter().any(|variable| !measured.contains(variable)) {
                return Err(QueryError::InvalidTransport(
                    TransportFault::ConditioningNeedsMeasured,
                ));
            }
            let conditioned = conditioned_on
                .iter()
                .chain(on.iter())
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
                .into();
            Ok(ProjectedLaw {
                measured: Arc::clone(measured),
                conditioned_on: conditioned,
                distribution: distribution.clone(),
            })
        }
    }
}

/// Supported projection of an evidence regime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EvidenceProjection {
    /// Drop measured variables. The intervention set is unchanged.
    Marginalize {
        /// Variables removed from the measured set.
        drop: Arc<[VariableId]>,
    },
    /// Condition on measured variables. Support obligations stay with the caller.
    Condition {
        /// Conditioning variables.
        on: Arc<[VariableId]>,
    },
    /// Explicitly refused: do not strip a hard intervention.
    Deintervene {
        /// Intervention variables the caller asked to remove.
        variables: Arc<[VariableId]>,
    },
}

/// How units in a bound table relate to other studies.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DependenceGroup {
    /// Known independent studies.
    IndependentStudies,
    /// Linked units across tables.
    LinkedUnits,
    /// Dependence is unknown.
    UnknownDependence,
}

impl CanonicalEncode for DependenceGroup {
    fn encode(&self, writer: &mut CanonicalWriter) {
        let tag = match self {
            Self::IndependentStudies => 1,
            Self::LinkedUnits => 2,
            Self::UnknownDependence => 3,
        };
        writer.word(tag);
    }
}

impl DependenceGroup {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IndependentStudies => "independent_studies",
            Self::LinkedUnits => "linked_units",
            Self::UnknownDependence => "unknown_dependence",
        }
    }
}

/// Sampling design recorded on a regime binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SamplingDesign {
    /// Independent draws from the named population.
    Independent,
    /// Clustered or otherwise dependent draws.
    Clustered,
    /// Unknown design.
    Unknown,
}

impl CanonicalEncode for SamplingDesign {
    fn encode(&self, writer: &mut CanonicalWriter) {
        let tag = match self {
            Self::Independent => 1,
            Self::Clustered => 2,
            Self::Unknown => 3,
        };
        writer.word(tag);
    }
}

impl SamplingDesign {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Clustered => "clustered",
            Self::Unknown => "unknown",
        }
    }
}

/// Supported weights attached to a regime binding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SupportedWeights {
    /// Snapshot identity the weights were written for.
    pub snapshot_identity: Arc<str>,
}

/// Bind a dataset / table to one regime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegimeBinding {
    /// Shared underlying dataset identity for explicitly forwarded study copies.
    /// Aliases must contain the same rows, worlds and sampling contract.
    pub dataset_identity: Option<Arc<str>>,
    /// Regime this snapshot satisfies.
    pub regime: RegimeId,
    /// Snapshot identity.
    pub snapshot_identity: Arc<str>,
    /// Schema names in column order.
    pub schema_names: Arc<[Arc<str>]>,
    /// Sampling design.
    pub sampling: SamplingDesign,
    /// Optional supported weights.
    pub weights: Option<SupportedWeights>,
    /// Unit / cluster / dependence group.
    pub dependence: DependenceGroup,
}

impl CanonicalEncode for SupportedWeights {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(&self.snapshot_identity);
    }
}

/// Every field is written. `schema_names` is physical column order and is kept
/// as given.
impl CanonicalEncode for RegimeBinding {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer
            .opt_text(self.dataset_identity.as_deref())
            .word(u64::from(self.regime.raw()))
            .text(&self.snapshot_identity)
            .texts(&self.schema_names);
        self.sampling.encode(writer);
        encode_option(writer, self.weights.as_ref());
        self.dependence.encode(writer);
    }
}

/// How the target population law is supplied.
///
/// A convenience sample is not automatically representative.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TargetSampling {
    /// Caller supplied the population law.
    SuppliedPopulationLaw,
    /// Representative target sample.
    RepresentativeSample,
    /// Explicitly supported weighted design.
    SupportedWeightedDesign,
    /// Convenience sample. Not automatically representative.
    ConvenienceSample,
}

impl CanonicalEncode for TargetSampling {
    fn encode(&self, writer: &mut CanonicalWriter) {
        let tag = match self {
            Self::SuppliedPopulationLaw => 1,
            Self::RepresentativeSample => 2,
            Self::SupportedWeightedDesign => 3,
            Self::ConvenienceSample => 4,
        };
        writer.word(tag);
    }
}

impl TargetSampling {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SuppliedPopulationLaw => "supplied_population_law",
            Self::RepresentativeSample => "representative_sample",
            Self::SupportedWeightedDesign => "supported_weighted_design",
            Self::ConvenienceSample => "convenience_sample",
        }
    }

    /// Whether this sampling can stand in for the target population law.
    #[must_use]
    pub const fn represents_target_law(self) -> bool {
        matches!(
            self,
            Self::SuppliedPopulationLaw
                | Self::RepresentativeSample
                | Self::SupportedWeightedDesign
        )
    }
}

/// One unmet factor dependency, in stable report order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnmetDependency {
    /// Stable factor id.
    pub factor_id: Arc<str>,
    /// Stable reason id.
    pub reason: Arc<str>,
    /// Variables the factor needed.
    pub variables: Arc<[VariableId]>,
}

/// A variable list as a set: ascending, one entry per variable.
fn canonical_variables(variables: &[VariableId]) -> Arc<[VariableId]> {
    Arc::from(crate::canonical_order::set(variables.to_vec()))
}

/// Supplied evidence for one transport query. Multiple sources are first-class.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceCatalog {
    /// Environments. Duplicate identities are rejected.
    pub environments: Arc<[Environment]>,
    /// Regimes. Matching names across sources never imply invariance.
    pub regimes: Arc<[EvidenceRegime]>,
    /// Dataset bindings.
    pub bindings: Arc<[RegimeBinding]>,
    /// Target-population sampling semantics.
    pub target_sampling: Option<TargetSampling>,
}

/// The order-free form [`EvidenceCatalog::canonicalized`] fixes: environments,
/// regimes and bindings are sets (each item digested, digests sorted), as are
/// the collections inside them; schema column order is kept. Encoding does not
/// validate the catalog.
impl CanonicalEncode for EvidenceCatalog {
    fn encode(&self, writer: &mut CanonicalWriter) {
        encode_set(writer, &self.environments);
        encode_set(writer, &self.regimes);
        encode_set(writer, &self.bindings);
        encode_option(writer, self.target_sampling.as_ref());
    }
}

impl EvidenceCatalog {
    /// Canonical ordering for new semantic identities. Numeric regime identities
    /// and physical schema column order are preserved. Historical artifact readers
    /// deliberately do not call this method before checking their saved digests.
    ///
    /// # Errors
    /// Invalid catalog entries or references.
    pub fn canonicalized(&self) -> Result<Self, QueryError> {
        self.validate()?;
        let fault = |fault: TransportFault| QueryError::InvalidTransport(fault);
        let mut result = self.clone();
        let mut environments =
            crate::canonical_order::by_unique_key(result.environments.to_vec(), |environment| {
                environment.identity.clone()
            })
            .map_err(|_| fault(TransportFault::EnvironmentIdentitiesNotDistinct))?;
        for env in &mut environments {
            env.variables =
                crate::canonical_order::by_unique_key(env.variables.to_vec(), |v| v.variable)
                    .map_err(|_| fault(TransportFault::CoordinatesNotUnique))?
                    .into();
            env.selection_targets = canonical_variables(&env.selection_targets);
        }
        result.environments = environments.into();
        let mut regimes =
            crate::canonical_order::by_unique_key(result.regimes.to_vec(), |regime| regime.id)
                .map_err(|_| fault(TransportFault::RegimeIdsNotUnique))?;
        for regime in &mut regimes {
            regime.interventions = canonical_variables(&regime.interventions);
            regime.intervention_values = crate::canonical_order::by_unique_key(
                regime.intervention_values.to_vec(),
                |assignment| assignment.variable,
            )
            .map_err(|_| fault(TransportFault::InterventionAssignment))?
            .into();
            regime.measured = canonical_variables(&regime.measured);
            regime.conditioned_on = canonical_variables(&regime.conditioned_on);
            if let SamplingSelection::SelectedOn { variables } = &mut regime.selection {
                *variables = canonical_variables(variables);
            }
            if let DistributionAvailability::SeparateMarginals { variables } =
                &mut regime.distribution
            {
                *variables = canonical_variables(variables);
            }
        }
        result.regimes = regimes.into();
        result.bindings =
            crate::canonical_order::by_unique_key(result.bindings.to_vec(), |b| b.regime)
                .map_err(|_| fault(TransportFault::BindingInvalid))?
                .into();
        Ok(result)
    }

    /// Empty catalog: no source experimental evidence.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            environments: Arc::from([]),
            regimes: Arc::from([]),
            bindings: Arc::from([]),
            target_sampling: None,
        }
    }

    /// Construct and validate a catalog.
    ///
    /// # Errors
    ///
    /// [`QueryError::InvalidTransport`] for duplicate identities, incompatible
    /// domains, duplicate regime ids, or bindings that name an unknown regime.
    pub fn try_new(
        environments: impl Into<Arc<[Environment]>>,
        regimes: impl Into<Arc<[EvidenceRegime]>>,
        bindings: impl Into<Arc<[RegimeBinding]>>,
        target_sampling: Option<TargetSampling>,
    ) -> Result<Self, QueryError> {
        let catalog = Self {
            environments: environments.into(),
            regimes: regimes.into(),
            bindings: bindings.into(),
            target_sampling,
        };
        catalog.validate()?;
        Ok(catalog)
    }

    /// Reject duplicate identities, incompatible domains, and dangling bindings.
    ///
    /// # Errors
    ///
    /// [`QueryError::InvalidTransport`].
    pub fn validate(&self) -> Result<(), QueryError> {
        let (identities, domains) = self.declared_environments()?;
        let mut regime_ids = BTreeSet::new();
        let mut labels = BTreeSet::new();
        let declared_variables: BTreeSet<u32> = domains.keys().copied().collect();
        for regime in self.regimes.iter() {
            if !identities.is_empty() {
                // A population or variable no environment declares can never match
                // anything: reject it instead of letting the evidence read as missing.
                if !identities.contains(regime.population.as_ref()) {
                    return Err(QueryError::InvalidTransport(
                        TransportFault::PopulationNotDeclared,
                    ));
                }
                let undeclared = regime
                    .interventions
                    .iter()
                    .chain(regime.measured.iter())
                    .any(|v| !declared_variables.contains(&v.raw()));
                if undeclared {
                    return Err(QueryError::InvalidTransport(TransportFault::VariableNotDeclared));
                }
            }
            if let Some(label) = &regime.label
                && (label.trim().is_empty() || !labels.insert(label.as_ref()))
            {
                return Err(QueryError::InvalidTransport(TransportFault::RegimeLabel));
            }
            EvidenceRegime::try_new(
                regime.id,
                regime.kind,
                regime.evidence_kind,
                Arc::clone(&regime.interventions),
                Arc::clone(&regime.intervention_values),
                Arc::clone(&regime.measured),
                Arc::clone(&regime.population),
                regime.distribution.clone(),
            )?;
            unique_variables(Arc::clone(&regime.conditioned_on), "conditioning coordinates")?;
            regime.validate_descriptor()?;
            if regime.conditioned_on.iter().any(|v| !regime.measured.contains(v)) {
                return Err(QueryError::InvalidTransport(
                    TransportFault::ConditioningNeedsCoordinates,
                ));
            }
            for assignment in regime.intervention_values.iter() {
                if let Some((domain, _)) = domains.get(&assignment.variable.raw()) {
                    let valid = domain.accepts(&assignment.value);
                    if !valid {
                        return Err(QueryError::InvalidTransport(
                            TransportFault::InterventionValueDomain,
                        ));
                    }
                }
            }
            if !regime_ids.insert(regime.id.raw()) {
                return Err(QueryError::InvalidTransport(TransportFault::RegimeIdsNotUnique));
            }
        }
        self.validate_bindings()
    }

    /// Distinct environment identities and the merged domain and unit each variable is
    /// declared with across environments.
    fn declared_environments(&self) -> Result<(BTreeSet<&str>, DeclaredDomains<'_>), QueryError> {
        let mut identities = BTreeSet::new();
        let mut domains = DeclaredDomains::new();
        for environment in self.environments.iter() {
            Environment::try_new(
                Arc::clone(&environment.identity),
                Arc::clone(&environment.variables),
                Arc::clone(&environment.selection_targets),
            )?;
            if !identities.insert(environment.identity.as_ref()) {
                return Err(QueryError::InvalidTransport(
                    TransportFault::EnvironmentIdentitiesNotDistinct,
                ));
            }
            for coordinate in environment.variables.iter() {
                if let Some((existing_domain, existing_unit)) =
                    domains.get_mut(&coordinate.variable.raw())
                {
                    if !existing_domain.compatible_with(&coordinate.domain) {
                        return Err(QueryError::InvalidTransport(
                            TransportFault::IncompatibleDomains,
                        ));
                    }
                    if *existing_unit != coordinate.unit.as_ref()
                        && existing_unit.is_some()
                        && coordinate.unit.is_some()
                    {
                        return Err(QueryError::InvalidTransport(
                            TransportFault::IncompatibleUnits,
                        ));
                    }
                    if matches!(existing_domain, VariableDomain::Unspecified) {
                        *existing_domain = &coordinate.domain;
                    }
                    if existing_unit.is_none() {
                        *existing_unit = coordinate.unit.as_ref();
                    }
                } else {
                    domains.insert(
                        coordinate.variable.raw(),
                        (&coordinate.domain, coordinate.unit.as_ref()),
                    );
                }
            }
        }
        Ok((identities, domains))
    }

    fn validate_bindings(&self) -> Result<(), QueryError> {
        let mut bound_regimes = BTreeSet::new();
        for binding in self.bindings.iter() {
            if !bound_regimes.insert(binding.regime)
                || binding.snapshot_identity.trim().is_empty()
                || binding.dataset_identity.as_ref().is_some_and(|id| id.trim().is_empty())
                || binding.schema_names.iter().any(|s| s.trim().is_empty())
                || binding.schema_names.iter().collect::<BTreeSet<_>>().len()
                    != binding.schema_names.len()
                || binding
                    .weights
                    .as_ref()
                    .is_some_and(|w| w.snapshot_identity != binding.snapshot_identity)
            {
                return Err(QueryError::InvalidTransport(TransportFault::BindingInvalid));
            }
            let Some(regime) = self.regimes.iter().find(|regime| regime.id == binding.regime)
            else {
                return Err(QueryError::InvalidTransport(TransportFault::BindingUnknownRegime));
            };
            if !regime.evidence_kind.can_satisfy_factor() {
                return Err(QueryError::InvalidTransport(TransportFault::BindingMissingResults));
            }
        }
        Ok(())
    }

    /// Available experimental intervention variables in `population`.
    ///
    /// Each regime contributes its own intervention set. Separate `do(A)` and
    /// `do(B)` regimes yield `{A, B}` as a compatibility view; they still do
    /// not constitute `do(A,B)`.
    #[must_use]
    pub fn source_experiment_variables(&self, population: &str) -> Arc<[VariableId]> {
        let mut variables = BTreeSet::new();
        for regime in self.regimes.iter() {
            if regime.supplies_population_law()
                && regime.kind == RegimeKind::Experimental
                && regime.population.as_ref() == population
            {
                variables.extend(regime.interventions.iter().copied());
            }
        }
        variables.into_iter().collect::<Vec<_>>().into()
    }

    /// Whether an available experimental regime matches `variables` exactly.
    #[must_use]
    pub fn has_available_experiment(&self, population: &str, variables: &[VariableId]) -> bool {
        self.regimes.iter().any(|regime| regime.available_experiment_on(population, variables))
    }

    /// The lowest-id available regime that can supply `need` (see
    /// [`EvidenceRegime::satisfies`]); every transport route binds the same
    /// regime for the same need whatever the catalog's declaration order.
    #[must_use]
    pub fn satisfying_regime(&self, need: &FactorNeed<'_>) -> Option<&EvidenceRegime> {
        self.regimes
            .iter()
            .filter(|regime| regime.satisfies(need))
            .min_by_key(|regime| regime.id.raw())
    }

    /// Unmet executable-factor dependencies, sorted by factor id then reason.
    ///
    /// A factor is met only by a regime that [`EvidenceRegime::satisfies`] it, so
    /// an experiment that never measured the needed variables, a set of separate
    /// marginals, or a value-restricted assignment leaves it unmet. Reported
    /// `variables` are the ones the factor reads.
    #[must_use]
    pub fn unmet_factor_dependencies(
        &self,
        needed: &[(Arc<str>, FactorNeed<'_>)],
    ) -> Arc<[UnmetDependency]> {
        let mut unmet = needed
            .iter()
            .filter(|(_, need)| self.satisfying_regime(need).is_none())
            .map(|(factor_id, need)| UnmetDependency {
                factor_id: Arc::clone(factor_id),
                reason: Arc::from("transport.missing_evidence"),
                variables: need.needed_variables().into_iter().collect::<Vec<_>>().into(),
            })
            .collect::<Vec<_>>();
        unmet.sort_by(|a, b| (&*a.factor_id, &*a.reason).cmp(&(&*b.factor_id, &*b.reason)));
        unmet.into()
    }

    /// Compatibility catalog: one available single-variable experiment per id.
    #[must_use]
    pub fn from_source_experiments(
        population: impl Into<Arc<str>>,
        experiments: &[VariableId],
    ) -> Self {
        let population = population.into();
        let regimes = experiments
            .iter()
            .copied()
            .enumerate()
            .map(|(index, variable)| EvidenceRegime {
                // A slice past u32::MAX experiments cannot be built in memory; saturate
                // rather than wrap, and `validate` rejects the resulting duplicate ids.
                id: RegimeId::from_raw(u32::try_from(index).unwrap_or(u32::MAX)),
                label: None,
                kind: RegimeKind::Experimental,
                evidence_kind: EvidenceKind::Available,
                interventions: Arc::from([variable]),
                intervention_values: Arc::from([]),
                measured: Arc::from([]),
                conditioned_on: Arc::from([]),
                population: Arc::clone(&population),
                distribution: DistributionAvailability::Joint,
                study: None,
                selection: SamplingSelection::Population,
                origin: LawOrigin::Measured,
            })
            .collect::<Vec<_>>();
        Self {
            environments: Arc::from([]),
            regimes: regimes.into(),
            bindings: Arc::from([]),
            target_sampling: None,
        }
    }
}

fn unique_variables(
    variables: Arc<[VariableId]>,
    label: &'static str,
) -> Result<Arc<[VariableId]>, QueryError> {
    let mut seen = BTreeSet::new();
    for variable in variables.iter() {
        if !seen.insert(variable.raw()) {
            return Err(QueryError::InvalidTransport(TransportFault::NotUnique { label }));
        }
    }
    Ok(variables)
}

pub(crate) fn same_variable_set(left: &[VariableId], right: &[VariableId]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut a = left.to_vec();
    let mut b = right.to_vec();
    a.sort_unstable_by_key(|id| id.raw());
    b.sort_unstable_by_key(|id| id.raw());
    a == b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coord(id: u32, domain: VariableDomain) -> VariableCoordinate {
        VariableCoordinate { variable: VariableId::from_raw(id), domain, unit: None }
    }

    fn experimental(id: u32, population: &str, interventions: &[u32]) -> EvidenceRegime {
        EvidenceRegime::try_new(
            RegimeId::from_raw(id),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            interventions.iter().copied().map(VariableId::from_raw).collect::<Vec<_>>(),
            [],
            [VariableId::from_raw(2)],
            population,
            DistributionAvailability::Joint,
        )
        .unwrap()
    }

    #[test]
    fn single_and_joint_experiments_are_distinct() {
        let catalog = EvidenceCatalog::try_new(
            [Environment::try_new(
                "trial",
                [
                    coord(0, VariableDomain::Binary),
                    coord(1, VariableDomain::Binary),
                    coord(2, VariableDomain::Binary),
                ],
                [],
            )
            .unwrap()],
            [experimental(1, "trial", &[0]), experimental(2, "trial", &[1])],
            [],
            None,
        )
        .unwrap();
        assert!(catalog.has_available_experiment("trial", &[VariableId::from_raw(0)]));
        assert!(catalog.has_available_experiment("trial", &[VariableId::from_raw(1)]));
        assert!(!catalog.has_available_experiment(
            "trial",
            &[VariableId::from_raw(0), VariableId::from_raw(1)]
        ));
        let joint =
            EvidenceCatalog::try_new([], [experimental(3, "trial", &[0, 1])], [], None).unwrap();
        assert!(joint.has_available_experiment(
            "trial",
            &[VariableId::from_raw(0), VariableId::from_raw(1)]
        ));
    }

    #[test]
    fn manipulable_is_not_available_evidence() {
        let regime = EvidenceRegime::try_new(
            RegimeId::from_raw(1),
            RegimeKind::Experimental,
            EvidenceKind::Manipulable,
            [VariableId::from_raw(0)],
            [],
            [],
            "trial",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let catalog = EvidenceCatalog::try_new([], [regime], [], None).unwrap();
        assert!(!catalog.has_available_experiment("trial", &[VariableId::from_raw(0)]));
        assert!(catalog.source_experiment_variables("trial").is_empty());
    }

    #[test]
    fn convenience_sample_is_not_the_target_law() {
        assert!(!TargetSampling::ConvenienceSample.represents_target_law());
        assert!(TargetSampling::SuppliedPopulationLaw.represents_target_law());
        assert!(TargetSampling::RepresentativeSample.represents_target_law());
        assert_ne!(
            TargetSampling::ConvenienceSample.as_str(),
            TargetSampling::SuppliedPopulationLaw.as_str()
        );
    }

    #[test]
    fn same_named_incompatible_domains_are_rejected() {
        let source = Environment::try_new(
            "trial",
            [VariableCoordinate {
                variable: VariableId::from_raw(0),
                domain: VariableDomain::Binary,
                unit: Some(Arc::from("dose")),
            }],
            [],
        )
        .unwrap();
        let target = Environment::try_new(
            "target",
            [VariableCoordinate {
                variable: VariableId::from_raw(0),
                domain: VariableDomain::Continuous,
                unit: Some(Arc::from("mg")),
            }],
            [],
        )
        .unwrap();
        let error = EvidenceCatalog::try_new([source, target], [], [], None).unwrap_err();
        assert!(matches!(
            error,
            QueryError::InvalidTransport(
                TransportFault::IncompatibleDomains | TransportFault::IncompatibleUnits
            )
        ));
    }

    #[test]
    fn a_categorical_cardinality_beyond_the_limit_is_refused() {
        let at = |n| {
            Environment::try_new(
                "trial",
                [coord(0, VariableDomain::Categorical { cardinality: n })],
                [],
            )
        };
        assert!(at(MAX_CATEGORICAL_CARDINALITY).is_ok());
        assert!(at(0).is_err());
        assert!(at(MAX_CATEGORICAL_CARDINALITY + 1).is_err());
    }

    #[test]
    fn duplicate_environment_identities_are_rejected() {
        let a = Environment::try_new("trial", [], []).unwrap();
        let b = Environment::try_new("trial", [], []).unwrap();
        assert!(EvidenceCatalog::try_new([a, b], [], [], None).is_err());
    }

    #[test]
    fn deintervening_is_refused() {
        let regime = experimental(1, "trial", &[0]);
        let error = regime
            .project(EvidenceProjection::Deintervene {
                variables: Arc::from([VariableId::from_raw(0)]),
            })
            .unwrap_err();
        assert!(matches!(error, QueryError::InvalidTransport(_)));
    }

    #[test]
    fn unmet_dependencies_are_stable_and_complete() {
        let catalog = EvidenceCatalog::empty();
        let (v0, v1) = ([VariableId::from_raw(0)], [VariableId::from_raw(1)]);
        let need = |interventions: &'static [VariableId]| FactorNeed {
            population: "trial",
            variables: &[],
            conditioned_on: &[],
            interventions,
        };
        let (do_v0, do_v1): (&'static [VariableId], &'static [VariableId]) =
            (Box::leak(Box::new(v0)), Box::leak(Box::new(v1)));
        let unmet = catalog.unmet_factor_dependencies(&[
            (Arc::from("factor.b"), need(do_v1)),
            (Arc::from("factor.a"), need(do_v0)),
        ]);
        assert_eq!(unmet.len(), 2);
        assert_eq!(&*unmet[0].factor_id, "factor.a");
        assert_eq!(&*unmet[1].factor_id, "factor.b");
    }

    fn regime_with(
        measured: &[u32],
        interventions: &[u32],
        distribution: DistributionAvailability,
    ) -> EvidenceRegime {
        let ids = |raw: &[u32]| raw.iter().copied().map(VariableId::from_raw).collect::<Vec<_>>();
        EvidenceRegime::try_new(
            RegimeId::from_raw(1),
            if interventions.is_empty() {
                RegimeKind::Observational
            } else {
                RegimeKind::Experimental
            },
            EvidenceKind::Available,
            ids(interventions),
            [],
            ids(measured),
            "trial",
            distribution,
        )
        .unwrap()
    }

    #[test]
    fn unmet_dependencies_require_the_measured_law_not_just_the_intervention_set() {
        let (x, y) = ([VariableId::from_raw(0)], [VariableId::from_raw(1)]);
        let need = FactorNeed {
            population: "trial",
            variables: &y,
            conditioned_on: &[],
            interventions: &x,
        };
        let unmet = |regime: EvidenceRegime| {
            EvidenceCatalog::try_new([], [regime], [], None)
                .unwrap()
                .unmet_factor_dependencies(&[(Arc::from("f"), need)])
                .len()
        };
        // do(X) that never measured Y cannot supply P(Y | do(X)).
        assert_eq!(unmet(regime_with(&[], &[0], DistributionAvailability::Joint)), 1);
        // do(X) measuring Y does.
        assert_eq!(unmet(regime_with(&[1], &[0], DistributionAvailability::Joint)), 0);
        // A wrong intervention set does not.
        assert_eq!(unmet(regime_with(&[1], &[1], DistributionAvailability::Joint)), 1);
        // Two needed variables need a joint law, not separate marginals.
        let two = [VariableId::from_raw(1), VariableId::from_raw(2)];
        let joint_need = FactorNeed { variables: &two, ..need };
        let marginals = DistributionAvailability::SeparateMarginals {
            variables: Arc::from([VariableId::from_raw(1), VariableId::from_raw(2)]),
        };
        let separate = regime_with(&[1, 2], &[0], marginals);
        assert!(!separate.satisfies(&joint_need));
        assert!(regime_with(&[1, 2], &[0], DistributionAvailability::Joint).satisfies(&joint_need));
        // A value-restricted assignment cannot supply an unrestricted response.
        let mut restricted = regime_with(&[1], &[0], DistributionAvailability::Joint);
        restricted.intervention_values = Arc::from([InterventionAssignment {
            variable: VariableId::from_raw(0),
            value: Value::f64(1.0),
        }]);
        assert!(!restricted.satisfies(&need));
        // An unavailable (proposed) regime supplies nothing.
        let mut proposed = regime_with(&[1], &[0], DistributionAvailability::Joint);
        proposed.evidence_kind = EvidenceKind::Proposed;
        assert!(!proposed.satisfies(&need));
    }

    #[test]
    fn regimes_must_name_declared_environments_and_variables() {
        let env = || {
            Environment::try_new(
                "trial",
                [coord(0, VariableDomain::Binary), coord(2, VariableDomain::Binary)],
                [],
            )
            .unwrap()
        };
        let build = |regime: EvidenceRegime| EvidenceCatalog::try_new([env()], [regime], [], None);
        assert!(build(experimental(1, "trial", &[0])).is_ok());
        // A typo'd population would otherwise read as missing evidence.
        let typo = build(experimental(1, "trail", &[0])).unwrap_err();
        assert!(matches!(
            typo,
            QueryError::InvalidTransport(TransportFault::PopulationNotDeclared)
        ));
        // Variable 1 is declared by no environment.
        let undeclared = build(experimental(1, "trial", &[1])).unwrap_err();
        assert!(matches!(
            undeclared,
            QueryError::InvalidTransport(TransportFault::VariableNotDeclared)
        ));
        // Without environments nothing is declared, so nothing is checked.
        assert!(
            EvidenceCatalog::try_new([], [experimental(1, "anywhere", &[1])], [], None).is_ok()
        );
    }

    #[test]
    fn bindings_to_regimes_without_results_are_rejected() {
        let binding = |regime: u32| RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(regime),
            snapshot_identity: Arc::from("snap"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        };
        let mut proposed = experimental(1, "trial", &[0]);
        proposed.evidence_kind = EvidenceKind::Proposed;
        let error = EvidenceCatalog::try_new([], [proposed], [binding(1)], None).unwrap_err();
        assert!(matches!(
            error,
            QueryError::InvalidTransport(TransportFault::BindingMissingResults)
        ));
        assert!(
            EvidenceCatalog::try_new([], [experimental(1, "trial", &[0])], [binding(1)], None)
                .is_ok()
        );
    }
    #[test]
    fn admitted_binding_schema_order_stays_with_its_regime_and_snapshot() {
        use crate::identity_collection_laws::compare_admission_cases;
        let mut cases = Vec::new();
        for reverse in [false, true] {
            for weighted in [false, true] {
                for snapshot in ["snapshot-a", "snapshot-b"] {
                    let mut names = vec!["x", "y"];
                    if reverse {
                        names.reverse();
                    }
                    let key = (reverse, weighted, snapshot);
                    cases.push(((names, weighted, snapshot, false), Ok(key)));
                }
            }
        }
        cases.push(cases[0].clone());
        cases.push((
            (vec!["x", "x"], false, "snapshot-a", false),
            Err(QueryError::InvalidTransport(TransportFault::BindingInvalid)),
        ));
        cases.push((
            (vec!["x", "y"], true, "snapshot-a", true),
            Err(QueryError::InvalidTransport(TransportFault::BindingInvalid)),
        ));
        compare_admission_cases(&cases, |(names, weighted, snapshot, bad_weights)| {
            let binding = RegimeBinding {
                dataset_identity: None,
                regime: RegimeId::from_raw(1),
                snapshot_identity: Arc::from(*snapshot),
                schema_names: names
                    .iter()
                    .map(|name| Arc::<str>::from(*name))
                    .collect::<Vec<_>>()
                    .into(),
                sampling: SamplingDesign::Independent,
                weights: weighted.then(|| SupportedWeights {
                    snapshot_identity: Arc::from(if *bad_weights { "wrong" } else { *snapshot }),
                }),
                dependence: DependenceGroup::IndependentStudies,
            };
            let catalog =
                EvidenceCatalog::try_new([], [experimental(1, "trial", &[0])], [binding], None)?;
            let mut writer = CanonicalWriter::new("catalog_binding_review");
            catalog.encode(&mut writer);
            Ok(writer.finish())
        });
    }
}
