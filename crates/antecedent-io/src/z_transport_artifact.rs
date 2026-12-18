//! Independent point-result artifacts for single-source z transport.
//!
//! Format version 4. A consumer trusts nothing in the artifact: the proof is
//! re-verified, the catalog re-bound, the laws re-validated and re-counted, the
//! program re-checked and the point recomputed, all under the consumer's own
//! limits. The limits an artifact records are provenance; a stored limit larger
//! than the consumer's refuses. Version 1 artifacts carried an optional program
//! and a `Debug`-rendered graph signature and are refused as unsupported. Version 2 artifacts carried no
//! variable-name mapping and are refused too: the digest now binds the names. Version 3
//! artifacts carried no evidence digest, so their laws, request, program and result were bound
//! by no digest, and are refused as well.

use crate::exact_transport_laws::canonical_laws;
use crate::{
    IoError, admg_from_wire, admg_to_wire,
    exact_law_wire::ExactLawWire,
    expr_wire::{
        ExprArenaWire, FunctionalProgramWire, expr_arena_from_wire, expr_arena_to_wire,
        functional_program_from_wire, functional_program_to_wire,
    },
    query_wire::ValueWire,
    transport_catalog_wire::EvidenceCatalogWire,
    wire::AdmgWire,
};
use antecedent_core::{ExecutionContext, IdentityDomain, VariableId};
use antecedent_expr::{
    Assignment, ExactDistribution, ExactEvaluationLimits, ExactTransportData, FunctionalProgram,
    ProgramLimits,
};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{
    BoundZTransportFunctional, ZTransportDerivation, ZTransportDerivationRecord,
    bind_z_transport_catalog,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The artifact format this reader writes and accepts.
pub const Z_TRANSPORT_ARTIFACT_VERSION: u32 = 4;
/// The feature marker of the accepted format.
pub const Z_TRANSPORT_ARTIFACT_FEATURE: &str = "checked_z_transport_point_v4";
/// The one interval status this point format reports.
pub const Z_TRANSPORT_NO_INTERVAL: &str = "no_interval_reported";

pub use antecedent_io_core::transport_errors::ZTransportArtifactError;
pub use antecedent_io_core::transport_query_wire::ZTransportQueryWire;
/// Bounds a consumer imposes on an artifact it replays. Nothing the artifact
/// stores raises them.
pub type ZTransportConsumeLimits = crate::ConsumeLimits;

/// Versioned z-transport point execution, including every premise needed for replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZTransportArtifactWire {
    /// Independent format version.
    pub version: u32,
    /// Required feature marker.
    pub required_features: Vec<String>,
    /// Causal graph.
    pub graph: AdmgWire,
    /// Selection targets.
    pub selections: Vec<u32>,
    /// The theorem query.
    pub query: ZTransportQueryWire,
    /// Target effect request.
    pub request: Vec<(u32, ValueWire)>,
    /// Operation limit the producer evaluated under. Provenance only.
    pub operation_limit: usize,
    /// Depth limit the producer evaluated under. Provenance only.
    pub depth_limit: usize,
    /// Checked proof premises.
    pub proof: ZTransportDerivationRecord,
    /// Expression nodes produced by the checked derivation.
    pub expression: ExprArenaWire,
    /// Owned, structurally checked provider-bound program.
    pub program: FunctionalProgramWire,
    /// Evidence catalog binding factor authority.
    pub catalog: EvidenceCatalogWire,
    /// Joint source and target laws with provider snapshots, in canonical order.
    pub laws: Vec<ExactLawWire>,
    /// Support budget the producer evaluated under. Provenance only.
    pub max_support_rows: usize,
    /// Point result recomputed by independent consumers.
    pub result: ZTransportPointWire,
    /// This format never reports an interval.
    pub interval_status: String,
    /// Variable name of every graph coordinate, or empty. Bound by the premises digest.
    pub variable_names: Vec<String>,
    /// Semantic digest of the canonical premises: sorted graph, selections,
    /// query, proof record, expression and variable names. Stable across re-encodings of the
    /// same premises, unlike a digest of the artifact bytes.
    pub premises_digest: String,
    /// Digest of the whole stored artifact but this field: the request, catalog, program,
    /// laws (probabilities included), limits and reported point that the premises digest
    /// leaves out.
    pub evidence_digest: String,
}

/// Complete point distribution in canonical atom order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ZTransportPointWire {
    /// Outcome coordinates.
    pub outcomes: Vec<u32>,
    /// Complete outcome assignments.
    pub atoms: Vec<Vec<ValueWire>>,
    /// Point probabilities.
    pub probabilities: Vec<f64>,
}

impl ZTransportPointWire {
    fn from_distribution(distribution: &ExactDistribution) -> Self {
        Self {
            outcomes: distribution.outcomes.iter().map(|v| v.raw()).collect(),
            atoms: distribution
                .atoms
                .iter()
                .map(|atom| atom.iter().map(ValueWire::from_value).collect())
                .collect(),
            probabilities: distribution.probabilities.to_vec(),
        }
    }

    /// Whether a recomputed point replays this stored point.
    ///
    /// Equality policy: the replay runs the same deterministic exact evaluator
    /// on the same laws, so probabilities are compared bit for bit; a stored or
    /// recomputed probability that is not finite fails closed, and NaN never
    /// equals itself.
    fn replays(&self, recomputed: &Self) -> bool {
        self.outcomes == recomputed.outcomes
            && self.atoms == recomputed.atoms
            && self.probabilities.len() == recomputed.probabilities.len()
            && self.probabilities.iter().zip(&recomputed.probabilities).all(|(stored, fresh)| {
                stored.is_finite() && fresh.is_finite() && stored.to_bits() == fresh.to_bits()
            })
    }
}

/// Everything a replay reconstructed and recomputed.
pub struct ConsumedZTransport {
    /// The declared selection diagram.
    pub diagram: SelectionDiagram,
    /// The re-verified, re-bound functional.
    pub functional: BoundZTransportFunctional,
    /// The re-validated laws.
    pub data: ExactTransportData,
    /// The target request.
    pub request: Assignment,
    /// The limits the replay evaluated under (the consumer's).
    pub limits: ExactEvaluationLimits,
    /// The recomputed point.
    pub distribution: ExactDistribution,
    /// The decoded artifact.
    pub wire: ZTransportArtifactWire,
}

/// Semantic digest of the premises an artifact replays.
fn premises_digest(
    graph: &AdmgWire,
    selections: &[u32],
    query: &ZTransportQueryWire,
    proof: &ZTransportDerivationRecord,
    expression: &ExprArenaWire,
    variable_names: &[String],
) -> Result<String, IoError> {
    let mut graph = graph.clone();
    graph.directed =
        antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.directed));
    graph.bidirected =
        antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.bidirected));
    let selections = antecedent_core::canonical_order::multiset(selections.to_vec());
    crate::digest_hex(
        IdentityDomain::TransportCertificate,
        &("z_transport_point_v3", graph, selections, query, proof, expression, variable_names),
    )
}

impl ZTransportArtifactWire {
    /// Validate and construct an artifact from checked premises and a point result.
    ///
    /// # Errors
    /// The premises do not encode, or the program does not match the functional.
    #[allow(
        clippy::too_many_arguments,
        reason = "one artifact: premises, data, point, the names that bind it, and the context"
    )]
    pub fn checked(
        diagram: &SelectionDiagram,
        functional: &BoundZTransportFunctional,
        data: &ExactTransportData,
        request: &Assignment,
        limits: ExactEvaluationLimits,
        result: &ExactDistribution,
        program: &FunctionalProgram,
        variable_names: &[String],
    ) -> Result<Self, IoError> {
        let graph = admg_to_wire(diagram.causal_graph())?;
        let selections = diagram.selection_targets().iter().map(|v| v.raw()).collect::<Vec<_>>();
        let query = ZTransportQueryWire::from_query(functional.derivation().query());
        let proof = functional.derivation().to_record();
        let expression = expr_arena_to_wire(functional.derivation().arena())?;
        let premises_digest =
            premises_digest(&graph, &selections, &query, &proof, &expression, variable_names)?;
        let mut wire = Self {
            version: Z_TRANSPORT_ARTIFACT_VERSION,
            required_features: vec![Z_TRANSPORT_ARTIFACT_FEATURE.into()],
            graph,
            selections,
            query,
            request: request
                .entries()
                .iter()
                .map(|(v, x)| (v.raw(), ValueWire::from_value(x)))
                .collect(),
            operation_limit: limits.operations,
            depth_limit: limits.depth,
            proof,
            expression,
            program: functional_program_to_wire(program)?,
            catalog: EvidenceCatalogWire::from_catalog(functional.catalog()),
            laws: canonical_laws(data)?,
            max_support_rows: data.max_support_rows(),
            result: ZTransportPointWire::from_distribution(result),
            interval_status: Z_TRANSPORT_NO_INTERVAL.into(),
            variable_names: variable_names.to_vec(),
            premises_digest,
            evidence_digest: String::new(),
        };
        wire.evidence_digest = wire.expected_evidence_digest()?;
        wire.validate_shape()?;
        validate_functional_program(program, functional)?;
        Ok(wire)
    }

    /// The evidence digest the stored artifact should carry.
    ///
    /// # Errors
    /// The artifact does not encode.
    pub fn expected_evidence_digest(&self) -> Result<String, IoError> {
        crate::evidence_digest::evidence_digest("z_transport_evidence_v4", self, |wire| {
            wire.evidence_digest = String::new();
        })
    }

    fn validate_shape(&self) -> Result<(), ZTransportArtifactError> {
        if self.required_features != [Z_TRANSPORT_ARTIFACT_FEATURE] {
            return Err(ZTransportArtifactError::UnsupportedSemantics("required features"));
        }
        if self.interval_status != Z_TRANSPORT_NO_INTERVAL {
            return Err(ZTransportArtifactError::UnsupportedSemantics("interval status"));
        }
        if self.result.atoms.len() != self.result.probabilities.len()
            || self.result.outcomes != self.query.outcomes
        {
            return Err(ZTransportArtifactError::UnsupportedSemantics("point result shape"));
        }
        if !self.variable_names.is_empty()
            && (u32::try_from(self.variable_names.len()).ok() != Some(self.graph.node_count)
                || self.variable_names.iter().any(|name| name.trim().is_empty())
                || self.variable_names.iter().collect::<std::collections::BTreeSet<_>>().len()
                    != self.variable_names.len())
        {
            return Err(ZTransportArtifactError::UnsupportedSemantics("variable names"));
        }
        Ok(())
    }

    /// Check a caller's variable names against the verified name mapping.
    ///
    /// # Errors
    /// [`ZTransportArtifactError::NamesMismatch`] unless `names` equals the stored
    /// mapping (an artifact without a mapping accepts none but the empty one).
    pub fn check_variable_names(&self, names: &[String]) -> Result<(), ZTransportArtifactError> {
        if self.variable_names.as_slice() == names {
            Ok(())
        } else {
            Err(ZTransportArtifactError::NamesMismatch)
        }
    }

    /// Encode the versioned artifact as CBOR.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self).and_then(|bytes| {
            antecedent_io_core::compiled_study::export_family_artifact(
                FAMILY_KIND,
                &[&self.premises_digest, &self.evidence_digest],
                &bytes,
            )
        })
    }

    /// Decode an artifact, refusing any version other than the accepted one
    /// before the payload is interpreted.
    ///
    /// # Errors
    /// [`IoError::UnsupportedVersion`] for another format version; a decoding
    /// failure otherwise.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        let family = antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::decode_with_version(bytes, |version| {
            if version == Z_TRANSPORT_ARTIFACT_VERSION {
                Ok(())
            } else {
                Err(IoError::UnsupportedVersion { version })
            }
        })?;
        wire.validate_shape()?;
        Ok(wire)
    }

    /// [`Self::decode`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn decode_expecting(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, Self::decode)
    }

    /// Rebuild checked proof and provider objects under the consumer's limits
    /// without executing the point formula.
    ///
    /// # Errors
    /// An unsupported version, a stored limit above the consumer's, a proof,
    /// binding, law or program that does not check, or a premises digest that
    /// does not match.
    pub fn reconstruct(
        bytes: &[u8],
        limits: ZTransportConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<
        (
            SelectionDiagram,
            BoundZTransportFunctional,
            ExactTransportData,
            Assignment,
            ExactEvaluationLimits,
            Self,
        ),
        IoError,
    > {
        let wire = Self::decode(bytes)?;
        wire.check_limits(&limits, ctx)?;
        crate::require_digest(
            &wire.premises_digest,
            premises_digest(
                &wire.graph,
                &wire.selections,
                &wire.query,
                &wire.proof,
                &wire.expression,
                &wire.variable_names,
            ),
            std::convert::identity,
            || ZTransportArtifactError::PremisesMismatch.into(),
        )?;
        let graph = admg_from_wire(&wire.graph)?;
        let diagram = SelectionDiagram::try_new(
            graph,
            Arc::<[VariableId]>::from(
                wire.selections.iter().copied().map(VariableId::from_raw).collect::<Vec<_>>(),
            ),
        )
        .map_err(|e| IoError::Convert(e.to_string()))?;
        let query = wire.query.to_query();
        let arena = expr_arena_from_wire(&wire.expression)?;
        let proof = ZTransportDerivation::from_record_checked(
            &diagram,
            &query,
            &wire.proof,
            arena,
            limits.identification(),
            ctx,
        )
        .map_err(ZTransportArtifactError::ProofMismatch)?;
        let catalog = wire.catalog.to_catalog()?;
        let functional = bind_z_transport_catalog(&diagram, &query, &proof, &catalog)
            .map_err(ZTransportArtifactError::CatalogBinding)?;
        let program = functional_program_from_wire(&wire.program, ProgramLimits::default())?;
        if program.mapping().source != proof.root()
            || program.mapping().executable != functional.root()
            || program.arena().len() != functional.arena().len()
        {
            return Err(ZTransportArtifactError::ProgramMismatch(
                "program roots do not match the checked proof and binding",
            )
            .into());
        }
        validate_functional_program(&program, &functional)?;
        program
            .compile()
            .map_err(|error| IoError::from(antecedent_estimate::refuse_eval(&error)))?;
        let laws = wire
            .laws
            .iter()
            .map(ExactLawWire::to_law)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| ZTransportArtifactError::LawInvalid(error.to_string()))?;
        let data = ExactTransportData::try_new(laws, limits.support_rows(ctx))
            .map_err(|error| ZTransportArtifactError::LawInvalid(error.to_string()))?;
        let request = Assignment::from_pairs(
            wire.request.iter().map(|(v, x)| (VariableId::from_raw(*v), x.to_value())),
        );
        Ok((diagram, functional, data, request, limits.evaluation, wire))
    }

    /// [`Self::reconstruct`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::reconstruct`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn reconstruct_expecting(
        bytes: &[u8],
        limits: ZTransportConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<
        (
            SelectionDiagram,
            BoundZTransportFunctional,
            ExactTransportData,
            Assignment,
            ExactEvaluationLimits,
            Self,
        ),
        IoError,
    > {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::reconstruct(bytes, limits, ctx)
        })
    }

    fn check_limits(
        &self,
        limits: &ZTransportConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(), ZTransportArtifactError> {
        if let Some(what) = limits.budget(
            ctx,
            self.operation_limit,
            self.depth_limit,
            self.max_support_rows,
            self.laws.len(),
        ) {
            return Err(ZTransportArtifactError::LimitsExceeded(what));
        }
        if let Some(what) = limits.law_cells(ctx, &self.laws, true) {
            return Err(ZTransportArtifactError::LimitsExceeded(what));
        }
        Ok(())
    }

    /// Decode, recheck the proof and evidence bindings under the consumer's
    /// limits, then recompute the point result. No external provider is accessed.
    ///
    /// # Errors
    /// Any reconstruction failure, an evaluation refusal, or a point that does
    /// not replay.
    pub fn consume_with_limits(
        bytes: &[u8],
        limits: ZTransportConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedZTransport, IoError> {
        let (diagram, functional, data, request, evaluation, wire) =
            Self::reconstruct(bytes, limits, ctx)?;
        let plan = antecedent_estimate::prepare_exact_z_transport(
            &functional,
            data.clone(),
            request.clone(),
            evaluation,
            ctx,
        )
        .map_err(|error| antecedent_estimate::refuse_eval(&error))?;
        let distribution =
            plan.evaluate(ctx).map_err(|error| antecedent_estimate::refuse_eval(&error))?;
        if !wire.result.replays(&ZTransportPointWire::from_distribution(&distribution)) {
            return Err(ZTransportArtifactError::PointMismatch.into());
        }
        crate::require_digest(
            &wire.evidence_digest,
            wire.expected_evidence_digest(),
            std::convert::identity,
            || ZTransportArtifactError::EvidenceMismatch.into(),
        )?;
        Ok(ConsumedZTransport {
            diagram,
            functional,
            data,
            request,
            limits: evaluation,
            distribution,
            wire,
        })
    }

    /// [`Self::consume_with_limits`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_with_limits`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_with_limits_expecting(
        bytes: &[u8],
        limits: ZTransportConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<ConsumedZTransport, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_with_limits(bytes, limits, ctx)
        })
    }

    /// [`Self::consume_with_limits`] under the default consumer limits.
    ///
    /// # Errors
    /// As [`Self::consume_with_limits`].
    pub fn consume(
        bytes: &[u8],
        ctx: &ExecutionContext,
    ) -> Result<(SelectionDiagram, ExactDistribution), IoError> {
        let consumed = Self::consume_with_limits(bytes, ZTransportConsumeLimits::default(), ctx)?;
        Ok((consumed.diagram, consumed.distribution))
    }

    /// [`Self::consume`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(SelectionDiagram, ExactDistribution), IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume(bytes, ctx)
        })
    }
}

/// The schema name of a z-transport program variable: one name per graph
/// coordinate, shared by every environment that declares it.
#[must_use]
pub fn program_variable_name(variable: VariableId) -> String {
    format!("v{}", variable.raw())
}

fn validate_functional_program(
    program: &FunctionalProgram,
    functional: &BoundZTransportFunctional,
) -> Result<(), IoError> {
    if program.mapping().source != functional.derivation().root()
        || program.mapping().executable != functional.root()
    {
        return Err(ZTransportArtifactError::ProgramMismatch(
            "program roots do not match the checked formula",
        )
        .into());
    }
    if program.arena() != functional.arena() {
        return Err(ZTransportArtifactError::ProgramMismatch(
            "program arena does not match the bound formula",
        )
        .into());
    }
    let expected = functional
        .catalog()
        .environments
        .iter()
        .flat_map(|environment| environment.variables.iter())
        .map(|coordinate| (coordinate.variable.raw(), program_variable_name(coordinate.variable)))
        .collect::<std::collections::BTreeMap<_, _>>();
    let supplied = program
        .schema()
        .variables()
        .map(|(id, variable)| (id.raw(), variable.name.to_string()))
        .collect::<std::collections::BTreeMap<_, _>>();
    if supplied != expected {
        return Err(ZTransportArtifactError::ProgramMismatch(
            "program schema does not match the evidence catalog",
        )
        .into());
    }
    Ok(())
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "z_transport";

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn z_transport_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            ZTransportArtifactWire::consume(support::bytes(), &ctx),
            ZTransportArtifactWire::consume_expecting(
                support::bytes(),
                &ctx,
                &support::matching_container(),
            ),
            ZTransportArtifactWire::consume_expecting(support::bytes(), &ctx, &support::other()),
        );
        support::assert_binds(
            ZTransportArtifactWire::consume_with_limits(
                support::bytes(),
                ZTransportConsumeLimits::default(),
                &ctx,
            ),
            ZTransportArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                ZTransportConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            ZTransportArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                ZTransportConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            ZTransportArtifactWire::decode(support::bytes()),
            ZTransportArtifactWire::decode_expecting(
                support::bytes(),
                &support::matching_container(),
            ),
            ZTransportArtifactWire::decode_expecting(support::bytes(), &support::other()),
        );
        support::assert_binds(
            ZTransportArtifactWire::reconstruct(
                support::bytes(),
                ZTransportConsumeLimits::default(),
                &ctx,
            ),
            ZTransportArtifactWire::reconstruct_expecting(
                support::bytes(),
                ZTransportConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            ZTransportArtifactWire::reconstruct_expecting(
                support::bytes(),
                ZTransportConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
    }
}
