//! One law, two carriages: the declared law and the distribution artifact.
//!
//! A declared law is the computational carriage (an exact form or retained draws, with its
//! declaration); the distribution artifact is the wire carriage (draws only, with per-column
//! quantities, weights, alignment and the identity of the law they came from).
//!
//! | Conversion | Rule |
//! |------------|------|
//! | [`artifact_of_law`] on a draws law | lossless: values, weights, alignment class and quantities |
//! | [`artifact_of_law`] on an exact form | draws of the law, sampled in bounded slices from one stream; the artifact records the source law's identity, the stream and the count |
//! | [`artifact_of_law`] on a moments law | refused: moments declare no sample (supply: assume a distributional basis) |
//! | [`OfferedLaw::into_declared`] on a set or a state-indexed family | the set collapses when its members agree, otherwise refused with its supply |
//! | [`law_of_artifact`] | always a draws law; evidence is the artifact's, and an artifact stored without the evidence section is undeclared |
//!
//! The artifact states no operations of its own: what the source form declared is declared by
//! the source law, whose identity the artifact carries as its snapshot identity, and a consumer
//! that needs a CDF takes the law, not the artifact.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{DistributionMeaning, ScientificQuantity};
use antecedent_core::{CanonicalWriter, CausalRng, ExecutionContext, SemanticDigest};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
#[cfg(test)]
use antecedent_stats::result_law::LawEvidence;
use antecedent_stats::result_law::{
    AlignmentKey, Coordinates, DeclarationError, DeclaredLaw, DrawsLaw, LawDeclaration, LawParts,
    LawSet, ObligationRef, Operation, OperationOrigin, OperationSet, ProviderSource, Reading,
    ReadingKind, ResultLaw, ResultLawError, StateIndexedLaw, Supply, Unmet, draws_identity,
};
use thiserror::Error;

use crate::law_vocabulary::{
    CoordinateRefusal, NoArtifactMeaning, coordinate_of, facets_of, meaning_of, named_by,
    text_digest,
};

const STREAM_TAG: &str = "antecedent.law_carriage.stream.v1";
const OBLIGATIONS_TAG: &str = "antecedent.law_carriage.obligations.v1";
const ALIGNMENT_TAG: &str = "antecedent.law_carriage.alignment.v1";
const ARTIFACT_TAG: &str = "antecedent.law_carriage.artifact.v1";

/// The bytes a slice of draws may take when the context sets no tighter limit.
const SLICE_BYTES_CEILING: u64 = 1 << 20;

/// How many draws of an exact law an artifact holds, and the seed of the one stream they come
/// from. A stored draw set is carried whole and ignores both.
///
/// An execution request for materializing an exact law: the stream and the count. A request is
/// not a law, and it is not a second form beside the law it asks to draw.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DrawPlan {
    /// The number of draws.
    pub draws: usize,
    /// The seed of the stream the draws are read from, in order.
    pub seed: u64,
}

/// Why a law could not be carried as an artifact or an artifact as a law.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum CarriageRefusal {
    /// The law does not declare an operation the conversion needs; the supply is the one the
    /// law's own check names.
    #[error("{0}")]
    Unmet(Unmet),
    /// The number of quantities given is not the number of columns of the law.
    #[error("{names} quantities were named for a law of {columns} columns; name every column")]
    NameCount {
        /// The quantities given.
        names: usize,
        /// The columns of the law.
        columns: usize,
    },
    /// A quantity does not denote the coordinate its column declares.
    #[error("column {column}: {reason}")]
    Coordinate {
        /// The column.
        column: usize,
        /// Why the quantity and the coordinate disagree.
        reason: CoordinateRefusal,
    },
    /// No distribution meaning names the law's subject, basis and reading.
    #[error("{0}")]
    Meaning(#[from] NoArtifactMeaning),
    /// A set of laws is not a law.
    #[error(
        "a set of {members} laws whose members differ is not a law; select one member or \
         declare a prior over the members (supply: {supply})"
    )]
    SetIsNotALaw {
        /// The number of members.
        members: usize,
        /// How the premise can be supplied.
        supply: Supply,
    },
    /// A family indexed by an initial state is not a law until a state law is supplied.
    #[error(
        "a family of laws indexed by an initial state is not a law; supply a law of the state \
         (supply: {supply})"
    )]
    StateLawRequired {
        /// How the premise can be supplied.
        supply: Supply,
    },
    /// An exact law needs a draw count to be carried as draws.
    #[error("an exact law is carried as draws: ask for at least one draw")]
    NoDraws,
    /// The execution context refused the work before it was entered.
    #[error("not admitted: {0}")]
    Admission(String),
    /// A column of the artifact is masked as unsupported, which a declared law cannot state.
    #[error("column {column} of the artifact is masked unsupported; a declared law has no mask")]
    MaskedColumn {
        /// The masked column.
        column: usize,
    },
    /// The artifact or its quantities could not be built or read.
    #[error("artifact: {0}")]
    Artifact(String),
    /// A declaration was refused.
    #[error("declaration: {0}")]
    Declaration(#[from] DeclarationError),
    /// A law operation was refused.
    #[error("law: {0}")]
    Law(#[from] ResultLawError),
}

/// Source-law lineage of a draw set, beside the distribution artifact that holds the draws.
///
/// The artifact's provenance and shape already carry the source-law identity, the draw-set
/// identity, the stream and the count. This record names the operations the source declared.
/// Those operations stay lineage: a stored sample offers its own empirical operations, and
/// naming the source operations as the artifact's would give the sample the source CDF.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceLawRecord {
    /// The identity of the source law (carried by the artifact as its snapshot identity).
    pub law_identity: SemanticDigest,
    /// The identity of this draw set: the law identity, the stream and the count.
    pub draws_identity: SemanticDigest,
    /// The stream the draws were read from: a digest of the seed, or the content of a stored
    /// draw set.
    pub stream: SemanticDigest,
    /// The number of draws.
    pub count: usize,
    /// The operations the source law declared. The artifact declares none of its own.
    pub operations: OperationSet,
}

/// A distribution artifact plus the source-law lineage the artifact does not declare.
///
/// The artifact is the draw carriage, and it carries the law's evidence. The source record is
/// the lineage of the law the draws came from. The operation set stays on that record so the
/// sample is not granted the source law's exact operations.
#[derive(Clone, Debug)]
pub struct LawArtifact {
    /// The distribution artifact.
    pub artifact: DistributionArtifact,
    /// The source law, stream and count.
    pub source: SourceLawRecord,
}

/// A producer offer: one declared law, a set of declared laws, or a family indexed by an
/// initial state.
///
/// This sum is not a distribution artifact. An artifact holds draws of one law. A set whose
/// members differ is not a law, and a state-indexed family is not a law until a state law is
/// supplied. The sum stays whole until an operation requires one case: an agreeing set
/// collapses to that case, and the other two refuse with the supply that would make them one.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum OfferedLaw {
    /// A declared law.
    Law(DeclaredLaw),
    /// An indexed family of declared laws.
    Set(LawSet),
    /// A family of laws indexed by an initial state.
    StateFamily(StateIndexedLaw),
}

impl OfferedLaw {
    /// The one declared law this offer is.
    ///
    /// A set whose members agree collapses to one law (derived, carrying the obligation that
    /// the class contains the true member).
    ///
    /// # Errors
    /// [`CarriageRefusal::SetIsNotALaw`] for a set whose members differ and
    /// [`CarriageRefusal::StateLawRequired`] for a state-indexed family; both supply an
    /// assumption.
    pub fn into_declared(self) -> Result<DeclaredLaw, CarriageRefusal> {
        match self {
            Self::Law(law) => Ok(law),
            Self::Set(set) => match set.collapse()? {
                Some(law) => Ok(law),
                None => Err(CarriageRefusal::SetIsNotALaw {
                    members: set.members().len(),
                    supply: Supply::Assume,
                }),
            },
            Self::StateFamily(_) => {
                Err(CarriageRefusal::StateLawRequired { supply: Supply::Assume })
            }
        }
    }
}

/// The rows of one slice of draws: as many as a quarter of the context's memory limit holds
/// (at most a mebibyte), at least one.
pub(crate) fn slice_rows(ctx: &ExecutionContext, width: usize, total: usize) -> usize {
    let row = (width as u64).saturating_mul(8).max(8);
    let mut bytes = SLICE_BYTES_CEILING;
    if let Some(limit) = ctx.memory_limit_bytes() {
        bytes = bytes.min(limit / 4);
    }
    usize::try_from(bytes / row).unwrap_or(usize::MAX).clamp(1, total.max(1))
}

fn stream_identity(seed: u64) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(STREAM_TAG);
    writer.word(seed);
    SemanticDigest::from_bytes(writer.finish())
}

/// The identity of a set of obligations as the artifact's causal-contract identity.
pub(crate) fn obligations_id(obligations: &[ObligationRef]) -> String {
    if obligations.is_empty() {
        return "none_declared".to_owned();
    }
    let mut writer = CanonicalWriter::new(OBLIGATIONS_TAG);
    // The obligations are the whole stream, each framed by its own lengths.
    for obligation in
        antecedent_core::canonical_order::ordered(obligations.iter().collect::<Vec<_>>())
    {
        writer.bytes(obligation.digest().as_bytes()).text(obligation.kind());
    }
    SemanticDigest::from_bytes(writer.finish()).to_hex()
}

fn sample_in_slices(
    law: &DeclaredLaw,
    count: usize,
    seed: u64,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, CarriageRefusal> {
    let columns = law.law().dimension();
    let cells = count.checked_mul(columns).ok_or_else(|| {
        CarriageRefusal::Admission("the draw table is too large to represent".into())
    })?;
    let bytes = u64::try_from(cells).unwrap_or(u64::MAX).saturating_mul(8);
    let _lease = ctx
        .acquire_admission(0, bytes)
        .map_err(|error| CarriageRefusal::Admission(error.to_string()))?;
    let mut values = Vec::with_capacity(cells);
    let mut rng = CausalRng::from_seed(seed);
    let slice = slice_rows(ctx, columns, count);
    let mut done = 0;
    while done < count {
        let rows = slice.min(count - done);
        let drawn = law.law().sample(rows, &mut rng, ctx)?;
        values.extend_from_slice(drawn.values());
        done += rows;
    }
    Ok(values)
}

/// Carry a declared law as a distribution artifact, naming each column by the quantity of
/// `names`.
///
/// A stored draw set keeps its values, weights and quantities, and its alignment class (an
/// unaligned multi-column set is carried as independent marginals). An exact form is sampled
/// in bounded slices from one stream seeded by `plan.seed`, `plan.draws` draws in all, and
/// the artifact is of the same law: its snapshot identity is the source law's identity and the
/// record says which stream and count it was drawn with. The calibration label is
/// `not_measured`: the draws are a Monte Carlo sample of the law.
///
/// # Errors
/// [`CarriageRefusal::Unmet`] for a law that does not declare a sample (moments: assume a
/// distributional basis); [`CarriageRefusal::NameCount`] and [`CarriageRefusal::Coordinate`]
/// when a column has no quantity or its quantity denotes another coordinate;
/// [`CarriageRefusal::Meaning`] for a subject, basis and reading no meaning names;
/// [`CarriageRefusal::NoDraws`], [`CarriageRefusal::Admission`] and the law's own refusals for
/// the sampling.
pub fn artifact_of_law(
    law: &DeclaredLaw,
    names: &[ScientificQuantity],
    plan: DrawPlan,
    ctx: &ExecutionContext,
) -> Result<LawArtifact, CarriageRefusal> {
    law.requires(Operation::Sample).map_err(CarriageRefusal::Unmet)?;
    let declaration = law.declaration();
    let columns = law.law().dimension();
    if names.len() != columns {
        return Err(CarriageRefusal::NameCount { names: names.len(), columns });
    }
    for (column, name) in names.iter().enumerate() {
        let Some(declared) = declaration.coordinates().column(column) else {
            return Err(CarriageRefusal::NameCount { names: names.len(), columns });
        };
        named_by(declared, name)
            .map_err(|reason| CarriageRefusal::Coordinate { column, reason })?;
    }
    let meaning =
        meaning_of(declaration.subject(), declaration.basis(), declaration.reading().kind())?;
    let stored = law.law().as_draws();
    let (values, weights, key, count, stream) = if let Some(draws) = stored {
        (
            draws.values().to_vec(),
            draws.weights().map(<[f64]>::to_vec),
            *draws.alignment(),
            draws.len(),
            law.content_digest(),
        )
    } else {
        if plan.draws == 0 {
            return Err(CarriageRefusal::NoDraws);
        }
        (
            sample_in_slices(law, plan.draws, plan.seed, ctx)?,
            None,
            AlignmentKey::Unaligned,
            plan.draws,
            stream_identity(plan.seed),
        )
    };
    let unpaired = stored.is_some() && columns > 1 && matches!(key, AlignmentKey::Unaligned);
    let alignment =
        if unpaired { DrawAlignment::IndependentMarginals } else { DrawAlignment::Joint };
    let law_identity = law.identity();
    let draws_id = draws_identity(&law_identity, &stream, count);
    let provenance = DistributionProvenance {
        source_id: draws_id.to_hex(),
        provider_id: declaration.provider().to_hex(),
        rng_id: if stored.is_some() {
            "stored_draws".to_owned()
        } else {
            format!("splitmix64:{}", stream.to_hex())
        },
        snapshot_id: law_identity.to_hex(),
        causal_contract_id: obligations_id(declaration.obligations()),
    };
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::from(meaning),
        names,
        alignment,
        provenance,
    )
    .map_err(|error| CarriageRefusal::Artifact(error.to_string()))?;
    let metadata = DistributionMetadata {
        version: 1,
        identity,
        axes: ["draw".into(), "quantity".into()],
        shape: [count, columns],
        weights,
        supported: None,
        calibration: DistributionCalibration::NotMeasured,
        trust: DistributionTrust::Unverified,
        legacy_posterior: None,
        legacy_bindings: None,
    };
    let artifact = DistributionArtifact::new(metadata, values)
        .map_err(|error| CarriageRefusal::Artifact(error.to_string()))?
        .with_evidence(declaration.evidence().clone());
    Ok(LawArtifact {
        artifact,
        source: SourceLawRecord {
            law_identity,
            draws_identity: draws_id,
            stream,
            count,
            operations: law.operations(),
        },
    })
}

/// The declared law of a distribution artifact: always a retained-draws law.
///
/// Each quantity becomes the column coordinate it denotes; the meaning gives the subject, basis
/// and reading (a meaning that does not state its reading is read observationally, the
/// weakest claim); a joint artifact's alignment key is declared from its alignment identity and
/// independent marginals are unaligned; weights are kept. Evidence is the artifact's: a section
/// that is absent, including every artifact stored before evidence was carried, is undeclared,
/// and a declared set (empty or not) is kept. The provider and declaration digests are those of
/// the artifact's own provenance strings.
///
/// # Errors
/// [`CarriageRefusal::MaskedColumn`] when a column is masked unsupported (a declared law has no
/// mask, and the column is not silently read as supported); [`CarriageRefusal::Coordinate`] for
/// a quantity whose role has no column counterpart; [`CarriageRefusal::Declaration`] when the
/// meaning's reading contradicts the quantities' regimes (an interventional meaning over an
/// observed regime).
pub fn law_of_artifact(artifact: &DistributionArtifact) -> Result<DeclaredLaw, CarriageRefusal> {
    let metadata = artifact.metadata();
    if let Some(mask) = metadata.supported.as_deref()
        && let Some(column) = mask.iter().position(|supported| !supported)
    {
        return Err(CarriageRefusal::MaskedColumn { column });
    }
    let mut columns = Vec::with_capacity(artifact.quantities().len());
    for (column, wire) in artifact.quantities().iter().enumerate() {
        let quantity = ScientificQuantity::try_from(wire.clone())
            .map_err(|reason| CarriageRefusal::Artifact(reason.to_owned()))?;
        columns.push(
            coordinate_of(&quantity)
                .map_err(|reason| CarriageRefusal::Coordinate { column, reason })?,
        );
    }
    let width = columns.len();
    let coordinates = Coordinates::per_column(columns)?;
    let meaning = DistributionMeaning::from(artifact.semantic());
    let facets = facets_of(meaning);
    let reading = match facets.reading {
        ReadingKind::Interventional => Reading::Interventional,
        _ => Reading::Observational,
    };
    let identity = &metadata.identity;
    let alignment = match identity.alignment {
        DrawAlignment::Joint => {
            let id = artifact
                .alignment_identity()
                .map_err(|error| CarriageRefusal::Artifact(error.to_string()))?;
            AlignmentKey::DeclaredBlock(text_digest(ALIGNMENT_TAG, &id))
        }
        DrawAlignment::IndependentMarginals => AlignmentKey::Unaligned,
    };
    let draws =
        DrawsLaw::new(artifact.draws().to_vec(), width, metadata.weights.clone(), alignment)?;
    let mut writer = CanonicalWriter::new(ARTIFACT_TAG);
    writer
        .text(&identity.source_id)
        .text(&identity.provider_id)
        .text(&identity.rng_id)
        .text(&identity.snapshot_id)
        .text(&identity.causal_contract_id);
    let declaration = LawDeclaration::new(LawParts {
        declaration: SemanticDigest::from_bytes(writer.finish()),
        coordinates,
        provider: text_digest(ARTIFACT_TAG, &identity.provider_id),
        source: ProviderSource::Executed {
            declaration: text_digest(ARTIFACT_TAG, &identity.source_id),
            receipt: text_digest(ARTIFACT_TAG, &identity.snapshot_id),
        },
        reading,
        subject: facets.subject,
        basis: facets.basis,
        evidence: artifact.evidence().clone(),
    })?;
    Ok(DeclaredLaw::new(ResultLaw::Draws(draws), declaration, OperationOrigin::Form)?)
}

#[cfg(test)]
mod tests {
    use antecedent_contract::{QuantityCondition, QuantityRole};
    use antecedent_stats::result_law::{
        Basis, GaussianLaw, MomentsLaw, NormalityBasis, Subject, jointly_usable,
    };

    use super::*;
    use crate::law_vocabulary::declare_law;

    fn quantity(variable: &str, regime: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: QuantityRole::Outcome,
            units: "mmHg".into(),
            population_id: "target".into(),
            regime_id: regime.into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: vec![QuantityCondition {
                variable_id: "schema:z".into(),
                value_id: "high".into(),
            }],
            transform_id: "identity".into(),
        }
    }

    fn gaussian(mean: Vec<f64>, covariance: &[f64]) -> ResultLaw {
        ResultLaw::Gaussian(
            GaussianLaw::new(mean, covariance, NormalityBasis::DeclaredModelLaw).unwrap(),
        )
    }

    fn predictive(law: ResultLaw, names: &[ScientificQuantity], reading: Reading) -> DeclaredLaw {
        declare_law(
            law,
            names,
            reading,
            Subject::Outcome,
            Basis::Predictive,
            LawEvidence::undeclared(),
        )
        .unwrap()
    }

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(11)
    }

    fn stored(
        values: Vec<f64>,
        width: usize,
        weights: Option<Vec<f64>>,
        key: AlignmentKey,
    ) -> ResultLaw {
        ResultLaw::Draws(DrawsLaw::new(values, width, weights, key).unwrap())
    }

    #[test]
    fn a_draws_law_round_trips_through_the_artifact_keeping_what_a_declaration_states() {
        let names = [quantity("schema:y0", "do(a=0)"), quantity("schema:y1", "do(a=1)")];
        // Three draws of two columns; weights 1, 2, 1.
        let values = vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        let key = AlignmentKey::RowKeys(text_digest("test", "rows"));
        let law = predictive(
            stored(values.clone(), 2, Some(vec![1.0, 2.0, 1.0]), key),
            &names,
            Reading::Interventional,
        );
        let carried =
            artifact_of_law(&law, &names, DrawPlan { draws: 0, seed: 0 }, &ctx()).unwrap();
        let artifact = &carried.artifact;
        assert_eq!(artifact.shape(), [3, 2]);
        assert_eq!(artifact.draws(), values.as_slice());
        assert_eq!(artifact.metadata().weights, Some(vec![1.0, 2.0, 1.0]));
        assert_eq!(artifact.metadata().identity.alignment, DrawAlignment::Joint);
        assert_eq!(artifact.semantic(), DistributionMeaningWire::InterventionalPredictive);
        // The artifact names the source law and the stream and count it was drawn with.
        assert_eq!(carried.source.law_identity, law.identity());
        assert_eq!(carried.source.count, 3);
        assert_eq!(
            carried.source.draws_identity,
            draws_identity(&law.identity(), &carried.source.stream, 3)
        );
        assert_eq!(artifact.metadata().identity.snapshot_id, law.identity().to_hex());
        assert_eq!(carried.source.operations, law.operations());

        let back = law_of_artifact(artifact).unwrap();
        let (a, b) = (law.declaration(), back.declaration());
        assert_eq!(a.coordinates(), b.coordinates());
        assert_eq!(a.subject(), b.subject());
        assert_eq!(a.basis(), b.basis());
        assert_eq!(a.reading(), b.reading());
        let draws = back.law().as_draws().unwrap();
        assert_eq!(draws.values(), values.as_slice());
        assert_eq!(draws.weights(), Some([1.0, 2.0, 1.0].as_slice()));
        // The rows stay a joint law; this law declared no evidence, so the artifact reads undeclared.
        assert!(!matches!(draws.alignment(), AlignmentKey::Unaligned));
        assert!(jointly_usable(
            draws.alignment(),
            law_of_artifact(artifact).unwrap().law().as_draws().unwrap().alignment()
        ));
        assert!(!b.evidence().is_declared());
    }

    #[test]
    fn declared_evidence_survives_the_artifact_and_an_empty_set_is_not_undeclared() {
        let names = [quantity("schema:y", "observational")];
        let evidence = LawEvidence::declared(vec![SemanticDigest::from_bytes([7; 32])]);
        let law = declare_law(
            stored(vec![1.0, 2.0, 3.0], 1, None, AlignmentKey::Unaligned),
            &names,
            Reading::Observational,
            Subject::Outcome,
            Basis::Predictive,
            evidence.clone(),
        )
        .unwrap();
        let carried =
            artifact_of_law(&law, &names, DrawPlan { draws: 0, seed: 0 }, &ctx()).unwrap();
        assert_eq!(carried.artifact.evidence(), &evidence);
        assert_eq!(carried.artifact.metadata().identity.snapshot_id, law.identity().to_hex());
        let back = law_of_artifact(&carried.artifact).unwrap();
        assert_eq!(back.declaration().evidence(), &evidence);

        let empty = declare_law(
            stored(vec![1.0, 2.0, 3.0], 1, None, AlignmentKey::Unaligned),
            &names,
            Reading::Observational,
            Subject::Outcome,
            Basis::Predictive,
            LawEvidence::none(),
        )
        .unwrap();
        let carried_empty =
            artifact_of_law(&empty, &names, DrawPlan { draws: 0, seed: 0 }, &ctx()).unwrap();
        assert_eq!(carried_empty.artifact.evidence(), &LawEvidence::none());
        assert_ne!(carried_empty.artifact.evidence(), &LawEvidence::undeclared());
        let back_empty = law_of_artifact(&carried_empty.artifact).unwrap();
        assert_eq!(back_empty.declaration().evidence(), &LawEvidence::none());
    }

    #[test]
    fn unaligned_columns_are_independent_marginals_and_stay_unaligned() {
        let names =
            [quantity("schema:y0", "observational"), quantity("schema:y1", "observational")];
        let law = predictive(
            stored(vec![1.0, 2.0, 3.0, 4.0], 2, None, AlignmentKey::Unaligned),
            &names,
            Reading::Observational,
        );
        let carried =
            artifact_of_law(&law, &names, DrawPlan { draws: 0, seed: 0 }, &ctx()).unwrap();
        assert_eq!(
            carried.artifact.metadata().identity.alignment,
            DrawAlignment::IndependentMarginals
        );
        assert_eq!(carried.artifact.semantic(), DistributionMeaningWire::PosteriorPredictive);
        let back = law_of_artifact(&carried.artifact).unwrap();
        assert_eq!(back.law().as_draws().unwrap().alignment(), &AlignmentKey::Unaligned);
        assert_eq!(back.declaration().reading(), &Reading::Observational);
    }

    #[test]
    fn an_exact_form_becomes_draws_of_the_law_from_one_stream_in_slices() {
        let names = [quantity("schema:y", "do(a=1)")];
        let law = predictive(gaussian(vec![3.0], &[4.0]), &names, Reading::Interventional);
        let plan = DrawPlan { draws: 20_000, seed: 5 };
        let carried = artifact_of_law(&law, &names, plan, &ctx()).unwrap();
        let again = artifact_of_law(&law, &names, plan, &ctx()).unwrap();
        assert_eq!(carried.artifact.draws(), again.artifact.draws());
        assert_eq!(carried.source.count, 20_000);
        assert_eq!(carried.source.operations, law.operations());
        assert_eq!(carried.source.law_identity, law.identity());
        assert_eq!(carried.artifact.metadata().calibration, DistributionCalibration::NotMeasured);
        // Slicing does not change the stream: a limit of 400000 bytes allows slices of a quarter
        // of it, 100000 / 8 = 12500 rows, so the 20000 draws come in two slices (12500 and 7500)
        // and are the same draws. The sample mean of 20000 draws of N(3, 4) has standard error
        // 2 / sqrt(20000); five of them bound it.
        let limited = ExecutionContext::for_tests(11).with_memory_limit(Some(400_000));
        let sliced = artifact_of_law(&law, &names, plan, &limited).unwrap();
        assert_eq!(sliced.artifact.draws(), carried.artifact.draws());
        let mean = carried.artifact.draws().iter().sum::<f64>() / 20_000.0;
        let bound = 5.0 * 2.0 / 20_000.0_f64.sqrt();
        assert!((mean - 3.0).abs() < bound, "mean {mean}, bound {bound}");
    }

    #[test]
    fn moments_declare_no_sample_and_are_refused_with_the_assumption_that_supplies_one() {
        let names = [quantity("schema:y", "observational")];
        let moments = ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).unwrap());
        let law = predictive(moments, &names, Reading::Observational);
        let refused = artifact_of_law(&law, &names, DrawPlan { draws: 10, seed: 1 }, &ctx());
        let Err(CarriageRefusal::Unmet(unmet)) = refused else {
            panic!("expected an unmet premise, got {refused:?}");
        };
        assert_eq!(unmet.supply, Supply::Assume);
    }

    #[test]
    fn columns_without_names_or_with_other_names_are_refused_naming_the_column() {
        let names = [quantity("schema:y0", "do(a=0)"), quantity("schema:y1", "do(a=1)")];
        let law = predictive(
            gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]),
            &names,
            Reading::Interventional,
        );
        let plan = DrawPlan { draws: 10, seed: 1 };
        assert!(matches!(
            artifact_of_law(&law, &names[..1], plan, &ctx()),
            Err(CarriageRefusal::NameCount { names: 1, columns: 2 })
        ));
        let swapped = [names[1].clone(), names[0].clone()];
        assert!(matches!(
            artifact_of_law(&law, &swapped, plan, &ctx()),
            Err(CarriageRefusal::Coordinate { column: 0, .. })
        ));
        assert!(matches!(
            artifact_of_law(&law, &names, DrawPlan { draws: 0, seed: 1 }, &ctx()),
            Err(CarriageRefusal::NoDraws)
        ));
    }

    #[test]
    fn a_law_no_meaning_names_is_refused_not_given_the_nearest_meaning() {
        let names = [quantity("schema:y", "observational")];
        let law = declare_law(
            gaussian(vec![0.0], &[1.0]),
            &names,
            Reading::Observational,
            Subject::Outcome,
            Basis::Enumerated,
            LawEvidence::undeclared(),
        )
        .unwrap();
        let refused = artifact_of_law(&law, &names, DrawPlan { draws: 10, seed: 1 }, &ctx());
        assert!(matches!(refused, Err(CarriageRefusal::Meaning(_))), "{refused:?}");
    }

    #[test]
    fn a_masked_column_is_not_read_as_supported() {
        let names = [quantity("schema:y", "do(a=1)")];
        let law = predictive(
            stored(vec![1.0, 2.0], 1, None, AlignmentKey::Unaligned),
            &names,
            Reading::Interventional,
        );
        let carried =
            artifact_of_law(&law, &names, DrawPlan { draws: 0, seed: 0 }, &ctx()).unwrap();
        let mut metadata = carried.artifact.metadata().clone();
        metadata.supported = Some(vec![false]);
        let masked =
            DistributionArtifact::new(metadata, carried.artifact.draws().to_vec()).unwrap();
        assert!(matches!(
            law_of_artifact(&masked),
            Err(CarriageRefusal::MaskedColumn { column: 0 })
        ));
    }

    #[test]
    fn a_set_with_differing_members_and_a_state_family_are_refused_with_their_supply() {
        let names = [quantity("schema:y", "observational")];
        let member =
            |mean: f64| predictive(gaussian(vec![mean], &[1.0]), &names, Reading::Observational);
        let set = LawSet::new(
            text_digest("test", "class"),
            vec![(text_digest("test", "a"), member(0.0)), (text_digest("test", "b"), member(1.0))],
        )
        .unwrap();
        let refused = OfferedLaw::Set(set).into_declared();
        assert!(matches!(
            refused,
            Err(CarriageRefusal::SetIsNotALaw { members: 2, supply: Supply::Assume })
        ));
        let family = StateIndexedLaw::new(
            member(0.0).declaration().clone(),
            GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap(),
            vec![1.0],
            1,
        )
        .unwrap();
        assert!(matches!(
            OfferedLaw::StateFamily(family).into_declared(),
            Err(CarriageRefusal::StateLawRequired { supply: Supply::Assume })
        ));
        assert_eq!(OfferedLaw::Law(member(2.0)).into_declared().unwrap().law().dimension(), 1);
    }
}
