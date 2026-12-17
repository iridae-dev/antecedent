//! Mechanism discrepancy artifact (`mechanism_discrepancy_v1`).
//!
//! A bounded, checksummed, sectioned container holding one source-target mechanism discrepancy
//! diagnostic:
//!
//! * `mechanism_discrepancy_meta` (CBOR): version, feature marker, the frozen null, the
//!   asymptotic-Wald claim, the **`not_measured`** calibration coordinate, the level and power, the
//!   compared-intercept declaration, the declared dependence, the population / selection
//!   alignment text, each population's label, measurement contract (node, units, parents,
//!   protocol id) and row count, the identity digests, the stored result and the standing
//!   caveats;
//! * `mechanism_discrepancy_numbers` (little-endian `f64`): for the source and then the target,
//!   the summary statistics `X'X` (row-major), `X'y` and `y'y`, in the declared design order
//!   (intercept, then the declared parents).
//!
//! A consumer trusts none of the stored results. It rebuilds the request from the stored
//! declarations and summary statistics, reruns the core diagnostic (both OLS fits, the Wald
//! statistic, the p-value, the per-coefficient breakdown with Holm adjustment and the minimal
//! detectable differences) and refuses unless every stored value is bit-identical. It then
//! recomputes the identity digests and compares them with the stored ones and, when the caller
//! retained an identity of its own, with that: a changed measurement contract, summary statistic,
//! level, alignment or null is refused even when the artifact was resealed consistently.
//!
//! What this does **not** say: non-rejection never certifies invariance
//! (`non_rejection_certifies_invariance` is `false` and a stored `true` is refused), the
//! diagnostic informs only a selection node on the compared node, Type I error and power are
//! `not_measured` (`calibration = "not_measured"`), and no causal or interval support is granted.
//! Unknown major versions refuse.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CanonicalWriter;
use antecedent_estimate::mechanism_discrepancy::{
    DiscrepancyConclusion, DiscrepancyOptions, MECHANISM_DISCREPANCY_ALIGNMENT,
    MECHANISM_DISCREPANCY_CAVEAT, MECHANISM_DISCREPANCY_DEPENDENCE,
    MECHANISM_DISCREPANCY_INFERENCE_CLAIM, MECHANISM_DISCREPANCY_MAX_PARENTS,
    MECHANISM_DISCREPANCY_NULL, MECHANISM_DISCREPANCY_POWER_CAVEAT, MechanismDiscrepancyResult,
    MechanismMeasurement, MechanismSummary, ParentSpec, PopulationFit, SampleDependence,
    test_mechanism_discrepancy_from_summaries,
};
use antecedent_io_core::unit_calibration::{LEGACY_WIRE_STATUS, is_v1_wire_status};
use serde::{Deserialize, Serialize};

/// The artifact major version this reader writes and accepts.
pub const MECHANISM_DISCREPANCY_ARTIFACT_VERSION: u16 = 1;
/// The feature marker of the accepted format.
pub const MECHANISM_DISCREPANCY_ARTIFACT_FEATURE: &str = "mechanism_discrepancy_v1";
/// The unit the diagnostic runs under.
const MECHANISM_DISCREPANCY_UNIT: &str = "propagation_chain.mechanism_discrepancy_diagnostic";
/// The calibration state of the mechanism-discrepancy unit: Type I error and power.
#[deprecated(since = "3.1.0", note = "use measurement()")]
#[must_use]
pub fn mechanism_discrepancy_calibration() -> &'static str {
    antecedent_io_core::unit_calibration::capability(MECHANISM_DISCREPANCY_UNIT)
}
/// The default ceiling on the bytes of an artifact read without an execution context
/// ([`MechanismDiscrepancyArtifact::from_bytes`]). [`MechanismDiscrepancyArtifact::from_bytes_within`] raises it to the
/// context's memory limit; a writer applies no fixed ceiling.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const MAX_MECHANISM_DISCREPANCY_ARTIFACT_BYTES: usize = 16 * 1024 * 1024;

const ARTIFACT_KIND: &str = crate::artifact_kinds::MECHANISM_DISCREPANCY;
const META_SECTION: &str = "mechanism_discrepancy_meta";
const NUMBERS_SECTION: &str = "mechanism_discrepancy_numbers";
const DEPENDENCE_INDEPENDENT: &str = "independent";
const DEPENDENCE_SHARED_UNITS: &str = "shared_units";
const DEPENDENCE_UNKNOWN: &str = "unknown";

crate::sectioned_artifact_error!(
    /// Why a mechanism discrepancy artifact was refused or could not be produced.
    MechanismDiscrepancyArtifactError,
    "mechanism discrepancy",
    "mechanism_discrepancy",
    "result",
    false
);

fn invalid_request(message: &str) -> MechanismDiscrepancyArtifactError {
    MechanismDiscrepancyArtifactError::refused(
        antecedent_core::reason_code!("invalid_argument"),
        antecedent_core::reason_details::mechanism_discrepancy::INVALID_REQUEST,
        message,
    )
}

/// One parent on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParentWire {
    /// Parent variable name.
    pub name: String,
    /// Unit / coordinate of the parent.
    pub unit: String,
}

/// The measurement contract of one population on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementWire {
    /// The node whose mechanism is compared.
    pub node: String,
    /// Unit / coordinate of the node.
    pub node_unit: String,
    /// The parents, in design order.
    pub parents: Vec<ParentWire>,
    /// Declared measurement protocol id.
    pub protocol_id: String,
}

impl MeasurementWire {
    fn measurement(&self) -> MechanismMeasurement {
        MechanismMeasurement {
            node: self.node.clone(),
            node_unit: self.node_unit.clone(),
            parents: self
                .parents
                .iter()
                .map(|p| ParentSpec { name: p.name.clone(), unit: p.unit.clone() })
                .collect(),
            protocol_id: self.protocol_id.clone(),
        }
    }

    fn from_measurement(m: &MechanismMeasurement) -> Self {
        Self {
            node: m.node.clone(),
            node_unit: m.node_unit.clone(),
            parents: m
                .parents
                .iter()
                .map(|p| ParentWire { name: p.name.clone(), unit: p.unit.clone() })
                .collect(),
            protocol_id: m.protocol_id.clone(),
        }
    }
}

/// One population's declaration and summary statistics, as supplied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationWire {
    /// Population label.
    pub label: String,
    /// The measurement contract.
    pub measurement: MeasurementWire,
    /// Row count.
    pub n: u64,
    /// Row-major `p x p` `X'X` in design order (intercept, then the parents).
    pub xtx: Vec<f64>,
    /// `X'y`.
    pub xty: Vec<f64>,
    /// `y'y`.
    pub yty: f64,
}

/// A complete diagnostic request: what the producer declares and the core consumes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismDiscrepancyRequestWire {
    /// The source population.
    pub source: PopulationWire,
    /// The target population.
    pub target: PopulationWire,
    /// Whether the intercept enters the compared coefficient vector.
    pub compare_intercept: bool,
    /// Level of the decisions.
    pub alpha: f64,
    /// Power of the minimal detectable differences.
    pub power: f64,
    /// `independent`, `shared_units` or `unknown`; only `independent` runs.
    pub dependence: String,
}

/// Identity digests of one diagnostic: BLAKE3 over a canonical byte encoding.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismDiscrepancyIdentity {
    /// Both measurement contracts (node, units, parents, protocol ids).
    pub measurement_id: String,
    /// The source label, row count and summary statistics.
    pub source_evidence_id: String,
    /// The target label, row count and summary statistics.
    pub target_evidence_id: String,
    /// The frozen null.
    pub null: String,
    /// Compared-intercept declaration, level, power, dependence and the alignment text.
    pub design_id: String,
    /// Digest over all of the above.
    pub digest: String,
}

/// One fit on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitWire {
    /// Population label.
    pub label: String,
    /// Row count.
    pub n: u64,
    /// Residual degrees of freedom.
    pub residual_df: u32,
    /// Residual variance.
    pub residual_variance: f64,
    /// OLS coefficients in canonical order (intercept, then parents by name).
    pub coefficients: Vec<f64>,
    /// Their standard errors.
    pub standard_errors: Vec<f64>,
}

impl FitWire {
    fn from_fit(fit: &PopulationFit) -> Result<Self, MechanismDiscrepancyArtifactError> {
        Ok(Self {
            label: fit.label.clone(),
            n: fit.n as u64,
            residual_df: u32::try_from(fit.residual_df).map_err(|_| {
                MechanismDiscrepancyArtifactError::LimitsExceeded("residual degrees of freedom")
            })?,
            residual_variance: fit.residual_variance,
            coefficients: fit.coefficients.clone(),
            standard_errors: fit.standard_errors.clone(),
        })
    }
}

/// One compared coefficient on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoefficientWire {
    /// Coefficient name.
    pub name: String,
    /// Source coefficient.
    pub source: f64,
    /// Target coefficient.
    pub target: f64,
    /// `target - source`.
    pub difference: f64,
    /// Standard error of the difference.
    pub standard_error: f64,
    /// Standardized difference.
    pub z: f64,
    /// Two-sided normal p-value, unadjusted.
    pub p_value: f64,
    /// Holm-adjusted p-value.
    pub p_holm: f64,
    /// Whether the Holm-adjusted p-value is below the level.
    pub rejected: bool,
    /// Minimal detectable difference at the declared level and power.
    pub minimal_detectable_difference: f64,
}

/// The stored result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultWire {
    /// The Wald statistic.
    pub statistic: f64,
    /// Degrees of freedom.
    pub degrees_of_freedom: u32,
    /// Chi-square tail probability.
    pub p_value: f64,
    /// `not_rejected` or `rejected`; non-rejection never certifies invariance.
    pub conclusion: String,
    /// Always `false`.
    pub non_rejection_certifies_invariance: bool,
    /// `z_{1-alpha/2} + z_{power}`.
    pub detectability_factor: f64,
    /// What differences were detectable.
    pub power_statement: String,
    /// The variables whose selection node the diagnostic informs.
    pub informs_selection_on: Vec<String>,
    /// Canonical coefficient names of the fits.
    pub coefficient_names: Vec<String>,
    /// Source fit.
    pub source: FitWire,
    /// Target fit.
    pub target: FitWire,
    /// Compared coefficients with Holm adjustment and detectability.
    pub coefficients: Vec<CoefficientWire>,
}

impl ResultWire {
    fn from_result(
        result: &MechanismDiscrepancyResult,
    ) -> Result<Self, MechanismDiscrepancyArtifactError> {
        let degrees_of_freedom = u32::try_from(result.test.degrees_of_freedom)
            .map_err(|_| MechanismDiscrepancyArtifactError::LimitsExceeded("degrees of freedom"))?;
        Ok(Self {
            statistic: result.test.statistic,
            degrees_of_freedom,
            p_value: result.test.p_value,
            conclusion: match result.conclusion {
                DiscrepancyConclusion::NotRejected => "not_rejected",
                DiscrepancyConclusion::Rejected => "rejected",
            }
            .to_owned(),
            non_rejection_certifies_invariance: result.non_rejection_certifies_invariance,
            detectability_factor: result.detectability_factor,
            power_statement: result.power_statement.clone(),
            informs_selection_on: result.informs_selection_on.clone(),
            coefficient_names: result.coefficient_names.clone(),
            source: FitWire::from_fit(&result.source)?,
            target: FitWire::from_fit(&result.target)?,
            coefficients: result
                .coefficients
                .iter()
                .map(|c| CoefficientWire {
                    name: c.name.clone(),
                    source: c.source,
                    target: c.target,
                    difference: c.difference,
                    standard_error: c.standard_error,
                    z: c.z,
                    p_value: c.p_value,
                    p_holm: c.p_holm,
                    rejected: c.rejected,
                    minimal_detectable_difference: c.minimal_detectable_difference,
                })
                .collect(),
        })
    }
}

/// A population's declaration without its numbers (those live in the numbers section).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationMeta {
    /// Population label.
    pub label: String,
    /// The measurement contract.
    pub measurement: MeasurementWire,
    /// Row count.
    pub n: u64,
}

/// The CBOR metadata section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismDiscrepancyMeta {
    /// Major version ([`MECHANISM_DISCREPANCY_ARTIFACT_VERSION`]).
    pub version: u16,
    /// Feature marker ([`MECHANISM_DISCREPANCY_ARTIFACT_FEATURE`]).
    pub feature: String,
    /// The frozen null.
    pub null: String,
    /// Always the asymptotic-Wald claim with `not_measured` calibration.
    pub inference_claim: String,
    /// Always `not_measured`.
    pub calibration: String,
    /// Level of the decisions.
    pub alpha: f64,
    /// Power of the minimal detectable differences.
    pub power: f64,
    /// Whether the intercept entered the comparison.
    pub compare_intercept: bool,
    /// `independent`, `shared_units` or `unknown`.
    pub dependence: String,
    /// The population / selection alignment text.
    pub alignment: String,
    /// The dependence assumption text.
    pub dependence_assumption: String,
    /// Source declaration.
    pub source: PopulationMeta,
    /// Target declaration.
    pub target: PopulationMeta,
    /// Identity digests.
    pub identity: MechanismDiscrepancyIdentity,
    /// The stored result.
    pub result: ResultWire,
    /// Standing caveats: non-rejection is not invariance, error rates `not_measured`.
    pub caveats: Vec<String>,
}

/// The full, self-describing report handed to host languages.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismDiscrepancyReportWire {
    /// Major version.
    pub version: u16,
    /// Feature marker.
    pub feature: String,
    /// The frozen null.
    pub null: String,
    /// Inference claim.
    pub inference_claim: String,
    /// Always `not_measured`.
    pub calibration: String,
    /// Level of the decisions.
    pub alpha: f64,
    /// Power of the minimal detectable differences.
    pub power: f64,
    /// Whether the intercept entered the comparison.
    pub compare_intercept: bool,
    /// Declared dependence.
    pub dependence: String,
    /// The population / selection alignment text.
    pub alignment: String,
    /// The dependence assumption text.
    pub dependence_assumption: String,
    /// The shared measurement protocol: node, units, parents in name order, protocol id.
    pub protocol: MeasurementWire,
    /// The diagnostic result.
    pub result: ResultWire,
    /// Standing caveats.
    pub caveats: Vec<String>,
    /// Identity digests.
    pub identity: MechanismDiscrepancyIdentity,
}

fn dependence_of(kind: &str) -> Result<SampleDependence, MechanismDiscrepancyArtifactError> {
    match kind {
        DEPENDENCE_INDEPENDENT => Ok(SampleDependence::Independent),
        DEPENDENCE_SHARED_UNITS => Ok(SampleDependence::SharedUnits),
        DEPENDENCE_UNKNOWN => Ok(SampleDependence::Unknown),
        _ => Err(invalid_request("unknown dependence kind")),
    }
}

fn summary_of(
    wire: &PopulationWire,
) -> Result<MechanismSummary, MechanismDiscrepancyArtifactError> {
    if wire.measurement.parents.len() > MECHANISM_DISCREPANCY_MAX_PARENTS {
        return Err(MechanismDiscrepancyArtifactError::LimitsExceeded("parents"));
    }
    Ok(MechanismSummary {
        label: wire.label.clone(),
        measurement: wire.measurement.measurement(),
        n: usize::try_from(wire.n)
            .map_err(|_| invalid_request("row count is not representable"))?,
        xtx: wire.xtx.clone(),
        xty: wire.xty.clone(),
        yty: wire.yty,
    })
}

fn measurement_digest(canon: &mut CanonicalWriter, m: &MechanismMeasurement) {
    canon.text(&m.node);
    canon.text(&m.node_unit);
    canon.text(&m.protocol_id);
    canon.ordered_items(&m.parents, |canon, parent| {
        canon.text(&parent.name);
        canon.text(&parent.unit);
    });
}

fn evidence_digest(tag: &str, s: &MechanismSummary) -> String {
    let mut canon = CanonicalWriter::new(tag);
    canon.text(&s.label);
    canon.word(s.n as u64);
    // The matrix and the vector end the stream with the response term: their sizes are fixed
    // by one another, so neither carries a count.
    let moments: Vec<f64> = s.xtx.iter().chain(&s.xty).copied().collect();
    for v in antecedent_core::canonical_order::ordered(moments) {
        canon.real(v);
    }
    canon.real(s.yty);
    canon.finish_hex()
}

fn identity_of(
    source: &MechanismSummary,
    target: &MechanismSummary,
    options: &DiscrepancyOptions,
    dependence_kind: &str,
    result: &MechanismDiscrepancyResult,
) -> MechanismDiscrepancyIdentity {
    let mut measurement = CanonicalWriter::new("mechanism_discrepancy_v1.measurement");
    measurement_digest(&mut measurement, &source.measurement);
    measurement_digest(&mut measurement, &target.measurement);

    let mut design = CanonicalWriter::new("mechanism_discrepancy_v1.design");
    design.word(u64::from(options.compare_intercept));
    design.real(options.alpha);
    design.real(options.power);
    design.text(dependence_kind);
    design.text(result.alignment);
    design.text(result.dependence_assumption);
    // The nodes end this stream, so the list needs no count to be unambiguous.
    for node in antecedent_core::canonical_order::ordered(result.informs_selection_on.clone()) {
        design.text(&node);
    }

    let measurement_id = measurement.finish_hex();
    let source_evidence_id = evidence_digest("mechanism_discrepancy_v1.source", source);
    let target_evidence_id = evidence_digest("mechanism_discrepancy_v1.target", target);
    let design_id = design.finish_hex();
    let mut whole = CanonicalWriter::new("mechanism_discrepancy_v1.identity");
    for part in [
        measurement_id.as_str(),
        source_evidence_id.as_str(),
        target_evidence_id.as_str(),
        MECHANISM_DISCREPANCY_NULL,
        design_id.as_str(),
    ] {
        whole.text(part);
    }
    MechanismDiscrepancyIdentity {
        measurement_id,
        source_evidence_id,
        target_evidence_id,
        null: MECHANISM_DISCREPANCY_NULL.to_owned(),
        design_id,
        digest: whole.finish_hex(),
    }
}

/// The first identity field that differs, in the order the contract names them.
fn identity_diff(
    stored: &MechanismDiscrepancyIdentity,
    other: &MechanismDiscrepancyIdentity,
) -> Option<&'static str> {
    crate::first_identity_difference!(stored, other, {
        measurement_id => "measurement",
        source_evidence_id => "source_evidence",
        target_evidence_id => "target_evidence",
        null => "null",
        design_id => "design",
        digest => "identity",
    })
}

fn numbers_of(request: &MechanismDiscrepancyRequestWire) -> Vec<u8> {
    let columns = [&request.source, &request.target].into_iter().flat_map(|population| {
        [
            population.xtx.as_slice(),
            population.xty.as_slice(),
            std::slice::from_ref(&population.yty),
        ]
    });
    crate::width::columns_to_le(columns)
}

struct Computed {
    result: MechanismDiscrepancyResult,
    identity: MechanismDiscrepancyIdentity,
}

fn options_of(
    request: &MechanismDiscrepancyRequestWire,
) -> Result<DiscrepancyOptions, MechanismDiscrepancyArtifactError> {
    Ok(DiscrepancyOptions {
        compare_intercept: request.compare_intercept,
        alpha: request.alpha,
        power: request.power,
        dependence: dependence_of(&request.dependence)?,
    })
}

fn compute(
    request: &MechanismDiscrepancyRequestWire,
) -> Result<Computed, MechanismDiscrepancyArtifactError> {
    let source = summary_of(&request.source)?;
    let target = summary_of(&request.target)?;
    let options = options_of(request)?;
    let result = test_mechanism_discrepancy_from_summaries(&source, &target, &options)?;
    let identity = identity_of(&source, &target, &options, &request.dependence, &result);
    Ok(Computed { result, identity })
}

fn population_of(meta: &PopulationMeta, values: &[f64]) -> PopulationWire {
    let p = meta.measurement.parents.len() + 1;
    let mut rest = values;
    PopulationWire {
        label: meta.label.clone(),
        measurement: meta.measurement.clone(),
        n: meta.n,
        xtx: crate::width::split_reals(&mut rest, p * p).to_vec(),
        xty: crate::width::split_reals(&mut rest, p).to_vec(),
        yty: crate::width::split_reals(&mut rest, 1)[0],
    }
}

fn request_of(
    meta: &MechanismDiscrepancyMeta,
    numbers: &[u8],
) -> Result<MechanismDiscrepancyRequestWire, MechanismDiscrepancyArtifactError> {
    let (ks, kt) = (meta.source.measurement.parents.len(), meta.target.measurement.parents.len());
    if ks > MECHANISM_DISCREPANCY_MAX_PARENTS || kt > MECHANISM_DISCREPANCY_MAX_PARENTS {
        return Err(MechanismDiscrepancyArtifactError::LimitsExceeded("parents"));
    }
    let width = |k: usize| (k + 1) * (k + 1) + (k + 1) + 1;
    let (ws, wt) = (width(ks), width(kt));
    if numbers.len() != (ws + wt) * 8 {
        return Err(MechanismDiscrepancyArtifactError::Malformed("numbers section length".into()));
    }
    let values = crate::width::f64s_from_le_bytes(numbers);
    let mut rest = values.as_slice();
    Ok(MechanismDiscrepancyRequestWire {
        source: population_of(&meta.source, crate::width::split_reals(&mut rest, ws)),
        target: population_of(&meta.target, crate::width::split_reals(&mut rest, wt)),
        compare_intercept: meta.compare_intercept,
        alpha: meta.alpha,
        power: meta.power,
        dependence: meta.dependence.clone(),
    })
}

/// Encode a metadata section and a numbers section as a checksummed container.
///
/// Hidden: the producer path is [`MechanismDiscrepancyArtifact::to_bytes`]; tests use this to
/// build deliberately inconsistent or resealed artifacts.
///
/// # Errors
/// An empty id, an encoding failure or an oversized payload.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn encode_parts(
    meta: &MechanismDiscrepancyMeta,
    numbers: &[u8],
    artifact_id: &str,
) -> Result<Vec<u8>, MechanismDiscrepancyArtifactError> {
    encode_parts_impl(meta, numbers, artifact_id)
}

fn encode_parts_impl(
    meta: &MechanismDiscrepancyMeta,
    numbers: &[u8],
    artifact_id: &str,
) -> Result<Vec<u8>, MechanismDiscrepancyArtifactError> {
    crate::artifact_codec::encode_sectioned(
        &crate::ArtifactContainer {
            kind: ARTIFACT_KIND,
            note: "mechanism_discrepancy_wald_not_measured_never_certifies_invariance",
            // A writer applies no fixed ceiling: the reader decides what it admits.
            max_bytes: None,
            artifact_id,
            library_version: env!("CARGO_PKG_VERSION"),
        },
        META_SECTION,
        meta,
        &[crate::OutSection {
            id: NUMBERS_SECTION,
            content_type: crate::CONTENT_BYTES,
            bytes: numbers,
        }],
    )
}

/// Decode the two sections of a container, refusing another version before the metadata is
/// interpreted.
///
/// Hidden: see [`encode_parts`].
///
/// # Errors
/// Oversized, truncated, corrupt, differently laid out or other-version artifacts.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn decode_parts(
    bytes: &[u8],
) -> Result<(MechanismDiscrepancyMeta, Vec<u8>), MechanismDiscrepancyArtifactError> {
    decode_parts_impl(
        bytes,
        antecedent_io_core::artifact_admission::artifact_byte_ceiling_ambient(),
    )
}

fn decode_parts_impl(
    bytes: &[u8],
    ceiling: usize,
) -> Result<(MechanismDiscrepancyMeta, Vec<u8>), MechanismDiscrepancyArtifactError> {
    let (meta, parts) = crate::artifact_codec::decode_sectioned::<
        MechanismDiscrepancyArtifactError,
        MechanismDiscrepancyMeta,
    >(
        ARTIFACT_KIND,
        ceiling,
        META_SECTION,
        &[NUMBERS_SECTION],
        MECHANISM_DISCREPANCY_ARTIFACT_VERSION,
        bytes,
    )?;
    let Ok([payload]) = <[Vec<u8>; 1]>::try_from(parts) else {
        return Err(MechanismDiscrepancyArtifactError::Malformed(
            "unsupported container layout".into(),
        ));
    };
    Ok((meta, payload))
}

fn check_semantics(
    meta: &MechanismDiscrepancyMeta,
) -> Result<(), MechanismDiscrepancyArtifactError> {
    use MechanismDiscrepancyArtifactError as E;
    crate::artifact_codec::require_semantics::<E>(
        meta.feature == MECHANISM_DISCREPANCY_ARTIFACT_FEATURE,
        "feature marker",
    )?;
    if meta.null != MECHANISM_DISCREPANCY_NULL {
        return Err(E::IdentityMismatch { field: "null" });
    }
    crate::artifact_codec::require_markers::<E>(&[
        (meta.inference_claim == MECHANISM_DISCREPANCY_INFERENCE_CLAIM, "inference claim"),
        (is_v1_wire_status(&meta.calibration), "calibration"),
        (
            meta.caveats == [MECHANISM_DISCREPANCY_CAVEAT, MECHANISM_DISCREPANCY_POWER_CAVEAT],
            "caveats",
        ),
        (meta.alignment == MECHANISM_DISCREPANCY_ALIGNMENT, "alignment"),
        (meta.dependence_assumption == MECHANISM_DISCREPANCY_DEPENDENCE, "dependence assumption"),
        (!meta.result.non_rejection_certifies_invariance, "non-rejection certifies invariance"),
    ])
}

/// A produced or consumed discrepancy artifact: the declared request, the recomputed result and
/// the identity digests.
#[derive(Clone, Debug, PartialEq)]
pub struct MechanismDiscrepancyArtifact {
    meta: MechanismDiscrepancyMeta,
    request: MechanismDiscrepancyRequestWire,
    result: MechanismDiscrepancyResult,
}

impl MechanismDiscrepancyArtifact {
    /// Run the core diagnostic on `request` and seal the answer with its identity.
    ///
    /// # Errors
    /// The core diagnostic's refusals (`route_not_supported` for incomparable measurements or
    /// unknown dependence, `invalid_argument` for bad inputs) and the format's bounds.
    pub fn seal(
        request: &MechanismDiscrepancyRequestWire,
    ) -> Result<Self, MechanismDiscrepancyArtifactError> {
        let computed = compute(request)?;
        let meta = MechanismDiscrepancyMeta {
            version: MECHANISM_DISCREPANCY_ARTIFACT_VERSION,
            feature: MECHANISM_DISCREPANCY_ARTIFACT_FEATURE.to_owned(),
            null: MECHANISM_DISCREPANCY_NULL.to_owned(),
            inference_claim: MECHANISM_DISCREPANCY_INFERENCE_CLAIM.to_owned(),
            calibration: LEGACY_WIRE_STATUS.to_owned(),
            alpha: request.alpha,
            power: request.power,
            compare_intercept: request.compare_intercept,
            dependence: request.dependence.clone(),
            alignment: MECHANISM_DISCREPANCY_ALIGNMENT.to_owned(),
            dependence_assumption: MECHANISM_DISCREPANCY_DEPENDENCE.to_owned(),
            source: PopulationMeta {
                label: request.source.label.clone(),
                measurement: request.source.measurement.clone(),
                n: request.source.n,
            },
            target: PopulationMeta {
                label: request.target.label.clone(),
                measurement: request.target.measurement.clone(),
                n: request.target.n,
            },
            identity: computed.identity,
            result: ResultWire::from_result(&computed.result)?,
            caveats: vec![
                MECHANISM_DISCREPANCY_CAVEAT.to_owned(),
                MECHANISM_DISCREPANCY_POWER_CAVEAT.to_owned(),
            ],
        };
        Ok(Self { meta, request: request.clone(), result: computed.result })
    }

    /// The metadata section.
    #[must_use]
    pub fn meta(&self) -> &MechanismDiscrepancyMeta {
        &self.meta
    }

    /// The request the diagnostic was run on.
    #[must_use]
    pub fn request(&self) -> &MechanismDiscrepancyRequestWire {
        &self.request
    }

    /// The core diagnostic result.
    #[must_use]
    pub fn result(&self) -> &MechanismDiscrepancyResult {
        &self.result
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &MechanismDiscrepancyIdentity {
        &self.meta.identity
    }

    /// What the measurement records say about the products of
    /// `propagation_chain.mechanism_discrepancy_diagnostic`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> antecedent_io_core::unit_measurement::Measurement {
        antecedent_io_core::unit_measurement::Measurement::of_unit(
            "capability",
            MECHANISM_DISCREPANCY_UNIT,
        )
    }

    /// The self-describing report for host languages.
    #[must_use]
    pub fn report(&self) -> MechanismDiscrepancyReportWire {
        MechanismDiscrepancyReportWire {
            version: self.meta.version,
            feature: self.meta.feature.clone(),
            null: self.meta.null.clone(),
            inference_claim: self.meta.inference_claim.clone(),
            calibration: antecedent_io_core::unit_calibration::capability(
                MECHANISM_DISCREPANCY_UNIT,
            )
            .to_owned(),
            alpha: self.meta.alpha,
            power: self.meta.power,
            compare_intercept: self.meta.compare_intercept,
            dependence: self.meta.dependence.clone(),
            alignment: self.meta.alignment.clone(),
            dependence_assumption: self.meta.dependence_assumption.clone(),
            protocol: MeasurementWire::from_measurement(&self.result.measurement),
            result: self.meta.result.clone(),
            caveats: self.meta.caveats.clone(),
            identity: self.meta.identity.clone(),
        }
    }

    /// Serialize through the checksummed sectioned container.
    ///
    /// # Errors
    /// An empty id, an encoding failure or an oversized payload.
    pub fn to_bytes(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<u8>, MechanismDiscrepancyArtifactError> {
        encode_parts_impl(&self.meta, &numbers_of(&self.request), artifact_id)
    }

    /// Consume an artifact by recomputation.
    ///
    /// `expected` is an identity the consumer retained independently (for example from the
    /// producer's result); when given, every identity field must match it, so a resealed change
    /// of measurement contract, summary statistics, level, alignment or null is refused.
    ///
    /// # Errors
    /// Corruption, another major version, unsupported semantics (including a stored claim that
    /// non-rejection certifies invariance), a changed identity
    /// ([`MechanismDiscrepancyArtifactError::IdentityMismatch`]), a stored result that does not
    /// replay, or a core refusal.
    pub fn from_bytes(
        bytes: &[u8],
        expected: Option<&MechanismDiscrepancyIdentity>,
    ) -> Result<Self, MechanismDiscrepancyArtifactError> {
        Self::consume(
            bytes,
            expected,
            antecedent_io_core::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::from_bytes`] under the execution context `ctx`: the bytes are admitted against its
    /// memory limit, which sets the largest artifact this call reads in place of the format's
    /// default ceiling.
    ///
    /// # Errors
    /// As [`Self::from_bytes`], and `execution_resource_limit` when the context does not admit
    /// the bytes.
    pub fn from_bytes_within(
        bytes: &[u8],
        expected: Option<&MechanismDiscrepancyIdentity>,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, MechanismDiscrepancyArtifactError> {
        let (ceiling, _lease) = crate::artifact_budget::admit_artifact_read(ctx, bytes)?;
        Self::consume(bytes, expected, ceiling)
    }

    /// [`Self::from_bytes_within`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_within(
        bytes: &[u8],
        expected: Option<&MechanismDiscrepancyIdentity>,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, MechanismDiscrepancyArtifactError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, expected, ctx)
        })
    }

    fn consume(
        bytes: &[u8],
        expected: Option<&MechanismDiscrepancyIdentity>,
        ceiling: usize,
    ) -> Result<Self, MechanismDiscrepancyArtifactError> {
        let (meta, numbers) = decode_parts_impl(bytes, ceiling)?;
        check_semantics(&meta)?;
        let request = request_of(&meta, &numbers)?;
        let computed = compute(&request)?;
        if let Some(field) = identity_diff(&meta.identity, &computed.identity) {
            return Err(MechanismDiscrepancyArtifactError::IdentityMismatch { field });
        }
        if meta.result != ResultWire::from_result(&computed.result)? {
            return Err(MechanismDiscrepancyArtifactError::ResultMismatch(
                "statistic, p-value, coefficients or detectability",
            ));
        }
        if let Some(expected) = expected
            && let Some(field) = identity_diff(expected, &computed.identity)
        {
            return Err(MechanismDiscrepancyArtifactError::IdentityMismatch { field });
        }
        Ok(Self { meta, request, result: computed.result })
    }

    /// [`Self::from_bytes`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected: Option<&MechanismDiscrepancyIdentity>,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, MechanismDiscrepancyArtifactError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected)
        })
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn mechanism_discrepancy_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        support::assert_binds(
            MechanismDiscrepancyArtifact::from_bytes(support::BYTES, None),
            MechanismDiscrepancyArtifact::from_bytes_expecting(
                support::BYTES,
                None,
                &support::matching(),
            ),
            MechanismDiscrepancyArtifact::from_bytes_expecting(
                support::BYTES,
                None,
                &support::other(),
            ),
        );
    }

    #[test]
    fn mechanism_discrepancy_artifact_expecting_within_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            MechanismDiscrepancyArtifact::from_bytes_within(support::BYTES, None, &ctx),
            MechanismDiscrepancyArtifact::from_bytes_expecting_within(
                support::BYTES,
                None,
                &support::matching(),
                &ctx,
            ),
            MechanismDiscrepancyArtifact::from_bytes_expecting_within(
                support::BYTES,
                None,
                &support::other(),
                &ctx,
            ),
        );
    }
}

#[cfg(test)]
mod ceiling_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_the_bytes() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(MechanismDiscrepancyArtifact::from_bytes_within(&[0u8; 4096], None, &ctx).is_err());
    }
}

#[cfg(test)]
mod fa7_identity_tests {
    use super::*;

    #[test]
    fn fa7_measurement_and_evidence_preserve_coordinate_and_population_roles() {
        let measurement = MechanismMeasurement {
            node: "V".into(),
            node_unit: "mg".into(),
            protocol_id: "protocol".into(),
            parents: vec![ParentSpec { name: "x".into(), unit: "cm".into() }],
        };
        let source = MechanismSummary {
            label: "source".into(),
            measurement: measurement.clone(),
            n: 4,
            xtx: vec![4.0, 6.0, 6.0, 14.0],
            xty: vec![10.0, 19.0],
            yty: 30.0,
        };
        let target = MechanismSummary {
            label: "target".into(),
            measurement,
            n: 4,
            xtx: vec![4.0, 6.0, 6.0, 14.0],
            xty: vec![13.0, 26.0],
            yty: 52.5,
        };
        let options = DiscrepancyOptions {
            compare_intercept: false,
            alpha: 0.05,
            power: 0.8,
            dependence: SampleDependence::Independent,
        };
        let result = test_mechanism_discrepancy_from_summaries(&source, &target, &options).unwrap();
        let baseline = identity_of(&source, &target, &options, "independent", &result);
        let swapped = identity_of(&target, &source, &options, "independent", &result);
        assert_ne!(baseline.digest, swapped.digest);
        assert_ne!(baseline.source_evidence_id, swapped.source_evidence_id);
        assert_ne!(baseline.target_evidence_id, swapped.target_evidence_id);

        let mut cases = Vec::new();
        for m in 0..8 {
            let mut measure = source.measurement.clone();
            measure.parents.push(ParentSpec { name: "z".into(), unit: "s".into() });
            if m & 1 != 0 {
                measure.parents.reverse();
            }
            if m & 2 != 0 {
                let (left, right) = measure.parents.split_at_mut(1);
                std::mem::swap(&mut left[0].unit, &mut right[0].unit);
            }
            if m & 4 != 0 {
                measure.parents.push(measure.parents[0].clone());
            }
            let mut writer = CanonicalWriter::new("test");
            measurement_digest(&mut writer, &measure);
            cases.push((m, writer.finish()));
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
        let mut variants = vec![source.clone()];
        let mut changed = source.clone();
        changed.xty.swap(0, 1);
        variants.push(changed);
        let mut changed = source.clone();
        changed.xtx.swap(0, 1);
        variants.push(changed);
        let mut changed = source.clone();
        changed.yty += 1.0;
        variants.push(changed);
        let mut changed = source.clone();
        changed.label = "other".into();
        variants.push(changed);
        for (i, a) in variants.iter().enumerate() {
            for (j, b) in variants.iter().enumerate() {
                assert_eq!(evidence_digest("source", a) == evidence_digest("source", b), i == j);
            }
        }
        assert_ne!(evidence_digest("source", &source), evidence_digest("target", &source));
        let mut changed = source.clone();
        changed.measurement.parents[0].name = "cm".into();
        changed.measurement.parents[0].unit = "x".into();
        let reassociated = identity_of(&changed, &target, &options, "independent", &result);
        assert_ne!(baseline.measurement_id, reassociated.measurement_id);
        assert_eq!(baseline.source_evidence_id, reassociated.source_evidence_id);
    }
}
