//! Compact runtime export of a fitted linear-in-coefficients effect model.
//!
//! The artifact stores a coefficient vector, its full covariance, the finite
//! basis specification (intercept, linear, polynomial and one-hot terms of
//! named quantities), the declared support of every input and a refusal mask
//! of query regions the model must refuse. One BLAKE3 identity binds every
//! semantic field, so a change to any coefficient, covariance entry, term,
//! support bound, mask region or scope statement is refused even when the
//! container is resealed with recomputed section checksums.
//!
//! Scope. The export evaluates a point prediction `f(x) = b' phi(x)` inside the
//! declared support and outside the refusal mask, and nothing else. The only
//! uncertainty it can report is the model-based standard error
//! `se = sqrt(phi' V phi)` from the stored covariance. That number is marked as
//! model-based with calibration `not_measured`; it is never an interval or a
//! coverage claim, and it carries no extrapolation or misspecification
//! uncertainty. The verifier evaluates from the stored fields only.

use std::collections::BTreeMap;

use antecedent_contract::ScientificQuantity;
use antecedent_core::CanonicalWriter;
use antecedent_core::canonical_order;
use serde::{Deserialize, Serialize};

use crate::artifact_codec::CanonicalSize;
use crate::container::{
    ArtifactManifest, CompressPolicy, ContainerLimits, EncodedArtifact, SectionBytes,
    section_descriptor_with_policy,
};
use crate::convert::{from_cbor, to_cbor};
use crate::error::IoError;
use crate::quantity_wire::ScientificQuantityWire;
use crate::reader::ArtifactReader;
use crate::wire::{ArtifactKind, ProvenanceWire, SemanticVersion};

/// Body format version this module reads and writes.
pub const COMPACT_EXPORT_VERSION: u16 = 1;
/// Artifact kind tag in the container manifest.
pub const COMPACT_EXPORT_ARTIFACT_KIND: &str = crate::artifact_kinds::COMPACT_RUNTIME_EXPORT;
/// Id of the single body section.
pub const COMPACT_EXPORT_SECTION: &str = "compact_export_body";
/// Stored statement of what the point prediction means.
pub const POINT_SCOPE: &str = "point prediction f(x) = b'phi(x) of the declared linear-in-coefficients basis, valid only inside the declared support and outside the refusal mask";
/// Stored statement of what the reported uncertainty means.
pub const UNCERTAINTY_SCOPE: &str = "model-based standard error se = sqrt(phi' V phi) from the stored covariance; not an interval, not a coverage claim, and without extrapolation or misspecification uncertainty";
/// Stored calibration status of the standard error.
pub const CALIBRATION_STATUS: &str = "calibration not_measured";
/// Label carried by every reported standard error.
pub const SE_BASIS: &str = "model_based_sqrt_phi_v_phi";
/// Default largest polynomial degree a term may declare. This is a numeric-stability
/// default (the power basis is ill-conditioned at high degree), not a format limit: a
/// consumer that wants other degrees sets [`ExportLimits::max_degree`].
pub const MAX_POLYNOMIAL_DEGREE: u32 = 8;

const SYMMETRY_TOLERANCE: f64 = 1e-9;
const PSD_TOLERANCE: f64 = 1e-9;
const NEGATIVE_VARIANCE_TOLERANCE: f64 = 1e-9;

/// Bounds a consumer applies before and after decoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExportLimits {
    /// Largest artifact, and largest declared uncompressed payload, in bytes.
    pub max_bytes: usize,
    /// Largest number of basis terms.
    pub max_terms: usize,
    /// Largest number of declared input quantities.
    pub max_inputs: usize,
    /// Largest number of refusal-mask regions.
    pub max_mask_regions: usize,
    /// Largest number of levels in one level set.
    pub max_levels: usize,
    /// Largest polynomial degree a power term may declare (default
    /// [`MAX_POLYNOMIAL_DEGREE`]).
    pub max_degree: u32,
}

impl Default for ExportLimits {
    fn default() -> Self {
        Self {
            max_bytes: crate::artifact_admission::artifact_byte_ceiling_ambient(),
            max_terms: 256,
            max_inputs: 64,
            max_mask_regions: 256,
            max_levels: 1024,
            max_degree: MAX_POLYNOMIAL_DEGREE,
        }
    }
}

/// A typed refusal. `detail` is a stable `compact_export.<snake_case>` literal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExportRefusal {
    /// Registered reason code.
    pub code: &'static str,
    /// Stable refusal detail under the `compact_export` namespace.
    pub detail: &'static str,
    /// The quantity, region, field or value the refusal is about.
    pub subject: String,
}

impl std::fmt::Display for ExportRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}{}: {} ({})",
            antecedent_core::reason_code::PREFIX,
            self.code,
            self.detail,
            self.subject
        )
    }
}

impl std::error::Error for ExportRefusal {}

fn invalid(detail: &'static str, subject: impl Into<String>) -> ExportRefusal {
    ExportRefusal {
        code: antecedent_core::reason_code!("invalid_argument"),
        detail,
        subject: subject.into(),
    }
}

fn io_refusal(error: &IoError) -> ExportRefusal {
    let detail = match error {
        IoError::UnsupportedVersion { .. } | IoError::UnsupportedFormat { .. } => {
            antecedent_core::reason_details::compact_export::UNSUPPORTED_VERSION
        }
        IoError::TooLarge => antecedent_core::reason_details::compact_export::OVERSIZED,
        IoError::ChecksumMismatch { .. } => {
            antecedent_core::reason_details::compact_export::CONTAINER_CHECKSUM_MISMATCH
        }
        _ => antecedent_core::reason_details::compact_export::CONTAINER_INVALID,
    };
    invalid(detail, error.to_string())
}

/// Declared support or mask set of one named quantity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSupport {
    /// Closed finite interval `[lo, hi]` of a numeric quantity.
    Range {
        /// Lower bound.
        lo: f64,
        /// Upper bound.
        hi: f64,
    },
    /// Finite level set of a categorical quantity.
    Levels {
        /// Levels, strictly ascending after canonicalisation.
        levels: Vec<String>,
    },
}

/// One declared input: its scientific coordinate and its support.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportInput {
    /// Scientific coordinate (units included); `variable_id` is the query key.
    pub quantity: ScientificQuantityWire,
    /// Declared support.
    pub support: InputSupport,
}

/// One basis term. The derived order is the canonical term order.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TermSpec {
    /// The constant 1.
    Intercept,
    /// The numeric quantity itself.
    Linear {
        /// Input `variable_id`.
        quantity: String,
    },
    /// The numeric quantity raised to `degree` (2 to [`ExportLimits::max_degree`]).
    Power {
        /// Input `variable_id`.
        quantity: String,
        /// Exponent.
        degree: u32,
    },
    /// Indicator that a categorical quantity equals `level`.
    OneHot {
        /// Input `variable_id`.
        quantity: String,
        /// Level whose indicator this term is.
        level: String,
    },
}

/// One conjunctive condition of a refusal-mask region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskCondition {
    /// Input `variable_id`.
    pub quantity: String,
    /// Closed range or level subset the query value must lie in.
    pub within: InputSupport,
}

/// A query region the model must refuse: every condition holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskRegion {
    /// Stable region id, reported in the refusal.
    pub id: String,
    /// Conditions, one per quantity, ascending by quantity.
    pub conditions: Vec<MaskCondition>,
}

/// Stored scope statements, bound into the identity.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportScope {
    /// What the point prediction means.
    pub point: String,
    /// What the uncertainty means.
    pub uncertainty: String,
    /// Calibration status of the uncertainty.
    pub calibration: String,
}

impl ExportScope {
    /// The only scope this module writes and accepts.
    #[must_use]
    pub fn declared() -> Self {
        Self {
            point: POINT_SCOPE.into(),
            uncertainty: UNCERTAINTY_SCOPE.into(),
            calibration: CALIBRATION_STATUS.into(),
        }
    }
}

/// The stored body: every semantic field plus the digests that bind them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactExportBody {
    /// Body format version.
    pub version: u16,
    /// Scientific coordinate of the response.
    pub response: ScientificQuantityWire,
    /// Declared inputs, ascending by `variable_id`.
    pub inputs: Vec<ExportInput>,
    /// Basis terms in canonical order.
    pub terms: Vec<TermSpec>,
    /// Coefficients aligned with `terms`.
    pub coefficients: Vec<f64>,
    /// Row-major full covariance of the coefficients.
    pub covariance: Vec<f64>,
    /// Refusal mask, ascending by region id.
    pub mask: Vec<MaskRegion>,
    /// Scope statements.
    pub scope: ExportScope,
    /// BLAKE3 over everything except coefficients and covariance.
    pub premises_blake3: String,
    /// BLAKE3 over the coefficient and covariance payload.
    pub data_blake3: String,
    /// BLAKE3 over both digests; the identity a consumer retains.
    pub identity: String,
}

fn hash_quantity(canon: &mut CanonicalWriter, quantity: &ScientificQuantityWire) {
    canon.size(usize::from(quantity.version));
    for field in [
        &quantity.variable_id,
        &quantity.variable_name,
        &quantity.role,
        &quantity.units,
        &quantity.population_id,
        &quantity.regime_id,
    ] {
        canon.text(field);
    }
    canon.size(quantity.horizon as usize);
    canon.text(&quantity.functional_id);
    canon.size(quantity.conditioning.len());
    for condition in &quantity.conditioning {
        canon.text(&condition.variable_id);
        canon.text(&condition.value_id);
    }
    canon.text(&quantity.transform_id);
}

fn hash_support(canon: &mut CanonicalWriter, support: &InputSupport) {
    match support {
        InputSupport::Range { lo, hi } => {
            canon.text("range");
            canon.real(*lo);
            canon.real(*hi);
        }
        InputSupport::Levels { levels } => {
            canon.text("levels");
            canon.size(levels.len());
            for level in levels {
                canon.text(level);
            }
        }
    }
}

fn hash_term(canon: &mut CanonicalWriter, term: &TermSpec) {
    match term {
        TermSpec::Intercept => {
            canon.text("intercept");
        }
        TermSpec::Linear { quantity } => {
            canon.text("linear");
            canon.text(quantity);
        }
        TermSpec::Power { quantity, degree } => {
            canon.text("power");
            canon.text(quantity);
            canon.size(*degree as usize);
        }
        TermSpec::OneHot { quantity, level } => {
            canon.text("one_hot");
            canon.text(quantity);
            canon.text(level);
        }
    }
}

impl CompactExportBody {
    fn premises_digest(&self) -> String {
        let mut canon = CanonicalWriter::new("antecedent.compact_export.v1.premises");
        canon.size(usize::from(self.version));
        hash_quantity(&mut canon, &self.response);
        canon.size(self.inputs.len());
        for input in &self.inputs {
            hash_quantity(&mut canon, &input.quantity);
            hash_support(&mut canon, &input.support);
        }
        canon.size(self.terms.len());
        for term in &self.terms {
            hash_term(&mut canon, term);
        }
        canon.size(self.mask.len());
        for region in &self.mask {
            canon.text(&region.id);
            canon.size(region.conditions.len());
            for condition in &region.conditions {
                canon.text(&condition.quantity);
                hash_support(&mut canon, &condition.within);
            }
        }
        canon.text(&self.scope.point);
        canon.text(&self.scope.uncertainty);
        canon.text(&self.scope.calibration);
        canon.finish_hex()
    }

    fn data_digest(&self) -> String {
        let mut canon = CanonicalWriter::new("antecedent.compact_export.v1.data");
        canon.size(self.coefficients.len());
        for value in &self.coefficients {
            canon.real(*value);
        }
        canon.size(self.covariance.len());
        for value in &self.covariance {
            canon.real(*value);
        }
        canon.finish_hex()
    }

    /// Recompute `(premises, data, identity)` from the semantic fields only.
    #[must_use]
    pub fn compute_digests(&self) -> (String, String, String) {
        let premises = self.premises_digest();
        let data = self.data_digest();
        let mut canon = CanonicalWriter::new("antecedent.compact_export.v1.identity");
        canon.text(&premises);
        canon.text(&data);
        (premises, data, canon.finish_hex())
    }

    /// Overwrite the stored digests and identity with the recomputed ones.
    pub fn seal(&mut self) {
        let (premises, data, identity) = self.compute_digests();
        self.premises_blake3 = premises;
        self.data_blake3 = data;
        self.identity = identity;
    }
}

/// Everything needed to build an export. Term, input, level, mask and
/// condition order are canonicalised; `coefficients` and the row-major
/// `covariance` are aligned with `terms` as given.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportSpec {
    /// Scientific coordinate of the response.
    pub response: ScientificQuantityWire,
    /// Declared inputs.
    pub inputs: Vec<ExportInput>,
    /// Basis terms.
    pub terms: Vec<TermSpec>,
    /// Coefficients aligned with `terms`.
    pub coefficients: Vec<f64>,
    /// Row-major `terms.len()` squared covariance aligned with `terms`.
    pub covariance: Vec<f64>,
    /// Refusal mask.
    pub mask: Vec<MaskRegion>,
}

/// One query value.
#[derive(Clone, Debug, PartialEq)]
pub enum QueryValue {
    /// A numeric quantity value.
    Number(f64),
    /// A categorical quantity level.
    Level(String),
}

/// A query: one value per declared input.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExportQuery {
    /// Values keyed by input `variable_id`.
    pub values: BTreeMap<String, QueryValue>,
}

impl ExportQuery {
    /// Empty query.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a numeric value.
    #[must_use]
    pub fn with_number(mut self, quantity: &str, value: f64) -> Self {
        self.values.insert(quantity.into(), QueryValue::Number(value));
        self
    }

    /// Set a categorical level.
    #[must_use]
    pub fn with_level(mut self, quantity: &str, level: &str) -> Self {
        self.values.insert(quantity.into(), QueryValue::Level(level.into()));
        self
    }
}

/// A point prediction with its model-based standard error.
#[derive(Clone, Debug, PartialEq)]
pub struct PointWithSe {
    /// `b' phi(x)`.
    pub point: f64,
    /// `sqrt(phi' V phi)` from the stored covariance. Not an interval.
    pub model_based_se: f64,
    /// Always [`SE_BASIS`].
    pub se_basis: &'static str,
    /// Always [`CALIBRATION_STATUS`].
    pub calibration: &'static str,
    /// Identity of the export that produced the numbers.
    pub export_identity: String,
}

/// A validated compact export.
#[derive(Clone, Debug, PartialEq)]
pub struct CompactExport {
    body: CompactExportBody,
}

fn check_support(
    support: &InputSupport,
    subject: &str,
    limits: &ExportLimits,
) -> Result<(), ExportRefusal> {
    match support {
        InputSupport::Range { lo, hi } => {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(invalid(
                    antecedent_core::reason_details::compact_export::INVALID_SUPPORT,
                    subject,
                ));
            }
        }
        InputSupport::Levels { levels } => {
            if levels.len() > limits.max_levels {
                return Err(invalid(
                    antecedent_core::reason_details::compact_export::TOO_MANY_LEVELS,
                    subject,
                ));
            }
            if levels.is_empty()
                || levels.iter().any(|level| level.trim().is_empty())
                || levels.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Err(invalid(
                    antecedent_core::reason_details::compact_export::INVALID_SUPPORT,
                    subject,
                ));
            }
        }
    }
    Ok(())
}

fn check_quantity(quantity: &ScientificQuantityWire) -> Result<(), ExportRefusal> {
    ScientificQuantity::try_from(quantity.clone()).map(|_| ()).map_err(|_| {
        invalid(
            antecedent_core::reason_details::compact_export::INVALID_QUANTITY,
            quantity.variable_id.clone(),
        )
    })
}

/// Dimension and count checks that run before any index is trusted.
fn check_shape(body: &CompactExportBody, limits: &ExportLimits) -> Result<(), ExportRefusal> {
    let n = body.terms.len();
    if n == 0 {
        return Err(invalid(antecedent_core::reason_details::compact_export::NO_TERMS, "terms"));
    }
    if n > limits.max_terms {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::TOO_MANY_TERMS,
            n.to_string(),
        ));
    }
    if body.inputs.len() > limits.max_inputs {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::TOO_MANY_INPUTS,
            body.inputs.len().to_string(),
        ));
    }
    if body.mask.len() > limits.max_mask_regions {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::TOO_MANY_MASK_REGIONS,
            body.mask.len().to_string(),
        ));
    }
    if body.coefficients.len() != n {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::DIMENSION_MISMATCH,
            "coefficients",
        ));
    }
    if n.checked_mul(n) != Some(body.covariance.len()) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::DIMENSION_MISMATCH,
            "covariance",
        ));
    }
    Ok(())
}

fn check_inputs(
    body: &CompactExportBody,
    limits: &ExportLimits,
) -> Result<BTreeMap<String, InputSupport>, ExportRefusal> {
    check_quantity(&body.response)?;
    let input_ids: Vec<&String> = body.inputs.iter().map(|i| &i.quantity.variable_id).collect();
    if !canonical_order::is_set(&input_ids) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::INPUTS_NOT_CANONICAL,
            "inputs",
        ));
    }
    let mut supports = BTreeMap::new();
    for input in &body.inputs {
        check_quantity(&input.quantity)?;
        check_support(&input.support, &input.quantity.variable_id, limits)?;
        supports.insert(input.quantity.variable_id.clone(), input.support.clone());
    }
    Ok(supports)
}

fn check_terms(
    body: &CompactExportBody,
    supports: &BTreeMap<String, InputSupport>,
    limits: &ExportLimits,
) -> Result<(), ExportRefusal> {
    if !canonical_order::is_set(&body.terms) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::TERMS_NOT_CANONICAL,
            "terms",
        ));
    }
    let support_of = |quantity: &String| {
        supports.get(quantity).ok_or_else(|| {
            invalid(
                antecedent_core::reason_details::compact_export::UNKNOWN_QUANTITY,
                quantity.clone(),
            )
        })
    };
    for term in &body.terms {
        match term {
            TermSpec::Intercept => {}
            TermSpec::Linear { quantity } | TermSpec::Power { quantity, .. } => {
                if !matches!(support_of(quantity)?, InputSupport::Range { .. }) {
                    return Err(invalid(
                        antecedent_core::reason_details::compact_export::TERM_SUPPORT_MISMATCH,
                        quantity.clone(),
                    ));
                }
                if let TermSpec::Power { degree, .. } = term
                    && !(2..=limits.max_degree).contains(degree)
                {
                    return Err(invalid(
                        antecedent_core::reason_details::compact_export::INVALID_DEGREE,
                        quantity.clone(),
                    ));
                }
            }
            TermSpec::OneHot { quantity, level } => match support_of(quantity)? {
                InputSupport::Levels { levels } => {
                    if !levels.contains(level) {
                        return Err(invalid(
                            antecedent_core::reason_details::compact_export::UNKNOWN_LEVEL,
                            level.clone(),
                        ));
                    }
                }
                InputSupport::Range { .. } => {
                    return Err(invalid(
                        antecedent_core::reason_details::compact_export::TERM_SUPPORT_MISMATCH,
                        quantity.clone(),
                    ));
                }
            },
        }
    }
    Ok(())
}

fn check_covariance(body: &CompactExportBody) -> Result<(), ExportRefusal> {
    let n = body.terms.len();
    if body.coefficients.iter().chain(&body.covariance).any(|value| !value.is_finite()) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::NON_FINITE_VALUE,
            "coefficients_or_covariance",
        ));
    }
    let at = |i: usize, j: usize| body.covariance[i * n + j];
    for i in 0..n {
        if at(i, i) < 0.0 {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::COVARIANCE_NOT_PSD,
                format!("diagonal {i}"),
            ));
        }
        for j in (i + 1)..n {
            let (a, b) = (at(i, j), at(j, i));
            if (a - b).abs() > SYMMETRY_TOLERANCE * (1.0 + a.abs().max(b.abs())) {
                return Err(invalid(
                    antecedent_core::reason_details::compact_export::COVARIANCE_ASYMMETRIC,
                    format!("entry {i},{j}"),
                ));
            }
            let bound = (at(i, i) * at(j, j)).sqrt() * (1.0 + PSD_TOLERANCE);
            if a.abs().max(b.abs()) > bound + f64::MIN_POSITIVE {
                return Err(invalid(
                    antecedent_core::reason_details::compact_export::COVARIANCE_NOT_PSD,
                    format!("entry {i},{j}"),
                ));
            }
        }
    }
    // The diagonal and pairwise bounds are necessary but not sufficient from three
    // dimensions up: the full positive-semidefinite condition is checked below.
    if let Some(pivot) = first_negative_pivot(&body.covariance, n) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::COVARIANCE_NOT_PSD,
            format!("pivot {pivot}"),
        ));
    }
    Ok(())
}

/// Symmetric-pivoted Cholesky elimination of the row-major `n x n` matrix `matrix`
/// (symmetrized first). Returns the step at which the Schur complement acquires a diagonal
/// below `-tolerance`, which certifies a negative eigenvalue beyond rounding, or `None` when
/// the matrix is positive semidefinite to the tolerance. Singular matrices pass: once the
/// largest remaining diagonal is within the tolerance of zero the rest of the Schur
/// complement is zero to that tolerance (a PSD matrix bounds each entry by the geometric mean
/// of its diagonals) and the elimination stops.
#[allow(
    clippy::needless_range_loop,
    reason = "the calculation follows the retained matrix indexing"
)]
fn first_negative_pivot(matrix: &[f64], n: usize) -> Option<usize> {
    let mut a: Vec<f64> = (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            0.5 * (matrix[i * n + j] + matrix[j * n + i])
        })
        .collect();
    let scale = (0..n).map(|i| a[i * n + i]).fold(0.0_f64, f64::max);
    let tolerance = PSD_TOLERANCE * scale * f64::from(u32::try_from(n).unwrap_or(u32::MAX));
    let mut order: Vec<usize> = (0..n).collect();
    for step in 0..n {
        // Largest remaining diagonal is the pivot; any remaining diagonal below
        // -tolerance already certifies a negative eigenvalue.
        let (mut best, mut best_value) = (step, f64::NEG_INFINITY);
        for k in step..n {
            let d = a[order[k] * n + order[k]];
            if d < -tolerance {
                return Some(step);
            }
            if d > best_value {
                (best, best_value) = (k, d);
            }
        }
        if best_value <= tolerance {
            return None;
        }
        order.swap(step, best);
        let p = order[step];
        for r in (step + 1)..n {
            let (i, factor) = (order[r], a[order[r] * n + p] / best_value);
            if factor == 0.0 {
                continue;
            }
            for c in (step + 1)..n {
                let j = order[c];
                a[i * n + j] -= factor * a[p * n + j];
            }
        }
    }
    None
}

fn check_region(
    region: &MaskRegion,
    supports: &BTreeMap<String, InputSupport>,
    limits: &ExportLimits,
) -> Result<(), ExportRefusal> {
    if region.id.trim().is_empty() {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::INVALID_MASK_REGION,
            region.id.clone(),
        ));
    }
    if region.conditions.is_empty() {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::EMPTY_MASK_REGION,
            region.id.clone(),
        ));
    }
    if !canonical_order::is_set(
        &region.conditions.iter().map(|c| &c.quantity).collect::<Vec<&String>>(),
    ) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::MASK_NOT_CANONICAL,
            region.id.clone(),
        ));
    }
    for condition in &region.conditions {
        let declared = supports.get(&condition.quantity).ok_or_else(|| {
            invalid(
                antecedent_core::reason_details::compact_export::UNKNOWN_QUANTITY,
                condition.quantity.clone(),
            )
        })?;
        check_support(&condition.within, &region.id, limits)?;
        match (&condition.within, declared) {
            (InputSupport::Range { .. }, InputSupport::Range { .. }) => {}
            (InputSupport::Levels { levels: chosen }, InputSupport::Levels { levels: all }) => {
                if chosen.iter().any(|level| !all.contains(level)) {
                    return Err(invalid(
                        antecedent_core::reason_details::compact_export::UNKNOWN_LEVEL,
                        region.id.clone(),
                    ));
                }
            }
            _ => {
                return Err(invalid(
                    antecedent_core::reason_details::compact_export::MASK_SUPPORT_MISMATCH,
                    condition.quantity.clone(),
                ));
            }
        }
    }
    Ok(())
}

fn check_mask(
    body: &CompactExportBody,
    supports: &BTreeMap<String, InputSupport>,
    limits: &ExportLimits,
) -> Result<(), ExportRefusal> {
    if !canonical_order::is_set(&body.mask.iter().map(|r| &r.id).collect::<Vec<&String>>()) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::MASK_NOT_CANONICAL,
            "mask",
        ));
    }
    body.mask.iter().try_for_each(|region| check_region(region, supports, limits))
}

fn check_semantics(body: &CompactExportBody, limits: &ExportLimits) -> Result<(), ExportRefusal> {
    if body.scope != ExportScope::declared() {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::SCOPE_MISMATCH,
            "scope",
        ));
    }
    let supports = check_inputs(body, limits)?;
    check_terms(body, &supports, limits)?;
    check_covariance(body)?;
    check_mask(body, &supports, limits)
}

fn check_input_value(input: &ExportInput, query: &ExportQuery) -> Result<(), ExportRefusal> {
    let name = &input.quantity.variable_id;
    let value = query.values.get(name).ok_or_else(|| {
        invalid(antecedent_core::reason_details::compact_export::MISSING_QUANTITY, name.clone())
    })?;
    match (&input.support, value) {
        (InputSupport::Range { lo, hi }, QueryValue::Number(x)) => {
            if !x.is_finite() {
                Err(invalid(
                    antecedent_core::reason_details::compact_export::NON_FINITE_INPUT,
                    name.clone(),
                ))
            } else if x < lo || x > hi {
                Err(invalid(
                    antecedent_core::reason_details::compact_export::OUT_OF_SUPPORT,
                    name.clone(),
                ))
            } else {
                Ok(())
            }
        }
        (InputSupport::Levels { levels }, QueryValue::Level(level)) => {
            if levels.contains(level) {
                Ok(())
            } else {
                Err(invalid(
                    antecedent_core::reason_details::compact_export::OUT_OF_SUPPORT,
                    name.clone(),
                ))
            }
        }
        _ => Err(invalid(
            antecedent_core::reason_details::compact_export::QUERY_TYPE_MISMATCH,
            name.clone(),
        )),
    }
}

fn region_matches(region: &MaskRegion, query: &ExportQuery) -> bool {
    region.conditions.iter().all(|condition| {
        match (&condition.within, query.values.get(&condition.quantity)) {
            (InputSupport::Range { lo, hi }, Some(QueryValue::Number(x))) => x >= lo && x <= hi,
            (InputSupport::Levels { levels }, Some(QueryValue::Level(level))) => {
                levels.contains(level)
            }
            _ => false,
        }
    })
}

fn number_of(query: &ExportQuery, quantity: &str) -> Result<f64, ExportRefusal> {
    match query.values.get(quantity) {
        Some(QueryValue::Number(x)) => Ok(*x),
        _ => Err(invalid(
            antecedent_core::reason_details::compact_export::QUERY_TYPE_MISMATCH,
            quantity,
        )),
    }
}

fn basis_row(terms: &[TermSpec], query: &ExportQuery) -> Result<Vec<f64>, ExportRefusal> {
    terms
        .iter()
        .map(|term| match term {
            TermSpec::Intercept => Ok(1.0),
            TermSpec::Linear { quantity } => number_of(query, quantity),
            TermSpec::Power { quantity, degree } => number_of(query, quantity)
                .map(|x| x.powi(i32::try_from(*degree).unwrap_or(i32::MAX))),
            TermSpec::OneHot { quantity, level } => match query.values.get(quantity) {
                Some(QueryValue::Level(chosen)) => Ok(if chosen == level { 1.0 } else { 0.0 }),
                _ => Err(invalid(
                    antecedent_core::reason_details::compact_export::QUERY_TYPE_MISMATCH,
                    quantity.clone(),
                )),
            },
        })
        .collect()
}

/// Evaluate from the stored fields only: support, then mask, then the basis.
fn evaluate_body(
    body: &CompactExportBody,
    query: &ExportQuery,
) -> Result<PointWithSe, ExportRefusal> {
    let known = |name: &str| body.inputs.iter().any(|input| input.quantity.variable_id == name);
    if let Some(extra) = query.values.keys().find(|key| !known(key.as_str())) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::UNKNOWN_QUANTITY,
            extra.clone(),
        ));
    }
    for input in &body.inputs {
        check_input_value(input, query)?;
    }
    if let Some(region) = body.mask.iter().find(|region| region_matches(region, query)) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::MASKED_REGION,
            region.id.clone(),
        ));
    }
    let phi = basis_row(&body.terms, query)?;
    let n = phi.len();
    let point: f64 = body.coefficients.iter().zip(&phi).map(|(b, p)| b * p).sum();
    let variance: f64 = body
        .covariance
        .chunks_exact(n.max(1))
        .zip(&phi)
        .map(|(row, pi)| pi * row.iter().zip(&phi).map(|(v, pj)| v * pj).sum::<f64>())
        .sum();
    let scale: f64 = body.covariance.iter().step_by(n + 1).zip(&phi).map(|(v, p)| v * p * p).sum();
    if variance < -NEGATIVE_VARIANCE_TOLERANCE * (1.0 + scale.abs()) {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::NEGATIVE_VARIANCE,
            "phi_v_phi",
        ));
    }
    let se = variance.max(0.0).sqrt();
    if !point.is_finite() || !se.is_finite() {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::NON_FINITE_RESULT,
            "evaluation",
        ));
    }
    Ok(PointWithSe {
        point,
        model_based_se: se,
        se_basis: SE_BASIS,
        calibration: CALIBRATION_STATUS,
        export_identity: body.identity.clone(),
    })
}

fn canonical_support(support: &mut InputSupport) {
    if let InputSupport::Levels { levels } = support {
        *levels = canonical_order::multiset(std::mem::take(levels));
    }
}

fn verify_body(
    body: &CompactExportBody,
    limits: &ExportLimits,
    expected_identity: &str,
) -> Result<(), ExportRefusal> {
    if body.version != COMPACT_EXPORT_VERSION {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::UNSUPPORTED_VERSION,
            body.version.to_string(),
        ));
    }
    check_shape(body, limits)?;
    let (premises, data, identity) = body.compute_digests();
    if body.premises_blake3 != premises {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::PREMISES_DIGEST_MISMATCH,
            "premises_blake3",
        ));
    }
    if body.data_blake3 != data {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::DATA_DIGEST_MISMATCH,
            "data_blake3",
        ));
    }
    if body.identity != identity {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::IDENTITY_MISMATCH,
            "identity",
        ));
    }
    if body.identity != expected_identity {
        return Err(invalid(
            antecedent_core::reason_details::compact_export::IDENTITY_UNEXPECTED,
            expected_identity,
        ));
    }
    check_semantics(body, limits)
}

impl CompactExport {
    /// Validate a specification, canonicalise its order and seal its identity.
    ///
    /// The covariance must be finite, symmetric, with a nonnegative diagonal and
    /// every off-diagonal within the Cauchy-Schwarz bound (necessary conditions
    /// for positive semidefiniteness; a full factorisation is not attempted).
    ///
    /// # Errors
    /// A malformed term, support, mask, quantity or covariance refuses.
    pub fn build(spec: ExportSpec) -> Result<Self, ExportRefusal> {
        let limits = ExportLimits::default();
        let n = spec.terms.len();
        if spec.coefficients.len() != n {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::DIMENSION_MISMATCH,
                "coefficients",
            ));
        }
        if n.checked_mul(n) != Some(spec.covariance.len()) {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::DIMENSION_MISMATCH,
                "covariance",
            ));
        }
        let order = canonical_order::by_unique_key((0..n).collect::<Vec<usize>>(), |&i| {
            spec.terms[i].clone()
        })
        .map_err(|_| {
            invalid(antecedent_core::reason_details::compact_export::DUPLICATE_TERM, "terms")
        })?;
        let source = &spec.covariance;
        let covariance: Vec<f64> =
            order.iter().flat_map(|&i| order.iter().map(move |&j| source[i * n + j])).collect();
        let mut inputs =
            canonical_order::by_unique_key(spec.inputs, |input| input.quantity.variable_id.clone())
                .map_err(|_| {
                    invalid(
                        antecedent_core::reason_details::compact_export::INPUTS_NOT_CANONICAL,
                        "inputs",
                    )
                })?;
        for input in &mut inputs {
            canonical_support(&mut input.support);
        }
        let mut mask = spec.mask;
        for region in &mut mask {
            region.conditions.iter_mut().for_each(|c| canonical_support(&mut c.within));
            region.conditions =
                canonical_order::by_unique_key(std::mem::take(&mut region.conditions), |c| {
                    c.quantity.clone()
                })
                .map_err(|_| {
                    invalid(
                        antecedent_core::reason_details::compact_export::MASK_NOT_CANONICAL,
                        "mask",
                    )
                })?;
        }
        let mask =
            canonical_order::by_unique_key(mask, |region| region.id.clone()).map_err(|_| {
                invalid(antecedent_core::reason_details::compact_export::MASK_NOT_CANONICAL, "mask")
            })?;
        let mut body = CompactExportBody {
            version: COMPACT_EXPORT_VERSION,
            response: spec.response,
            inputs,
            terms: order.iter().map(|&i| spec.terms[i].clone()).collect(),
            coefficients: order.iter().map(|&i| spec.coefficients[i]).collect(),
            covariance,
            mask,
            scope: ExportScope::declared(),
            premises_blake3: String::new(),
            data_blake3: String::new(),
            identity: String::new(),
        };
        check_shape(&body, &limits)?;
        check_semantics(&body, &limits)?;
        body.seal();
        Ok(Self { body })
    }

    /// The stored, validated body.
    #[must_use]
    pub fn body(&self) -> &CompactExportBody {
        &self.body
    }

    /// The identity a consumer retains to verify the artifact.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.body.identity
    }

    /// Point prediction and model-based standard error at a query.
    ///
    /// # Errors
    /// Out-of-support, masked, missing, unknown, mistyped or non-finite queries
    /// refuse with a `compact_export.*` detail; nothing is extrapolated.
    pub fn evaluate(&self, query: &ExportQuery) -> Result<PointWithSe, ExportRefusal> {
        evaluate_body(&self.body, query)
    }

    /// Serialize through the checksummed sectioned container.
    ///
    /// # Errors
    /// A blank artifact id, an oversized payload or an encoding failure refuses.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, ExportRefusal> {
        if artifact_id.trim().is_empty() {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::MISSING_ARTIFACT_ID,
                "artifact_id",
            ));
        }
        let payload = to_cbor(&self.body).map_err(|error| io_refusal(&error))?;
        let descriptor = section_descriptor_with_policy(
            COMPACT_EXPORT_SECTION,
            "application/cbor",
            &payload,
            CompressPolicy::Never,
        );
        let library_version = SemanticVersion::from_crate_version(env!("CARGO_PKG_VERSION"))
            .map_err(|error| io_refusal(&error))?;
        let encoded = EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: crate::migrate::STABLE_FORMAT,
                minimum_reader_version: crate::migrate::STABLE_FORMAT,
                artifact_kind: ArtifactKind::Other(COMPACT_EXPORT_ARTIFACT_KIND.into()),
                library_version,
                artifact_id: artifact_id.into(),
                sections: vec![descriptor],
                provenance: ProvenanceWire { note: "compact_runtime_export".into() },
            },
            sections: vec![SectionBytes::new(COMPACT_EXPORT_SECTION, payload)],
        };
        let mut bytes = Vec::new();
        encoded.write_to(&mut bytes).map_err(|error| io_refusal(&error))?;
        if bytes.len() > ExportLimits::default().max_bytes {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::OVERSIZED,
                bytes.len().to_string(),
            ));
        }
        Ok(bytes)
    }

    /// Independent verifier: decode with bounded sizes, recompute the digests
    /// and identity from the stored fields, require the consumer's retained
    /// identity, then validate support, mask, basis and covariance.
    ///
    /// # Errors
    /// Oversized claims, unknown versions, a tampered coefficient, covariance,
    /// term, support, mask or scope (even when the container is resealed), an
    /// identity other than `expected_identity`, or a malformed body refuse.
    pub fn consume(
        bytes: &[u8],
        limits: &ExportLimits,
        expected_identity: &str,
    ) -> Result<Self, ExportRefusal> {
        Self::consume_inner(bytes, limits, Some(expected_identity))
    }

    /// Validate a candidate compact model before a bundle binds its verified identity.
    ///
    /// # Errors
    /// Malformed model declarations, mismatched payload digests or exceeded bounds.
    #[doc(hidden)]
    pub fn inspect_for_bundle(bytes: &[u8], limits: &ExportLimits) -> Result<Self, ExportRefusal> {
        Self::consume_inner(bytes, limits, None)
    }

    fn consume_inner(
        bytes: &[u8],
        limits: &ExportLimits,
        expected_identity: Option<&str>,
    ) -> Result<Self, ExportRefusal> {
        if bytes.len() > limits.max_bytes {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::OVERSIZED,
                bytes.len().to_string(),
            ));
        }
        let mut reader = ArtifactReader::open_seek_with_limits(
            std::io::Cursor::new(bytes),
            ContainerLimits::for_declared_size_check(limits.max_bytes),
        )
        .map_err(|error| io_refusal(&error))?;
        let (layout_ok, declared) = {
            let manifest = reader.manifest();
            let layout_ok = manifest.artifact_kind
                == ArtifactKind::Other(COMPACT_EXPORT_ARTIFACT_KIND.into())
                && manifest.sections.len() == 1
                && manifest.sections[0].id == COMPACT_EXPORT_SECTION;
            let declared = manifest
                .sections
                .iter()
                .try_fold(0u64, |total, section| total.checked_add(section.uncompressed_size));
            (layout_ok, declared)
        };
        if !layout_ok {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::LAYOUT_INVALID,
                "manifest",
            ));
        }
        if crate::error::declared_exceeds_usize_limit(declared, limits.max_bytes) {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::OVERSIZED,
                "declared_uncompressed_size",
            ));
        }
        let section =
            reader.load_section(COMPACT_EXPORT_SECTION).map_err(|error| io_refusal(&error))?;
        if section.as_bytes().len() > limits.max_bytes {
            return Err(invalid(
                antecedent_core::reason_details::compact_export::OVERSIZED,
                "section",
            ));
        }
        let body: CompactExportBody =
            from_cbor(section.as_bytes()).map_err(|error| io_refusal(&error))?;
        verify_body(&body, limits, expected_identity.unwrap_or(&body.identity))?;
        Ok(Self { body })
    }

    /// As [`Self::consume`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        limits: &ExportLimits,
        expected_identity: &str,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, ExportRefusal> {
        crate::retained_artifact::bind_retained_artifact(bytes, retained)
            .map_err(|error| io_refusal(&error))?;
        Self::consume(bytes, limits, expected_identity)
    }
}

#[cfg(test)]
mod psd_tests {
    use super::first_negative_pivot;

    #[test]
    fn a_unit_diagonal_matrix_with_strongly_negative_correlations_is_not_psd() {
        let m = [1.0, -0.9, -0.9, -0.9, 1.0, -0.9, -0.9, -0.9, 1.0];
        // Eliminating the first row leaves diagonals 0.19 and an off-diagonal of -1.71, so the
        // Schur complement's last diagonal is 0.19 - 1.71^2 / 0.19 < 0 at the third pivot.
        assert_eq!(first_negative_pivot(&m, 3), Some(2));
    }

    #[test]
    fn singular_and_diagonal_matrices_pass() {
        // Rank one: v v' with v = (1, 2, 3).
        let v = [1.0_f64, 2.0, 3.0];
        let rank_one: Vec<f64> = (0..9).map(|k| v[k / 3] * v[k % 3]).collect();
        assert!(first_negative_pivot(&rank_one, 3).is_none());
        assert!(first_negative_pivot(&[0.0; 4], 2).is_none());
        assert!(first_negative_pivot(&[2.0, 0.0, 0.0, 0.5], 2).is_none());
    }
}

#[cfg(test)]
mod identity_site_tests {
    use super::*;
    use crate::identity_site_laws::set_laws;

    fn quantity(id: &str, role: &str, units: &str) -> ScientificQuantityWire {
        ScientificQuantityWire {
            version: 1,
            variable_id: id.into(),
            variable_name: id.into(),
            role: role.into(),
            units: units.into(),
            population_id: "target".into(),
            regime_id: "observed".into(),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    fn dose() -> ExportInput {
        ExportInput {
            quantity: quantity("x", "treatment", "mg"),
            support: InputSupport::Range { lo: 0.0, hi: 10.0 },
        }
    }

    fn group(levels: &[&str]) -> ExportInput {
        ExportInput {
            quantity: quantity("g", "covariate", "category"),
            support: InputSupport::Levels {
                levels: levels.iter().map(|level| (*level).to_owned()).collect(),
            },
        }
    }

    /// A spec over `(term, coefficient, variance)` with a diagonal covariance, so each term
    /// carries its own row and column through any permutation.
    fn spec(terms: &[(TermSpec, f64, f64)], inputs: Vec<ExportInput>) -> ExportSpec {
        let n = terms.len();
        let mut covariance = vec![0.0; n * n];
        for (index, term) in terms.iter().enumerate() {
            covariance[index * n + index] = term.2;
        }
        ExportSpec {
            response: quantity("y", "outcome", "mmHg"),
            inputs,
            terms: terms.iter().map(|term| term.0.clone()).collect(),
            coefficients: terms.iter().map(|term| term.1).collect(),
            covariance,
            mask: vec![],
        }
    }

    fn identity(spec: ExportSpec) -> Option<String> {
        CompactExport::build(spec).ok().map(|export| export.body().identity.clone())
    }

    #[test]
    fn fa7_compact_wire_fields_match_independent_bounded_representations() {
        use crate::quantity_wire::QuantityConditionWire;
        let condition = |variable: &str, value: &str| QuantityConditionWire {
            variable_id: variable.into(),
            value_id: value.into(),
        };
        let mut quantities = Vec::new();
        for pairs in [
            vec![],
            vec![condition("a", "1")],
            vec![condition("a", "2")],
            vec![condition("a", "1"), condition("b", "2")],
            vec![condition("b", "2"), condition("a", "1")],
            vec![condition("a", "2"), condition("b", "1")],
            vec![condition("a", "1"), condition("a", "1")],
        ] {
            let mut q = quantity("y", "outcome", "mmHg");
            q.conditioning = pairs;
            quantities.push(q);
        }
        let quantity_hash = |q: &ScientificQuantityWire| {
            let mut writer = CanonicalWriter::new("test.compact.quantity");
            hash_quantity(&mut writer, q);
            writer.finish_hex()
        };
        for a in &quantities {
            for b in &quantities {
                // The raw wire preserves ordered pairs; validation of canonical admission
                // is outside this low-level writer's scope.
                assert_eq!(quantity_hash(a) == quantity_hash(b), a == b);
            }
        }
        let supports = [
            InputSupport::Range { lo: 0.0, hi: 1.0 },
            InputSupport::Range { lo: 0.0, hi: 2.0 },
            InputSupport::Levels { levels: vec![] },
            InputSupport::Levels { levels: vec!["a".into(), "b".into()] },
            InputSupport::Levels { levels: vec!["b".into(), "a".into()] },
            InputSupport::Levels { levels: vec!["a".into(), "a".into()] },
        ];
        let support_hash = |support: &InputSupport| {
            let mut writer = CanonicalWriter::new("test.compact.support");
            hash_support(&mut writer, support);
            writer.finish_hex()
        };
        for a in &supports {
            for b in &supports {
                assert_eq!(support_hash(a) == support_hash(b), a == b);
            }
        }
    }

    #[test]
    fn fa7_compact_data_and_premises_preserve_distinct_ordered_fields() {
        let terms = [
            (TermSpec::Intercept, 1.0, 0.04),
            (TermSpec::Linear { quantity: "x".into() }, 2.0, 0.01),
            (TermSpec::Power { quantity: "x".into(), degree: 2 }, -0.5, 0.0004),
        ];
        let base = CompactExport::build(spec(&terms, vec![dose()])).unwrap().body().clone();
        let mut bodies = vec![base.clone()];
        for i in 0..base.coefficients.len() {
            let mut changed = base.clone();
            changed.coefficients[i] += 0.125;
            bodies.push(changed);
        }
        for i in 0..base.covariance.len() {
            let mut changed = base.clone();
            changed.covariance[i] += 0.25;
            bodies.push(changed);
        }
        for a in &bodies {
            for b in &bodies {
                let expected_equal =
                    a.coefficients == b.coefficients && a.covariance == b.covariance;
                assert_eq!(a.data_digest() == b.data_digest(), expected_equal);
                assert_eq!(a.premises_digest(), b.premises_digest());
            }
        }
        let mut variants = vec![base.clone()];
        let mut changed = base.clone();
        changed.response.units = "seconds".into();
        variants.push(changed);
        let mut changed = base.clone();
        changed.inputs[0].support = InputSupport::Range { lo: 0.0, hi: 9.0 };
        variants.push(changed);
        let mut changed = base.clone();
        changed.terms.swap(0, 1);
        variants.push(changed);
        let mut changed = base.clone();
        changed.mask.push(MaskRegion {
            id: "restricted".into(),
            conditions: vec![MaskCondition {
                quantity: "x".into(),
                within: InputSupport::Range { lo: 2.0, hi: 3.0 },
            }],
        });
        variants.push(changed);
        let mut changed = base.clone();
        changed.scope.point.push('!');
        variants.push(changed);
        for a in &variants {
            for b in &variants {
                let expected_equal = a.response == b.response
                    && a.inputs == b.inputs
                    && a.terms == b.terms
                    && a.mask == b.mask
                    && a.scope == b.scope;
                assert_eq!(a.premises_digest() == b.premises_digest(), expected_equal);
                assert_eq!(a.data_digest(), b.data_digest());
            }
        }
    }

    /// Site `io_core.compact_export.CompactExport.build`: terms (with their coefficients and
    /// covariance rows), inputs and categorical levels are sets; a repeated term, input or
    /// level is refused.
    #[test]
    fn site_compact_export_terms_inputs_and_levels_are_sets() {
        let terms = [
            (TermSpec::Intercept, 1.0, 0.04),
            (TermSpec::Linear { quantity: "x".into() }, 2.0, 0.01),
            (TermSpec::Power { quantity: "x".into(), degree: 2 }, -0.5, 0.0004),
        ];
        set_laws(&terms, |items| identity(spec(items, vec![dose()])));
        let with_group = [
            (TermSpec::Intercept, 1.0, 0.04),
            (TermSpec::Linear { quantity: "x".into() }, 2.0, 0.01),
            (TermSpec::OneHot { quantity: "g".into(), level: "b".into() }, 0.5, 0.09),
        ];
        crate::identity_site_laws::set_laws_restricted(
            &[dose(), group(&["a", "b", "c"])],
            |items| identity(spec(&with_group, items.to_vec())),
        );
        set_laws(&["a", "b", "c"], |items| identity(spec(&with_group, vec![dose(), group(items)])));
        let mut changed_group = group(&["a", "b", "c"]);
        changed_group.quantity.units = "changed units".into();
        assert_ne!(
            identity(spec(&with_group, vec![dose(), group(&["a", "b", "c"])])).unwrap(),
            identity(spec(&with_group, vec![dose(), changed_group])).unwrap()
        );
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn compact_export_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // CompactExport::consume_expecting
        assert_eq!(
            format!(
                "{:?}",
                CompactExport::consume_expecting(bytes, &ExportLimits::default(), "", &retained)
                    .err()
            ),
            format!("{:?}", CompactExport::consume(bytes, &ExportLimits::default(), "").err()),
        );
        let refused = format!(
            "{:?}",
            CompactExport::consume_expecting(bytes, &ExportLimits::default(), "", &other).err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
