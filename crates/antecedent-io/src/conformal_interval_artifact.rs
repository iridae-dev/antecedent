//! Replay artifact of a conformal interval for a predictive law.
//!
//! One checksummed CBOR document holding everything the interval was calibrated from: the
//! method and its declared parameters, the level, the identity of the law the interval applies
//! to, the target it is about, the values each calibration law declared (its means, or its
//! quantiles at two levels), the realised calibration outcomes, the identities of the
//! calibration observations and of what the law was fitted on, the values each test law
//! declared, the content digest of every law, an optional coverage record the interval was
//! annotated with, and the intervals computed. It also records what admitted the laws: the
//! identity of the calibration laws and of the test laws, which fixed predictor the laws were
//! read through, the reading and regime the test laws declare, and the obligations the interval
//! stands on (the premise of its variant and every assumption declared on the test laws).
//!
//! A consumer trusts none of the stored results. It refuses a changed seal, rechecks that the
//! calibration observations share none with the fitting observations (an overlap, or one that
//! cannot be decided, is refused as it was when the interval was made), recalibrates from the
//! stored values with the same code the producer ran and refuses unless every stored interval,
//! rank, count and bound is reproduced bit for bit. A consumer that retained the identity of the
//! interval independently refuses a consistently resealed interval of another law or other
//! observations.
//!
//! The artifact stores the values the laws declared, not the laws: the law identity binds the
//! interval to the law, and the content digest of each law lets a holder of the laws check that
//! they are the ones that supplied the values.
//!
//! What this does **not** say: the standing of the interval's coverage. An interval is reported
//! as not measured unless a coverage record at its own coordinate was supplied; no assessment
//! of the law and no replay of the calibration stands in for that measurement.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::CoverageRecord;
use antecedent_core::{ExecutionContext, SemanticDigest, blake3_hex};
use antecedent_stats::conformal::CoverageBound;
use antecedent_validate::conformal_admission::{PredictorSource, premise_kind};
use antecedent_validate::conformal_interval::{
    AdaptiveSummary, ConformalIntervalError, ConformalMethod, ConformalOutcome, IntervalBounds,
    IntervalShape, LawValues, calibrate, check_calibration_disjoint, detail,
};
use antecedent_validate::predictive_assessment::{
    FitDeclaration, Horizon, ObservationKey, PredictiveTarget,
};
use serde::{Deserialize, Serialize};

use crate::IoError;
use crate::predictive_assessment_artifact::TargetWire;

/// The artifact major version.
pub const CONFORMAL_INTERVAL_ARTIFACT_VERSION: u16 = 1;
/// The feature marker of the accepted format.
pub const CONFORMAL_INTERVAL_ARTIFACT_FEATURE: &str = "conformal_interval_v1";
/// The artifact kind; a different kind is a different artifact.
pub const CONFORMAL_INTERVAL_ARTIFACT_KIND: &str = "conformal_interval_v1";

const SEAL_TAG: &str = "conformal_interval_seal_v1";
const IDENTITY_TAG: &str = "conformal_interval_identity_v1";
const PROGRAM_TAG: &str = "antecedent.conformal_interval.program.v1";

fn refused(error: &ConformalIntervalError) -> IoError {
    IoError::Refused { code: error.code, message: format!("{}: {}", error.detail, error.message) }
}

fn refuse_with(code: &'static str, detail: &'static str, message: impl Into<String>) -> IoError {
    IoError::Refused { code, message: format!("{detail}: {}", message.into()) }
}

fn invalid(message: impl Into<String>) -> IoError {
    refuse_with(
        antecedent_core::reason_code!("invalid_argument"),
        detail::INVALID_ARTIFACT,
        message,
    )
}

// -- the plain record -----------------------------------------------------------------------

/// Everything an interval is calibrated from, in plain types: the input of a replay.
#[derive(Clone, Debug, PartialEq)]
pub struct ConformalIntervalRecord {
    /// The method and its declared parameters.
    pub method: ConformalMethod,
    /// The miscoverage level, strictly inside `(0, 1)`.
    pub alpha: f64,
    /// The identity of the law the interval applies to: the identity of the test laws.
    pub law_identity: SemanticDigest,
    /// The digest of the law's declaration.
    pub declaration: SemanticDigest,
    /// The identity of the calibration laws.
    pub calibration_identity: SemanticDigest,
    /// The fixed predictor every law was read through.
    pub predictor: PredictorSource,
    /// The reading the test laws declare (the name of the reading kind).
    pub reading: String,
    /// The identity of the regime the test laws declare.
    pub regime: SemanticDigest,
    /// The obligations the interval stands on, as kind and digest, sorted without repeats.
    pub obligations: Vec<(String, SemanticDigest)>,
    /// The quantity, horizon, population and units the interval is about.
    pub target: PredictiveTarget,
    /// What each calibration law declared.
    pub calibration: LawValues,
    /// The realised outcome of each calibration observation.
    pub outcomes: Vec<f64>,
    /// The ledger identity of each calibration observation.
    pub calibration_keys: Vec<ObservationKey>,
    /// What the law was fitted on.
    pub fit: FitDeclaration,
    /// What each test law declared.
    pub test: LawValues,
    /// The content digest of each calibration law, in order.
    pub calibration_law_digests: Vec<SemanticDigest>,
    /// The content digest of each test law, in order.
    pub test_law_digests: Vec<SemanticDigest>,
    /// The coverage record the interval was annotated with, when one was supplied.
    pub coverage_record: Option<CoverageRecord>,
}

// These synthetic identities depend only on the index and domain tag. Retain
// at most 16,384 keys, in lazily populated blocks. No observations, user
// keys, outcomes or laws are stored. Small requests use the scalar path.
const BLOCK: usize = 64;
struct KeyBlock {
    keys: [ObservationKey; BLOCK],
    encoded: Vec<u8>,
}
static BLOCKS: [std::sync::OnceLock<Box<KeyBlock>>; 256] =
    [const { std::sync::OnceLock::new() }; 256];

fn fixed_key(index: usize) -> ObservationKey {
    ObservationKey::from_bytes(
        antecedent_core::CanonicalWriter::new("antecedent.declared_law.calibration")
            .word(index as u64)
            .finish(),
    )
}

/// Deterministic observation keys for the fixed Gaussian split entry point.
#[doc(hidden)]
#[must_use]
pub fn fixed_split_keys(rows: usize) -> Vec<ObservationKey> {
    let mut keys = Vec::with_capacity(rows);
    let blocks = if rows < BLOCK { 0 } else { rows.div_ceil(BLOCK) };
    for (i, slot) in BLOCKS.iter().take(blocks).enumerate() {
        let block = slot.get_or_init(|| {
            let keys = std::array::from_fn(|j| fixed_key(i * BLOCK + j));
            let mut out = InputCbor(Vec::with_capacity(BLOCK * 66));
            out.digest_body(keys.iter().map(ObservationKey::as_bytes));
            Box::new(KeyBlock { keys, encoded: out.0 })
        });
        keys.extend_from_slice(&block.keys[..BLOCK.min(rows - keys.len())]);
    }
    keys.extend((keys.len()..rows).map(fixed_key));
    keys
}

// The v1 identity preimages are definite-length CBOR tuples. A digest is
// an array of 32 unsigned integers, *not* a byte string. Keep Serde for
// all other fields and write these large fixed-width lists directly.
struct InputCbor(Vec<u8>);

impl InputCbor {
    fn new() -> Self {
        // Both domains have ten common fields and one nested input tuple.
        Self(vec![0x80 | 0x0b])
    }

    fn field(&mut self, value: impl Serialize) -> Result<(), IoError> {
        ciborium::into_writer(&value, &mut self.0).map_err(IoError::cbor_encode)
    }

    fn digests<'a>(
        &mut self,
        rows: impl ExactSizeIterator<Item = &'a [u8; 32]>,
    ) -> Result<(), IoError> {
        self.digest_header(rows.len())?;
        self.digest_body(rows);
        Ok(())
    }

    fn keys(&mut self, keys: &[ObservationKey]) -> Result<(), IoError> {
        self.digest_header(keys.len())?;
        let mut rest = keys;
        for slot in BLOCKS.iter().take(keys.len() / BLOCK) {
            let Some(block) = slot.get() else { break };
            let (chunk, tail) = rest.split_at(BLOCK);
            // Even when a fixed call populated the cache, ordinary records
            // and replay may have unrelated keys. Verify every digest.
            if chunk != block.keys {
                break;
            }
            self.0.extend_from_slice(&block.encoded);
            rest = tail;
        }
        self.digest_body(rest.iter().map(ObservationKey::as_bytes));
        Ok(())
    }

    // CBOR uses the shortest exact floating representation. A finite value
    // that cannot round-trip through f32 must be written as binary64.
    #[allow(clippy::cast_possible_truncation, reason = "exact representability test")]
    fn outcomes(&mut self, values: &[f64]) -> Result<(), IoError> {
        self.array_header(values.len())?;
        self.0.reserve(values.len().saturating_mul(9));
        for &value in values {
            if value.is_finite() && f64::from(value as f32).to_bits() != value.to_bits() {
                self.0.push(0xfb);
                self.0.extend_from_slice(&value.to_be_bytes());
            } else {
                self.field(value)?;
            }
        }
        Ok(())
    }

    fn array_header(&mut self, count: usize) -> Result<(), IoError> {
        // A definite array length and an unsigned integer share the same
        // argument encoding. Only the major type differs.
        let header = self.0.len();
        self.field(count)?;
        self.0[header] |= 0x80;
        Ok(())
    }

    fn digest_header(&mut self, count: usize) -> Result<(), IoError> {
        self.array_header(count)?;
        self.0.reserve(count.saturating_mul(66));
        Ok(())
    }

    fn digest_body<'a>(&mut self, rows: impl Iterator<Item = &'a [u8; 32]>) {
        // A digest occupies two header bytes and one or two bytes per
        // integer. Reuse its exact encoding across consecutive equal rows.
        let mut encoded = [0_u8; 66];
        encoded[..2].copy_from_slice(&[0x98, 32]);
        let mut len = 0;
        let mut previous = None;
        for digest in rows {
            if previous != Some(digest) {
                len = 2;
                for &byte in digest {
                    // For a small integer the byte overwrites the extra marker.
                    encoded[len] = 0x18;
                    len += usize::from(byte >= 24);
                    encoded[len] = byte;
                    len += 1;
                }
                previous = Some(digest);
            }
            self.0.extend_from_slice(&encoded[..len]);
        }
    }
}

// The fixed split question ends with deterministic keys, NotFitted, the
// repeated content digest, its single test copy and no coverage annotation.
// Only cache this exact suffix. All metadata and outcomes precede it and
// are hashed afresh. Different CBOR widths change the absolute offsets.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SuffixKey {
    rows: usize,
    digest: SemanticDigest,
    prefix_len: usize,
}

impl SuffixKey {
    fn of(record: &ConformalIntervalRecord, prefix_len: usize) -> Option<Self> {
        let rows = record.calibration_keys.len();
        let [digest] = record.test_law_digests.as_slice() else { return None };
        if !(256..=BLOCK * BLOCKS.len()).contains(&rows)
            || !matches!(record.fit, FitDeclaration::NotFitted)
            || record.coverage_record.is_some()
            || record.calibration_law_digests.len() != rows
            || !record.calibration_law_digests.iter().all(|d| d == digest)
        {
            return None;
        }
        for (i, chunk) in record.calibration_keys.chunks(BLOCK).enumerate() {
            if chunk != &BLOCKS[i].get()?.keys[..chunk.len()] {
                return None;
            }
        }
        Some(Self { rows, digest: *digest, prefix_len })
    }
}

// BLAKE3's left child is the largest power-of-two subtree strictly
// shorter than its parent. Descend the left edge until the variable
// prefix fits in one subtree. Retain its public key padding and the
// right siblings, never outcome bytes or an interval result.
struct QuestionSuffix {
    key: SuffixKey,
    body_len: usize,
    padding: Vec<u8>,
    siblings: Vec<[u8; 32]>,
}

thread_local! {
    static LAST_SUFFIX: std::cell::RefCell<Option<QuestionSuffix>> = const { std::cell::RefCell::new(None) };
}

impl QuestionSuffix {
    // CanonicalWriter::new(PROGRAM_TAG).bytes(body) length-prefixes both fields.
    const FRAME: usize = 16 + PROGRAM_TAG.len();

    fn build(key: SuffixKey, body: &[u8]) -> Option<Self> {
        use blake3::hazmat::{HasherExt, left_subtree_len};
        let prefix = Self::FRAME.checked_add(key.prefix_len)?;
        let boundary = prefix.max(blake3::CHUNK_LEN).checked_next_power_of_two()?;
        // Bound storage and keep the padding entirely in the synthetic keys.
        if boundary - prefix > key.rows * 32 || boundary - prefix > 128 * 1024 {
            return None;
        }
        let mut end = Self::FRAME.checked_add(body.len())?;
        if end <= boundary {
            return None;
        }
        let mut siblings = Vec::new();
        while end > boundary {
            let start = usize::try_from(left_subtree_len(end as u64)).ok()?;
            let hash = blake3::Hasher::new()
                .set_input_offset(start as u64)
                .update(&body[start - Self::FRAME..end - Self::FRAME])
                .finalize_non_root();
            siblings.push(hash);
            end = start;
        }
        let padding = body[key.prefix_len..boundary - Self::FRAME].to_vec();
        Some(Self { key, body_len: body.len(), padding, siblings })
    }

    fn digest(&self, prefix: &[u8]) -> SemanticDigest {
        use blake3::hazmat::{HasherExt, Mode, merge_subtrees_non_root, merge_subtrees_root};
        let mut node = blake3::Hasher::new()
            .update(&(PROGRAM_TAG.len() as u64).to_le_bytes())
            .update(PROGRAM_TAG.as_bytes())
            .update(&(self.body_len as u64).to_le_bytes())
            .update(prefix)
            .update(&self.padding)
            .finalize_non_root();
        for sibling in self.siblings[1..].iter().rev() {
            node = merge_subtrees_non_root(&node, sibling, Mode::Hash);
        }
        SemanticDigest::from_bytes(
            *merge_subtrees_root(&node, &self.siblings[0], Mode::Hash).as_bytes(),
        )
    }
}

impl ConformalIntervalRecord {
    /// The digest of the declared inputs of the interval: everything the record holds except the
    /// values the laws declared and the result computed from them. A program that runs the
    /// interval is asked this question before any value is read, so the same question follows
    /// from a request and from the record a stored interval carries.
    ///
    /// # Errors
    /// An encoding failure.
    pub fn program_question(&self) -> Result<SemanticDigest, IoError> {
        self.question(None)
    }

    /// Hash a split template whose synthetic keys and repeated law identities
    /// are implicit. Stored artifacts always use the full verification path.
    ///
    /// # Errors
    /// Rejects a populated or non-split template and propagates encoding failures.
    #[doc(hidden)]
    pub fn fixed_split_question(&self) -> Result<SemanticDigest, IoError> {
        let [digest] = self.test_law_digests.as_slice() else {
            return Err(invalid("expected one fixed predictor"));
        };
        if !matches!(self.method, ConformalMethod::Split)
            || !matches!(self.fit, FitDeclaration::NotFitted)
            || self.coverage_record.is_some()
            || !self.calibration_keys.is_empty()
            || !self.calibration_law_digests.is_empty()
        {
            return Err(invalid("expected an unexpanded fixed split template"));
        }
        self.question(Some(*digest))
    }

    fn question(&self, fixed: Option<SemanticDigest>) -> Result<SemanticDigest, IoError> {
        let mut out = InputCbor::new();
        out.field(PROGRAM_TAG)?;
        out.field(MethodWire::from_method(&self.method))?;
        out.field(self.alpha)?;
        out.field(self.law_identity.as_bytes())?;
        out.field(self.declaration.as_bytes())?;
        out.field(self.calibration_identity.as_bytes())?;
        out.field(self.predictor.name())?;
        out.field(&self.reading)?;
        out.field(self.regime.as_bytes())?;
        out.field(
            self.obligations
                .iter()
                .map(|(kind, digest)| (kind.as_str(), *digest.as_bytes()))
                .collect::<Vec<_>>(),
        )?;
        out.0.push(0x80 | 7);
        out.field(target_to_wire(&self.target))?;
        out.outcomes(&self.outcomes)?;
        let key = match fixed {
            Some(digest) => (self.outcomes.len() >= 256).then_some(SuffixKey {
                rows: self.outcomes.len(),
                digest,
                prefix_len: out.0.len(),
            }),
            None => SuffixKey::of(self, out.0.len()),
        };
        if let Some(key) = key
            && let Some(digest) = LAST_SUFFIX.with_borrow(|slot| {
                slot.as_ref().filter(|cached| cached.key == key).map(|cached| cached.digest(&out.0))
            })
        {
            return Ok(digest);
        }
        if let Some(digest) = &fixed {
            let rows = self.outcomes.len();
            out.keys(&fixed_split_keys(rows))?;
            out.field(FitWire::from_fit(&self.fit))?;
            out.digests(std::iter::repeat_n(digest.as_bytes(), rows))?;
        } else {
            out.keys(&self.calibration_keys)?;
            out.field(FitWire::from_fit(&self.fit))?;
            out.digests(self.calibration_law_digests.iter().map(SemanticDigest::as_bytes))?;
        }
        out.digests(self.test_law_digests.iter().map(SemanticDigest::as_bytes))?;
        out.field(self.coverage_record.as_ref().map(|stored| {
            (
                &stored.record_id,
                &stored.coordinate_id,
                &stored.construction,
                stored.nominal_level,
                stored.measured,
            )
        }))?;
        let bytes = out.0;
        if let Some(key) = key
            && let Some(cached) = QuestionSuffix::build(key, &bytes)
        {
            let digest = cached.digest(&bytes[..key.prefix_len]);
            LAST_SUFFIX.set(Some(cached));
            return Ok(digest);
        }
        let mut writer = antecedent_core::CanonicalWriter::new(PROGRAM_TAG);
        writer.bytes(&bytes);
        Ok(SemanticDigest::from_bytes(writer.finish()))
    }
}

// -- wire types -----------------------------------------------------------------------------

/// The method on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MethodWire {
    /// `split`, `rolling`, `weighted`, `adaptive` or `conformalized_quantile`.
    pub kind: String,
    /// Window (rolling and adaptive).
    pub window: Option<u64>,
    /// Declared weights (weighted).
    pub weights: Option<Vec<f64>>,
    /// Declared distances (rolling and weighted).
    pub distances: Option<Vec<f64>>,
    /// Step size (adaptive).
    pub gamma: Option<f64>,
    /// Starting level (adaptive).
    pub initial_alpha: Option<f64>,
    /// Lower quantile level (conformalized quantile).
    pub lower_level: Option<f64>,
    /// Upper quantile level (conformalized quantile).
    pub upper_level: Option<f64>,
    /// Bracket tolerance (conformalized quantile).
    pub tolerance: Option<f64>,
}

impl MethodWire {
    #[doc(hidden)]
    #[must_use]
    pub fn from_method(method: &ConformalMethod) -> Self {
        let mut wire = Self {
            kind: method.variant().name().to_owned(),
            window: None,
            weights: None,
            distances: None,
            gamma: None,
            initial_alpha: None,
            lower_level: None,
            upper_level: None,
            tolerance: None,
        };
        match method {
            ConformalMethod::Split => {}
            ConformalMethod::Rolling { window, distances } => {
                wire.window = Some(*window as u64);
                wire.distances.clone_from(distances);
            }
            ConformalMethod::Weighted { weights, distances } => {
                wire.weights = Some(weights.clone());
                wire.distances.clone_from(distances);
            }
            ConformalMethod::Adaptive { gamma, window, initial_alpha } => {
                wire.gamma = Some(*gamma);
                wire.window = Some(*window as u64);
                wire.initial_alpha = *initial_alpha;
            }
            ConformalMethod::ConformalizedQuantile { lower_level, upper_level, tolerance } => {
                wire.lower_level = Some(*lower_level);
                wire.upper_level = Some(*upper_level);
                wire.tolerance = Some(*tolerance);
            }
        }
        wire
    }

    fn to_method(&self) -> Result<ConformalMethod, IoError> {
        let missing = |field: &str| invalid(format!("the {} method stores no {field}", self.kind));
        let window = || -> Result<usize, IoError> {
            let stored = self.window.ok_or_else(|| missing("window"))?;
            usize::try_from(stored).map_err(|_| invalid("the stored window does not fit"))
        };
        Ok(match self.kind.as_str() {
            "split" => ConformalMethod::Split,
            "rolling" => {
                ConformalMethod::Rolling { window: window()?, distances: self.distances.clone() }
            }
            "weighted" => ConformalMethod::Weighted {
                weights: self.weights.clone().ok_or_else(|| missing("weights"))?,
                distances: self.distances.clone(),
            },
            "adaptive" => ConformalMethod::Adaptive {
                gamma: self.gamma.ok_or_else(|| missing("gamma"))?,
                window: window()?,
                initial_alpha: self.initial_alpha,
            },
            "conformalized_quantile" => ConformalMethod::ConformalizedQuantile {
                lower_level: self.lower_level.ok_or_else(|| missing("lower level"))?,
                upper_level: self.upper_level.ok_or_else(|| missing("upper level"))?,
                tolerance: self.tolerance.ok_or_else(|| missing("tolerance"))?,
            },
            other => return Err(invalid(format!("the stored method `{other}` is not known"))),
        })
    }
}

/// The declared values of a set of laws on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValuesWire {
    /// `means` or `quantiles`.
    pub kind: String,
    /// The declared means (`means`).
    pub means: Vec<f64>,
    /// The lower-level quantiles (`quantiles`).
    pub lower: Vec<f64>,
    /// The upper-level quantiles (`quantiles`).
    pub upper: Vec<f64>,
}

impl ValuesWire {
    fn from_values(values: &LawValues) -> Self {
        match values {
            LawValues::Means(means) => Self {
                kind: "means".to_owned(),
                means: means.clone(),
                lower: Vec::new(),
                upper: Vec::new(),
            },
            LawValues::Quantiles { lower, upper } => Self {
                kind: "quantiles".to_owned(),
                means: Vec::new(),
                lower: lower.clone(),
                upper: upper.clone(),
            },
        }
    }

    fn to_values(&self) -> Result<LawValues, IoError> {
        match self.kind.as_str() {
            "means" => Ok(LawValues::Means(self.means.clone())),
            "quantiles" if self.lower.len() == self.upper.len() => {
                Ok(LawValues::Quantiles { lower: self.lower.clone(), upper: self.upper.clone() })
            }
            other => Err(invalid(format!("the stored values `{other}` are not well formed"))),
        }
    }
}

/// What the law was fitted on, on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitWire {
    /// `fitted_on`, `not_fitted`, `undeclared` or `per_case`.
    pub kind: String,
    /// The fit observation identities (`fitted_on`).
    pub keys: Vec<[u8; 32]>,
    /// Why undeclared (`undeclared`).
    pub reason: Option<String>,
    /// One declaration per calibration case (`per_case`).
    pub cases: Option<Vec<FitWire>>,
}

impl FitWire {
    fn from_fit(fit: &FitDeclaration) -> Self {
        let blank = |kind: &str| Self {
            kind: kind.to_owned(),
            keys: Vec::new(),
            reason: None,
            cases: None,
        };
        match fit {
            FitDeclaration::FittedOn(keys) => Self {
                keys: keys.iter().map(|key| *key.as_bytes()).collect(),
                ..blank("fitted_on")
            },
            FitDeclaration::NotFitted => blank("not_fitted"),
            FitDeclaration::Undeclared { reason } => {
                Self { reason: Some(reason.clone()), ..blank("undeclared") }
            }
            FitDeclaration::PerCase(cases) => Self {
                cases: Some(cases.iter().map(Self::from_fit).collect()),
                ..blank("per_case")
            },
        }
    }

    fn to_fit(&self) -> Result<FitDeclaration, IoError> {
        Ok(match self.kind.as_str() {
            "fitted_on" => FitDeclaration::FittedOn(
                self.keys.iter().copied().map(ObservationKey::from_bytes).collect(),
            ),
            "not_fitted" => FitDeclaration::NotFitted,
            "undeclared" => FitDeclaration::Undeclared {
                reason: self.reason.clone().unwrap_or_else(|| "not declared".to_owned()),
            },
            "per_case" => FitDeclaration::PerCase(
                self.cases
                    .as_ref()
                    .ok_or_else(|| invalid("a per-case fit stores no cases"))?
                    .iter()
                    .map(Self::to_fit)
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            other => return Err(invalid(format!("the stored fit `{other}` is not known"))),
        })
    }
}

/// A coverage record on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageRecordWire {
    /// The record identity.
    pub record_id: String,
    /// The coordinate the record was measured at.
    pub coordinate_id: String,
    /// The interval construction the record was measured for.
    pub construction: String,
    /// The nominal level.
    pub nominal_level: f64,
    /// Whether the record is a completed, attested measurement.
    pub measured: bool,
}

/// One obligation on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObligationWire {
    /// The kind of the obligation.
    pub kind: String,
    /// Its digest.
    pub digest: [u8; 32],
}

/// One interval on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalWire {
    /// Lower end.
    pub lower: f64,
    /// Upper end.
    pub upper: f64,
    /// `finite`, `whole_line` or `empty`.
    pub shape: String,
    /// Whether the quantile bounds crossed.
    pub crossed: bool,
}

/// The adaptive recursion on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveWire {
    /// Step size.
    pub gamma: f64,
    /// Window of calibration steps.
    pub window: u64,
    /// Starting level.
    pub initial_alpha: f64,
    /// Steps taken.
    pub steps: u64,
    /// Steps that missed.
    pub misses: u64,
    /// Miss frequency.
    pub miss_frequency: f64,
    /// Level the test intervals are built at.
    pub final_alpha: f64,
    /// Bound on `|miss frequency - alpha|`.
    pub long_run_bound: f64,
}

/// The calibrated result on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutcomeWire {
    /// The construction.
    pub variant: String,
    /// The miscoverage level.
    pub alpha: f64,
    /// The premise label.
    pub premise: String,
    /// Calibration count.
    pub calibration_count: u64,
    /// Calibration rows that carry weight.
    pub effective_rows: u64,
    /// The rank used.
    pub rank: Option<u64>,
    /// The half-width or correction.
    pub width: f64,
    /// The coverage lower bound, absent when not computed.
    pub coverage_lower_bound: Option<f64>,
    /// The coverage gap, absent when not computed.
    pub coverage_gap: Option<f64>,
    /// The adaptive recursion.
    pub adaptive: Option<AdaptiveWire>,
    /// The intervals.
    pub intervals: Vec<IntervalWire>,
}

fn shape_name(shape: IntervalShape) -> &'static str {
    match shape {
        IntervalShape::Finite => "finite",
        IntervalShape::WholeLine => "whole_line",
        IntervalShape::Empty => "empty",
    }
}

fn bound_value(bound: CoverageBound) -> Option<f64> {
    bound.value()
}

impl OutcomeWire {
    fn from_outcome(outcome: &ConformalOutcome) -> Self {
        Self {
            variant: outcome.variant.name().to_owned(),
            alpha: outcome.alpha,
            premise: outcome.premise.label().to_owned(),
            calibration_count: outcome.calibration_count as u64,
            effective_rows: outcome.effective_rows as u64,
            rank: outcome.rank.map(|rank| rank as u64),
            width: outcome.width,
            coverage_lower_bound: bound_value(outcome.coverage_lower_bound),
            coverage_gap: bound_value(outcome.coverage_gap),
            adaptive: outcome.adaptive.as_ref().map(|summary: &AdaptiveSummary| AdaptiveWire {
                gamma: summary.gamma,
                window: summary.window as u64,
                initial_alpha: summary.initial_alpha,
                steps: summary.steps,
                misses: summary.misses,
                miss_frequency: summary.miss_frequency,
                final_alpha: summary.final_alpha,
                long_run_bound: summary.long_run_bound,
            }),
            intervals: outcome
                .intervals
                .iter()
                .map(|bounds: &IntervalBounds| IntervalWire {
                    lower: bounds.lower,
                    upper: bounds.upper,
                    shape: shape_name(bounds.shape).to_owned(),
                    crossed: bounds.crossed,
                })
                .collect(),
        }
    }
}

/// The artifact document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConformalIntervalArtifactWire {
    /// Major version ([`CONFORMAL_INTERVAL_ARTIFACT_VERSION`]).
    pub version: u16,
    /// Feature markers a reader must understand.
    pub required_features: Vec<String>,
    /// The artifact kind.
    pub kind: String,
    /// The caller's artifact identifier.
    pub artifact_id: String,
    /// The method.
    pub method: MethodWire,
    /// The miscoverage level.
    pub alpha: f64,
    /// The identity of the law the interval applies to.
    pub law_identity: [u8; 32],
    /// The digest of the law's declaration.
    pub declaration: [u8; 32],
    /// The identity of the calibration laws.
    pub calibration_identity: [u8; 32],
    /// The fixed predictor the laws were read through.
    pub predictor: String,
    /// The reading the test laws declare.
    pub reading: String,
    /// The identity of the regime the test laws declare.
    pub regime: [u8; 32],
    /// The obligations the interval stands on.
    pub obligations: Vec<ObligationWire>,
    /// The target.
    pub target: TargetWire,
    /// The calibration laws' declared values.
    pub calibration: ValuesWire,
    /// The calibration outcomes.
    pub outcomes: Vec<f64>,
    /// The calibration observation identities.
    pub calibration_keys: Vec<[u8; 32]>,
    /// What the law was fitted on.
    pub fit: FitWire,
    /// The test laws' declared values.
    pub test: ValuesWire,
    /// Content digest of each calibration law.
    pub calibration_law_digests: Vec<[u8; 32]>,
    /// Content digest of each test law.
    pub test_law_digests: Vec<[u8; 32]>,
    /// The coverage record, when one annotated the interval.
    pub coverage_record: Option<CoverageRecordWire>,
    /// The stored result.
    pub result: OutcomeWire,
    /// Seal over every other field.
    pub seal: String,
}

#[doc(hidden)]
#[must_use]
pub fn target_to_wire(target: &PredictiveTarget) -> TargetWire {
    TargetWire {
        quantity: target.quantity.clone(),
        horizon_steps: match target.horizon {
            Horizon::Contemporaneous => None,
            Horizon::Steps(steps) => Some(steps),
        },
        population: target.population.clone(),
        units: target.units.clone(),
    }
}

fn target_from_wire(wire: &TargetWire) -> PredictiveTarget {
    PredictiveTarget::new(
        wire.quantity.clone(),
        wire.horizon_steps.map_or(Horizon::Contemporaneous, Horizon::Steps),
        wire.population.clone(),
        wire.units.clone(),
    )
}

fn digests(values: &[SemanticDigest]) -> Vec<[u8; 32]> {
    values.iter().map(|digest| *digest.as_bytes()).collect()
}

impl ConformalIntervalArtifactWire {
    fn unsealed(
        artifact_id: &str,
        record: &ConformalIntervalRecord,
        outcome: &ConformalOutcome,
    ) -> Self {
        Self {
            version: CONFORMAL_INTERVAL_ARTIFACT_VERSION,
            required_features: vec![CONFORMAL_INTERVAL_ARTIFACT_FEATURE.to_owned()],
            kind: CONFORMAL_INTERVAL_ARTIFACT_KIND.to_owned(),
            artifact_id: artifact_id.to_owned(),
            method: MethodWire::from_method(&record.method),
            alpha: record.alpha,
            law_identity: *record.law_identity.as_bytes(),
            declaration: *record.declaration.as_bytes(),
            calibration_identity: *record.calibration_identity.as_bytes(),
            predictor: record.predictor.name().to_owned(),
            reading: record.reading.clone(),
            regime: *record.regime.as_bytes(),
            obligations: record
                .obligations
                .iter()
                .map(|(kind, digest)| ObligationWire {
                    kind: kind.clone(),
                    digest: *digest.as_bytes(),
                })
                .collect(),
            target: target_to_wire(&record.target),
            calibration: ValuesWire::from_values(&record.calibration),
            outcomes: record.outcomes.clone(),
            calibration_keys: record.calibration_keys.iter().map(|key| *key.as_bytes()).collect(),
            fit: FitWire::from_fit(&record.fit),
            test: ValuesWire::from_values(&record.test),
            calibration_law_digests: digests(&record.calibration_law_digests),
            test_law_digests: digests(&record.test_law_digests),
            coverage_record: record.coverage_record.as_ref().map(|stored| CoverageRecordWire {
                record_id: stored.record_id.clone(),
                coordinate_id: stored.coordinate_id.clone(),
                construction: stored.construction.clone(),
                nominal_level: stored.nominal_level,
                measured: stored.measured,
            }),
            result: OutcomeWire::from_outcome(outcome),
            seal: String::new(),
        }
    }

    fn to_record(&self) -> Result<ConformalIntervalRecord, IoError> {
        Ok(ConformalIntervalRecord {
            method: self.method.to_method()?,
            alpha: self.alpha,
            law_identity: SemanticDigest::from_bytes(self.law_identity),
            declaration: SemanticDigest::from_bytes(self.declaration),
            calibration_identity: SemanticDigest::from_bytes(self.calibration_identity),
            predictor: PredictorSource::from_name(&self.predictor).ok_or_else(|| {
                invalid(format!("the stored predictor `{}` is not known", self.predictor))
            })?,
            reading: self.reading.clone(),
            regime: SemanticDigest::from_bytes(self.regime),
            obligations: self
                .obligations
                .iter()
                .map(|stored| (stored.kind.clone(), SemanticDigest::from_bytes(stored.digest)))
                .collect(),
            target: target_from_wire(&self.target),
            calibration: self.calibration.to_values()?,
            outcomes: self.outcomes.clone(),
            calibration_keys: self
                .calibration_keys
                .iter()
                .copied()
                .map(ObservationKey::from_bytes)
                .collect(),
            fit: self.fit.to_fit()?,
            test: self.test.to_values()?,
            calibration_law_digests: self
                .calibration_law_digests
                .iter()
                .copied()
                .map(SemanticDigest::from_bytes)
                .collect(),
            test_law_digests: self
                .test_law_digests
                .iter()
                .copied()
                .map(SemanticDigest::from_bytes)
                .collect(),
            coverage_record: self.coverage_record.as_ref().map(|stored| CoverageRecord {
                record_id: stored.record_id.clone(),
                coordinate_id: stored.coordinate_id.clone(),
                construction: stored.construction.clone(),
                nominal_level: stored.nominal_level,
                measured: stored.measured,
            }),
        })
    }

    /// The seal these fields imply. A consumer never trusts the stored one.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn compute_seal(&self) -> Result<String, IoError> {
        let mut body = self.clone();
        body.seal = String::new();
        let bytes = crate::to_cbor(&(SEAL_TAG, body))?;
        Ok(blake3_hex(&bytes))
    }

    /// The identity of the interval: a digest of what it was calibrated from, independent of
    /// the artifact identifier, the stored result and the seal. A consumer that retained it
    /// refuses a consistently resealed interval of another law or other observations.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn identity(&self) -> Result<String, IoError> {
        let mut out = InputCbor::new();
        out.field(IDENTITY_TAG)?;
        out.field(&self.method)?;
        out.field(self.alpha)?;
        out.field(self.law_identity)?;
        out.field(self.declaration)?;
        out.field(self.calibration_identity)?;
        out.field(&self.predictor)?;
        out.field(&self.reading)?;
        out.field(self.regime)?;
        out.field(&self.obligations)?;
        out.0.push(0x80 | 9);
        out.field(&self.target)?;
        out.field(&self.calibration)?;
        out.outcomes(&self.outcomes)?;
        out.digests(self.calibration_keys.iter())?;
        out.field(&self.fit)?;
        out.field(&self.test)?;
        out.digests(self.calibration_law_digests.iter())?;
        out.digests(self.test_law_digests.iter())?;
        out.field(&self.coverage_record)?;
        let bytes = out.0;
        Ok(blake3_hex(&bytes))
    }
}

// -- the sealed artifact --------------------------------------------------------------------

/// A sealed conformal interval: its record, its calibrated result and its replay artifact.
#[derive(Clone, Debug)]
pub struct ConformalIntervalArtifact {
    record: ConformalIntervalRecord,
    outcome: ConformalOutcome,
    identity: String,
}

impl ConformalIntervalArtifact {
    /// Seal a record with the result calibrated from it.
    ///
    /// # Errors
    /// An encoding failure.
    pub fn seal(
        record: ConformalIntervalRecord,
        outcome: ConformalOutcome,
    ) -> Result<Self, IoError> {
        // Only the identity survives in memory. The portable seal binds the
        // caller's artifact identifier, which is not known until export.
        let wire = ConformalIntervalArtifactWire::unsealed("", &record, &outcome);
        let identity = wire.identity()?;
        Ok(Self { record, outcome, identity })
    }

    /// What the interval was calibrated from.
    #[must_use]
    pub fn record(&self) -> &ConformalIntervalRecord {
        &self.record
    }

    /// The calibrated result.
    #[must_use]
    pub fn outcome(&self) -> &ConformalOutcome {
        &self.outcome
    }

    /// The identity digest of the interval (see [`ConformalIntervalArtifactWire::identity`]).
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Serialize the portable artifact.
    ///
    /// # Errors
    /// An empty identifier or an encoding failure.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, IoError> {
        if artifact_id.trim().is_empty() {
            return Err(invalid("an artifact needs a non-empty identifier"));
        }
        let mut wire =
            ConformalIntervalArtifactWire::unsealed(artifact_id, &self.record, &self.outcome);
        // The v1 seal preimage is the CBOR pair (SEAL_TAG, wire with an
        // empty seal). The wire ends in the "seal" key and an empty text
        // string, so only that last value changes after hashing.
        let mut bytes = crate::to_cbor(&wire)?;
        if !bytes.ends_with(b"\x64seal\x60") {
            // Fall back to independent serialization if the layout changes.
            wire.seal = wire.compute_seal()?;
            return crate::to_cbor(&wire);
        }
        let mut hash = blake3::Hasher::new();
        hash.update(&[0x82]); // definite pair
        hash.update(&crate::to_cbor(&SEAL_TAG)?);
        hash.update(&bytes);
        let seal = hash.finalize().to_hex();
        bytes.pop();
        ciborium::into_writer(seal.as_str(), &mut bytes).map_err(IoError::cbor_encode)?;
        Ok(bytes)
    }

    /// Decode and replay an artifact.
    ///
    /// `expected` is an interval identity the caller retained independently of the bytes.
    ///
    /// # Errors
    /// Corruption, another version, kind or feature, a changed seal, an overlap between the
    /// calibration and fitting observations, a changed identity, a stored result that does not
    /// replay, and `execution_resource_limit` when the bytes exceed the byte ceiling or the
    /// memory limit of `ctx`.
    pub fn from_bytes(
        bytes: &[u8],
        expected: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        // Every stored count is bounded by the bytes that hold it: the byte ceiling is checked
        // before anything is decoded and the memory the decode needs is admitted before it is
        // allocated.
        let over = |message: String| {
            refuse_with(
                antecedent_core::reason_code!("execution_resource_limit"),
                detail::RESOURCE_LIMIT_EXCEEDED,
                format!("{message}; next attempt: raise the memory limit"),
            )
        };
        let ceiling = antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx);
        if bytes.len() > ceiling {
            return Err(over(format!(
                "the artifact of {} bytes exceeds the byte ceiling {ceiling} of the execution \
                 context",
                bytes.len()
            )));
        }
        let _admitted = antecedent_io_core::artifact_admission::admit_artifact(ctx, bytes)
            .map_err(|error| match error {
                cancelled @ IoError::Admission(
                    antecedent_core::execution::AdmissionError::Cancelled,
                ) => cancelled,
                other => over(format!("the execution context cannot hold the artifact ({other})")),
            })?;
        let wire = Self::decode(bytes)?;
        if wire.compute_seal()? != wire.seal {
            return Err(refuse_with(
                antecedent_core::reason_code!("invalid_argument"),
                detail::INVALID_ARTIFACT,
                "the seal does not match the stored fields",
            ));
        }
        let identity = wire.identity()?;
        if let Some(expected) = expected
            && expected != identity
        {
            return Err(refuse_with(
                antecedent_core::reason_code!("invalid_argument"),
                detail::REPLAY_MISMATCH,
                "the interval is not the one whose identity the consumer retained",
            ));
        }
        let record = wire.to_record()?;
        let outcome = Self::replay(&record, &wire.result, ctx)?;
        Ok(Self { record, outcome, identity })
    }

    /// [`Self::from_bytes`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected: Option<&str>,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected, ctx)
        })
    }

    fn decode(bytes: &[u8]) -> Result<ConformalIntervalArtifactWire, IoError> {
        let wire: ConformalIntervalArtifactWire =
            crate::decode_with_version(bytes, |version: u16| {
                if version == CONFORMAL_INTERVAL_ARTIFACT_VERSION {
                    Ok(())
                } else {
                    Err(IoError::UnsupportedVersion { version: u32::from(version) })
                }
            })?;
        if wire.required_features != [CONFORMAL_INTERVAL_ARTIFACT_FEATURE]
            || wire.kind != CONFORMAL_INTERVAL_ARTIFACT_KIND
        {
            return Err(invalid("the artifact is of another kind or needs another feature"));
        }
        Ok(wire)
    }

    fn replay(
        record: &ConformalIntervalRecord,
        stored: &OutcomeWire,
        ctx: &ExecutionContext,
    ) -> Result<ConformalOutcome, IoError> {
        let rows = record.calibration.len();
        if record.outcomes.len() != rows
            || record.calibration_keys.len() != rows
            || record.calibration_law_digests.len() != rows
            || record.test_law_digests.len() != record.test.len()
        {
            return Err(invalid("the stored rows do not align"));
        }
        check_calibration_disjoint(&record.fit, &record.calibration_keys)
            .map_err(|error| refused(&error))?;
        // The interval states the premise of its variant as an obligation; a stored interval
        // that does not carry it is not one this producer wrote.
        let premise = stored_premise(&record.method);
        if !record.obligations.iter().any(|(kind, _)| kind == premise) {
            return Err(invalid(format!(
                "the stored interval does not carry the obligation `{premise}` its method rests on"
            )));
        }
        let replayed = calibrate(
            &record.method,
            record.alpha,
            &record.calibration,
            &record.outcomes,
            &record.test,
            ctx,
        )
        .map_err(|error| refused(&error))?;
        if crate::to_cbor(&OutcomeWire::from_outcome(&replayed))? != crate::to_cbor(stored)? {
            return Err(refuse_with(
                antecedent_core::reason_code!("invalid_argument"),
                detail::REPLAY_MISMATCH,
                "the stored interval is not the one the stored values calibrate to",
            ));
        }
        Ok(replayed)
    }
}

/// The kind of the premise obligation the method of a stored interval must carry.
fn stored_premise(method: &ConformalMethod) -> &'static str {
    use antecedent_stats::conformal::ConformalPremise;
    premise_kind(match method {
        ConformalMethod::Split | ConformalMethod::ConformalizedQuantile { .. } => {
            ConformalPremise::ExchangeableFixedPredictor
        }
        ConformalMethod::Rolling { distances, .. }
        | ConformalMethod::Weighted { distances, .. } => {
            ConformalPremise::DeclaredWeights { distances_declared: distances.is_some() }
        }
        ConformalMethod::Adaptive { .. } => ConformalPremise::BoundedStepLongRunFrequency,
    })
}

#[cfg(test)]
mod input_encoding_tests {
    use super::*;

    // Independent v1 tuple encoding, without digest specialization or subtree reuse.
    fn reference_question(record: &ConformalIntervalRecord) -> Result<SemanticDigest, IoError> {
        let bytes = crate::to_cbor(&(
            PROGRAM_TAG,
            MethodWire::from_method(&record.method),
            record.alpha,
            record.law_identity.as_bytes(),
            record.declaration.as_bytes(),
            record.calibration_identity.as_bytes(),
            record.predictor.name(),
            &record.reading,
            record.regime.as_bytes(),
            record
                .obligations
                .iter()
                .map(|(kind, digest)| (kind.as_str(), *digest.as_bytes()))
                .collect::<Vec<_>>(),
            (
                target_to_wire(&record.target),
                &record.outcomes,
                record.calibration_keys.iter().map(|key| *key.as_bytes()).collect::<Vec<_>>(),
                FitWire::from_fit(&record.fit),
                digests(&record.calibration_law_digests),
                digests(&record.test_law_digests),
                record.coverage_record.as_ref().map(|stored| {
                    (
                        &stored.record_id,
                        &stored.coordinate_id,
                        &stored.construction,
                        stored.nominal_level,
                        stored.measured,
                    )
                }),
            ),
        ))?;
        let mut writer = antecedent_core::CanonicalWriter::new(PROGRAM_TAG);
        writer.bytes(&bytes);
        Ok(SemanticDigest::from_bytes(writer.finish()))
    }

    #[test]
    fn question_subtrees_match_canonical_framing_at_tree_boundaries() {
        let mut bytes = vec![0_u8; 256 * 1024 + 1];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = i.to_le_bytes()[0];
        }
        let frame = QuestionSuffix::FRAME;
        for power in 10..=16 {
            for delta in [-1, 0, 1] {
                let prefix_len = (1_usize << power).checked_add_signed(delta).unwrap() - frame;
                let key = SuffixKey {
                    rows: 8192,
                    digest: SemanticDigest::from_bytes([9; 32]),
                    prefix_len,
                };
                for size in [131_073, 190_031, 262_143, 262_144, 262_145] {
                    let body = &mut bytes[..size - frame];
                    let suffix = QuestionSuffix::build(key, body).unwrap();
                    for byte in [0, 255] {
                        body[prefix_len - 1] = byte;
                        let mut reference = antecedent_core::CanonicalWriter::new(PROGRAM_TAG);
                        reference.bytes(body);
                        assert_eq!(
                            suffix.digest(&body[..prefix_len]).as_bytes(),
                            &reference.finish()
                        );
                    }
                }
            }
        }
    }

    fn fixed_record(n: usize) -> ConformalIntervalRecord {
        let digest = SemanticDigest::from_bytes([42; 32]);
        ConformalIntervalRecord {
            method: ConformalMethod::Split,
            alpha: 0.1,
            law_identity: digest,
            declaration: digest,
            calibration_identity: digest,
            predictor: PredictorSource::Declared,
            reading: "observational".into(),
            regime: digest,
            obligations: vec![("trial".into(), digest)],
            target: PredictiveTarget::new("x", Horizon::Contemporaneous, "group", "units"),
            calibration: LawValues::Means(Vec::new()),
            outcomes: vec![1.0; n],
            calibration_keys: fixed_split_keys(n),
            fit: FitDeclaration::NotFitted,
            test: LawValues::Means(Vec::new()),
            calibration_law_digests: vec![digest; n],
            test_law_digests: vec![digest],
            coverage_record: None,
        }
    }

    #[test]
    fn export_matches_independent_v1_seal_and_serialization() {
        let ctx = ExecutionContext::for_tests(5);
        let mut record = fixed_record(9);
        record.calibration = LawValues::Means(vec![-0.0; 9]);
        record.test = LawValues::Means(vec![0.25]);
        let result = calibrate(
            &record.method,
            record.alpha,
            &record.calibration,
            &record.outcomes,
            &record.test,
            &ctx,
        )
        .unwrap();
        let artifact = ConformalIntervalArtifact::seal(record, result).unwrap();
        assert!(artifact.to_bytes(" ").is_err());
        for id in ["α", "12345678901234567890123", "123456789012345678901234"] {
            let mut reference =
                ConformalIntervalArtifactWire::unsealed(id, artifact.record(), artifact.outcome());
            reference.seal = reference.compute_seal().unwrap();
            let mut bytes = artifact.to_bytes(id).unwrap();
            assert_eq!(bytes, crate::to_cbor(&reference).unwrap());
            assert_eq!(reference.identity().unwrap(), artifact.identity());
            *bytes.last_mut().unwrap() ^= 1;
            assert!(
                ConformalIntervalArtifact::from_bytes(&bytes, Some(artifact.identity()), &ctx)
                    .is_err()
            );
        }
    }

    #[test]
    fn outcome_widths_match_ciborium() {
        let values = [
            0.0,
            -0.0,
            1.0,
            65504.0,
            f64::from(f32::MIN_POSITIVE),
            f64::from(f32::from_bits(1)),
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0xfff8_0000_0000_0001),
        ];
        let mut reference = InputCbor::new();
        reference.field(&values[..]).unwrap();
        let mut fast = InputCbor::new();
        fast.outcomes(&values).unwrap();
        assert_eq!(fast.0, reference.0);
    }

    #[test]
    fn implicit_split_matches_expanded_questions_across_cache_boundaries() {
        for n in [1, 63, 64, 255, 256, 513, 16385, 50000] {
            let mut expanded = fixed_record(n);
            assert!(expanded.fixed_split_question().is_err());
            let mut template = expanded.clone();
            template.calibration_keys.clear();
            template.calibration_law_digests.clear();
            for value in [0.0, -0.0, 0.123_456_789, 0.123_456_788] {
                expanded.outcomes[0] = value;
                template.outcomes[0] = value;
                assert_eq!(
                    template.fixed_split_question().unwrap(),
                    reference_question(&expanded).unwrap()
                );
            }
            template.fit = FitDeclaration::FittedOn(Vec::new());
            assert!(template.fixed_split_question().is_err());
        }
    }

    #[test]
    fn question_reuse_rechecks_all_suffix_fields() {
        let n = 513;
        let mut record = fixed_record(n);
        let check = |r: &ConformalIntervalRecord| {
            assert_eq!(r.program_question().unwrap(), reference_question(r).unwrap());
        };
        check(&record);
        assert!(LAST_SUFFIX.with_borrow(Option::is_some));
        record.outcomes[0] = -0.0;
        check(&record);
        record.outcomes[1] = f64::MIN_POSITIVE;
        check(&record);
        let other = SemanticDigest::from_bytes([43; 32]);
        let mut changed = record.clone();
        changed.calibration_law_digests[n - 1] = other;
        check(&changed);
        changed = record.clone();
        changed.test_law_digests[0] = other;
        check(&changed);
        changed = record.clone();
        changed.calibration_keys[n - 1] = ObservationKey::from_bytes([0; 32]);
        check(&changed);
        changed = record.clone();
        changed.fit = FitDeclaration::FittedOn(Vec::new());
        check(&changed);
        record.coverage_record = Some(CoverageRecord {
            record_id: "a".into(),
            coordinate_id: "b".into(),
            construction: "c".into(),
            nominal_level: 0.9,
            measured: true,
        });
        check(&record);
    }

    #[test]
    fn cached_keys_preserve_partial_blocks_and_mixed_records() {
        let mut keys = fixed_split_keys(BLOCKS.len() * BLOCK + 3);
        for change in [None, Some(BLOCK + 13), Some(0)] {
            if let Some(i) = change {
                keys[i] = ObservationKey::from_bytes([7; 32]);
            }
            let mut out = InputCbor(Vec::new());
            out.keys(&keys).unwrap();
            let reference = keys.iter().map(ObservationKey::as_bytes).collect::<Vec<_>>();
            assert_eq!(out.0, crate::to_cbor(&reference).unwrap());
        }
    }

    #[test]
    fn digest_arrays_match_serde_at_cbor_length_boundaries() {
        let mut rows = vec![[0; 32]; 65_536];
        for (byte, slot) in (0..=u8::MAX).zip(rows.iter_mut().flatten()) {
            *slot = byte;
        }
        for len in [0, 1, 8, 23, 24, 255, 256, 65_535, 65_536] {
            let mut out = InputCbor(Vec::new());
            out.digests(rows[..len].iter()).unwrap();
            let reference = crate::to_cbor(&&rows[..len]).unwrap();
            assert!(out.0 == reference, "encoding changed for {len} digest rows");
        }
    }
}

#[cfg(test)]
mod from_bytes_expecting_tests {
    use super::*;

    #[test]
    fn other_bytes_are_refused_before_the_conformal_artifact_is_read() {
        let bytes = b"not a conformal artifact";
        let ctx = ExecutionContext::for_tests(1);
        let other = antecedent_io_core::RetainedArtifactIdentity::of_bytes(b"other");
        let refused =
            ConformalIntervalArtifact::from_bytes_expecting(bytes, None, &ctx, &other).unwrap_err();
        match refused {
            IoError::Refused { code, message } => {
                assert_eq!(code, "external_binding_mismatch");
                assert!(
                    message
                        .contains(antecedent_io_core::retained_artifact::RETAINED_ARTIFACT_REFUSAL),
                    "{message}"
                );
            }
            other => panic!("expected a binding refusal, got {other}"),
        }

        let same = antecedent_io_core::RetainedArtifactIdentity::of_bytes(bytes);
        let decoded =
            ConformalIntervalArtifact::from_bytes_expecting(bytes, None, &ctx, &same).unwrap_err();
        if let IoError::Refused { code: "external_binding_mismatch", .. } = decoded {
            panic!("matching bytes were refused as a binding mismatch");
        }
    }
}
