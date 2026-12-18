//! Coverage records loaded from `data/coverage_records.json`.
//!
//! `assurance/measurement/records.toml` is the registry. `scripts/generate_support_matrix_docs.py`
//! writes the snapshot, including attesting ids and identity aliases. Rows are parsed
//! on first use and leaked so the structs stay [`Copy`] with `'static` fields.
//!
//! Every row was emitted by a coverage test through `CoverageTally::for_record`
//! and collected by `scripts/collect_coverage_records.py`.

#![allow(missing_docs)]

use std::ops::Deref;
use std::sync::OnceLock;

use antecedent_core::IntervalMethod;
use serde::Deserialize;

#[cfg(not(antecedent_trace_attribution))]
const SNAPSHOT: &str = include_str!("../data/coverage_records.json");

// Private smoke builds only. The trace runner binds these exact bytes into its receipt.
#[cfg(antecedent_trace_attribution)]
const SNAPSHOT: &str =
    include_str!(concat!(env!("ANTECEDENT_ATTRIBUTION_SNAPSHOT_ROOT"), "/coverage_records.json"));

/// Copy handle for a leaked slice. The static itself is const; the slice is built
/// on first use.
///
/// `iter` and `IntoIterator` return `'static` items. A [`std::sync::LazyLock`]
/// deref would borrow the lock and could not satisfy `&'static` row lookups.
#[derive(Clone, Copy, Debug)]
pub struct StaticTable<T: 'static> {
    load: fn() -> &'static [T],
}

impl<T: 'static> StaticTable<T> {
    /// `'static` iterator. Prefer this over the [`Deref`] to `[T]`, whose items
    /// are bound to the borrow of the handle.
    #[must_use = "consume the iterator to visit the coverage records"]
    pub fn iter(&self) -> std::slice::Iter<'static, T> {
        (self.load)().iter()
    }

    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        (self.load)().len()
    }

    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        (self.load)().is_empty()
    }
}

impl<T: 'static> Deref for StaticTable<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        (self.load)()
    }
}

impl<T: 'static> IntoIterator for StaticTable<T> {
    type Item = &'static T;
    type IntoIter = std::slice::Iter<'static, T>;

    fn into_iter(self) -> Self::IntoIter {
        (self.load)().iter()
    }
}

impl<T: 'static> IntoIterator for &StaticTable<T> {
    type Item = &'static T;
    type IntoIter = std::slice::Iter<'static, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// One measured coverage record. Key fields first, then the measured scope,
/// then the measurement and its provenance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoverageRecord {
    pub id: &'static str,
    pub validation_schema: u8,
    pub validation: &'static str,
    pub query: &'static str,
    pub graph_class: &'static str,
    pub structure: &'static str,
    pub modality: &'static str,
    pub inference: &'static str,
    pub estimator: &'static str,
    pub interval_method: &'static str,
    pub se_kind: &'static str,
    pub dependence: &'static str,
    pub posterior: &'static str,
    pub functional: &'static str,
    pub identification: &'static str,
    pub nominal: f64,
    pub n_min: u64,
    pub n_max: u64,
    pub replicates_min: u32,
    pub posterior_draws_min: u32,
    pub unidentified_mass_max: f64,
    pub observed: f64,
    pub mcse: f64,
    pub replicates: u32,
    pub boundary: bool,
    /// The measurement at each sample-size grid point, smallest `n` first.
    /// `n_min..n_max` spans these points; the record is a boundary when any
    /// point is.
    pub grid: &'static [CoverageGridPoint],
    /// The same sample sizes re-measured with fresh seeds, smallest `n`
    /// first; empty when the record was never independently confirmed.
    pub confirmation: &'static [CoverageGridPoint],
    /// Contiguous sample-size span `(n_lo, n_hi)` of a boundary record whose
    /// every grid point passed in the measurement and again in the
    /// confirmation. Rows in it are not governed by the failing points outside it.
    pub confirmed_passing_range: Option<(u64, u64)>,
    pub dgp: &'static str,
    pub test: &'static str,
    pub calibration_sha: &'static str,
}

/// Empirical calibration of the intervals returned by a simulation study.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalCounts {
    /// Simulations attempted, including runs which returned no interval.
    pub attempted: u32,
    /// Finite ordered intervals returned.
    pub returned: u32,
    /// Returned intervals containing the known truth.
    pub covered: u32,
}

/// One sample-size grid point of a coverage record: the rows it measured and
/// the coverage it measured there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoverageGridPoint {
    /// Conditional coverage counts for an exactly matched panel design.
    pub interval_counts: Option<IntervalCounts>,
    /// Additional panels refused by the fitted overlap check when coverage conditions on returned intervals.
    pub overlap_refusals: Option<u64>,
    pub point: u8,
    pub n_min: u64,
    pub n_max: u64,
    pub observed: f64,
    pub mcse: f64,
    pub replicates: u32,
    pub boundary: bool,
}

const fn table<T: 'static>(load: fn() -> &'static [T]) -> StaticTable<T> {
    StaticTable { load }
}

pub static RECORDS: StaticTable<CoverageRecord> = table(records);

/// Exact identity-only migrations with reviewed original-engine replay evidence.
/// All other construction axes, measured bounds and attestation remain mandatory.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FunctionalIdentityAlias {
    pub(crate) record_id: &'static str,
    pub(crate) measurement_sha: &'static str,
    pub(crate) original_functional: &'static str,
    pub(crate) canonical_functional: &'static str,
}

pub(crate) static FUNCTIONAL_IDENTITY_ALIASES: StaticTable<FunctionalIdentityAlias> =
    table(functional_identity_aliases);

/// Ids of the records in [`RECORDS`] that attest the tree this snapshot was
/// generated from (`assurance/measurement/measurement_status.py`: the record's dependency
/// fingerprint is unchanged since it was measured or last passed a probe). Regenerated
/// with the registry; a `calibrated` slot requires its governing record to be
/// listed.
pub static ATTESTING_RECORD_IDS: StaticTable<&str> = table(attesting_record_ids);

/// What a record scored, beside its measured numbers: its role (`gated`, `named_boundary`,
/// `exact_fixture`, `one_sided`, ...) and, for a one-sided rate, the side and target the
/// rate was held to. Read by [`crate::unit_measurement`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RecordScoring {
    pub(crate) role: &'static str,
    pub(crate) one_sided: Option<(&'static str, f64)>,
}

/// The record `id` and what it scored, when the snapshot holds it.
pub(crate) fn record_with_scoring(id: &str) -> Option<(&'static CoverageRecord, RecordScoring)> {
    let registry = registry();
    let index = *registry.by_id.get(id)?;
    Some((&registry.records[index], registry.scoring[index]))
}

pub(crate) fn publication_records(kind: &str, id: &str) -> Option<&'static [String]> {
    registry().owners.get(&format!("{kind}:{id}")).map(Vec::as_slice)
}

pub static INTERVAL_METHOD_REASONS: StaticTable<(IntervalMethod, Option<&'static str>)> =
    table(interval_method_reasons);

fn records() -> &'static [CoverageRecord] {
    registry().records
}

fn functional_identity_aliases() -> &'static [FunctionalIdentityAlias] {
    registry().aliases
}

fn attesting_record_ids() -> &'static [&'static str] {
    registry().attesting
}

fn interval_method_reasons() -> &'static [(IntervalMethod, Option<&'static str>)] {
    registry().reasons
}

struct Registry {
    records: &'static [CoverageRecord],
    scoring: Vec<RecordScoring>,
    by_id: std::collections::HashMap<&'static str, usize>,
    aliases: &'static [FunctionalIdentityAlias],
    attesting: &'static [&'static str],
    owners: std::collections::BTreeMap<String, Vec<String>>,
    reasons: &'static [(IntervalMethod, Option<&'static str>)],
}

fn registry() -> &'static Registry {
    static CELL: OnceLock<Registry> = OnceLock::new();
    CELL.get_or_init(|| parse_registry(SNAPSHOT))
}

/// Parses a coverage snapshot; the shipped registry is this applied to [`SNAPSHOT`].
fn parse_registry(text: &str) -> Registry {
    let raw: RawRegistry = serde_json::from_str(text).expect("coverage records snapshot");
    let scoring = raw.records.iter().map(RecordScoring::from_raw).collect();
    let records = leak_slice(raw.records.into_iter().map(CoverageRecord::from_raw).collect());
    let by_id = records.iter().enumerate().map(|(index, record)| (record.id, index)).collect();
    Registry {
        records,
        scoring,
        by_id,
        aliases: leak_slice(
            raw.functional_identity_aliases
                .into_iter()
                .map(FunctionalIdentityAlias::from_raw)
                .collect(),
        ),
        attesting: leak_strs(raw.attesting_record_ids),
        owners: raw.publication_owners,
        reasons: leak_slice(
            raw.interval_method_reasons.into_iter().map(RawReason::into_pair).collect(),
        ),
    }
}

#[derive(Deserialize)]
struct RawRegistry {
    records: Vec<RawRecord>,
    functional_identity_aliases: Vec<RawAlias>,
    attesting_record_ids: Vec<String>,
    #[serde(default)]
    publication_owners: std::collections::BTreeMap<String, Vec<String>>,
    interval_method_reasons: Vec<RawReason>,
}

#[derive(Deserialize)]
struct RawRecord {
    id: String,
    validation_schema: u8,
    validation: String,
    query: String,
    graph_class: String,
    structure: String,
    modality: String,
    inference: String,
    estimator: String,
    interval_method: String,
    se_kind: String,
    dependence: String,
    posterior: String,
    functional: String,
    identification: String,
    nominal: String,
    n_min: u64,
    n_max: u64,
    replicates_min: u32,
    posterior_draws_min: u32,
    unidentified_mass_max: String,
    observed: String,
    mcse: String,
    replicates: u32,
    boundary: bool,
    grid: Vec<RawGrid>,
    #[serde(default)]
    confirmation: Vec<RawGrid>,
    #[serde(default)]
    confirmed_passing_range: Option<[u64; 2]>,
    dgp: String,
    test: String,
    measurement_sha: String,
    #[serde(default)]
    role: String,
    #[serde(default)]
    one_sided: Option<RawOneSided>,
}

#[derive(Deserialize)]
struct RawOneSided {
    side: String,
    target: String,
}

#[derive(Deserialize)]
struct RawGrid {
    interval_counts: Option<IntervalCounts>,
    overlap_refusals: Option<u64>,
    point: u8,
    n_min: u64,
    n_max: u64,
    observed: String,
    mcse: String,
    replicates: u32,
    boundary: bool,
}

#[derive(Deserialize)]
struct RawAlias {
    record_id: String,
    measurement_sha: String,
    original_functional: String,
    canonical_functional: String,
}

#[derive(Deserialize)]
struct RawReason {
    method: String,
    reason: Option<String>,
}

impl CoverageRecord {
    fn from_raw(raw: RawRecord) -> Self {
        let id = leak_str(raw.id);
        Self {
            id,
            validation_schema: raw.validation_schema,
            validation: leak_str(raw.validation),
            query: leak_str(raw.query),
            graph_class: leak_str(raw.graph_class),
            structure: leak_str(raw.structure),
            modality: leak_str(raw.modality),
            inference: leak_str(raw.inference),
            estimator: leak_str(raw.estimator),
            interval_method: leak_str(raw.interval_method),
            se_kind: leak_str(raw.se_kind),
            dependence: leak_str(raw.dependence),
            posterior: leak_str(raw.posterior),
            functional: leak_str(raw.functional),
            identification: leak_str(raw.identification),
            nominal: parse_f64(&raw.nominal, id, "nominal"),
            n_min: raw.n_min,
            n_max: raw.n_max,
            replicates_min: raw.replicates_min,
            posterior_draws_min: raw.posterior_draws_min,
            unidentified_mass_max: parse_f64(
                &raw.unidentified_mass_max,
                id,
                "unidentified_mass_max",
            ),
            observed: parse_f64(&raw.observed, id, "observed"),
            mcse: parse_f64(&raw.mcse, id, "mcse"),
            replicates: raw.replicates,
            boundary: raw.boundary,
            grid: leak_grid(raw.grid, id),
            confirmation: leak_grid(raw.confirmation, id),
            confirmed_passing_range: raw.confirmed_passing_range.map(|[lo, hi]| (lo, hi)),
            dgp: leak_str(raw.dgp),
            test: leak_str(raw.test),
            calibration_sha: leak_str(raw.measurement_sha),
        }
    }
}

impl RecordScoring {
    fn from_raw(raw: &RawRecord) -> Self {
        Self {
            role: leak_str(raw.role.clone()),
            one_sided: raw.one_sided.as_ref().map(|one_sided| {
                (
                    leak_str(one_sided.side.clone()),
                    parse_f64(&one_sided.target, &raw.id, "one_sided.target"),
                )
            }),
        }
    }
}

impl FunctionalIdentityAlias {
    fn from_raw(raw: RawAlias) -> Self {
        Self {
            record_id: leak_str(raw.record_id),
            measurement_sha: leak_str(raw.measurement_sha),
            original_functional: leak_str(raw.original_functional),
            canonical_functional: leak_str(raw.canonical_functional),
        }
    }
}

impl RawReason {
    fn into_pair(self) -> (IntervalMethod, Option<&'static str>) {
        (interval_method(&self.method), self.reason.map(leak_str))
    }
}

fn leak_grid(points: Vec<RawGrid>, id: &str) -> &'static [CoverageGridPoint] {
    if points.is_empty() {
        return &[];
    }
    leak_slice(
        points
            .into_iter()
            .map(|point| CoverageGridPoint {
                interval_counts: point.interval_counts,
                overlap_refusals: point.overlap_refusals,
                point: point.point,
                n_min: point.n_min,
                n_max: point.n_max,
                observed: parse_f64(&point.observed, id, "grid.observed"),
                mcse: parse_f64(&point.mcse, id, "grid.mcse"),
                replicates: point.replicates,
                boundary: point.boundary,
            })
            .collect(),
    )
}

fn interval_method(name: &str) -> IntervalMethod {
    match name {
        "AnalyticSe" => IntervalMethod::AnalyticSe,
        "BootstrapSe" => IntervalMethod::BootstrapSe,
        "PercentileBootstrap" => IntervalMethod::PercentileBootstrap,
        "PosteriorQuantile" => IntervalMethod::PosteriorQuantile,
        "PosteriorAbsoluteDeviation" => IntervalMethod::PosteriorAbsoluteDeviation,
        "UnitPosteriorQuantile" => IntervalMethod::UnitPosteriorQuantile,
        "IdentifiedSet" => IntervalMethod::IdentifiedSet,
        "CircularBlockSe" => IntervalMethod::CircularBlockSe,
        "SimultaneousBand" => IntervalMethod::SimultaneousBand,
        "HoeffdingOptimumSet" => IntervalMethod::HoeffdingOptimumSet,
        "AndersonRubin" => IntervalMethod::AndersonRubin,
        "None" => IntervalMethod::None,
        "DeclaredLawQuantile" => IntervalMethod::DeclaredLawQuantile,
        other => panic!("coverage snapshot: unknown interval method {other}"),
    }
}

fn parse_f64(text: &str, id: &str, field: &str) -> f64 {
    text.parse::<f64>()
        .unwrap_or_else(|_| panic!("coverage snapshot: {id} {field} is not an f64: {text}"))
}

fn leak_str(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

fn leak_slice<T>(items: Vec<T>) -> &'static [T] {
    Box::leak(items.into_boxed_slice())
}

fn leak_strs(items: Vec<String>) -> &'static [&'static str] {
    if items.is_empty() {
        return &[];
    }
    leak_slice(items.into_iter().map(leak_str).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = r#"{
        "records": [{
            "id": "cov.fixture", "validation_schema": 2, "validation": "v",
            "query": "Q", "graph_class": "g", "structure": "s", "modality": "m",
            "inference": "i", "estimator": "e", "interval_method": "analytic_se",
            "se_kind": "k", "dependence": "d", "posterior": "p", "functional": "f",
            "identification": "id", "nominal": "0.95", "n_min": 40, "n_max": 80,
            "replicates_min": 100, "posterior_draws_min": 0, "unidentified_mass_max": "0.5",
            "observed": "0.94", "mcse": "0.01", "replicates": 200, "boundary": false,
            "grid": [{
                "interval_counts": {"attempted": 10, "returned": 9, "covered": 8},
                "overlap_refusals": null, "point": 1, "n_min": 40, "n_max": 80,
                "observed": "0.9", "mcse": "0.02", "replicates": 10, "boundary": true
            }],
            "confirmed_passing_range": [40, 60], "dgp": "dgp", "test": "t",
            "measurement_sha": "abc", "role": "r",
            "one_sided": {"side": "lower", "target": "0.975"}
        }],
        "functional_identity_aliases": [],
        "attesting_record_ids": ["cov.fixture"],
        "interval_method_reasons": [
            {"method": "AnalyticSe", "reason": null},
            {"method": "None", "reason": "no interval"}
        ]
    }"#;

    #[test]
    fn a_snapshot_parses_into_records_attesting_ids_and_reasons() {
        let parsed = parse_registry(FIXTURE);
        assert_eq!(parsed.records.len(), 1);
        let record = &parsed.records[0];
        assert_eq!(record.id, "cov.fixture");
        assert_eq!(parsed.by_id["cov.fixture"], 0);
        assert_eq!(record.query, "Q");
        assert_eq!(record.interval_method, "analytic_se");
        assert_eq!(record.nominal.to_bits(), 0.95_f64.to_bits());
        assert_eq!(record.mcse.to_bits(), 0.01_f64.to_bits());
        assert_eq!((record.n_min, record.n_max, record.replicates), (40, 80, 200));
        assert_eq!(record.confirmed_passing_range, Some((40, 60)));
        assert_eq!(record.calibration_sha, "abc");
        assert_eq!(record.grid.len(), 1);
        assert_eq!(record.grid[0].observed.to_bits(), 0.9_f64.to_bits());
        assert_eq!(
            record.grid[0].interval_counts,
            Some(IntervalCounts { attempted: 10, returned: 9, covered: 8 })
        );
        assert_eq!(parsed.scoring[0].role, "r");
        assert_eq!(parsed.scoring[0].one_sided, Some(("lower", 0.975)));
        assert_eq!(parsed.attesting, ["cov.fixture"]);
        assert_eq!(
            parsed.reasons,
            [(IntervalMethod::AnalyticSe, None), (IntervalMethod::None, Some("no interval"))]
        );
    }
}
