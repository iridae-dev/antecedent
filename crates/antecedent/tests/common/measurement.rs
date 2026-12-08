//! Repeated-sampling coverage harness shared by the calibration suites.
//!
//! Every calibration test counts how often a reported interval covers a known
//! truth over `n_sim()` independent datasets, then calls [`CoverageTally::assert`].
//! The acceptance band is two-sided: `level ± 3·MCSE` with
//! `MCSE = sqrt(level·(1-level)/n)`. At the default `n = 400` and a nominal 90%
//! level that is `[0.855, 0.945]`, so both a 75% interval and a near-100%
//! interval fail. Mean interval length is reported so a passing gate also
//! records how wide the interval had to be.
//!
//! The band alone is a tolerance, not a claim that the interval's true
//! coverage is the level: an interval whose true coverage is 0.87 passes a
//! 400-replicate band most of the time. Two further rules make a pass mean
//! something:
//!
//! * **Recheck.** At fewer than [`RECHECK_N_SIM`] replicates, a cell whose
//!   coverage falls more than [`RECHECK_SHORTFALL`] (2 points) away from the
//!   level in either direction while still inside the band passes the band
//!   but prints a `measurement-recheck` line. That includes
//!   [`CoverageTally::emit`] for `reported_level` (0.95) records.
//!   `assurance/measurement.sh` re-runs such a group at the next registered
//!   look and takes that run's verdict: a run at [`DEFAULT_N_SIM`] replicates
//!   extends to [`INTERIM_N_SIM`], and a run at [`INTERIM_N_SIM`] that still
//!   prints a recheck extends to [`RECHECK_N_SIM`]. The deferral applies at
//!   [`INTERIM_N_SIM`] before the precision floor and ceiling below do.
//! * **Precision floor and ceiling.** At [`PRECISION_N_SIM`] replicates or
//!   more, coverage must lie in `[level − 2·MCSE, level + 2·MCSE]`: at 2000
//!   replicates and a 95% level that is about `[0.940, 0.960]`, and at 1000
//!   about `[0.936, 0.964]`. A cell that measures 2–4 points off at 400
//!   replicates therefore fails once it is measured precisely; a cell whose
//!   true coverage is the level fails a one-sided bound about 2% of the time.
//!   The bounds are unchanged by the intermediate look: a rate within
//!   [`RECHECK_SHORTFALL`] of the level at [`INTERIM_N_SIM`] replicates is judged
//!   against the floor and ceiling of 1000 replicates (or, under a family
//!   decision, the exact decision of that look), and a rate further away is not
//!   judged there but extended.
//!
//! "Nominal" in a test name means the cell passes both: the band at the
//! gate's replicate count and, when rechecked, the precision floor. Designs
//! whose precise measurement sits below the floor are named as boundary
//! cells and assert their measured band, not nominal ones.
//!
//! **Coverage records.** A tally built with [`CoverageTally::for_record`]
//! backs a row of `assurance/measurement/records.toml`. Each scored replicate's
//! execution is bound with [`CoverageTally::bind`] (for facade executions,
//! `common::measurement_bind::bind`), which takes the construction from the
//! runtime's own calibration match key, so a record describes exactly what
//! the facade reported. [`CoverageTally::assert`] then prints a
//! `measurement-record` line (boundary `false`), [`CoverageTally::assert_boundary_at`]
//! one flagged boundary, and [`CoverageTally::emit`] one for an
//! [`CoverageTally::unasserted`] second level scored on the same replicates
//! (boundary when it misses the nominal band). [`CoverageTally::assert_one_sided`]
//! prints a `one_sided` record for a conservative interval whose target is
//! at least nominal coverage of a true extremal bound: it states the `side`
//! and `target`, and its acceptance is a floor with no upper band or ceiling
//! ([`passes_one_sided`]). [`CoverageTally::assert_gaussian_study_t`] emits the
//! distinct `conservative_point` role for independent Gaussian study means.
//! The collector validates its exact construction and theorem declaration;
//! other nominal methods cannot adopt this role. `scripts/collect_coverage_records.py` turns those
//! lines into the registry.
//!
//! **Sample-size grid.** A record's scope is a measured range, not one row
//! count. Every record-keyed design draws its sample size through a
//! [`SampleGrid`] (`grid_n(base)` for the standard `n/2, n, 2n`), and the gate
//! runs each group once per grid point with [`GRID_POINT_ENV`] set. Each run
//! prints its `measurement-record` line with its `grid_point`; the collector
//! merges the points of one record into `n_min..n_max` with the coverage
//! measured at every point, and the record is a boundary when any point is.
//! The band, the recheck and the precision floor apply per point, so a
//! failing point is never averaged into a pass. The base point
//! ([`BASE_GRID_POINT`], also the default when the variable is unset)
//! generates exactly the replicate data the design generated before the grid;
//! the other points salt every generator in this module ([`grid_salt`]).
//!
//! **Independent confirmation.** With [`CONFIRMATION_ENV`] set, the same
//! design is measured again at the same grid points with a second, fixed seed
//! salt, so the confirmation shares no replicate data with the first
//! measurement. Its `measurement-record` lines say `"confirmation": true`, and
//! the collector keeps their tallies apart from the measurement's: a boundary
//! record whose grid points pass in both, over a contiguous run reaching the
//! top or the bottom of the grid, states that run as its
//! `confirmed_passing_range`.
//!
//! `ANTECEDENT_MEASUREMENT_NSIM` overrides the replicate count; the band
//! widens automatically with fewer replicates, and the precision floor applies
//! whenever the count reaches [`PRECISION_N_SIM`]. The gate script uses the
//! default of 400 and rechecks at 1000, then at 2000. Independent seeds run across
//! [`map_replicates`] workers (`std::thread::scope` + `available_parallelism`);
//! each seed still builds a serial [`antecedent_core::ExecutionContext::for_tests`]
//! study. Same seed, same interval. The old 1.6 h / overnight figures were
//! one-core loops.
//!
//! `ANTECEDENT_MEASUREMENT_THREADS=<n>` ([`THREADS_ENV`]) caps the worker
//! count of [`map_replicates`] (default `available_parallelism`, clamped to
//! `[1, replicates]`). `assurance/measurement/measurement_groups.py` sets it to
//! `ceil(cores / jobs)` so concurrent gate jobs share the machine instead of
//! each taking all of it. Results are folded in replicate order whatever the
//! worker count, so the cap changes no printed line.
//!
//! **Recheck by extension.** Replicate `k`'s outcome is a deterministic
//! function of `k`, so a recheck at [`INTERIM_N_SIM`] or [`RECHECK_N_SIM`] need not
//! recompute the previous look's replicates. Three variables make the gate's
//! recheck extend the previous look instead of restarting it:
//!
//! * [`TALLY_OUT_ENV`] (`ANTECEDENT_MEASUREMENT_TALLY_OUT=<path>`): every
//!   emitting tally appends its raw state (counts, length sum, bound scope,
//!   construction) as one JSON line when it is asserted or emitted. The gate
//!   sets it on every run.
//! * [`REPLICATE_START_ENV`] (`ANTECEDENT_MEASUREMENT_REPLICATE_START=<k>`):
//!   [`map_replicates`] evaluates replicates `k..n` instead of `0..n`, and
//!   marks the test thread as extending.
//! * [`PRIOR_TALLIES_ENV`] (`ANTECEDENT_MEASUREMENT_PRIOR_TALLIES=<path>`):
//!   the previous look's tally file. On an extending thread, each tally seeds
//!   itself from its prior state at its first `record` / `skip` / `bind`
//!   (before the extension's replicates are folded in, so the length sum is
//!   added in the same order as a fresh run's), and the band, recheck rule and
//!   precision floor are evaluated on the merged counts. The printed
//!   `calibration` and `measurement-record` lines equal a fresh run's at `n`.
//!
//! Only a test that draws its replicates through [`map_replicates`] (or a
//! helper built on it) extends; a serial `for rep in 0..n_sim()` loop never
//! sees the start and recomputes every replicate, and its tallies never seed,
//! so a whole-file group mixing both kinds stays correct. The seed refuses a
//! prior whose first run did not compute exactly `k` replicates through
//! `map_replicates`, so a test whose count is not `n_sim()` cannot double
//! count. A test that mixes an extended `map_replicates` with a serial
//! replicate loop feeding another tally is not supported (that tally would
//! seed too); keep every replicate of an extending test behind
//! `map_replicates`. Smoke runs ([`SMOKE_ENV`]) extend like measured runs:
//! the extension is wiring, which is what a smoke run proves.
//!
//! **Replicate digests.** Every `record` / `skip` / `bind` / `absorb` folds what
//! the replicate produced (the interval endpoints and truth as raw `f64` bits,
//! the bound scope facts, in a fixed field order; see [`ReplicateDigest`]) into
//! one 128-bit fingerprint per scored replicate. The tally keeps the first
//! [`MAX_DIGEST_PREFIX`] of them, and its `measurement-record` line and tally
//! sidecar carry the chained prefix digests at [`DIGEST_PREFIXES`] replicates
//! (`prefix_digests`: the fingerprint of the first `k` replicate fingerprints).
//! A later run at a smaller replicate count (`assurance/measurement/measurement_probe.py`)
//! reproduces the stored prefix digest exactly when the first `k` replicates
//! are bit-identical, which is what lets a coverage record stand across a
//! change that moves no measured number. The fingerprint is for equality
//! checks, not security.
//!
//! Every `measurement-recheck` line is followed by a
//! `measurement-recheck-test <test>` line naming the libtest thread (the test
//! function), so `assurance/measurement.sh` can recheck only that test of a
//! whole-file group.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    dead_code,
    reason = "each integration test binary includes this module and uses a subset of it"
)]

#[path = "measurement_decision.rs"]
mod decision;

/// Standard-normal 0.95 quantile (two-sided 90% interval).
pub const Z90: f64 = 1.644_853_626_951_472_2;

/// Standard-normal 0.975 quantile (two-sided 95% interval, the level the
/// runtime reports a standard error at).
pub const Z95: f64 = 1.959_963_984_540_054;

/// Level the runtime reports standard-error and posterior intervals at
/// (`antecedent::result::REPORTED_SE_INTERVAL_LEVEL`).
pub const REPORTED_LEVEL: f64 = 0.95;

/// Default replicate count for coverage tests.
pub const DEFAULT_N_SIM: u32 = 400;

/// Replicate count the gate script re-runs a `measurement-recheck` group at last.
pub const RECHECK_N_SIM: u32 = 2000;

/// Replicate count of the registered look between [`DEFAULT_N_SIM`] and [`RECHECK_N_SIM`]: a
/// first run's recheck extends to it, and is decided there unless it asks again.
pub const INTERIM_N_SIM: u32 = 1000;

/// Replicate count from which the precision floor and ceiling apply.
pub const PRECISION_N_SIM: u32 = 1000;

/// Absolute shortfall from the level (in coverage points) that asks for a
/// recheck at fewer than [`RECHECK_N_SIM`] replicates, on either side.
pub const RECHECK_SHORTFALL: f64 = 0.02;

/// Maximum refusal rate a run may show (1%), judged as the Monte Carlo estimate it is: the
/// skipped share may exceed it by two binomial standard errors. Skips count as misses in
/// [`CoverageTally::rate`]; the cap stops an estimator from discarding almost every draw and
/// still claiming coverage on the rest.
pub const SKIP_CAP_NUM: u32 = 1;
pub const SKIP_CAP_DEN: u32 = 100;

/// Environment variable selecting the sample-size grid point a run measures
/// (`0`, `1` or `2`; unset is the base point [`BASE_GRID_POINT`]).
pub const GRID_POINT_ENV: &str = "ANTECEDENT_MEASUREMENT_GRID_POINT";

/// Number of sample-size grid points every record-keyed tally is measured at.
pub const GRID_POINTS: usize = 3;

/// The grid point whose sample size is the design's base `n` and whose
/// replicate data is exactly the data the design generated before the grid
/// existed (no seed salt).
pub const BASE_GRID_POINT: usize = 1;

/// Sample-size grid of a coverage design: the factor applied to the design's
/// base `n` at each of the [`GRID_POINTS`] points, smallest first. The base
/// point (factor 1) is always [`BASE_GRID_POINT`].
///
/// A coverage record's measured scope is `[n at point 0, n at point 2]`; the
/// runtime labels an execution `calibrated` only inside that range and only
/// when the construction passed at every point
/// (`scripts/collect_coverage_records.py` merges the points; the matcher in
/// `antecedent_io::calibration` never extrapolates beyond them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleGrid {
    pub name: &'static str,
    /// `(numerator, denominator)` of each point's factor.
    pub factors: [(usize, usize); GRID_POINTS],
}

impl SampleGrid {
    /// `n/2, n, 2n`: the default for every design whose base `n` is a
    /// practical data size (tabular 300–1200 rows, series of 160–400 steps).
    pub const STANDARD: Self = Self { name: "standard", factors: [(1, 2), (1, 1), (2, 1)] };
    /// `3n/4, n, 2n`: short-series designs (base `n` ≤ 100 steps), whose base
    /// point is already the shortest series the construction is supported for;
    /// halving it would measure a series the runtime warns on, not the design.
    pub const SHORT_SERIES: Self = Self { name: "short_series", factors: [(3, 4), (1, 1), (2, 1)] };
    /// `n/2, n, 3n/2`: designs whose cost grows faster than `n` and that
    /// already run for hours at the base point (Bayesian derivative and
    /// response-Jacobian bands at 1000 rows, the 2500-row counterfactual
    /// designs, the ADMG front-door distribution).
    pub const HEAVY: Self = Self { name: "heavy", factors: [(1, 2), (1, 1), (3, 2)] };

    /// The design's sample size at the current grid point ([`grid_point`]).
    #[must_use]
    pub fn n(self, base: usize) -> usize {
        self.n_at(grid_point(), base)
    }

    /// The design's sample size at grid point `point` (rounded to nearest).
    #[must_use]
    pub fn n_at(self, point: usize, base: usize) -> usize {
        let (num, den) = self.factors[point];
        (base * num + den / 2) / den
    }
}

/// Sample-size grid point of this run, from [`GRID_POINT_ENV`].
///
/// # Panics
///
/// When the variable is set to anything but `0`, `1` or `2`: a typo must not
/// silently re-measure the base point under another point's label.
#[must_use]
pub fn grid_point() -> usize {
    static POINT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *POINT.get_or_init(|| match std::env::var(GRID_POINT_ENV) {
        Err(_) => BASE_GRID_POINT,
        Ok(raw) => raw
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&point| point < GRID_POINTS)
            .unwrap_or_else(|| panic!("{GRID_POINT_ENV}={raw}: want 0, 1 or 2")),
    })
}

/// Largest base `n` measured on [`SampleGrid::SHORT_SERIES`] by [`grid_n`].
pub const SHORT_SERIES_MAX_BASE: usize = 100;

/// Sample size of a design with base `base` at this run's grid point:
/// [`SampleGrid::SHORT_SERIES`] for a base of at most
/// [`SHORT_SERIES_MAX_BASE`], [`SampleGrid::STANDARD`] otherwise. Heavy designs
/// call [`SampleGrid::HEAVY`] explicitly.
#[must_use]
pub fn grid_n(base: usize) -> usize {
    grid_for(base).n(base)
}

/// The grid [`grid_n`] measures a design with base `base` on.
#[must_use]
pub fn grid_for(base: usize) -> SampleGrid {
    if base <= SHORT_SERIES_MAX_BASE { SampleGrid::SHORT_SERIES } else { SampleGrid::STANDARD }
}

/// Seed salt of this run's grid point: zero at [`BASE_GRID_POINT`] (the data
/// every design generated before the grid), a fixed distinct constant at the
/// other points, so each point measures independent replicate data and every
/// point stays deterministic.
#[must_use]
pub fn grid_salt() -> u64 {
    const SALTS: [u64; GRID_POINTS] = [0x9E6C_63D0_676A_9A98, 0, 0xD1B5_4A32_D192_ED02];
    SALTS[grid_point()] ^ validation_seed(0) ^ if confirmation() { CONFIRMATION_SALT } else { 0 }
}

/// Fresh validation seed for generators outside this module. Historical runs
/// retain their exact seeds; registered validation uses its source-fixed domain.
#[must_use]
pub fn validation_seed(seed: u64) -> u64 {
    let salt = if let Some(config) = decision::from_environment() {
        assert!(
            !confirmation(),
            "independent confirmation is not a registered family-wise coverage look"
        );
        config.validation_salt().expect("validated registered domain")
    } else {
        0
    };
    seed ^ salt
}

/// Environment variable of an independent confirmation run (`1`): every
/// generator is salted a second time ([`CONFIRMATION_SALT`]), so the run's
/// replicates are fresh data at the same designs and sample sizes.
pub const CONFIRMATION_ENV: &str = "ANTECEDENT_MEASUREMENT_CONFIRMATION";

/// Seed salt folded into [`grid_salt`] by a confirmation run. Distinct from
/// every grid point's salt, so no confirmation point reuses any measured
/// point's replicate stream.
pub const CONFIRMATION_SALT: u64 = 0x5851_F42D_4C95_7F2D;

/// Whether this is an independent confirmation run ([`CONFIRMATION_ENV`]).
#[must_use]
pub fn confirmation() -> bool {
    std::env::var(CONFIRMATION_ENV).is_ok_and(|value| value == "1")
}

/// A replicate seed for a generator that does not draw through this module
/// (e.g. `CausalRng::from_seed`): unchanged at the base point, salted at the
/// others. Every generator in this module is salted already.
#[must_use]
pub fn grid_seed(seed: u64) -> u64 {
    seed ^ grid_salt()
}

/// Environment variable naming the commit under measurement (`assurance/measurement.sh`
/// exports it). Every record carries it, so a line copied from another run or another
/// commit is refused by `scripts/collect_coverage_records.py` on its own, not only when
/// its log's trailer happens to agree.
pub const MEASURED_AT_ENV: &str = "ANTECEDENT_MEASUREMENT_SHA";

/// The commit this run measures; empty outside the gate (the collector then refuses the line).
#[must_use]
pub fn measured_at() -> String {
    std::env::var(MEASURED_AT_ENV).unwrap_or_default()
}

/// Environment variable of a wiring smoke run (`1`): tallies emit their
/// records flagged `"smoke": true` and never gate. A smoke run proves that
/// designs scale with the grid and that the records key and bind; it measures
/// nothing (it is paired with a reduced `ANTECEDENT_MEASUREMENT_NSIM`), so
/// `scripts/collect_coverage_records.py` refuses its lines unless it writes a
/// scratch registry with `--smoke`.
pub const SMOKE_ENV: &str = "ANTECEDENT_MEASUREMENT_SMOKE";

thread_local! {
    static GATED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this is a wiring smoke run ([`SMOKE_ENV`]) outside [`gated`].
#[must_use]
pub fn smoke() -> bool {
    !GATED.with(std::cell::Cell::get) && std::env::var(SMOKE_ENV).is_ok_and(|value| value == "1")
}

/// A fixed inner budget (draws, resamples, chain length, rows): `full` outside a
/// [`smoke`] run, `floor.min(full)` inside one. `floor` must keep every count a
/// support rule thresholds at or above its threshold, so a smoke run decides the
/// same units on the same code paths, only cheaply.
#[must_use]
pub fn smoke_budget(full: usize, floor: usize) -> usize {
    if smoke() { floor.min(full) } else { full }
}

/// Run `body` with the gate in force whatever [`SMOKE_ENV`] says: a test of the gate's own
/// decision on a synthetic tally asserts that decision in every run.
pub fn gated<R>(body: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            GATED.with(|gated| gated.set(self.0));
        }
    }
    let _reset = Reset(GATED.with(|gated| gated.replace(true)));
    body()
}

/// Assert `condition`, a property of the measured sample, except in a smoke run, which
/// measures nothing.
#[track_caller]
pub fn assert_measured(condition: bool, message: impl FnOnce() -> String) {
    assert!(smoke() || condition, "{}", message());
}

/// Replicate count, honoring `ANTECEDENT_MEASUREMENT_NSIM` for smoke runs.
#[must_use]
pub fn n_sim() -> u32 {
    std::env::var("ANTECEDENT_MEASUREMENT_NSIM")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_N_SIM)
}

/// Environment variable capping the worker threads of [`map_replicates`]
/// (unset: `available_parallelism`). Clamped to `[1, replicates]`.
pub const THREADS_ENV: &str = "ANTECEDENT_MEASUREMENT_THREADS";

/// Environment variable of a recheck by extension: the first replicate index
/// [`map_replicates`] evaluates (the first run's replicate count). Unset or
/// `0` runs every replicate.
pub const REPLICATE_START_ENV: &str = "ANTECEDENT_MEASUREMENT_REPLICATE_START";

/// Environment variable of a replicate shard: the end (exclusive) of the replicate
/// range [`map_replicates`] evaluates, from [`REPLICATE_START_ENV`] (`0` when unset).
/// A shard computes `start..end` of the `n_sim()` replicates on empty tallies and
/// writes their raw state (with each interval length, so a merge can fold the
/// length sum in replicate order) to [`TALLY_OUT_ENV`]; it asserts and prints
/// nothing. `assurance/measurement/measurement_shards.py` merges the states of consecutive shards
/// into the prior of an ordinary extension, which does the asserting.
pub const REPLICATE_END_ENV: &str = "ANTECEDENT_MEASUREMENT_REPLICATE_END";

/// Environment variable naming the first run's tally file an extending run
/// seeds its tallies from (written by that run under [`TALLY_OUT_ENV`]).
pub const PRIOR_TALLIES_ENV: &str = "ANTECEDENT_MEASUREMENT_PRIOR_TALLIES";

/// Environment variable naming the file every emitting tally appends its raw
/// state to, one JSON line per tally, so a later run can extend this one.
pub const TALLY_OUT_ENV: &str = "ANTECEDENT_MEASUREMENT_TALLY_OUT";

/// Worker threads for `n` replicates: [`THREADS_ENV`] when set, else
/// `available_parallelism`, clamped to `[1, n]`.
///
/// # Panics
///
/// When the variable is set to anything but a positive integer.
#[must_use]
pub fn worker_threads(n: usize) -> usize {
    let threads = match std::env::var(THREADS_ENV) {
        Err(_) => std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
        Ok(raw) => raw
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&t| t > 0)
            .unwrap_or_else(|| panic!("{THREADS_ENV}={raw}: want a positive integer")),
    };
    threads.clamp(1, n.max(1))
}

/// First replicate index of this run ([`REPLICATE_START_ENV`]; `0` when unset).
///
/// # Panics
///
/// When the variable is set to anything but a non-negative integer.
#[must_use]
pub fn replicate_start() -> u32 {
    static START: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *START.get_or_init(|| match std::env::var(REPLICATE_START_ENV) {
        Err(_) => 0,
        Ok(raw) => raw
            .trim()
            .parse::<u32>()
            .unwrap_or_else(|_| panic!("{REPLICATE_START_ENV}={raw}: want a replicate index")),
    })
}

/// End of this run's replicate shard ([`REPLICATE_END_ENV`]); `None` outside a shard.
///
/// # Panics
///
/// When the variable is set to anything but a replicate index.
#[must_use]
pub fn replicate_end() -> Option<u32> {
    static END: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *END.get_or_init(|| {
        std::env::var(REPLICATE_END_ENV).ok().map(|raw| {
            raw.trim()
                .parse::<u32>()
                .unwrap_or_else(|_| panic!("{REPLICATE_END_ENV}={raw}: want a replicate index"))
        })
    })
}

/// Whether this run is a replicate shard ([`REPLICATE_END_ENV`] is set).
fn sharding() -> bool {
    replicate_end().is_some()
}

thread_local! {
    /// Per test thread: the replicate count of the last [`map_replicates`]
    /// call, and whether that call extended a first run (`replicate_start() > 0`).
    /// libtest runs each test on its own named thread, so a whole-file group
    /// keeps one state per test.
    static MAP_STATE: std::cell::Cell<(Option<u32>, bool)> = const { std::cell::Cell::new((None, false)) };
}

/// Whether the current test thread's last [`map_replicates`] call extended a
/// first run, so its tallies seed from [`PRIOR_TALLIES_ENV`].
fn extending() -> bool {
    MAP_STATE.with(|state| state.get().1)
}

/// Replicate count of the current test thread's last [`map_replicates`] call.
fn last_map_end() -> Option<u32> {
    MAP_STATE.with(|state| state.get().0)
}

/// Prefix lengths (replicates) at which a tally reports a chained digest.
pub const DIGEST_PREFIXES: [u32; 5] = [10, 32, 100, 320, 1000];

/// Replicate fingerprints a tally retains: the longest digest prefix.
pub const MAX_DIGEST_PREFIX: usize = 1000;

/// Canonical bytes of a replicate's output: floats as raw bits, integers
/// little-endian, optional values behind a presence byte, sequences behind a
/// length, always in the fixed field order of the implementation. Two runs
/// that produce bit-identical output produce identical bytes.
pub trait ReplicateDigest {
    fn write_digest(&self, out: &mut Vec<u8>);
}

impl ReplicateDigest for f64 {
    fn write_digest(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
}

impl ReplicateDigest for u64 {
    fn write_digest(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl ReplicateDigest for u32 {
    fn write_digest(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl ReplicateDigest for usize {
    fn write_digest(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(*self as u64).to_le_bytes());
    }
}

impl ReplicateDigest for bool {
    fn write_digest(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
}

impl<T: ReplicateDigest + ?Sized> ReplicateDigest for &T {
    fn write_digest(&self, out: &mut Vec<u8>) {
        (**self).write_digest(out);
    }
}

impl<T: ReplicateDigest> ReplicateDigest for Option<T> {
    fn write_digest(&self, out: &mut Vec<u8>) {
        match self {
            Some(value) => {
                out.push(1);
                value.write_digest(out);
            }
            None => out.push(0),
        }
    }
}

impl<T: ReplicateDigest> ReplicateDigest for [T] {
    fn write_digest(&self, out: &mut Vec<u8>) {
        (self.len() as u64).write_digest(out);
        for value in self {
            value.write_digest(out);
        }
    }
}

impl<T: ReplicateDigest> ReplicateDigest for Vec<T> {
    fn write_digest(&self, out: &mut Vec<u8>) {
        self.as_slice().write_digest(out);
    }
}

impl<A: ReplicateDigest, B: ReplicateDigest> ReplicateDigest for (A, B) {
    fn write_digest(&self, out: &mut Vec<u8>) {
        self.0.write_digest(out);
        self.1.write_digest(out);
    }
}

/// 128-bit non-cryptographic fingerprint of `bytes` (two FNV-1a style lanes
/// with a final avalanche), as 16 bytes.
fn fingerprint(chunks: &[&[u8]]) -> [u8; 16] {
    fn avalanche(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    let mut a: u64 = 0xcbf2_9ce4_8422_2325;
    let mut b: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut length: u64 = 0;
    for chunk in chunks {
        for &byte in *chunk {
            a = (a ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            b = (b.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0xff51_afd7_ed55_8ccd);
            length += 1;
        }
    }
    let hi = avalanche(a ^ length);
    let lo = avalanche(b ^ hi.rotate_left(17));
    let mut out = [0_u8; 16];
    out[..8].copy_from_slice(&hi.to_le_bytes());
    out[8..].copy_from_slice(&lo.to_le_bytes());
    out
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

fn unhex_digests(text: &str) -> Vec<[u8; 16]> {
    assert!(
        text.len().is_multiple_of(32),
        "event digests: hex length {} is not a multiple of 32",
        text.len()
    );
    (0..text.len() / 32)
        .map(|index| {
            let mut digest = [0_u8; 16];
            for (k, slot) in digest.iter_mut().enumerate() {
                let at = index * 32 + 2 * k;
                *slot = u8::from_str_radix(&text[at..at + 2], 16)
                    .unwrap_or_else(|err| panic!("event digests: bad hex: {err}"));
            }
            digest
        })
        .collect()
}

/// Evaluate `f(0), …, f(n-1)` on [`worker_threads`] workers, or, when
/// [`REPLICATE_START_ENV`] is `k > 0`, `f(k), …, f(n-1)` (a recheck by
/// extension; the tallies fed afterwards seed from the first run's state).
///
/// Results come back in seed order so `bind` / `record` stay deterministic.
/// Each call is an independent dataset; `f` must be deterministic in `rep`.
/// Workers are `std::thread::scope` threads — not `rayon`, and not product
/// [`antecedent_core::ExecutionContext`] parallelism. A single replicate
/// still builds its own serial test context.
///
/// # Panics
///
/// When [`REPLICATE_START_ENV`] is at least `n`: there is nothing to extend.
pub fn map_replicates<T: Send>(n: u32, f: impl Fn(u64) -> T + Sync) -> Vec<T> {
    let start = replicate_start();
    assert!(
        start == 0 || start < n,
        "{REPLICATE_START_ENV}={start} is not below the replicate count {n}: nothing to extend"
    );
    if let Some(end) = replicate_end() {
        // A shard: `start..end` on empty tallies, which only write their state.
        assert!(
            start < end && end <= n,
            "{REPLICATE_START_ENV}={start}, {REPLICATE_END_ENV}={end}: want start < end <= {n}"
        );
        MAP_STATE.with(|state| state.set((Some(end), false)));
        return map_replicates_from(start, end, f);
    }
    MAP_STATE.with(|state| state.set((Some(n), start > 0)));
    map_replicates_from(start, n, f)
}

/// Evaluate `f(start), …, f(end-1)` on [`worker_threads`] workers, results in
/// replicate order. The building block of [`map_replicates`]; it neither reads
/// [`REPLICATE_START_ENV`] nor marks the thread as extending.
pub fn map_replicates_from<T: Send>(start: u32, end: u32, f: impl Fn(u64) -> T + Sync) -> Vec<T> {
    let n_us = usize::try_from(end.saturating_sub(start)).expect("replicate count fits usize");
    if n_us == 0 {
        return Vec::new();
    }
    let threads = worker_threads(n_us);
    if threads == 1 {
        return (start..end).map(|rep| f(u64::from(rep))).collect();
    }
    let mut out: Vec<Option<T>> = (0..n_us).map(|_| None).collect();
    // Workers carry the test's name, so the evidence trace attributes their executions to it.
    let test = std::thread::current().name().map(str::to_owned);
    std::thread::scope(|scope| {
        let f = &f;
        let mut rest = out.as_mut_slice();
        let mut first = usize::try_from(start).expect("replicate index fits usize");
        for t in 0..threads {
            let take = rest.len().div_ceil(threads - t);
            let (mine, next) = rest.split_at_mut(take);
            let begin = first;
            let mut worker = std::thread::Builder::new();
            if let Some(test) = &test {
                worker = worker.name(test.clone());
            }
            worker
                .spawn_scoped(scope, move || {
                    for (k, slot) in mine.iter_mut().enumerate() {
                        *slot = Some(f((begin + k) as u64));
                    }
                })
                .expect("replicate worker spawns");
            rest = next;
            first += take;
            if rest.is_empty() {
                break;
            }
        }
    });
    out.into_iter().map(|slot| slot.expect("every replicate was filled")).collect()
}

/// The evidence trace file variable, `antecedent::support::TRACE_ENV`. This harness is also
/// compiled into crates below the facade, which cannot name it.
pub const TRACE_ENV: &str = "ANTECEDENT_EVIDENCE_TRACE";

/// Distinguish an output's observed owner from any historical manual declarations.
fn trace_record(id: &str, declared: &std::collections::BTreeSet<String>, owner: Option<&str>) {
    let Ok(path) = std::env::var(TRACE_ENV) else {
        return;
    };
    let stem = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.file_stem().map(|stem| stem.to_string_lossy().into_owned()))
        .unwrap_or_default();
    // Cargo's `-<16 hex>` suffix, as `antecedent::support::binary_name` strips it.
    let binary = match stem.rsplit_once('-') {
        Some((name, hash)) if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => {
            name.to_owned()
        }
        _ => stem.clone(),
    };
    let test = std::thread::current().name().unwrap_or("").to_owned();
    let mut line = if let Some(owner) = owner {
        format!("record-owner\t{binary}\t{test}\t{id}\t{owner}")
    } else {
        let mut line = format!("record\t{binary}\t{test}\t{id}");
        for unit in declared {
            line.push('\t');
            line.push_str(unit);
        }
        line
    };
    line.push('\n');
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = std::io::Write::write_all(&mut file, line.as_bytes());
    }
}

/// Monte Carlo standard error of an empirical coverage rate at the level.
#[must_use]
pub fn coverage_mcse(n_sim: u32, level: f64) -> f64 {
    (level * (1.0 - level) / f64::from(n_sim)).sqrt()
}

/// Two-sided acceptance band for an empirical coverage rate.
#[must_use]
pub fn coverage_band(n_sim: u32, level: f64) -> (f64, f64) {
    let mcse = coverage_mcse(n_sim, level);
    ((level - 3.0 * mcse).max(0.0), (level + 3.0 * mcse).min(1.0))
}

/// Precision floor `level − 2·MCSE`, in force from [`PRECISION_N_SIM`]
/// replicates; `None` below that count.
#[must_use]
pub fn precision_floor(n_sim: u32, level: f64) -> Option<f64> {
    (n_sim >= PRECISION_N_SIM).then(|| level - 2.0 * coverage_mcse(n_sim, level))
}

/// Precision ceiling `level + 2·MCSE`, in force from [`PRECISION_N_SIM`]
/// replicates; `None` below that count. Symmetric counterpart of
/// [`precision_floor`]: a conservative interval that over-covers must fail
/// once it is measured precisely.
#[must_use]
pub fn precision_ceiling(n_sim: u32, level: f64) -> Option<f64> {
    (n_sim >= PRECISION_N_SIM).then(|| level + 2.0 * coverage_mcse(n_sim, level))
}

/// Whether `construction`'s interval was reported at `level`.
fn published_level(construction: &Construction, level: f64) -> bool {
    (construction.reported_level - level).abs() < 1e-9
}

/// Whether `count` skipped or refused replicates of `total` stay within the skip cap.
///
/// The share is a Monte Carlo estimate of the refusal rate: the cap
/// [`SKIP_CAP_NUM`]/[`SKIP_CAP_DEN`] is exceeded only when the share lies more than two
/// binomial standard errors (at the cap) above it.
fn skips_within_cap(count: u32, total: u32) -> bool {
    if total == 0 {
        return count == 0;
    }
    let cap = f64::from(SKIP_CAP_NUM) / f64::from(SKIP_CAP_DEN);
    let share = f64::from(count) / f64::from(total);
    let mcse = (cap * (1.0 - cap) / f64::from(total)).sqrt();
    share <= cap + 2.0 * mcse
}

/// Whether a rate at `n_sim` replicates asks for a recheck: more than
/// [`RECHECK_SHORTFALL`] from the level in either direction at fewer than
/// [`RECHECK_N_SIM`] replicates (the first run and the [`INTERIM_N_SIM`] look).
#[must_use]
pub fn needs_recheck(n_sim: u32, level: f64, rate: f64) -> bool {
    n_sim < RECHECK_N_SIM && (rate < level - RECHECK_SHORTFALL || rate > level + RECHECK_SHORTFALL)
}

/// Whether `rate` passes the two-sided band and, from [`PRECISION_N_SIM`],
/// the precision floor and ceiling. Used by gated [`CoverageTally::assert`]
/// and by [`CoverageTally::emit`] for `reported_level` records.
#[must_use]
pub fn passes_precision(n_sim: u32, level: f64, rate: f64) -> bool {
    let (lo, hi) = coverage_band(n_sim, level);
    if !(rate >= lo && rate <= hi) {
        return false;
    }
    if precision_floor(n_sim, level).is_some_and(|floor| rate < floor) {
        return false;
    }
    if precision_ceiling(n_sim, level).is_some_and(|ceiling| rate > ceiling) {
        return false;
    }
    true
}

/// Which true extremal bound a one-sided coverage record targets.
///
/// A conservative interval (e.g. the endpoint percentile bootstrap of an
/// assumption range) is built to cover a value at the edge of a set at least
/// at the level. Its record names the side of the set whose true bound is the
/// truth (and so the conservative endpoint that binds), and its acceptance is
/// a floor only ([`passes_one_sided`]): over-coverage is the claim, not a
/// failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageSide {
    /// The true lower extremal bound, covered by the conservative lower endpoint.
    Lower,
    /// The true upper extremal bound, covered by the conservative upper endpoint.
    Upper,
}

impl CoverageSide {
    /// The `side` written into a `one_sided` record.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lower => "lower",
            Self::Upper => "upper",
        }
    }
}

/// Whether `rate` passes a one-sided (at least nominal) target: at or above
/// `level − 3·MCSE`, and from [`PRECISION_N_SIM`] at or above the precision
/// floor `level − 2·MCSE`. There is no upper band and no ceiling. Mirrors the
/// `one_sided` role check in `scripts/gate_parity_schema.sh`.
#[must_use]
pub fn passes_one_sided(n_sim: u32, level: f64, rate: f64) -> bool {
    let (lo, _) = coverage_band(n_sim, level);
    rate >= lo && precision_floor(n_sim, level).is_none_or(|floor| rate >= floor)
}

/// Whether a one-sided rate asks for a recheck: more than
/// [`RECHECK_SHORTFALL`] BELOW the level at fewer than [`RECHECK_N_SIM`]
/// replicates (over-coverage never does).
#[must_use]
pub fn needs_one_sided_recheck(n_sim: u32, level: f64, rate: f64) -> bool {
    n_sim < RECHECK_N_SIM && rate < level - RECHECK_SHORTFALL
}

/// Provenance of a record-keyed tally: which test measured it, on which data
/// generating process, and which reported interval it scores.
///
/// `test` and `dgp` are function names in the calling file (or
/// `path::fn` for a DGP defined elsewhere, e.g. in `tests/common/`);
/// `interval` is the `IntervalMethod::as_str()` of the interval the test
/// scores. The construction (query, graph axis, estimator, SE kind,
/// dependence, posterior, identification) is never declared by hand: it is
/// bound from the executions themselves with [`CoverageTally::bind`], so a
/// record can only describe a construction the facade actually reported.
#[derive(Debug, Clone, Copy)]
pub struct RecordKey {
    pub test: &'static str,
    pub dgp: &'static str,
    pub interval: &'static str,
}

/// Construction of one reported interval, as the runtime keys it
/// (`antecedent_io::calibration::CalibrationKeyWire` without the level: the
/// record's level is the tally's).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Construction {
    pub query: String,
    pub graph_class: String,
    pub structure: String,
    pub modality: String,
    pub inference: String,
    pub estimator: String,
    pub interval_method: String,
    pub se_kind: String,
    pub dependence: String,
    pub posterior: String,
    pub functional: String,
    pub identification: String,
    /// Level the runtime reported this interval at. Not part of the record
    /// key (a record's level is its tally's), but an [`CoverageTally::unasserted`]
    /// tally must score exactly this level.
    pub reported_level: f64,
    /// `<kind>\t<record id>` of the evidence unit the execution reported, for the record's
    /// trace line; `None` for a construction not read from an execution.
    #[serde(skip)]
    pub unit: Option<String>,
}

/// Execution facts of one replicate that bound a record's scope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScopeFacts {
    pub row_count: u64,
    pub replicates_ok: Option<u32>,
    pub posterior_draws: Option<u32>,
    pub unidentified_mass: f64,
}

/// Construction plus the measured scope aggregated over bound replicates.
#[derive(Debug, Clone)]
struct BoundRecord {
    key: RecordKey,
    file: &'static str,
    label: Option<String>,
    product: Option<&'static str>,
    construction: Option<Construction>,
    validation: Option<String>,
    n_min: u64,
    n_max: u64,
    replicates_min: Option<u32>,
    posterior_draws_min: Option<u32>,
    unidentified_mass_max: f64,
    bound: u32,
    /// Emits without asserting (a second level scored on the same replicates).
    unasserted: bool,
    /// Manual declarations retained for historical description.
    units: std::collections::BTreeSet<String>,
    pending_owner: PendingOwner,
    owned_attempts: u32,
    /// Attempts the publisher did not answer: skips, and replicates scored as misses with no
    /// bound execution (a refusal). They are not attempts of any publisher, so they neither
    /// grant nor withhold ownership, but their share is held to the skip cap.
    refused_attempts: u32,
    observed_units: std::collections::BTreeSet<String>,
}

#[derive(Debug, Clone, Default)]
enum PendingOwner {
    #[default]
    Unbound,
    Bound(String),
    Unowned,
}

/// Running coverage count for one calibration target.
#[derive(Debug, Clone)]
pub struct CoverageTally {
    name: String,
    level: f64,
    covered: u32,
    scored: u32,
    skipped: u32,
    /// Full fixed panel budget when nominal coverage is conditional on a returned interval.
    panel_attempts: Option<u32>,
    /// Scored replicates that produced a finite, ordered interval.
    with_interval: u32,
    length_sum: f64,
    /// Each interval length in replicate order, kept only by a shard so a merge folds
    /// `length_sum` in the order a single run would.
    lengths: Vec<f64>,
    record: Option<BoundRecord>,
    /// Whether the first `record` / `skip` / `bind` has run (and, on an
    /// extending thread, seeded the tally from its prior state).
    seeded: bool,
    /// Canonical bytes folded since the last scored replicate (bound scope
    /// facts, [`Self::absorb`]), prepended to that replicate's fingerprint.
    pending: Vec<u8>,
    /// Fingerprint of each scored replicate, in order, up to
    /// [`MAX_DIGEST_PREFIX`].
    events: Vec<[u8; 16]>,
}

/// The raw state one tally writes to [`TALLY_OUT_ENV`] and an extending run
/// seeds from: everything [`CoverageTally::emit_record`] and the printed
/// line need, keyed by test thread, tally name and level.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct TallyState {
    key: String,
    level: f64,
    covered: u32,
    scored: u32,
    skipped: u32,
    with_interval: u32,
    length_sum: f64,
    /// Replicate count of the test thread's last [`map_replicates`] call when
    /// the tally was emitted; an extension must start exactly there.
    map_end: Option<u32>,
    record: Option<RecordState>,
    /// Hex of the retained replicate fingerprints (16 bytes each, in order),
    /// from which an extension continues the digest chain.
    #[serde(default)]
    event_digests: String,
    /// A shard's interval lengths in replicate order (empty outside a shard).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lengths: Vec<f64>,
    /// Chained digests of the first `k` replicate fingerprints, by `k`.
    #[serde(default)]
    prefix_digests: std::collections::BTreeMap<String, String>,
    /// A prefix belongs to one source, family, grid and validation domain.
    /// Historical extensions have no family declaration and remain unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decision_context: Option<serde_json::Value>,
}

fn decision_context() -> Option<serde_json::Value> {
    decision::from_environment().map(|config| {
        serde_json::json!({
            "config": config,
            "measured_at": measured_at(),
            "grid_point": grid_point(),
        })
    })
}

/// The measured part of a [`BoundRecord`] (its key, file and label are the
/// code's own and are not stored).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RecordState {
    construction: Option<Construction>,
    #[serde(default)]
    validation: Option<String>,
    n_min: u64,
    n_max: u64,
    replicates_min: Option<u32>,
    posterior_draws_min: Option<u32>,
    unidentified_mass_max: f64,
    bound: u32,
    #[serde(default)]
    units: std::collections::BTreeSet<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    owned_attempts: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    refused_attempts: u32,
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    observed_units: std::collections::BTreeSet<String>,
}

#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if passes the field by reference"
)]
fn is_zero(value: &u32) -> bool {
    *value == 0
}

/// The first run's tally states ([`PRIOR_TALLIES_ENV`]), by key.
fn prior_tallies() -> &'static std::collections::HashMap<String, TallyState> {
    static PRIOR: std::sync::OnceLock<std::collections::HashMap<String, TallyState>> =
        std::sync::OnceLock::new();
    PRIOR.get_or_init(|| {
        let path = std::env::var(PRIOR_TALLIES_ENV).unwrap_or_else(|_| {
            panic!("{REPLICATE_START_ENV} is set but {PRIOR_TALLIES_ENV} is not")
        });
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("{PRIOR_TALLIES_ENV}={path}: {err}"));
        let mut out = std::collections::HashMap::new();
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            let state: TallyState = serde_json::from_str(line)
                .unwrap_or_else(|err| panic!("{PRIOR_TALLIES_ENV}={path}: bad line: {err}"));
            assert!(
                !out.contains_key(&state.key),
                "{PRIOR_TALLIES_ENV}={path}: two tallies wrote the key {}",
                state.key
            );
            out.insert(state.key.clone(), state);
        }
        out
    })
}

impl CoverageTally {
    /// Start a tally for `name` at nominal `level` (e.g. `0.9`). Emits no record.
    #[must_use]
    pub fn new(name: impl Into<String>, level: f64) -> Self {
        Self {
            name: name.into(),
            level,
            covered: 0,
            scored: 0,
            skipped: 0,
            panel_attempts: None,
            with_interval: 0,
            length_sum: 0.0,
            lengths: Vec::new(),
            record: None,
            seeded: false,
            pending: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Fold extra replicate output into the next scored replicate's
    /// fingerprint (see [`ReplicateDigest`]). Call it before the `record` /
    /// `skip` of the same replicate.
    pub fn absorb(&mut self, value: &(impl ReplicateDigest + ?Sized)) {
        self.seed();
        value.write_digest(&mut self.pending);
    }

    /// Close the current replicate: its fingerprint covers the pending bytes,
    /// the event tag and the event's own canonical bytes.
    ///
    /// Ownership of the replicate: a scored replicate after one bind with a unit is an
    /// attempt of that publisher. A skip, or a miss scored with no bound execution
    /// (`refusal`: the publisher refused and returned nothing to bind), is no attempt of
    /// any publisher; it stays a miss in [`Self::rate`] and counts toward the skip cap in
    /// [`Self::observed_owner`]. A skip after a bind still names the bound unit, so a skip
    /// of another publisher makes the owner ambiguous.
    fn push_event(&mut self, tag: u8, body: &[u8], refusal: bool) {
        if let Some(record) = self.record.as_mut() {
            let skip = tag == b'S';
            match std::mem::take(&mut record.pending_owner) {
                PendingOwner::Bound(owner) => {
                    if skip {
                        record.refused_attempts += 1;
                    } else {
                        record.owned_attempts += 1;
                    }
                    record.observed_units.insert(owner);
                }
                PendingOwner::Unbound if skip || refusal => record.refused_attempts += 1,
                PendingOwner::Unowned if skip => record.refused_attempts += 1,
                PendingOwner::Unbound | PendingOwner::Unowned => {}
            }
        }
        let pending = std::mem::take(&mut self.pending);
        if self.events.len() < MAX_DIGEST_PREFIX {
            self.events.push(fingerprint(&[pending.as_slice(), &[tag][..], body]));
        }
    }

    /// Chained digests of the first `k` replicate fingerprints for every
    /// [`DIGEST_PREFIXES`] length the tally has reached.
    fn prefix_digests(&self) -> std::collections::BTreeMap<String, String> {
        DIGEST_PREFIXES
            .iter()
            .filter_map(|&k| {
                let k = usize::try_from(k).expect("prefix fits usize");
                let head = self.events.get(..k)?;
                let chunks: Vec<&[u8]> = head.iter().map(<[u8; 16]>::as_slice).collect();
                Some((k.to_string(), hex(&fingerprint(&chunks))))
            })
            .collect()
    }

    /// The key this tally's state is stored under: the libtest thread (the
    /// test function), the tally name and the level. A whole-file group runs
    /// several tests in one process, and one test scores the same name at two
    /// levels.
    fn state_key(&self) -> String {
        let thread = std::thread::current();
        format!("{}::{}@{:.6}", thread.name().unwrap_or(""), self.name, self.level)
    }

    /// Before the first mutation: on an extending thread, take over the first
    /// run's state so the extension's replicates are folded on top of it in
    /// replicate order, exactly as a fresh run would have folded them.
    ///
    /// # Panics
    ///
    /// When the prior file lacks this tally, scored another level, or its
    /// first run did not compute exactly [`replicate_start`] replicates
    /// through [`map_replicates`] (an extension would then double count or
    /// skip replicates).
    fn seed(&mut self) {
        if self.seeded {
            return;
        }
        self.seeded = true;
        if !extending() {
            return;
        }
        let key = self.state_key();
        let start = replicate_start();
        let prior = prior_tallies().get(&key).unwrap_or_else(|| {
            panic!("{}: no prior tally state under the key {key} to extend from", self.name)
        });
        assert_eq!(
            prior.decision_context,
            decision_context(),
            "{}: prior coverage prefix belongs to a different source, family, grid or validation domain",
            self.name
        );
        assert!(
            if decision::from_environment().is_some() {
                prior.level.to_bits() == self.level.to_bits()
            } else {
                (prior.level - self.level).abs() < 1e-9
            },
            "{}: the prior tally scored level {}, not {}",
            self.name,
            prior.level,
            self.level
        );
        assert!(
            prior.map_end == Some(start),
            "{}: the first run computed {:?} replicates through map_replicates, so an \
             extension cannot start at {REPLICATE_START_ENV}={start}",
            self.name,
            prior.map_end
        );
        self.covered = prior.covered;
        self.scored = prior.scored;
        self.skipped = prior.skipped;
        self.with_interval = prior.with_interval;
        self.length_sum = prior.length_sum;
        self.events = unhex_digests(&prior.event_digests);
        match (self.record.as_mut(), prior.record.as_ref()) {
            (Some(record), Some(prior)) => {
                record.construction.clone_from(&prior.construction);
                record.validation = prior
                    .validation
                    .clone()
                    .or_else(|| (prior.bound > 0).then(|| "unknown".to_owned()));
                record.n_min = prior.n_min;
                record.n_max = prior.n_max;
                record.replicates_min = prior.replicates_min;
                record.posterior_draws_min = prior.posterior_draws_min;
                record.unidentified_mass_max = prior.unidentified_mass_max;
                record.bound = prior.bound;
                record.units.extend(prior.units.iter().cloned());
                record.owned_attempts = prior.owned_attempts;
                record.refused_attempts = prior.refused_attempts;
                record.observed_units.clone_from(&prior.observed_units);
            }
            (None, None) => {}
            (mine, prior) => panic!(
                "{}: this tally {} a record but its prior state {}",
                self.name,
                if mine.is_some() { "backs" } else { "backs no" },
                if prior.is_some() { "does" } else { "does not" }
            ),
        }
    }

    /// This tally's raw state, for [`TALLY_OUT_ENV`].
    fn state(&self) -> TallyState {
        TallyState {
            key: self.state_key(),
            level: self.level,
            covered: self.covered,
            scored: self.scored,
            skipped: self.skipped,
            with_interval: self.with_interval,
            length_sum: self.length_sum,
            map_end: last_map_end(),
            decision_context: decision_context(),
            event_digests: hex(&self.events.concat()),
            lengths: self.lengths.clone(),
            prefix_digests: self.prefix_digests(),
            record: self.record.as_ref().map(|record| RecordState {
                construction: record.construction.clone(),
                validation: record.validation.clone(),
                n_min: record.n_min,
                n_max: record.n_max,
                replicates_min: record.replicates_min,
                posterior_draws_min: record.posterior_draws_min,
                unidentified_mass_max: record.unidentified_mass_max,
                bound: record.bound,
                units: record.units.clone(),
                owned_attempts: record.owned_attempts,
                refused_attempts: record.refused_attempts,
                observed_units: record.observed_units.clone(),
            }),
        }
    }

    /// The first step of every emission: append this tally's state to
    /// [`TALLY_OUT_ENV`] when it is set, and refuse to emit a tally on an
    /// extending thread that was never seeded (fed before `map_replicates`
    /// ran, so its counts would cover the extension alone).
    ///
    /// # Panics
    ///
    /// As described, or when the state file cannot be written.
    fn finish(&self) {
        assert!(
            self.seeded || !extending(),
            "{}: emitted on an extending thread without seeding from the first run; feed \
             every replicate of an extending test through map_replicates",
            self.name
        );
        let Ok(path) = std::env::var(TALLY_OUT_ENV) else {
            return;
        };
        let line = serde_json::to_string(&self.state()).expect("tally state serializes");
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .unwrap_or_else(|err| panic!("{TALLY_OUT_ENV}={path}: {err}"));
        // One write per line: a whole-file group's tests append concurrently.
        std::io::Write::write_all(&mut file, format!("{line}\n").as_bytes())
            .unwrap_or_else(|err| panic!("{TALLY_OUT_ENV}={path}: {err}"));
    }

    /// The `measurement-recheck` line and the `measurement-recheck-test`
    /// line that names this test for a per-test recheck.
    fn print_recheck(&self, attempts: u32, rate: f64) {
        let side = if rate < self.level { "below" } else { "above" };
        eprintln!(
            "measurement-recheck {}: coverage={rate:.3} is more than {RECHECK_SHORTFALL:.2} \
             {side} {:.2} at {attempts} replicates; re-run at a later registered look, \
             up to ANTECEDENT_MEASUREMENT_NSIM={RECHECK_N_SIM}",
            self.name, self.level
        );
        if let Some(test) = std::thread::current().name() {
            eprintln!("measurement-recheck-test {test}");
        }
    }

    /// Tally that backs a coverage record in `assurance/measurement/records.toml`.
    ///
    /// The single emission entry point. Bind every scored replicate's
    /// execution with [`Self::bind`]; [`Self::assert`] /
    /// [`Self::assert_boundary_at`] (or [`Self::emit`] for an
    /// [`Self::unasserted`] tally) then print one `measurement-record <json>`
    /// line, which `scripts/collect_coverage_records.py` collects.
    #[must_use]
    #[track_caller]
    pub fn for_record(key: RecordKey, level: f64) -> Self {
        let file = std::panic::Location::caller().file();
        let mut tally = Self::new(key.test, level);
        tally.record = Some(BoundRecord {
            key,
            file,
            label: None,
            product: None,
            construction: None,
            validation: None,
            n_min: u64::MAX,
            n_max: 0,
            replicates_min: None,
            posterior_draws_min: None,
            unidentified_mass_max: 0.0,
            bound: 0,
            unasserted: false,
            units: std::collections::BTreeSet::new(),
            pending_owner: PendingOwner::Unbound,
            owned_attempts: 0,
            refused_attempts: 0,
            observed_units: std::collections::BTreeSet::new(),
        });
        tally
    }

    /// Interval method a record-keyed tally scores.
    #[must_use]
    pub fn record_interval(&self) -> Option<&'static str> {
        self.record.as_ref().map(|record| record.key.interval)
    }

    /// Identify an output independently of its interval construction's match key.
    #[must_use]
    pub fn for_product(mut self, product: &'static str) -> Self {
        assert!(!product.is_empty() && !product.contains(char::is_whitespace));
        let record = self.record.as_mut().expect("a product belongs to a record");
        assert!(record.product.replace(product).is_none(), "one product per assay");
        self
    }

    /// The same tally under another name, its record unchanged: the name keys its state and
    /// decision, so two tallies of one test at one level (two interval methods) need two.
    #[must_use]
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Distinguish several records one test emits for the same interval
    /// (e.g. one per grid point).
    #[must_use]
    pub fn labelled(mut self, label: impl Into<String>) -> Self {
        let label = label.into();
        self.name = format!("{} [{label}]", self.name);
        if let Some(record) = self.record.as_mut() {
            record.label = Some(label);
        }
        self
    }

    /// Declare an evidence unit the record measures, for an execution that reports none (a
    /// kernel below the facade, or a route whose result carries no unit): `kind` is `matrix`,
    /// `construction`, `graphless` or `capability`, and `id` the unit's record id. Above the
    /// facade the unit must be one the test executed (`scripts/evidence_links.py`).
    ///
    /// # Panics
    ///
    /// On a tally without a record.
    #[must_use]
    pub fn measures(mut self, kind: &str, id: &str) -> Self {
        let name = self.name.clone();
        self.record
            .as_mut()
            .unwrap_or_else(|| panic!("{name}: a declared unit needs a record"))
            .units
            .insert(format!("{kind}\t{id}"));
        self
    }

    /// A tally scored on the same replicates at a second level (the runtime's
    /// reported level when the gate asserts another). It is never asserted
    /// against the gate band as a pass/fail of the cargo test, but
    /// [`Self::emit`] applies the same precision floor, ceiling and recheck
    /// rule as [`Self::assert`]: a miss marks the record a boundary, and a
    /// shortfall/overshoot near the level prints `measurement-recheck` so the
    /// gate remeasures at the next registered look.
    #[must_use]
    pub fn unasserted(mut self) -> Self {
        if let Some(record) = self.record.as_mut() {
            record.unasserted = true;
        }
        self
    }

    /// Bind one replicate's execution: the construction the runtime keyed
    /// the scored interval under, and the execution's scope facts.
    ///
    /// # Panics
    ///
    /// When the construction differs between replicates, when it is not the
    /// interval method the record declared, or on a tally without a record.
    pub fn bind(&mut self, construction: &Construction, scope: ScopeFacts) {
        self.bind_validation(construction, scope, "unknown");
    }

    /// Bind an execution's verified support validation mode; unknown is not a support coordinate.
    pub fn bind_validation(
        &mut self,
        construction: &Construction,
        scope: ScopeFacts,
        validation: &str,
    ) {
        assert!(matches!(validation, "unknown" | "not_applicable" | "none" | "cheap" | "full"));
        self.seed();
        let name = self.name.clone();
        let record = self
            .record
            .as_mut()
            .unwrap_or_else(|| panic!("{name}: bind on a tally without a record"));
        assert_eq!(
            construction.interval_method, record.key.interval,
            "{name}: the scored interval is not the one the runtime reported as {}",
            construction.interval_method
        );
        if record.unasserted {
            assert!(
                (construction.reported_level - self.level).abs() < 1e-9,
                "{name}: the runtime reported this interval at {}, not at the unasserted tally's {}",
                construction.reported_level,
                self.level
            );
        }
        // A record names a unit only for an interval that unit publishes: the tally's level
        // must be the level the runtime reported the interval at. An interval re-formed at
        // another level from the published standard error or draws is the harness's
        // construction, not the unit's (no facade route takes a caller level for it), so it
        // binds no owner and emits no record ([`Self::reconstructed_level`]).
        let published = record.key.interval == "none" || published_level(construction, self.level);
        record.pending_owner = match (&record.pending_owner, &construction.unit) {
            (PendingOwner::Unbound, Some(unit)) if published => PendingOwner::Bound(unit.clone()),
            _ => PendingOwner::Unowned,
        };
        // The unit is what one replicate's execution decided, not part of the construction:
        // a data-dependent row admits some replicates and not others.
        let keyed = Construction { unit: None, ..construction.clone() };
        match &record.construction {
            Some(seen) => assert_eq!(
                *seen, keyed,
                "{name}: replicates were keyed under different constructions"
            ),
            None => record.construction = Some(keyed),
        }
        match &record.validation {
            Some(previous) => assert_eq!(
                previous, validation,
                "{name}: replicates have different support validation modes"
            ),
            None => record.validation = Some(validation.to_owned()),
        }
        record.bound += 1;
        record.n_min = record.n_min.min(scope.row_count);
        record.n_max = record.n_max.max(scope.row_count);
        record.replicates_min = min_opt(record.replicates_min, scope.replicates_ok);
        record.posterior_draws_min = min_opt(record.posterior_draws_min, scope.posterior_draws);
        record.unidentified_mass_max = record.unidentified_mass_max.max(scope.unidentified_mass);
        scope.row_count.write_digest(&mut self.pending);
        scope.replicates_ok.write_digest(&mut self.pending);
        scope.posterior_draws.write_digest(&mut self.pending);
        scope.unidentified_mass.write_digest(&mut self.pending);
    }

    /// A versioned, complete-family Monte Carlo decision, when requested by
    /// the runner. The binomial denominator keeps the tally's existing skip and
    /// refusal semantics; the spending look uses the planned attempt budget.
    fn family_decision(&self, lower_only: bool) -> Option<decision::Decision> {
        if smoke() {
            return None;
        }
        let config = decision::from_environment()?;
        assert!(
            !confirmation(),
            "independent confirmation is not a registered family-wise coverage look"
        );
        // A tracked outer map completed its fixed attempt budget. Serial
        // tallies must account for every attempt; a smaller conditional subset
        // requires a tracked map, never an unobserved stopping prefix.
        if let Some(end) = last_map_end() {
            assert_eq!(
                end,
                n_sim(),
                "{}: outer replicate budget is not the registered look",
                self.name
            );
        } else {
            assert_eq!(
                self.attempts(),
                n_sim(),
                "{}: conditional coverage requires a tracked fixed-attempt map",
                self.name
            );
        }
        let decision = config
            .evaluate(n_sim(), self.attempts(), self.covered, self.level, lower_only)
            .unwrap_or_else(|error| panic!("{}: invalid family decision: {error}", self.name));
        let key = serde_json::json!([
            std::thread::current().name().unwrap_or("unnamed"),
            self.name,
            self.level.to_bits(),
            self.record_id(),
        ])
        .to_string();
        decision::register_cell(&key, &decision, self.level);
        Some(decision)
    }

    fn log_family_decision(&self, decision: &decision::Decision) {
        let payload = serde_json::json!({
            "test": std::thread::current().name().unwrap_or("unnamed"),
            "name": self.name,
            "nominal": self.level,
            "record_id": self.record_id(),
            "grid_point": grid_point(),
            "measured_at": measured_at(),
            "decision_protocol": decision,
        });
        let line = format!("measurement-decision {payload}\n");
        let _ = std::io::Write::write_all(&mut std::io::stderr().lock(), line.as_bytes());
    }

    /// Whether the rate passes the nominal band and the precision floor /
    /// ceiling at [`PRECISION_N_SIM`] replicates or more.
    fn passes_nominal(&self) -> bool {
        self.family_decision(false).map_or_else(
            || passes_precision(self.attempts(), self.level, self.rate()),
            |decision| decision.compatible,
        )
    }

    /// Print an [`Self::unasserted`] tally's line and its record.
    ///
    /// Applies the same band, floor, ceiling and recheck rule as
    /// [`Self::assert`]. A miss is recorded as a boundary (the cargo test
    /// still passes); a rate more than [`RECHECK_SHORTFALL`] from the level
    /// below [`RECHECK_N_SIM`] prints `measurement-recheck` so the gate
    /// remeasures.
    /// Persist this tally's raw state for extension without gating or printing
    /// a `calibration` line: for a tally that is only ever [`Self::record`]ed
    /// (an info-only accumulator never [`Self::assert`]ed or [`Self::emit`]ted,
    /// e.g. a class-prior's weighted-mean or a class-set's other-endpoint
    /// tally). Without this, [`Self::seed`] still fires on such a tally's first
    /// `record` call on an extending thread (it does not know the tally is
    /// info-only), and panics for want of prior state that a normal `assert`/
    /// `emit` would have written on the first run. Call once after every
    /// replicate has been recorded, alongside the info-only tally's own report.
    pub fn persist(&self) {
        // A shard's `finish` only writes its tally state; an unsharded run persists the same way.
        self.finish();
    }

    ///
    /// # Panics
    ///
    /// On a tally that is not unasserted, or that bound no execution.
    pub fn emit(&self) {
        assert!(
            self.record.as_ref().is_some_and(|record| record.unasserted),
            "{}: emit is for unasserted record tallies",
            self.name
        );
        self.finish();
        if sharding() {
            return;
        }
        let attempts = self.attempts();
        let rate = self.rate();
        let (lo, hi) = coverage_band(attempts, self.level);
        let floor = precision_floor(attempts, self.level);
        let ceiling = precision_ceiling(attempts, self.level);
        eprintln!(
            "calibration {} (recorded, not gated): nominal={:.2} coverage={:.3} mcse={:.4} \
             band=[{lo:.3}, {hi:.3}]{}{} mean_length={:.4} ({}/{} covered, {} skipped)",
            self.name,
            self.level,
            rate,
            coverage_mcse(attempts.max(1), self.level),
            floor.map_or(String::new(), |f| format!(" floor={f:.3}")),
            ceiling.map_or(String::new(), |c| format!(" ceiling={c:.3}")),
            self.mean_length(),
            self.covered,
            attempts,
            self.skipped
        );
        if needs_recheck(attempts, self.level, rate) {
            self.print_recheck(attempts, rate);
        }
        if let Some(decision) = self.family_decision(false) {
            self.log_family_decision(&decision);
            let unresolved = n_sim() < RECHECK_N_SIM && needs_recheck(attempts, self.level, rate);
            self.emit_record(!decision.compatible || unresolved, "reported_level");
            return;
        }
        // A short run more than RECHECK_SHORTFALL under the level is unresolved until
        // the recheck at a later look supersedes it; until then it is a boundary,
        // never a nominal pass.
        let unresolved_shortfall =
            attempts < RECHECK_N_SIM && rate < self.level - RECHECK_SHORTFALL;
        self.emit_record(!self.passes_nominal() || unresolved_shortfall, "reported_level");
    }

    /// Record a named boundary cell whose coverage the test measures but does
    /// not gate (e.g. a series below its SE family's short-series threshold,
    /// where the runtime warns). The record is always a boundary.
    ///
    /// # Panics
    ///
    /// On a tally without a record, or one that bound no execution.
    pub fn emit_named_boundary(&self) {
        assert!(self.record.is_some(), "{}: emit_named_boundary needs a record tally", self.name);
        self.finish();
        if sharding() {
            return;
        }
        let attempts = self.attempts();
        eprintln!(
            "calibration-boundary {} (recorded, not gated): nominal={:.2} coverage={:.3} \
             mean_length={:.4} ({}/{} covered, {} skipped)",
            self.name,
            self.level,
            self.rate(),
            self.mean_length(),
            self.covered,
            attempts,
            self.skipped
        );
        self.emit_record(true, "named_boundary");
    }

    /// Canonical emitter identity of this bound tally, for allocation checks.
    /// Returns `None` until the first actual producer has supplied its construction.
    pub fn record_id(&self) -> Option<String> {
        let record = self.record.as_ref()?;
        let construction = record.construction.as_ref()?;
        // A nominal level is in [0, 1], so the rounded percentage is in [0, 100].
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a nominal level is in [0, 1], so the rounded percentage is in [0, 100]"
        )]
        let level_pct = (self.level * 100.0).round() as u32;
        let mut id = format!(
            "cov.{}.{}.{}.{}.l{level_pct}.{}",
            snake(&construction.query),
            snake(&construction.graph_class),
            construction.inference.to_ascii_lowercase(),
            construction.interval_method,
            record.key.test
        );
        id.push_str(".v2_validation_");
        id.push_str(record.validation.as_deref().unwrap_or("unknown"));
        // The structures a test may measure beside the fixed graph on one base.
        if matches!(construction.structure.as_str(), "accepted" | "graph_posterior") {
            id.push_str(".v2_structure_");
            id.push_str(&construction.structure);
        }
        if let Some(label) = &record.label {
            id.push('.');
            id.push_str(&sanitize_label(label));
        }
        Some(id)
    }

    fn emit_record(&self, boundary: bool, role: &str) {
        self.emit_record_as(boundary, role, None);
    }

    /// Whether this interval tally scores a level other than the one the runtime reported
    /// its interval at (e.g. 0.90 re-formed from a 0.95 publication's standard error or
    /// draws). Such a tally still gates as a check of the construction rule, but it is no
    /// measurement of a published product: it names no owner and emits no record.
    #[must_use]
    pub fn reconstructed_level(&self) -> bool {
        self.record.as_ref().is_some_and(|record| {
            record.key.interval != "none"
                && record
                    .construction
                    .as_ref()
                    .is_some_and(|construction| !published_level(construction, self.level))
        })
    }

    /// The unique publisher bound to every attempt it answered, including the current extension.
    ///
    /// Refused attempts (skips and unbound refusal misses, see [`Self::push_event`]) are not
    /// attempts of the publisher. They keep the owner while their share of all attempts is
    /// within the skip cap, including for panel coverage conditioned on returning an interval.
    pub fn observed_owner(&self) -> Option<&str> {
        let record = self.record.as_ref()?;
        let attempted = self.panel_attempts.unwrap_or_else(|| self.attempts());
        record
            .observed_units
            .first()
            .filter(|owner| {
                record.owned_attempts + record.refused_attempts == attempted
                    && record.owned_attempts > 0
                    && skips_within_cap(record.refused_attempts, attempted)
                    && matches!(record.pending_owner, PendingOwner::Unbound)
                    && record.observed_units.len() == 1
                    && (record.units.is_empty()
                        || record.units.len() == 1 && record.units.contains(*owner))
            })
            .map(String::as_str)
    }

    /// [`Self::emit_record`] with the `one_sided` side and target of a
    /// `one_sided` record ([`Self::assert_one_sided`]); `None` for every other role.
    #[allow(clippy::too_many_lines, reason = "one record assembled field by field")]
    fn emit_record_as(&self, boundary: bool, role: &str, one_sided: Option<(CoverageSide, &str)>) {
        let Some(record) = self.record.as_ref() else {
            return;
        };
        let construction = record
            .construction
            .as_ref()
            .unwrap_or_else(|| panic!("{}: record tally never bound to an execution", self.name));
        if self.reconstructed_level() {
            eprintln!(
                "calibration-unrecorded {}: level {} is re-formed from the interval published at \
                 {}; gated as a construction check, not recorded",
                self.name, self.level, construction.reported_level
            );
            return;
        }
        let file = record.file.replace('\\', "/");
        let dgp = if record.key.dgp.contains("::") {
            record.key.dgp.to_string()
        } else {
            format!("{file}::{}", record.key.dgp)
        };
        let id = self.record_id().expect("bound record identity");
        let rate = self.rate();
        let attempts = self.attempts();
        let owner = self.observed_owner();
        trace_record(&id, &record.units, owner);
        let mut payload = serde_json::json!({
                "id": id,
                "validation_schema": 2,
                "validation": record.validation.as_deref().unwrap_or("unknown"),
                "query": construction.query,
                "graph_class": construction.graph_class,
                "structure": construction.structure,
                "modality": construction.modality,
                "inference": construction.inference,
                "estimator": construction.estimator,
                "interval_method": construction.interval_method,
                "se_kind": construction.se_kind,
                "dependence": construction.dependence,
                "posterior": construction.posterior,
                "functional": construction.functional,
                "identification": construction.identification,
                "nominal": self.level,
                "n_min": record.n_min,
                "n_max": record.n_max,
                "replicates_min": record.replicates_min.unwrap_or(0),
                "posterior_draws_min": record.posterior_draws_min.unwrap_or(0),
                "unidentified_mass_max": record.unidentified_mass_max,
                "observed": rate,
                "mcse": (rate * (1.0 - rate) / f64::from(attempts.max(1))).sqrt(),
                "replicates": attempts,
                "bound_replicates": record.bound,
                "prefix_digests": self.prefix_digests(),
                "grid_point": grid_point(),
                "measured_at": measured_at(),
                "boundary": boundary,
                "role": role,
                "dgp": dgp,
                "test": format!("{file}::{}", record.key.test),
        });
        if let Some((kind, unit)) = owner.and_then(|owner| owner.split_once('\t')) {
            payload["result_unit"] = serde_json::json!([kind, unit]);
            // Scoped panels report the full budget and refusals separately in interval_counts.
            if self.panel_attempts.is_none() && record.refused_attempts > 0 {
                payload["refused_replicates"] = serde_json::json!(record.refused_attempts);
            }
        }
        if let Some(product) = record.product {
            payload["assay_product"] = serde_json::Value::String(product.to_owned());
        }
        if let Some((side, target)) = one_sided {
            payload["one_sided"] = serde_json::json!({ "side": side.as_str(), "target": target });
        }
        if role == "exact_fixture" {
            assert_eq!(
                self.events.len(),
                1,
                "{}: an exact fixture records one comparison",
                self.name
            );
            payload["prefix_digests"] = serde_json::json!({
                "1": hex(&fingerprint(&[self.events[0].as_slice()])),
            });
        } else if role != "named_boundary"
            && let Some(decision) =
                self.family_decision(matches!(role, "one_sided" | "conservative_point"))
        {
            payload["decision_protocol"] =
                serde_json::to_value(decision).expect("decision serializes");
        }
        if role == "conservative_point" {
            payload["conservative_point"] = serde_json::json!({
                "target": "common_marginal_study_mean",
                "justification": "independent_gaussian_study_t.ibragimov_mueller_2010.v1",
            });
        }
        if smoke() {
            payload["smoke"] = serde_json::Value::Bool(true);
        }
        if confirmation() {
            payload["confirmation"] = serde_json::Value::Bool(true);
        }
        // One write of the whole line: a whole-file gate group runs its tests on
        // several threads with stdout and stderr in one pipe, and a line written
        // in pieces can be split by another test's `test ... ok`, which leaves
        // the collector an unparseable record.
        let line = format!("measurement-record {payload}\n");
        let _ = std::io::Write::write_all(&mut std::io::stderr().lock(), line.as_bytes());
    }

    /// Record one replicate's interval `[lo, hi]` against `truth`.
    ///
    /// A non-finite or inverted interval counts as a miss, never as a skip, so
    /// an estimator cannot improve its coverage by failing to report.
    pub fn record(&mut self, interval: Option<(f64, f64)>, truth: f64) {
        assert!(
            self.record.as_ref().is_none_or(|record| record.key.interval != "none"),
            "{}: a non-interval performance record cannot score interval containment",
            self.name,
        );
        self.seed();
        self.scored += 1;
        let mut body = Vec::with_capacity(25);
        interval.write_digest(&mut body);
        truth.write_digest(&mut body);
        let interval = interval.filter(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi);
        self.push_event(b'R', &body, interval.is_none());
        let Some((lo, hi)) = interval else {
            return;
        };
        self.with_interval += 1;
        self.length_sum += hi - lo;
        if sharding() {
            self.lengths.push(hi - lo);
        }
        if truth >= lo && truth <= hi {
            self.covered += 1;
        }
    }

    /// Score one exact fixture.
    ///
    /// `output` is the publisher's returned values and is the digest. `passed` is recorded
    /// beside those values. The comparison is one execution of fixed inputs: it is not a
    /// success rate and not interval coverage. Those stay on [`Self::record_performance`]
    /// and [`Self::record`] for independently generated datasets.
    pub fn record_exact_fixture(&mut self, output: &(impl ReplicateDigest + ?Sized), passed: bool) {
        assert!(
            self.record.as_ref().is_none_or(|record| record.key.interval == "none"),
            "{}: an exact fixture declares interval method 'none'",
            self.name,
        );
        assert_eq!(self.attempts(), 0, "{}: an exact fixture is one comparison", self.name);
        self.absorb(output);
        self.scored = 1;
        self.covered = u32::from(passed);
        self.push_event(b'X', &[u8::from(passed)], false);
    }

    /// Emit the one exact comparison. A miss fails the fixture.
    ///
    /// The recorded trial count stays 1 at every measurement budget. No family-wise
    /// success-rate look is applied.
    pub fn assert_exact_fixture(&self, criterion: &str) {
        assert!(
            self.record.as_ref().is_some_and(|record| record.key.interval == "none"),
            "{}: an exact fixture is a non-interval score",
            self.name,
        );
        assert!(
            !criterion.trim().is_empty(),
            "{}: an exact fixture names its comparison",
            self.name
        );
        assert_eq!(self.attempts(), 1, "{}: an exact fixture is one comparison", self.name);
        self.finish();
        if sharding() {
            return;
        }
        assert!(self.covered == 1, "{}: exact fixture `{criterion}` failed", self.name);
        self.emit_record(false, "exact_fixture");
    }

    /// Emit one frozen rule of a repeated-sampling study, scored as one comparison.
    ///
    /// Outside a [`smoke`] run this is [`Self::assert_exact_fixture`]. A smoke run repeats the
    /// study only [`n_sim`] times, which measures nothing about a rule frozen over its full
    /// repetition floor, so its comparison is emitted as a smoke line and not gated.
    pub fn assert_study_rule(&self, criterion: &str) {
        if !smoke() {
            self.assert_exact_fixture(criterion);
            return;
        }
        assert!(
            self.record.as_ref().is_some_and(|record| record.key.interval == "none"),
            "{}: a study rule is a non-interval score",
            self.name,
        );
        assert_eq!(self.attempts(), 1, "{}: a study rule is one comparison", self.name);
        self.finish();
        if sharding() {
            return;
        }
        self.emit_smoke(false, "exact_fixture");
    }

    /// Score a point estimate, decision or other non-interval product against synthetic truth.
    ///
    /// `output` is the scored observation that the probe must reproduce. A failed product
    /// contributes a miss. The record's method is `none` and no interval length is computed.
    /// Each call is one independently generated dataset. A fixed fixture uses
    /// [`Self::record_exact_fixture`].
    pub fn record_performance(&mut self, output: &(impl ReplicateDigest + ?Sized), success: bool) {
        assert!(
            self.record.as_ref().is_none_or(|record| record.key.interval == "none"),
            "{}: a performance tally declares interval method 'none'",
            self.name,
        );
        self.absorb(output);
        self.scored += 1;
        self.covered += u32::from(success);
        self.push_event(b'P', &[u8::from(success)], !success);
    }

    /// Enforce the prespecified minimum success rate for this named performance criterion.
    ///
    /// The existing one-sided rate protocol and its stop/recheck rules are used without
    /// reporting interval coverage. The target rate is stored in the legacy `nominal` field.
    pub fn assert_performance(&self, criterion: &str) {
        assert!(
            self.record.as_ref().is_some_and(|record| record.key.interval == "none"),
            "{}: performance is a non-interval score",
            self.name,
        );
        self.assert_one_sided(CoverageSide::Lower, criterion);
    }

    /// Record a replicate that could not be evaluated for a documented reason
    /// (e.g. a refused fit on a degenerate draw). A skip counts as a miss in
    /// [`Self::rate`] and is capped at [`SKIP_CAP_NUM`]/[`SKIP_CAP_DEN`] in
    /// [`Self::assert`].
    pub fn skip(&mut self) {
        self.seed();
        self.skipped += 1;
        self.push_event(b'S', &[], true);
    }

    /// Scored replicates plus skips: the denominator of [`Self::rate`].
    #[must_use]
    pub fn attempts(&self) -> u32 {
        self.scored + self.skipped
    }

    /// The numerator of [`Self::rate`]: replicates whose interval covered
    /// the recorded truth (a plain per-replicate flag counter reuses this by
    /// recording a fixed in-range/out-of-range pair, see e.g. a short-series
    /// warning rate that must stay extension-safe across a recheck).
    #[must_use]
    pub fn covered(&self) -> u32 {
        self.covered
    }

    /// Empirical coverage over scored replicates and skips (skips are misses).
    #[must_use]
    pub fn rate(&self) -> f64 {
        let n = self.attempts();
        if n == 0 { f64::NAN } else { f64::from(self.covered) / f64::from(n) }
    }

    /// Mean interval length over replicates that produced an interval.
    #[must_use]
    pub fn mean_length(&self) -> f64 {
        if self.with_interval == 0 {
            f64::NAN
        } else {
            self.length_sum / f64::from(self.with_interval)
        }
    }

    /// Assert nominal coverage; at most [`SKIP_CAP_NUM`]/[`SKIP_CAP_DEN`] of
    /// replicates may be skipped (skips count as misses).
    ///
    /// The two-sided band `level ± 3·MCSE` always applies. From
    /// [`PRECISION_N_SIM`] replicates the floor `level − 2·MCSE` and ceiling
    /// `level + 2·MCSE` apply as well; below [`RECHECK_N_SIM`] replicates a rate
    /// more than [`RECHECK_SHORTFALL`] from the level in either direction passes
    /// but prints a `measurement-recheck` line for the gate script to act on,
    /// before the floor and ceiling are applied.
    ///
    /// # Panics
    ///
    /// When coverage falls outside the band, below the precision floor, above
    /// the precision ceiling, or too many replicates were skipped.
    pub fn assert(&self) {
        assert!(
            !self.record.as_ref().is_some_and(|record| record.unasserted),
            "{}: an unasserted tally is emitted, not asserted",
            self.name
        );
        self.finish();
        if sharding() {
            return;
        }
        if smoke() {
            self.emit_smoke(!self.passes_nominal(), "gated");
            return;
        }
        self.check_skips();
        if let Some(decision) = self.family_decision(false) {
            self.log_family_decision(&decision);
            // Retain the original inexpensive first-look screen. This is an
            // extension request, not evidence of a nominal coverage failure.
            if n_sim() < RECHECK_N_SIM && needs_recheck(self.attempts(), self.level, self.rate()) {
                self.print_recheck(self.attempts(), self.rate());
                self.emit_record(false, "gated");
                return;
            }
            assert!(
                decision.compatible,
                "{}: suite coverage decision rejects nominal compatibility (p={}, family risk={})",
                self.name, decision.p_value, decision.config.family_alpha
            );
            self.emit_record(false, "gated");
            return;
        }
        let attempts = self.attempts();
        let (lo, hi) = coverage_band(attempts, self.level);
        let rate = self.rate();
        let mcse = coverage_mcse(attempts, self.level);
        let floor = precision_floor(attempts, self.level);
        let ceiling = precision_ceiling(attempts, self.level);
        eprintln!(
            "calibration {}: nominal={:.2} coverage={rate:.3} mcse={mcse:.4} band=[{lo:.3}, {hi:.3}]{}{} \
             mean_length={:.4} ({}/{} covered, {} skipped)",
            self.name,
            self.level,
            floor.map_or(String::new(), |f| format!(" floor={f:.3}")),
            ceiling.map_or(String::new(), |c| format!(" ceiling={c:.3}")),
            self.mean_length(),
            self.covered,
            attempts,
            self.skipped
        );
        // Below the final look, a rate that warrants a recheck defers its pass/fail to
        // the next look rather than hard-failing the wide first-pass band (or, at the
        // intermediate look, the floor and ceiling of 1000 replicates): the gate
        // re-measures on the `measurement-recheck` line, and the precision
        // floor/ceiling at the look that decides is authoritative. Without this, a
        // heavy-tailed design whose first-pass draw lands just outside the band panics
        // before the recheck it needs can fire.
        if needs_recheck(attempts, self.level, rate) {
            self.print_recheck(attempts, rate);
            self.emit_record(false, "gated");
            return;
        }
        assert!(
            rate >= lo && rate <= hi,
            "{} {:.0}% coverage={rate:.3} outside [{lo:.3}, {hi:.3}] ({}/{})",
            self.name,
            self.level * 100.0,
            self.covered,
            attempts
        );
        if let Some(floor) = floor {
            assert!(
                rate >= floor,
                "{} {:.0}% coverage={rate:.3} below the precision floor {floor:.3} \
                 (level - 2 MCSE at {attempts} replicates; {}/{})",
                self.name,
                self.level * 100.0,
                self.covered,
                attempts
            );
        }
        if let Some(ceiling) = ceiling {
            assert!(
                rate <= ceiling,
                "{} {:.0}% coverage={rate:.3} above the precision ceiling {ceiling:.3} \
                 (level + 2 MCSE at {attempts} replicates; {}/{})",
                self.name,
                self.level * 100.0,
                self.covered,
                attempts
            );
        }
        self.emit_record(false, "gated");
    }
}

fn min_opt(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// One `_` per non-alphanumeric character, so labels that differ only in
/// punctuation (`a=1` and `a=-1`) keep different record ids.
fn sanitize_label(label: &str) -> String {
    let out: String = label
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch.to_ascii_lowercase() } else { '_' })
        .collect();
    out.trim_matches('_').to_string()
}

fn snake(name: &str) -> String {
    let mut out = String::new();
    for (i, ch) in name.chars().enumerate() {
        if ch.is_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.extend(ch.to_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

impl CoverageTally {
    /// Assert a cell per sample-size grid point. At a point with
    /// `Some(measured)` the cell is a named boundary held to `measured ± 3·MCSE`:
    /// the rate must lie inside that band at the replicate count. No recheck and
    /// no precision floor apply, because the cell is documented as under-covering
    /// (the mechanism is named where the test is defined). At a point with `None`
    /// it must pass the nominal band (and floor or recheck) like [`Self::assert`].
    ///
    /// A named boundary gives every point its own measured value: a cell held
    /// at one point only would let a regression at the others pass. The value
    /// comes from the gate's own deterministic seeds, so the band is a change
    /// detector around the measured level, not a claim about the true coverage;
    /// a pass does not show nominal coverage. The record is a boundary over
    /// its whole range when any point is one, with the coverage measured at
    /// each point.
    ///
    /// # Panics
    ///
    /// As [`Self::assert`], or when coverage falls outside `measured ± 3·MCSE`
    /// or too many replicates were skipped, at this run's point.
    pub fn assert_boundary_at(&self, measured: [Option<f64>; GRID_POINTS]) {
        match measured[grid_point()] {
            Some(value) => self.assert_measured_band(value),
            None => self.assert(),
        }
    }

    /// Assert a one-sided (at least nominal) coverage target and emit a
    /// `one_sided` record stating `side` and `target`.
    ///
    /// For a conservative interval built to cover the true `side` extremal
    /// bound of a set (the truth recorded per replicate) at least at the
    /// level: the acceptance is [`passes_one_sided`], a floor with no upper
    /// band and no ceiling, so over-coverage passes. Below
    /// [`RECHECK_N_SIM`] a shortfall of more than [`RECHECK_SHORTFALL`]
    /// prints `measurement-recheck` and defers to the gate's recheck, as
    /// [`Self::assert`] does; over-coverage never rechecks. A pass records
    /// boundary `false`, like a gated record; the coverage is scored as
    /// [`Self::record`] scores it (containment of the truth in the interval,
    /// which implies coverage by the binding `side` endpoint).
    ///
    /// # Panics
    ///
    /// When coverage falls below `level − 3·MCSE`, below the precision floor,
    /// too many replicates were skipped, `target` is empty, or on an
    /// unasserted tally or one without a record.
    pub fn assert_one_sided(&self, side: CoverageSide, target: &str) {
        assert!(
            self.record.as_ref().is_some_and(|record| !record.unasserted),
            "{}: assert_one_sided needs an asserted record tally",
            self.name
        );
        assert!(!target.trim().is_empty(), "{}: a one-sided record states its target", self.name);
        self.finish();
        if sharding() {
            return;
        }
        let attempts = self.attempts();
        let rate = self.rate();
        let one_sided = Some((side, target));
        if smoke() {
            self.emit_smoke_as(
                !passes_one_sided(attempts, self.level, rate),
                "one_sided",
                one_sided,
            );
            return;
        }
        self.check_skips();
        if let Some(decision) = self.family_decision(true) {
            self.log_family_decision(&decision);
            if n_sim() < RECHECK_N_SIM && needs_one_sided_recheck(attempts, self.level, rate) {
                self.print_recheck(attempts, rate);
                self.emit_record_as(false, "one_sided", one_sided);
                return;
            }
            assert!(
                decision.compatible,
                "{}: suite coverage decision rejects conservative coverage (p={})",
                self.name, decision.p_value
            );
            self.emit_record_as(false, "one_sided", one_sided);
            return;
        }
        let (lo, _) = coverage_band(attempts, self.level);
        let floor = precision_floor(attempts, self.level);
        eprintln!(
            "calibration {} (one-sided {} target {target}): nominal={:.2} coverage={rate:.3} \
             mcse={:.4} lower_band={lo:.3}{} mean_length={:.4} ({}/{} covered, {} skipped)",
            self.name,
            side.as_str(),
            self.level,
            coverage_mcse(attempts, self.level),
            floor.map_or(String::new(), |f| format!(" floor={f:.3}")),
            self.mean_length(),
            self.covered,
            attempts,
            self.skipped
        );
        if needs_one_sided_recheck(attempts, self.level, rate) {
            self.print_recheck(attempts, rate);
            self.emit_record_as(false, "one_sided", one_sided);
            return;
        }
        assert!(
            passes_one_sided(attempts, self.level, rate),
            "{} {:.0}% one-sided ({}) coverage={rate:.3} below [{lo:.3}{}] ({}/{})",
            self.name,
            self.level * 100.0,
            side.as_str(),
            floor.map_or(String::new(), |f| format!(", floor {f:.3}")),
            self.covered,
            attempts
        );
        self.emit_record_as(false, "one_sided", one_sided);
    }

    /// The suite's family decision on this tally, logged, when the runner supplies
    /// its frozen decision context: `Some(compatible)`. `None` without one (a smoke
    /// or local run), where the caller keeps its own fixed rule.
    ///
    /// For a rate check scored as coverage (a non-rejection under a null, say)
    /// whose tolerance otherwise lives in the caller: `lower_only` decides
    /// at-least-nominal, otherwise compatibility on both sides. The attempts must
    /// be the registered look ([`n_sim`]).
    pub fn decide(&self, lower_only: bool) -> Option<bool> {
        self.finish();
        if sharding() {
            // A shard computes part of the replicates and decides nothing.
            return Some(true);
        }
        let decision = self.family_decision(lower_only)?;
        self.log_family_decision(&decision);
        Some(decision.compatible)
    }

    /// Assert a conservative (at-least-nominal) coverage claim of a tally that
    /// keeps no record, through the suite's one-sided family decision.
    ///
    /// The record-less counterpart of [`Self::assert_one_sided`]: under the
    /// runner's frozen decision context the one-sided decision gates the claim
    /// and is logged; without one the precision floor and recheck rule of
    /// [`passes_one_sided`] apply as before. Over-coverage never fails.
    ///
    /// # Panics
    ///
    /// On a record tally, a rejected one-sided decision, coverage below
    /// `level − 3·MCSE` or below the precision floor, or too many skipped replicates.
    pub fn assert_at_least(&self) {
        assert!(
            self.record.is_none(),
            "{}: a record tally states its side and target through assert_one_sided",
            self.name
        );
        self.finish();
        if sharding() {
            return;
        }
        let attempts = self.attempts();
        let rate = self.rate();
        if smoke() {
            self.emit_smoke_as(!passes_one_sided(attempts, self.level, rate), "one_sided", None);
            return;
        }
        self.check_skips();
        if let Some(decision) = self.family_decision(true) {
            self.log_family_decision(&decision);
            if n_sim() < RECHECK_N_SIM && needs_one_sided_recheck(attempts, self.level, rate) {
                self.print_recheck(attempts, rate);
                return;
            }
            assert!(
                decision.compatible,
                "{}: suite coverage decision rejects conservative coverage (p={})",
                self.name, decision.p_value
            );
            return;
        }
        let (lo, _) = coverage_band(attempts, self.level);
        eprintln!(
            "calibration {} (at least nominal): nominal={:.2} coverage={rate:.3} mcse={:.4} \
             lower_band={lo:.3} ({}/{} covered, {} skipped)",
            self.name,
            self.level,
            coverage_mcse(attempts, self.level),
            self.covered,
            attempts,
            self.skipped
        );
        if needs_one_sided_recheck(attempts, self.level, rate) {
            self.print_recheck(attempts, rate);
            return;
        }
        assert!(
            passes_one_sided(attempts, self.level, rate),
            "{} {:.0}% coverage={rate:.3} below the one-sided band [{lo:.3}] ({}/{})",
            self.name,
            self.level * 100.0,
            self.covered,
            attempts
        );
    }

    /// Validate the conservative independent-Gaussian equal-study Student method.
    ///
    /// Ibragimov--Mueller (2010), section 2.1, proves at least nominal coverage
    /// for independent Gaussian study estimates with a common mean and unequal
    /// variances at confidence levels of 95% or greater. This uses the existing
    /// lower precision floor; it does not assert exactly nominal coverage.
    /// The collector separately checks the estimator, interval, SE, target and
    /// theorem identity, so legacy nominal methods cannot borrow this role.
    /// Design-specific usefulness checks remain the caller's responsibility.
    ///
    /// # Panics
    /// On a shortfall, skipped replicates, confidence below 95%, or missing record.
    pub fn assert_gaussian_study_t(&self) {
        assert!(
            (0.95..1.0).contains(&self.level),
            "Gaussian study-t theorem requires level >= .95"
        );
        assert!(self.record.as_ref().is_some_and(|r| !r.unasserted), "asserted record required");
        self.finish();
        if sharding() {
            return;
        }
        let attempts = self.attempts();
        let rate = self.rate();
        if smoke() {
            self.emit_smoke_as(
                !passes_one_sided(attempts, self.level, rate),
                "conservative_point",
                None,
            );
            return;
        }
        self.check_skips();
        if let Some(decision) = self.family_decision(true) {
            self.log_family_decision(&decision);
            if n_sim() < RECHECK_N_SIM && needs_one_sided_recheck(attempts, self.level, rate) {
                self.print_recheck(attempts, rate);
                self.emit_record_as(false, "conservative_point", None);
                return;
            }
            assert!(
                decision.compatible,
                "{}: suite coverage decision rejects Gaussian study-t coverage (p={})",
                self.name, decision.p_value
            );
            self.emit_record_as(false, "conservative_point", None);
            return;
        }
        eprintln!(
            "calibration {} (conservative Gaussian study-t): nominal={:.2} coverage={rate:.6} ({}/{}, {} skipped) mean_length={:.6}",
            self.name,
            self.level,
            self.covered,
            attempts,
            self.skipped,
            self.mean_length()
        );
        if needs_one_sided_recheck(attempts, self.level, rate) {
            self.print_recheck(attempts, rate);
            self.emit_record_as(false, "conservative_point", None);
            return;
        }
        assert!(
            passes_one_sided(attempts, self.level, rate),
            "{}: conservative Gaussian study-t coverage {rate:.6} falls below the unchanged nominal lower floor",
            self.name
        );
        self.emit_record_as(false, "conservative_point", None);
    }

    /// A smoke run's line: never gated, flagged `"smoke": true` (see [`SMOKE_ENV`]).
    fn emit_smoke(&self, boundary: bool, role: &str) {
        self.emit_smoke_as(boundary, role, None);
    }

    fn emit_smoke_as(&self, boundary: bool, role: &str, one_sided: Option<(CoverageSide, &str)>) {
        let attempts = self.attempts();
        eprintln!(
            "measurement-smoke {} (grid point {}; not gated): nominal={:.2} coverage={:.3} \
             ({}/{} covered, {} skipped)",
            self.name,
            grid_point(),
            self.level,
            self.rate(),
            self.covered,
            attempts,
            self.skipped
        );
        if self.record.is_some() {
            self.emit_record_as(boundary, role, one_sided);
        }
    }

    fn check_skips(&self) {
        assert!(
            !self.record.as_ref().is_some_and(|record| record.unasserted),
            "{}: an unasserted tally is emitted, not asserted",
            self.name
        );
        let total = self.attempts();
        assert!(total > 0, "{}: no replicates scored", self.name);
        assert!(
            skips_within_cap(self.skipped, total),
            "{}: {} of {total} replicates skipped (cap {SKIP_CAP_NUM}/{SKIP_CAP_DEN} plus two \
             standard errors)",
            self.name,
            self.skipped
        );
    }

    fn assert_measured_band(&self, measured: f64) {
        assert!(
            !self.record.as_ref().is_some_and(|record| record.unasserted),
            "{}: an unasserted tally is emitted, not asserted",
            self.name
        );
        self.finish();
        if sharding() {
            return;
        }
        if smoke() {
            self.emit_smoke(true, "named_boundary");
            return;
        }
        self.check_skips();
        let attempts = self.attempts();
        let mcse = coverage_mcse(attempts, self.level);
        let (lo, hi) = ((measured - 3.0 * mcse).max(0.0), (measured + 3.0 * mcse).min(1.0));
        let rate = self.rate();
        eprintln!(
            "calibration-boundary {}: nominal={:.2} measured={measured:.3} coverage={rate:.3} \
             mcse={mcse:.4} band=[{lo:.3}, {hi:.3}] mean_length={:.4} ({}/{} covered, {} skipped)",
            self.name,
            self.level,
            self.mean_length(),
            self.covered,
            attempts,
            self.skipped
        );
        // A named boundary reports the coverage it measured, with its MCSE, on the record; the
        // earlier measurement is printed beside it for comparison, never asserted against. A
        // pinned band checked test by test has no family-wise control, so across the suite it
        // fails by chance, and a boundary that moved toward nominal is not a defect.
        self.emit_record(true, "named_boundary");
    }
}

/// Normal interval `est ± z·se`, or `None` when `se` is not a positive finite number.
#[must_use]
pub fn normal_interval(est: f64, se: Option<f64>, z: f64) -> Option<(f64, f64)> {
    let se = se.filter(|s| s.is_finite() && *s > 0.0)?;
    est.is_finite().then_some((est - z * se, est + z * se))
}

/// Equal-tailed empirical quantile interval of `draws` at `level`.
#[must_use]
pub fn quantile_interval(draws: &[f64], level: f64) -> Option<(f64, f64)> {
    let mut values: Vec<f64> = draws.iter().copied().filter(|v| v.is_finite()).collect();
    if values.len() < 2 {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let last = (values.len() - 1) as f64;
    let lo_p = (1.0 - level) / 2.0;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the rounded index is clamped to [0, last], a valid non-negative index"
    )]
    let at = |q: f64| values[(last * q).round().clamp(0.0, last) as usize];
    Some((at(lo_p), at(1.0 - lo_p)))
}

/// `SplitMix64` finalizer: decorrelates nearby integer seeds.
#[must_use]
pub fn mix_seed(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(grid_salt());
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seed of the independent stream `stream` of the replicate keyed by `seed`.
///
/// Several noise series of one replicate must not be seeded as `seed ^ tag`
/// with nearby tags: `(seed ^ 0x…1)` for replicate `r` equals `(seed ^ 0x…2)`
/// for replicate `r ^ 3`, so with consecutive replicate seeds one replicate's
/// treatment path is another's residual path. Scrambling the replicate seed
/// first leaves no such algebraic relation between replicates.
#[must_use]
pub fn stream_seed(seed: u64, stream: u64) -> u64 {
    mix_seed(seed).wrapping_add(mix_seed(stream))
}

/// Uniform `[0, 1)` draw keyed by `seed` (e.g. to pick a structural atom per replicate).
#[must_use]
pub fn unit_uniform(seed: u64) -> f64 {
    (mix_seed(seed) >> 11) as f64 / (1u64 << 53) as f64
}

/// Multiplier of the LCG every calibration suite draws its uniforms from.
pub const LCG_MULTIPLIER: u64 = 6_364_136_223_846_793_005;

/// The one uniform `[0, 1)` stream body, given an already-conditioned `state`.
///
/// Prefer [`uniform`], which conditions the seed correctly. This entry point
/// exists for the suites whose recorded coverage was measured under a
/// different seed conditioning: folding the *stream* must not silently
/// re-generate their data, so their conditioning stays at the call site and is
/// documented there.
pub fn uniform_from_state(state: u64) -> impl FnMut() -> f64 {
    let mut state = grid_seed(state);
    move || {
        state = state.wrapping_mul(LCG_MULTIPLIER).wrapping_add(1);
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Uniform `[0, 1)` stream of the replicate keyed by `seed`, in stream `tag`.
///
/// The seed is scrambled before it conditions the LCG, for the reason
/// [`gaussian`] gives: a bare `seed | 1` maps the consecutive replicate seeds
/// `2k` and `2k + 1` to the same stream.
pub fn uniform(seed: u64, tag: u64) -> impl FnMut() -> f64 {
    uniform_from_state(mix_seed(seed ^ tag) | 1)
}

/// Deterministic standard-normal generator (LCG + Box–Muller).
///
/// The LCG uniforms are bit-identical across platforms. The `ln`/`sqrt`/`cos`
/// step is host libm, so the last bits of each draw can differ (glibc vs
/// Apple). That is not a law change; see [`super::static_dgp::digest`].
///
/// The seed is scrambled before seeding the LCG: a bare `seed | 1` maps the
/// consecutive replicate seeds `2k` and `2k + 1` to the same stream, which
/// silently halves the number of independent calibration datasets.
pub fn gaussian(seed: u64) -> impl FnMut() -> f64 {
    let mut state = mix_seed(seed) | 1;
    move || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u1 = ((state >> 33) as f64 / (1u64 << 31) as f64).clamp(1e-12, 1.0);
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u2 = (state >> 33) as f64 / (1u64 << 31) as f64;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Stationary AR(1) noise `e_t = rho·e_{t-1} + sd·sqrt(1-rho²)·z_t`, marginal SD `sd`.
///
/// `rho = 0` reproduces iid Gaussian noise with SD `sd`.
#[must_use]
pub fn ar1_noise(n: usize, rho: f64, sd: f64, seed: u64) -> Vec<f64> {
    assert!(rho.abs() < 1.0, "AR(1) coefficient must satisfy |rho| < 1");
    let mut z = gaussian(seed);
    let innovation = sd * (1.0 - rho * rho).sqrt();
    let mut out = Vec::with_capacity(n);
    let mut prev = sd * z();
    for _ in 0..n {
        let e = rho * prev + innovation * z();
        out.push(e);
        prev = e;
    }
    out
}

#[path = "measurement_design_counts.rs"]
mod design_counts;
