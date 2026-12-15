//! Distribution providers for compiled expression evaluation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::borrow::Borrow;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, PoisonError, RwLock};

use antecedent_core::{RegimeId, Value, VariableId};
use rustc_hash::FxHashMap;

use crate::{DomainRef, FactorRequirement, InterventionAssignment};

/// Weighted quadrature nodes: assignment rows paired with integration weights.
pub(crate) type QuadratureNodes = Arc<[(Arc<[Value]>, f64)]>;

/// Shared cartesian support rows, as returned by [`DistributionProvider::support`].
type SupportRows = Arc<[Arc<[Value]>]>;

/// Evaluation context (optional posterior draw index).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EvalContext {
    /// Posterior draw index when evaluating against a draw-indexed provider.
    pub draw: Option<usize>,
}

/// Variable → value binding for density / outcome lookup.
#[derive(Clone, Debug, Default)]
pub struct Assignment {
    /// Sorted by variable id.
    entries: Vec<(VariableId, Value)>,
}

impl Assignment {
    /// Empty assignment.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build from unsorted pairs (sorted + last-wins on duplicate vars).
    #[must_use]
    pub fn from_pairs(pairs: impl IntoIterator<Item = (VariableId, Value)>) -> Self {
        // BTreeMap retains the last value for each variable and yields variable order,
        // matching repeated calls to `set` even when duplicates are interleaved.
        let entries = pairs.into_iter().collect::<BTreeMap<_, _>>().into_iter().collect();
        Self { entries }
    }

    /// Insert or replace a binding.
    pub fn set(&mut self, var: VariableId, value: Value) {
        match self.entries.binary_search_by_key(&var.raw(), |(v, _)| v.raw()) {
            Ok(i) => self.entries[i].1 = value,
            Err(i) => self.entries.insert(i, (var, value)),
        }
    }

    /// Borrow value for `var`, if present.
    #[must_use]
    pub fn get(&self, var: VariableId) -> Option<&Value> {
        self.entries
            .binary_search_by_key(&var.raw(), |(v, _)| v.raw())
            .ok()
            .map(|i| &self.entries[i].1)
    }

    /// All bindings, sorted.
    #[must_use]
    pub fn entries(&self) -> &[(VariableId, Value)] {
        &self.entries
    }

    /// Remove the binding for `var`, returning the previous value (if any).
    ///
    /// Lets evaluators treat one shared assignment as a binding stack: scoped
    /// bindings are `set` on entry and removed (or restored) on exit instead
    /// of cloning the whole assignment per scope.
    pub fn remove(&mut self, var: VariableId) -> Option<Value> {
        match self.entries.binary_search_by_key(&var.raw(), |(v, _)| v.raw()) {
            Ok(i) => Some(self.entries.remove(i).1),
            Err(_) => None,
        }
    }
}

/// Resolved distribution factor identity (no string keys).
#[derive(Clone, Debug)]
pub struct FactorSpec<'a> {
    /// Factor variables.
    pub variables: &'a [VariableId],
    /// Conditioning variables.
    pub conditioned_on: &'a [VariableId],
    /// Hard intervention assignments.
    pub intervention: &'a [InterventionAssignment],
    /// Observational vs interventional domain.
    pub domain: DomainRef,
    /// Population label. Empty is the default single-study factor.
    pub population: &'a str,
    /// Catalog regime this factor cites.
    pub regime: Option<RegimeId>,
}

impl<'a> FactorSpec<'a> {
    /// Untagged single-study factor (existing estimators).
    #[must_use]
    pub const fn new(
        variables: &'a [VariableId],
        conditioned_on: &'a [VariableId],
        intervention: &'a [InterventionAssignment],
        domain: DomainRef,
    ) -> Self {
        Self { variables, conditioned_on, intervention, domain, population: "", regime: None }
    }
}

/// Errors from compiling or evaluating causal expressions.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum EvalError {
    /// Located exact-law coverage or support failure.
    ExactLaw(Box<crate::exact::ExactLawError>),
    /// Continuous `IntegralOut` without quadrature nodes and without discrete support.
    UnsupportedIntegralOut,
    /// Provider has no entry for the requested factor / assignment.
    MissingTableEntry,
    /// Required variable binding absent from the assignment.
    MissingBinding(VariableId),
    /// Provider reported empty support for a summed variable.
    EmptySupport(VariableId),
    /// Division by zero while evaluating a ratio.
    DivisionByZero,
    /// Located zero denominator in an exact expression.
    ExactRatioSupport {
        /// Original ratio expression, not its compiled slot.
        expression: crate::ExprId,
        /// Assignment at the failing ratio, including scoped variables.
        assignment: Arc<[(VariableId, Value)]>,
        /// Population/regime dependencies of the ratio.
        bindings: Arc<[crate::LeafBinding]>,
    },
    /// Posterior draw index out of range.
    DrawOutOfRange {
        /// Requested draw.
        draw: usize,
        /// Number of draws available.
        n_draws: usize,
    },
    /// Support row length does not match requested variable count.
    SupportShape {
        /// Expected arity.
        expected: usize,
        /// Actual arity.
        actual: usize,
    },
    /// Empirical provider used where posterior draws are required (or vice versa).
    ProviderKind(&'static str),
    /// Provider cannot answer a conditional query (non-empty `conditioned_on`) —
    /// e.g. an independent-factor provider that only models unconditional marginals.
    UnsupportedConditioning(&'static str),
    /// A provider parameter is outside its valid range (for example a non-positive variance).
    InvalidParameter(&'static str),
    /// A ratio evaluated to a non-finite value: the denominator is nonzero but so small (or a
    /// term so large) that the quotient overflows.
    NonFiniteRatio,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExactLaw(error) => error.fmt(f),
            Self::ExactRatioSupport { expression, assignment, bindings } => write!(
                f,
                "zero denominator at expression {} with assignment {:?}, providers {:?}",
                expression.raw(),
                assignment,
                bindings
            ),
            Self::UnsupportedIntegralOut => {
                write!(f, "IntegralOut requires provider quadrature nodes or discrete support")
            }
            Self::MissingTableEntry => write!(f, "missing probability table entry"),
            Self::MissingBinding(v) => write!(f, "missing binding for V{}", v.raw()),
            Self::EmptySupport(v) => write!(f, "empty support for V{}", v.raw()),
            Self::DivisionByZero => write!(f, "division by zero in ratio"),
            Self::DrawOutOfRange { draw, n_draws } => {
                write!(f, "draw {draw} out of range (n_draws={n_draws})")
            }
            Self::SupportShape { expected, actual } => {
                write!(f, "support row arity {actual} != expected {expected}")
            }
            Self::NonFiniteRatio => write!(f, "ratio evaluated to a non-finite value"),
            Self::ProviderKind(msg)
            | Self::UnsupportedConditioning(msg)
            | Self::InvalidParameter(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for EvalError {}

/// Provides densities, discrete supports, and outcome values for evaluation.
pub trait DistributionProvider {
    /// Probability / density mass for a factor under an assignment.
    ///
    /// # Errors
    ///
    /// Missing table entries, bad draw index, or shape errors.
    fn probability(
        &self,
        spec: &FactorSpec<'_>,
        assignment: &Assignment,
        ctx: &EvalContext,
    ) -> Result<f64, EvalError>;

    /// Discrete support for variables (cartesian rows of values aligned to `vars`).
    ///
    /// # Errors
    ///
    /// Empty domains or unsupported queries.
    fn support(
        &self,
        vars: &[VariableId],
        ctx: &EvalContext,
    ) -> Result<Arc<[Arc<[Value]>]>, EvalError>;

    /// Optional continuous quadrature nodes `(assignment_row, Lebesgue weight)` for
    /// [`crate::ExprNode::IntegralOut`].
    ///
    /// Returning `Ok(None)` asks the evaluator to fall back to discrete [`Self::support`].
    ///
    /// # Errors
    ///
    /// Provider-specific continuous-integration failures.
    fn quadrature(
        &self,
        _vars: &[VariableId],
        _ctx: &EvalContext,
    ) -> Result<Option<QuadratureNodes>, EvalError> {
        Ok(None)
    }

    /// Outcome function value (identity: the bound value of `var`).
    ///
    /// # Errors
    ///
    /// Missing binding or non-numeric value.
    fn outcome(
        &self,
        var: VariableId,
        assignment: &Assignment,
        ctx: &EvalContext,
    ) -> Result<f64, EvalError>;

    /// Locate a zero denominator. Legacy providers preserve their historical error.
    fn zero_denominator(
        &self,
        _arena: &crate::CausalExprArena,
        _expression: crate::ExprId,
        _assignment: &Assignment,
    ) -> EvalError {
        EvalError::DivisionByZero
    }

    /// Number of posterior draws, or `None` for a single empirical world.
    fn n_draws(&self) -> Option<usize>;

    /// The provider's whole dense tables, when it answers from a [`DenseTableProvider`]: a
    /// compiled evaluator then resolves every factor and level once per evaluation and reads
    /// cells by index, with the answers and errors of [`Self::probability`].
    // doc(hidden): an evaluator fast path, not a provider capability downstream code supplies.
    #[doc(hidden)]
    fn dense_tables(&self) -> Option<&DenseTableProvider> {
        None
    }
}

/// Canonical key for a factor table row.
///
/// `Hash`/`PartialEq` are defined via [`FactorKeyView`] (not derived) so the
/// owned key and the borrowed lookup view hash and compare identically — the
/// `Borrow` contract the allocation-free `probability` lookup relies on.
#[derive(Clone, Debug, Eq)]
struct FactorKey {
    variables: Arc<[VariableId]>,
    conditioned_on: Arc<[VariableId]>,
    intervention: Arc<[InterventionAssignment]>,
    domain: DomainRef,
    /// A factor cites its population and regime: `P^source(y|x)` and `P^target(y|x)` are
    /// different table rows even when every other component agrees.
    population: Arc<str>,
    regime: Option<RegimeId>,
    /// Concatenation of values for `variables` then `conditioned_on`.
    values: Arc<[Value]>,
}

/// Borrowed view of a [`FactorKey`], usable as a `HashMap` lookup key.
///
/// `probability` is the innermost evaluator call; building an owned
/// `FactorKey` there costs several `Arc` allocations per lookup. The view
/// borrows the spec slices directly and only needs the caller to assemble the
/// value row, so a lookup reads the assignment in place and allocates nothing.
#[derive(Clone, Copy)]
struct FactorKeyView<'a> {
    variables: &'a [VariableId],
    conditioned_on: &'a [VariableId],
    intervention: &'a [InterventionAssignment],
    domain: DomainRef,
    population: &'a str,
    regime: Option<RegimeId>,
    /// Concatenation of values for `variables` then `conditioned_on`.
    values: FactorValues<'a>,
}

/// The value row of a factor key: stored cells, or the assignment read in place.
///
/// A lookup keys on the borrowed assignment, so no row is built per `probability` call. Both
/// forms hash and compare under the level identity (`-0.0` is the level `0.0`), so a stored
/// row (already canonical) and a probe over the raw assignment agree exactly as the cloned,
/// canonicalized row did.
#[derive(Clone, Copy)]
enum FactorValues<'a> {
    Cells(&'a [Value]),
    Bound {
        variables: &'a [VariableId],
        conditioned_on: &'a [VariableId],
        assignment: &'a Assignment,
    },
}

impl<'a> FactorValues<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Cells(cells) => cells.len(),
            Self::Bound { variables, conditioned_on, .. } => variables.len() + conditioned_on.len(),
        }
    }

    /// The `i`-th value; `None` past the row, or for a variable the assignment does not bind
    /// (which [`bound_values`] refuses before any lookup).
    fn nth(&self, i: usize) -> Option<&'a Value> {
        match *self {
            Self::Cells(cells) => cells.get(i),
            Self::Bound { variables, conditioned_on, assignment } => {
                let variable = match variables.get(i) {
                    Some(&variable) => variable,
                    None => *conditioned_on.get(i - variables.len())?,
                };
                assignment.get(variable)
            }
        }
    }
}

/// The value row of `spec` read from `assignment` in place.
///
/// # Errors
///
/// [`EvalError::MissingBinding`] for the first factor variable the assignment does not bind.
fn bound_values<'a>(
    spec: &FactorSpec<'a>,
    assignment: &'a Assignment,
) -> Result<FactorValues<'a>, EvalError> {
    for &v in spec.variables.iter().chain(spec.conditioned_on.iter()) {
        if assignment.get(v).is_none() {
            return Err(EvalError::MissingBinding(v));
        }
    }
    Ok(FactorValues::Bound {
        variables: spec.variables,
        conditioned_on: spec.conditioned_on,
        assignment,
    })
}

/// Unifies owned and borrowed factor keys behind one hash/equality identity,
/// so `HashMap<FactorKey, f64>::get` accepts a [`FactorKeyView`] through
/// `Borrow<dyn FactorKeyLookup>` without constructing a `FactorKey`.
trait FactorKeyLookup {
    fn view(&self) -> FactorKeyView<'_>;
}

impl FactorKeyLookup for FactorKey {
    fn view(&self) -> FactorKeyView<'_> {
        FactorKeyView {
            variables: &self.variables,
            conditioned_on: &self.conditioned_on,
            intervention: &self.intervention,
            domain: self.domain,
            population: &self.population,
            regime: self.regime,
            values: FactorValues::Cells(&self.values),
        }
    }
}

impl FactorKeyLookup for FactorKeyView<'_> {
    fn view(&self) -> FactorKeyView<'_> {
        *self
    }
}

impl<'a> Borrow<dyn FactorKeyLookup + 'a> for FactorKey {
    fn borrow(&self) -> &(dyn FactorKeyLookup + 'a) {
        self
    }
}

/// Single hashing routine for both key forms; hashing slices (rather than the
/// `Arc` wrappers) keeps the streams identical for owned and borrowed keys.
fn hash_factor_view<H: Hasher>(v: &FactorKeyView<'_>, state: &mut H) {
    v.variables.hash(state);
    v.conditioned_on.hash(state);
    v.intervention.hash(state);
    v.domain.hash(state);
    v.population.hash(state);
    v.regime.hash(state);
    state.write_usize(v.values.len());
    for i in 0..v.values.len() {
        match v.values.nth(i) {
            Some(value) => hash_level(value, state),
            None => state.write_u8(2),
        }
    }
}

/// Hash one level of a factor row so its distinguishing bits reach the bucket index.
///
/// The tables use a multiplicative hasher, whose low output bits depend only on the low
/// input bits. Two `f64` levels that differ only in sign and exponent (`0.0` and `1.0`, the
/// levels of every binary variable) then hash to the same bucket, and every cell of a binary
/// factor lands in one probe chain. Byte-swapping the bits moves the sign, exponent and high
/// mantissa to the low end; equal levels still hash equally, so the table's identity is
/// unchanged.
fn hash_level<H: Hasher>(value: &Value, state: &mut H) {
    match value {
        Value::Float64(level) => {
            state.write_u8(0);
            // `-0.0` is the level `0.0`: the stored rows spell it so.
            let bits = if *level == 0.0 { 0 } else { level.to_bits() };
            state.write_u64(bits.swap_bytes());
        }
        other => {
            state.write_u8(1);
            other.hash(state);
        }
    }
}

impl Hash for FactorKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_factor_view(&self.view(), state);
    }
}

impl PartialEq for FactorKey {
    fn eq(&self, other: &Self) -> bool {
        factor_views_eq(&self.view(), &other.view())
    }
}

impl Hash for dyn FactorKeyLookup + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_factor_view(&self.view(), state);
    }
}

impl PartialEq for dyn FactorKeyLookup + '_ {
    fn eq(&self, other: &Self) -> bool {
        factor_views_eq(&self.view(), &other.view())
    }
}

impl Eq for dyn FactorKeyLookup + '_ {}

fn factor_views_eq(a: &FactorKeyView<'_>, b: &FactorKeyView<'_>) -> bool {
    a.variables == b.variables
        && a.conditioned_on == b.conditioned_on
        && a.intervention == b.intervention
        && a.domain == b.domain
        && a.population == b.population
        && a.regime == b.regime
        && factor_values_eq(a.values, b.values)
}

/// Row equality under the level identity: `Value` equality, with `-0.0` equal to `0.0`.
fn factor_values_eq(a: FactorValues<'_>, b: FactorValues<'_>) -> bool {
    a.len() == b.len()
        && (0..a.len()).all(|i| match (a.nth(i), b.nth(i)) {
            (Some(Value::Float64(x)), Some(Value::Float64(y))) => {
                (*x == 0.0 && *y == 0.0) || x.to_bits() == y.to_bits()
            }
            (Some(x), Some(y)) => x == y,
            _ => false,
        })
}

/// Value row for an inserted factor key: `variables` then `conditioned_on`, cloned out
/// of the assignment (lookups read the assignment in place instead).
fn factor_values(spec: &FactorSpec<'_>, assignment: &Assignment) -> Result<Vec<Value>, EvalError> {
    let mut values = Vec::with_capacity(spec.variables.len() + spec.conditioned_on.len());
    for &v in spec.variables.iter().chain(spec.conditioned_on.iter()) {
        let Some(val) = assignment.get(v) else {
            return Err(EvalError::MissingBinding(v));
        };
        values.push(canonical_level(val));
    }
    Ok(values)
}

/// `0.0` and `-0.0` are one numeric level, but `Value` compares floats bitwise, so a table keyed
/// by both spellings would hold two rows for one cell. Tables and lookups use `0.0`.
fn canonical_level(value: &Value) -> Value {
    match value {
        Value::Float64(x) if *x == 0.0 => Value::Float64(0.0),
        other => other.clone(),
    }
}

/// Intervention levels with `-0.0` spelled `0.0`; borrowed unchanged in the common case.
fn canonical_interventions(
    assignments: &[InterventionAssignment],
) -> std::borrow::Cow<'_, [InterventionAssignment]> {
    let negative_zero = |a: &InterventionAssignment| matches!(a.value, Value::Float64(x) if x == 0.0 && x.is_sign_negative());
    if assignments.iter().any(negative_zero) {
        std::borrow::Cow::Owned(
            assignments
                .iter()
                .map(|a| InterventionAssignment {
                    variable: a.variable,
                    value: canonical_level(&a.value),
                })
                .collect(),
        )
    } else {
        std::borrow::Cow::Borrowed(assignments)
    }
}

/// The identity every cell of one factor shares: its variables, conditioners, intervention,
/// domain, population and regime. A table is inserted cell by cell, so the provider keeps the
/// last factor's identity and shares it with the next cell of the same factor.
#[derive(Clone, Debug, Eq, PartialEq)]
struct FactorIdentity {
    variables: Arc<[VariableId]>,
    conditioned_on: Arc<[VariableId]>,
    intervention: Arc<[InterventionAssignment]>,
    domain: DomainRef,
    population: Arc<str>,
    regime: Option<RegimeId>,
}

impl FactorIdentity {
    fn of(spec: &FactorSpec<'_>) -> Self {
        Self {
            variables: Arc::from(spec.variables),
            conditioned_on: Arc::from(spec.conditioned_on),
            intervention: Arc::from(canonical_interventions(spec.intervention).into_owned()),
            domain: spec.domain,
            population: Arc::from(spec.population),
            regime: spec.regime,
        }
    }

    fn describes(&self, spec: &FactorSpec<'_>) -> bool {
        self.variables.as_ref() == spec.variables
            && self.conditioned_on.as_ref() == spec.conditioned_on
            && self.intervention.as_ref() == canonical_interventions(spec.intervention).as_ref()
            && self.domain == spec.domain
            && self.population.as_ref() == spec.population
            && self.regime == spec.regime
    }
}

/// Most joint rows one memoized cartesian support may hold.
pub(crate) const MAX_EMPIRICAL_SUPPORT_ROWS: usize = 1 << 22;

/// Tabular empirical distribution provider (discrete factors + domains).
#[derive(Debug, Default)]
pub struct EmpiricalTableProvider {
    domains: FxHashMap<VariableId, Arc<[Value]>>,
    /// Factor cells keyed by factor and assignment. Every evaluation reads its
    /// probabilities through this map; the keys are local table cells, never
    /// iterated, so a fast non-keyed hash is used.
    tables: FxHashMap<FactorKey, f64>,
    /// Memoized cartesian supports keyed by the queried variable list.
    ///
    /// `support` takes `&self` (trait signature), so interior mutability is
    /// required; `RwLock` rather than `RefCell` keeps the provider `Sync` for
    /// callers that share it across threads. A cache hit is a cheap `Arc`
    /// clone. Only `set_domain` changes what `support` would return, so it is
    /// the one invalidation point.
    support_cache: RwLock<FxHashMap<Vec<VariableId>, SupportRows>>,
    /// The factor identity of the last inserted cell, shared with the next cell of the same
    /// factor so a table inserted cell by cell builds its identity once.
    last_identity: Option<FactorIdentity>,
}

/// One declared finite domain needed by a portable empirical factor snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscreteDomainSnapshot {
    /// Semantic variable identity.
    pub variable: VariableId,
    /// Declared levels in provider order.
    pub values: Arc<[Value]>,
}

/// One complete row of an empirical factor table.
#[derive(Clone, Debug, PartialEq)]
pub struct EmpiricalFactorRow {
    /// Values ordered as factor variables, then conditioning variables.
    pub values: Arc<[Value]>,
    /// Probability mass for this assignment.
    pub probability: f64,
}

/// Complete empirical probability table for one checked program factor.
#[derive(Clone, Debug, PartialEq)]
pub struct EmpiricalFactorTableSnapshot {
    /// Positions of equivalent requirements in the checked program.
    pub requirement_indices: Arc<[usize]>,
    /// Variables whose joint law is tabulated.
    pub variables: Arc<[VariableId]>,
    /// Conditioning variables.
    pub conditioned_on: Arc<[VariableId]>,
    /// Hard intervention values.
    pub intervention: Arc<[InterventionAssignment]>,
    /// Observational or interventional law.
    pub domain: DomainRef,
    /// Population key; empty is the single-study population.
    pub population: Arc<str>,
    /// Regime key when the program factor cites one.
    pub regime: Option<RegimeId>,
    /// Complete cartesian table, including zero probability cells.
    pub rows: Arc<[EmpiricalFactorRow]>,
}

/// Portable finite discrete tables and all domains they reference.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EmpiricalProviderSnapshot {
    /// Domains referenced by factors, sorted by semantic variable id.
    pub domains: Arc<[DiscreteDomainSnapshot]>,
    /// Deduplicated factor laws in first program-requirement order.
    pub factors: Arc<[EmpiricalFactorTableSnapshot]>,
}

/// Failure to create or validate a complete factor-law snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProviderSnapshotError {
    /// The factor's value domain is absent or empty.
    MissingDomain(VariableId),
    /// The requested factor cell is absent from the provider.
    MissingCell {
        /// Position of the factor requirement.
        factor: usize,
    },
    /// Snapshot expansion exceeded its explicit cell limit.
    CellLimit {
        /// Number of entries required to include the next factor.
        requested: usize,
        /// Maximum entries allowed for this snapshot.
        limit: usize,
    },
    /// A probability was negative, non-finite, or greater than one.
    InvalidProbability {
        /// Position of the factor requirement.
        factor: usize,
    },
    /// A conditional table does not sum to one for one conditioning assignment.
    NotNormalized {
        /// Position of the factor requirement.
        factor: usize,
    },
    /// Snapshot contains duplicate, malformed, or unreferenced fields.
    InvalidSnapshot(&'static str),
}

impl fmt::Display for ProviderSnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingDomain(variable) => write!(f, "missing domain for V{}", variable.raw()),
            Self::MissingCell { factor } => write!(f, "factor {factor} has a missing table cell"),
            Self::CellLimit { requested, limit } => {
                write!(f, "snapshot requires {requested} cells; limit is {limit}")
            }
            Self::InvalidProbability { factor } => {
                write!(f, "factor {factor} contains invalid probability mass")
            }
            Self::NotNormalized { factor } => {
                write!(f, "factor {factor} is not normalized for a conditioning assignment")
            }
            Self::InvalidSnapshot(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ProviderSnapshotError {}

/// Default maximum number of probability entries materialized per snapshot.
pub(crate) const DEFAULT_FACTOR_SNAPSHOT_CELL_LIMIT: usize = 1_000_000;

impl Clone for EmpiricalTableProvider {
    fn clone(&self) -> Self {
        Self {
            domains: self.domains.clone(),
            tables: self.tables.clone(),
            // Carrying the memoized supports over is safe: they are a pure
            // function of `domains`, which is cloned alongside.
            support_cache: RwLock::new(
                self.support_cache.read().unwrap_or_else(PoisonError::into_inner).clone(),
            ),
            last_identity: self.last_identity.clone(),
        }
    }
}

impl EmpiricalTableProvider {
    /// Empty provider.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare discrete domain for a variable.
    pub fn set_domain(&mut self, var: VariableId, values: impl IntoIterator<Item = Value>) {
        let mut v: Vec<Value> = values.into_iter().collect();
        // Stable unique per numeric level: `-0.0` and `0.0` are one level.
        for x in &mut v {
            *x = canonical_level(x);
        }
        let mut seen = std::collections::HashSet::new();
        v.retain(|x| seen.insert(x.clone()));
        self.domains.insert(var, Arc::from(v));
        // Memoized supports are cartesian products of the domains; any domain
        // change invalidates every cached row set.
        self.support_cache.write().unwrap_or_else(PoisonError::into_inner).clear();
    }

    /// Insert a factor probability for the given spec + assignment.
    ///
    /// # Errors
    ///
    /// Missing bindings for factor variables / conditions.
    pub fn insert_probability(
        &mut self,
        spec: &FactorSpec<'_>,
        assignment: &Assignment,
        probability: f64,
    ) -> Result<(), EvalError> {
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(EvalError::InvalidParameter("probability must be finite and in [0, 1]"));
        }
        let values = factor_values(spec, assignment)?;
        let identity = match self.last_identity.take() {
            Some(identity) if identity.describes(spec) => identity,
            _ => FactorIdentity::of(spec),
        };
        let key = FactorKey {
            variables: Arc::clone(&identity.variables),
            conditioned_on: Arc::clone(&identity.conditioned_on),
            intervention: Arc::clone(&identity.intervention),
            domain: identity.domain,
            population: Arc::clone(&identity.population),
            regime: identity.regime,
            values: Arc::from(values),
        };
        self.last_identity = Some(identity);
        self.tables.insert(key, probability);
        Ok(())
    }

    /// Snapshot every cell required by `requirements` in portable finite-discrete form.
    /// Equivalent full factor keys share one table and retain all requirement indices.
    pub fn snapshot_factors(
        &self,
        requirements: &[FactorRequirement],
    ) -> Result<EmpiricalProviderSnapshot, ProviderSnapshotError> {
        self.snapshot_factors_with_limit(requirements, DEFAULT_FACTOR_SNAPSHOT_CELL_LIMIT)
    }

    /// As [`Self::snapshot_factors`], with an explicit cap on expanded cells.
    pub fn snapshot_factors_with_limit(
        &self,
        requirements: &[FactorRequirement],
        cell_limit: usize,
    ) -> Result<EmpiricalProviderSnapshot, ProviderSnapshotError> {
        let mut domains_by_id = std::collections::BTreeMap::<VariableId, Arc<[Value]>>::new();
        let mut tables: Vec<EmpiricalFactorTableSnapshot> = Vec::new();
        let mut total_cells = 0usize;
        for (requirement_index, requirement) in requirements.iter().enumerate() {
            let mut ids = requirement.variables.to_vec();
            ids.extend(requirement.conditioned_on.iter().copied());
            let mut unique = std::collections::HashSet::new();
            if ids.iter().any(|id| !unique.insert(*id)) {
                return Err(ProviderSnapshotError::InvalidSnapshot(
                    "factor variables and conditioners must be unique and disjoint",
                ));
            }
            let mut level_sets = Vec::with_capacity(ids.len());
            for variable in &ids {
                let values = self
                    .domains
                    .get(variable)
                    .filter(|values| !values.is_empty())
                    .ok_or(ProviderSnapshotError::MissingDomain(*variable))?;
                domains_by_id.insert(*variable, Arc::clone(values));
                level_sets.push(Arc::clone(values));
            }
            if let Some(existing) = tables.iter_mut().find(|table| {
                table.variables.as_ref() == requirement.variables.as_ref()
                    && table.conditioned_on.as_ref() == requirement.conditioned_on.as_ref()
                    && table.intervention.as_ref() == requirement.intervention.as_ref()
                    && table.domain == requirement.domain
                    && table.population.as_ref() == requirement.population.as_ref()
                    && table.regime == requirement.regime
            }) {
                let mut indices = existing.requirement_indices.to_vec();
                indices.push(requirement_index);
                existing.requirement_indices = Arc::from(indices);
                continue;
            }
            let (table, cell_count) = self.snapshot_factor_table(
                requirement,
                requirement_index,
                &ids,
                &level_sets,
                total_cells,
                cell_limit,
            )?;
            total_cells += cell_count;
            tables.push(table);
        }
        Ok(EmpiricalProviderSnapshot {
            domains: Arc::from(
                domains_by_id
                    .into_iter()
                    .map(|(variable, values)| DiscreteDomainSnapshot { variable, values })
                    .collect::<Vec<_>>(),
            ),
            factors: Arc::from(tables),
        })
    }

    fn snapshot_factor_table(
        &self,
        requirement: &FactorRequirement,
        requirement_index: usize,
        ids: &[VariableId],
        level_sets: &[Arc<[Value]>],
        total_cells: usize,
        cell_limit: usize,
    ) -> Result<(EmpiricalFactorTableSnapshot, usize), ProviderSnapshotError> {
        let cell_count = level_sets
            .iter()
            .try_fold(1usize, |count, levels| count.checked_mul(levels.len()))
            .ok_or(ProviderSnapshotError::CellLimit { requested: usize::MAX, limit: cell_limit })?;
        let next_total = total_cells
            .checked_add(cell_count)
            .ok_or(ProviderSnapshotError::CellLimit { requested: usize::MAX, limit: cell_limit })?;
        if next_total > cell_limit {
            return Err(ProviderSnapshotError::CellLimit {
                requested: next_total,
                limit: cell_limit,
            });
        }
        let spec = FactorSpec {
            variables: &requirement.variables,
            conditioned_on: &requirement.conditioned_on,
            intervention: &requirement.intervention,
            domain: requirement.domain,
            population: &requirement.population,
            regime: requirement.regime,
        };
        let mut rows = Vec::with_capacity(cell_count);
        let mut conditional_sums = HashMap::<Vec<Value>, f64>::new();
        let split = requirement.variables.len();
        // One odometer row and one assignment, advanced in place cell by cell (first
        // variable slowest, as the cartesian product orders them): a cell is copied once,
        // into its retained row.
        let mut row: Vec<Value> = level_sets.iter().map(|levels| levels[0].clone()).collect();
        let mut positions = vec![0usize; level_sets.len()];
        let mut assignment = Assignment::from_pairs(ids.iter().copied().zip(row.iter().cloned()));
        for cell in 0..cell_count {
            if cell > 0 {
                for k in (0..positions.len()).rev() {
                    positions[k] += 1;
                    if positions[k] == level_sets[k].len() {
                        positions[k] = 0;
                    }
                    row[k] = level_sets[k][positions[k]].clone();
                    assignment.set(ids[k], row[k].clone());
                    if positions[k] != 0 {
                        break;
                    }
                }
            }
            let probability = self
                .probability(&spec, &assignment, &EvalContext::default())
                .map_err(|_| ProviderSnapshotError::MissingCell { factor: requirement_index })?;
            if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
                return Err(ProviderSnapshotError::InvalidProbability {
                    factor: requirement_index,
                });
            }
            match conditional_sums.get_mut(&row[split..]) {
                Some(sum) => *sum += probability,
                None => {
                    conditional_sums.insert(row[split..].to_vec(), 0.0 + probability);
                }
            }
            rows.push(EmpiricalFactorRow { values: Arc::from(&row[..]), probability });
        }
        if conditional_sums.values().any(|sum| (sum - 1.0).abs() > 1e-9) {
            return Err(ProviderSnapshotError::NotNormalized { factor: requirement_index });
        }
        Ok((
            EmpiricalFactorTableSnapshot {
                requirement_indices: Arc::from([requirement_index]),
                variables: Arc::clone(&requirement.variables),
                conditioned_on: Arc::clone(&requirement.conditioned_on),
                intervention: Arc::clone(&requirement.intervention),
                domain: requirement.domain,
                population: Arc::clone(&requirement.population),
                regime: requirement.regime,
                rows: Arc::from(rows),
            },
            cell_count,
        ))
    }
}

impl DistributionProvider for EmpiricalTableProvider {
    fn probability(
        &self,
        spec: &FactorSpec<'_>,
        assignment: &Assignment,
        _ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::ProviderInvocation,
            || {
                crate::execution_counts::note_static_work(
                    crate::execution_counts::StaticWork::ProviderCall,
                );
                crate::execution_counts::note_static_work(
                    crate::execution_counts::StaticWork::FactorEvaluation,
                );
                let factor_attempt = antecedent_core::execution_attempt::OperationGuard::begin(
                    antecedent_core::execution_attempt::Operation::FactorEvaluation,
                );
                // Borrowed-key lookup: no owned `FactorKey` (and its per-field `Arc`
                // allocations) on the hot path, and no value row either.
                let values = bound_values(spec, assignment)?;
                let intervention = canonical_interventions(spec.intervention);
                let key = FactorKeyView {
                    variables: spec.variables,
                    conditioned_on: spec.conditioned_on,
                    intervention: &intervention,
                    domain: spec.domain,
                    population: spec.population,
                    regime: spec.regime,
                    values,
                };
                let value = self
                    .tables
                    .get(&key as &dyn FactorKeyLookup)
                    .copied()
                    .ok_or(EvalError::MissingTableEntry)?;
                factor_attempt.complete();
                Ok(value)
            },
        )
    }

    fn support(
        &self,
        vars: &[VariableId],
        _ctx: &EvalContext,
    ) -> Result<Arc<[Arc<[Value]>]>, EvalError> {
        // Callers (SumOut / IntegralOut / Expectation) request the same
        // variable sets on every draw, replicate, and nesting level; the
        // cartesian product is a pure function of `domains`, so memoize it and
        // hand back a shared `Arc` on hits. Errors (missing / empty domain)
        // are not cached — that path aborts evaluation anyway.
        if let Some(hit) =
            self.support_cache.read().unwrap_or_else(PoisonError::into_inner).get(vars)
        {
            return Ok(Arc::clone(hit));
        }
        let out = cartesian_support(vars, |v| self.domains.get(&v))?;
        self.support_cache
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(vars.to_vec(), Arc::clone(&out));
        Ok(out)
    }

    fn outcome(
        &self,
        var: VariableId,
        assignment: &Assignment,
        _ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        let value = assignment.get(var).ok_or(EvalError::MissingBinding(var))?;
        value.as_f64().ok_or(EvalError::MissingBinding(var))
    }

    fn n_draws(&self) -> Option<usize> {
        None
    }
}

/// Every row of the cartesian product of the domains of `vars`, first variable slowest.
fn cartesian_support<'d>(
    vars: &[VariableId],
    domain_of: impl Fn(VariableId) -> Option<&'d Arc<[Value]>>,
) -> Result<SupportRows, EvalError> {
    // `vars.is_empty()` needs no special case: the fold below yields the
    // single empty row, matching the pre-memoization behavior.
    let mut rows: Vec<Vec<Value>> = vec![Vec::new()];
    for &v in vars {
        let domain = domain_of(v).ok_or(EvalError::EmptySupport(v))?;
        if domain.is_empty() {
            return Err(EvalError::EmptySupport(v));
        }
        let size = rows.len().saturating_mul(domain.len());
        if size > MAX_EMPIRICAL_SUPPORT_ROWS {
            return Err(EvalError::InvalidParameter(
                "empirical support exceeds the supported number of joint rows",
            ));
        }
        let mut next = Vec::with_capacity(size);
        for prefix in &rows {
            for val in domain.iter() {
                let mut row = prefix.clone();
                row.push(val.clone());
                next.push(row);
            }
        }
        rows = next;
    }
    Ok(rows.into_iter().map(Arc::from).collect())
}

/// Position of `value` in `domain` under the level identity of [`EmpiricalTableProvider`]
/// (`-0.0` is the level `0.0`; other values compare as [`Value`] does).
pub(crate) fn level_position(domain: &[Value], value: &Value) -> Option<usize> {
    match value {
        Value::Float64(x) if *x == 0.0 => {
            domain.iter().position(|level| matches!(level, Value::Float64(y) if y.to_bits() == 0))
        }
        other => domain.iter().position(|level| level == other),
    }
}

/// One whole factor table of a [`DenseTableProvider`].
#[derive(Clone, Debug)]
struct DenseFactorTable {
    identity: FactorIdentity,
    /// The domain of each variable then each conditioning variable.
    domains: Vec<Arc<[Value]>>,
    /// Cells in row-major order over `domains` (last fastest); `NaN` marks an absent cell.
    cells: Arc<[f64]>,
}

/// Tabular provider whose factors are whole dense tables over declared finite domains.
///
/// It answers exactly as an [`EmpiricalTableProvider`] holding the same cells inserted one by
/// one: the same level identity, the same support rows, the same errors, and a cell that
/// [`EmpiricalTableProvider::insert_probability`] would refuse (non-finite or outside
/// `[0, 1]`) is absent. A table is stored as one array and read by index, so a provider
/// rebuilt for every law of a posterior costs one pass over each table rather than one keyed
/// insert per cell.
#[derive(Debug, Default)]
pub struct DenseTableProvider {
    domains: FxHashMap<VariableId, Arc<[Value]>>,
    tables: Vec<DenseFactorTable>,
    support_cache: RwLock<FxHashMap<Vec<VariableId>, SupportRows>>,
}

impl DenseTableProvider {
    /// Empty provider.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare the discrete domain of a variable, as [`EmpiricalTableProvider::set_domain`].
    pub fn set_domain(&mut self, var: VariableId, values: impl IntoIterator<Item = Value>) {
        let mut v: Vec<Value> = values.into_iter().collect();
        for x in &mut v {
            *x = canonical_level(x);
        }
        let mut seen = std::collections::HashSet::new();
        v.retain(|x| seen.insert(x.clone()));
        self.domains.insert(var, Arc::from(v));
        self.support_cache.write().unwrap_or_else(PoisonError::into_inner).clear();
    }

    /// Insert the whole table of `spec`: one cell per assignment of its variables then its
    /// conditioning variables over their declared domains, last fastest. It replaces any
    /// table of the same factor.
    ///
    /// # Errors
    ///
    /// [`EvalError::EmptySupport`] for a variable without a declared domain, and
    /// [`EvalError::InvalidParameter`] when `cells` is not one value per assignment.
    pub fn insert_table(
        &mut self,
        spec: &FactorSpec<'_>,
        cells: impl Into<Arc<[f64]>>,
    ) -> Result<(), EvalError> {
        let domains = spec
            .variables
            .iter()
            .chain(spec.conditioned_on)
            .map(|v| self.domains.get(v).cloned().ok_or(EvalError::EmptySupport(*v)))
            .collect::<Result<Vec<_>, _>>()?;
        let cells: Arc<[f64]> = cells.into();
        if cells.len() != domains.iter().map(|d| d.len()).product::<usize>() {
            return Err(EvalError::InvalidParameter(
                "a dense table needs one cell per assignment of its variables",
            ));
        }
        let cells = if cells.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p)) {
            cells
        } else {
            cells
                .iter()
                .map(|&p| if p.is_finite() && (0.0..=1.0).contains(&p) { p } else { f64::NAN })
                .collect()
        };
        let table = DenseFactorTable { identity: FactorIdentity::of(spec), domains, cells };
        match self.tables.iter_mut().find(|t| t.identity.describes(spec)) {
            Some(slot) => *slot = table,
            None => self.tables.push(table),
        }
        Ok(())
    }
}

/// The parts of a dense provider that resolve expression operands, excluding cell values.
#[derive(Debug)]
pub(crate) struct DenseTableShape {
    domains: FxHashMap<VariableId, Arc<[Value]>>,
    tables: Vec<(FactorIdentity, Vec<Arc<[Value]>>)>,
}

impl DenseTableShape {
    pub(crate) fn matches(&self, provider: &DenseTableProvider) -> bool {
        self.domains == provider.domains
            && self.tables.len() == provider.tables.len()
            && self.tables.iter().zip(&provider.tables).all(|((identity, domains), table)| {
                *identity == table.identity && *domains == table.domains
            })
    }
}

impl DenseTableProvider {
    /// The declared domain of `var`.
    pub(crate) fn domain_of(&self, var: VariableId) -> Option<&Arc<[Value]>> {
        self.domains.get(&var)
    }

    /// The table [`DistributionProvider::probability`] reads for `spec`.
    pub(crate) fn table_of(&self, spec: &FactorSpec<'_>) -> Option<(usize, &[Arc<[Value]>])> {
        self.tables
            .iter()
            .enumerate()
            .find(|(_, table)| table.identity.describes(spec))
            .map(|(index, table)| (index, table.domains.as_slice()))
    }

    /// The current law's cells at a table index already resolved against this provider's shape.
    pub(crate) fn table_cells(&self, index: usize) -> &[f64] {
        &self.tables[index].cells
    }

    /// Retain the shape of a small provider. Larger laws can still bind for one evaluation.
    pub(crate) fn small_shape(&self) -> Option<DenseTableShape> {
        const MAX_TABLES: usize = 64;
        const MAX_LEVELS: usize = 256;
        if self.tables.len() > MAX_TABLES
            || self.domains.values().map(|domain| domain.len().max(1)).sum::<usize>() > MAX_LEVELS
        {
            return None;
        }
        let tables =
            self.tables.iter().map(|table| (table.identity.clone(), table.domains.clone()));
        Some(DenseTableShape { domains: self.domains.clone(), tables: tables.collect() })
    }
}

impl Clone for DenseTableProvider {
    fn clone(&self) -> Self {
        Self {
            domains: self.domains.clone(),
            tables: self.tables.clone(),
            support_cache: RwLock::new(
                self.support_cache.read().unwrap_or_else(PoisonError::into_inner).clone(),
            ),
        }
    }
}

impl DistributionProvider for DenseTableProvider {
    fn probability(
        &self,
        spec: &FactorSpec<'_>,
        assignment: &Assignment,
        _ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::ProviderInvocation,
            || {
                crate::execution_counts::note_static_work(
                    crate::execution_counts::StaticWork::ProviderCall,
                );
                crate::execution_counts::note_static_work(
                    crate::execution_counts::StaticWork::FactorEvaluation,
                );
                let factor_attempt = antecedent_core::execution_attempt::OperationGuard::begin(
                    antecedent_core::execution_attempt::Operation::FactorEvaluation,
                );
                // Bindings are checked before the factor, as the keyed lookup does.
                for &v in spec.variables.iter().chain(spec.conditioned_on) {
                    if assignment.get(v).is_none() {
                        return Err(EvalError::MissingBinding(v));
                    }
                }
                let table = self
                    .tables
                    .iter()
                    .find(|t| t.identity.describes(spec))
                    .ok_or(EvalError::MissingTableEntry)?;
                let mut flat = 0usize;
                for (&v, domain) in
                    spec.variables.iter().chain(spec.conditioned_on).zip(&table.domains)
                {
                    let value = assignment.get(v).ok_or(EvalError::MissingBinding(v))?;
                    let level =
                        level_position(domain, value).ok_or(EvalError::MissingTableEntry)?;
                    flat = flat * domain.len() + level;
                }
                let value = table.cells[flat];
                if value.is_nan() {
                    return Err(EvalError::MissingTableEntry);
                }
                factor_attempt.complete();
                Ok(value)
            },
        )
    }

    fn support(
        &self,
        vars: &[VariableId],
        _ctx: &EvalContext,
    ) -> Result<Arc<[Arc<[Value]>]>, EvalError> {
        if let Some(hit) =
            self.support_cache.read().unwrap_or_else(PoisonError::into_inner).get(vars)
        {
            return Ok(Arc::clone(hit));
        }
        let out = cartesian_support(vars, |v| self.domains.get(&v))?;
        self.support_cache
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(vars.to_vec(), Arc::clone(&out));
        Ok(out)
    }

    fn outcome(
        &self,
        var: VariableId,
        assignment: &Assignment,
        _ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        let value = assignment.get(var).ok_or(EvalError::MissingBinding(var))?;
        value.as_f64().ok_or(EvalError::MissingBinding(var))
    }

    fn n_draws(&self) -> Option<usize> {
        None
    }

    fn dense_tables(&self) -> Option<&DenseTableProvider> {
        Some(self)
    }
}

/// Draw-indexed posterior provider: one [`EmpiricalTableProvider`] per draw.
#[derive(Clone, Debug, Default)]
#[cfg(test)]
pub(crate) struct PosteriorDrawProvider {
    draws: Vec<EmpiricalTableProvider>,
}

#[cfg(test)]
impl PosteriorDrawProvider {
    /// Construct from per-draw empirical tables.
    #[must_use]
    #[cfg(test)]
    pub fn from_draws(draws: Vec<EmpiricalTableProvider>) -> Self {
        Self { draws }
    }

    #[cfg(test)]
    fn table(&self, ctx: &EvalContext) -> Result<&EmpiricalTableProvider, EvalError> {
        let draw = ctx
            .draw
            .ok_or(EvalError::ProviderKind("PosteriorDrawProvider requires EvalContext.draw"))?;
        self.draws.get(draw).ok_or(EvalError::DrawOutOfRange { draw, n_draws: self.draws.len() })
    }
}

#[cfg(test)]
impl DistributionProvider for PosteriorDrawProvider {
    fn probability(
        &self,
        spec: &FactorSpec<'_>,
        assignment: &Assignment,
        ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        self.table(ctx)?.probability(spec, assignment, ctx)
    }

    fn support(
        &self,
        vars: &[VariableId],
        ctx: &EvalContext,
    ) -> Result<Arc<[Arc<[Value]>]>, EvalError> {
        self.table(ctx)?.support(vars, ctx)
    }

    fn outcome(
        &self,
        var: VariableId,
        assignment: &Assignment,
        ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        self.table(ctx)?.outcome(var, assignment, ctx)
    }

    fn n_draws(&self) -> Option<usize> {
        Some(self.draws.len())
    }
}

/// Independent Gaussian density provider with Gauss–Hermite quadrature.
///
/// `probability` returns the product of univariate N(μ, σ²) densities for factor
/// variables. [`Self::quadrature`] returns product Gauss–Hermite nodes in
/// Lebesgue measure (suitable for ∫ body(x) dx near each Gaussian mode).
#[derive(Clone, Debug, Default)]
#[cfg(test)]
pub(crate) struct GaussianDensityProvider {
    /// Per-variable (mean, variance).
    params: HashMap<VariableId, (f64, f64)>,
}

#[cfg(test)]
impl GaussianDensityProvider {
    /// Empty provider.
    #[must_use]
    #[cfg(test)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare an independent Gaussian for `var` with mean `mean` and variance `variance`.
    ///
    /// # Errors
    ///
    /// [`EvalError::InvalidParameter`] unless `mean` is finite and `variance` is finite and
    /// positive; nothing is stored then.
    #[cfg(test)]
    pub fn set_gaussian(
        &mut self,
        var: VariableId,
        mean: f64,
        variance: f64,
    ) -> Result<(), EvalError> {
        if !(variance > 0.0 && variance.is_finite() && mean.is_finite()) {
            return Err(EvalError::InvalidParameter(
                "Gaussian mean must be finite and variance finite and positive",
            ));
        }
        self.params.insert(var, (mean, variance));
        Ok(())
    }
}

/// Physicists' Gauss–Hermite nodes/weights for ∫ e^{-t²} g(t) dt (n = 5).
#[cfg(test)]
const GH5_NODES: [f64; 5] = [
    -2.020_182_870_456_085_6,
    -0.958_572_464_613_818_5,
    0.0,
    0.958_572_464_613_818_5,
    2.020_182_870_456_085_6,
];
#[cfg(test)]
const GH5_WEIGHTS: [f64; 5] = [
    0.019_953_242_059_045_913,
    0.393_619_323_152_241_35,
    0.945_308_720_482_941_9,
    0.393_619_323_152_241_35,
    0.019_953_242_059_045_913,
];

#[cfg(test)]
impl DistributionProvider for GaussianDensityProvider {
    fn probability(
        &self,
        spec: &FactorSpec<'_>,
        assignment: &Assignment,
        _ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        // Independent Gaussians only model unconditional marginals; a non-empty
        // `conditioned_on` would silently return P(variables) instead of the
        // requested P(variables | conditioned_on), so reject rather than guess.
        if !spec.conditioned_on.is_empty() {
            return Err(EvalError::UnsupportedConditioning(
                "GaussianDensityProvider models independent Gaussians and cannot answer \
                 conditional queries; conditioned_on must be empty",
            ));
        }
        // Nor can it answer a factor under `do(.)`, or one that a population / regime tag asks a
        // specific study for: the marginal of y is not `P(y | do(t))`.
        if !spec.intervention.is_empty() || spec.domain == DomainRef::Interventional {
            return Err(EvalError::ProviderKind(
                "GaussianDensityProvider models observational marginals and cannot answer \
                 interventional factors",
            ));
        }
        if !spec.population.is_empty() || spec.regime.is_some() {
            return Err(EvalError::ProviderKind(
                "GaussianDensityProvider is untagged and cannot serve population- or \
                 regime-tagged factors",
            ));
        }
        let mut dens = 1.0;
        for &v in spec.variables {
            let (mean, var) = self.params.get(&v).copied().ok_or(EvalError::EmptySupport(v))?;
            let x =
                assignment.get(v).and_then(Value::as_f64).ok_or(EvalError::MissingBinding(v))?;
            let inv_sqrt = (2.0 * std::f64::consts::PI * var).sqrt().recip();
            let z = (x - mean) / var.sqrt();
            dens *= inv_sqrt * (-0.5 * z * z).exp();
        }
        Ok(dens)
    }

    fn support(
        &self,
        vars: &[VariableId],
        _ctx: &EvalContext,
    ) -> Result<Arc<[Arc<[Value]>]>, EvalError> {
        if vars.is_empty() {
            return Ok(Arc::from(vec![Arc::from(Vec::<Value>::new())]));
        }
        Err(EvalError::EmptySupport(vars[0]))
    }

    fn quadrature(
        &self,
        vars: &[VariableId],
        _ctx: &EvalContext,
    ) -> Result<Option<QuadratureNodes>, EvalError> {
        if vars.is_empty() {
            return Ok(Some(Arc::from([(Arc::from(Vec::<Value>::new()), 1.0)])));
        }
        // Product GH: start with empty prefix.
        let mut nodes: Vec<(Vec<Value>, f64)> = vec![(Vec::new(), 1.0)];
        for &v in vars {
            let (mean, variance) =
                self.params.get(&v).copied().ok_or(EvalError::EmptySupport(v))?;
            let sigma = variance.sqrt();
            let scale = sigma * std::f64::consts::SQRT_2;
            let mut next = Vec::with_capacity(nodes.len() * GH5_NODES.len());
            for (prefix, w0) in &nodes {
                for (i, &t) in GH5_NODES.iter().enumerate() {
                    let x = mean + scale * t;
                    // GH computes ∫ e^{-t²} g(t) dt. For Lebesgue ∫ h(x) dx with
                    // x = μ + σ√2 t we need g(t) = h(x) σ√2 e^{t²}, so the node
                    // weight applied to h(x) is w_i · σ√2 · e^{t²}.
                    let w = w0 * GH5_WEIGHTS[i] * scale * (t * t).exp();
                    let mut row = prefix.clone();
                    row.push(Value::f64(x));
                    next.push((row, w));
                }
            }
            nodes = next;
        }
        let out: Vec<(Arc<[Value]>, f64)> =
            nodes.into_iter().map(|(row, w)| (Arc::from(row), w)).collect();
        Ok(Some(Arc::from(out)))
    }

    fn outcome(
        &self,
        var: VariableId,
        assignment: &Assignment,
        _ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        let value = assignment.get(var).ok_or(EvalError::MissingBinding(var))?;
        value.as_f64().ok_or(EvalError::MissingBinding(var))
    }

    fn n_draws(&self) -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_variable as v;

    fn f(x: f64) -> Value {
        Value::f64(x)
    }

    fn requirement(variables: &[VariableId], conditioned_on: &[VariableId]) -> FactorRequirement {
        FactorRequirement {
            variables: Arc::from(variables),
            conditioned_on: Arc::from(conditioned_on),
            intervention: Arc::from([]),
            domain: DomainRef::Observational,
            population: Arc::from(""),
            regime: None,
        }
    }

    #[test]
    fn factor_snapshot_exports_complete_law_and_deduplicates_aliases() {
        let mut provider = EmpiricalTableProvider::new();
        let y = v(0);
        provider.set_domain(y, [f(0.0), f(1.0)]);
        let y_vars = [y];
        let spec = FactorSpec::new(&y_vars, &[], &[], DomainRef::Observational);
        for (value, probability) in [(0.0, 0.25), (1.0, 0.75)] {
            provider
                .insert_probability(&spec, &Assignment::from_pairs([(y, f(value))]), probability)
                .unwrap();
        }

        let snapshot =
            provider.snapshot_factors(&[requirement(&[y], &[]), requirement(&[y], &[])]).unwrap();
        assert_eq!(snapshot.domains.len(), 1);
        assert_eq!(snapshot.factors.len(), 1);
        assert_eq!(snapshot.factors[0].requirement_indices.as_ref(), &[0, 1]);
        assert_eq!(snapshot.factors[0].rows.len(), 2);
        assert_eq!(snapshot.factors[0].rows[0].values.as_ref(), &[f(0.0)]);
        assert!((snapshot.factors[0].rows[0].probability - 0.25).abs() < f64::EPSILON);
        assert!((snapshot.factors[0].rows[1].probability - 0.75).abs() < f64::EPSILON);
    }

    #[test]
    fn factor_snapshot_enumerates_a_conditional_table_first_variable_slowest() {
        let mut provider = EmpiricalTableProvider::new();
        let (y, z) = (v(0), v(1));
        provider.set_domain(y, [f(0.0), f(1.0), f(2.0)]);
        provider.set_domain(z, [f(0.0), f(1.0)]);
        let (ys, zs) = ([y], [z]);
        let spec = FactorSpec::new(&ys, &zs, &[], DomainRef::Observational);
        for z_level in [0.0, 1.0] {
            for (y_level, probability) in [(0.0, 0.25), (1.0, 0.25), (2.0, 0.5)] {
                let assignment = Assignment::from_pairs([(y, f(y_level)), (z, f(z_level))]);
                provider.insert_probability(&spec, &assignment, probability).unwrap();
            }
        }
        let snapshot = provider.snapshot_factors(&[requirement(&[y], &[z])]).unwrap();
        let rows = &snapshot.factors[0].rows;
        let expected = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (2.0, 0.0), (2.0, 1.0)];
        assert_eq!(rows.len(), expected.len());
        for (row, (y_level, z_level)) in rows.iter().zip(expected) {
            assert_eq!(row.values.as_ref(), &[f(y_level), f(z_level)]);
        }
        for (row, mass) in rows.iter().zip([0.25, 0.25, 0.25, 0.25, 0.5, 0.5]) {
            assert!((row.probability - mass).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn factor_snapshot_refuses_missing_conditional_cells_and_resource_overflow() {
        let mut provider = EmpiricalTableProvider::new();
        let x = v(0);
        let y = v(1);
        provider.set_domain(x, [f(0.0), f(1.0)]);
        provider.set_domain(y, [f(0.0), f(1.0)]);
        let y_vars = [y];
        let x_conditioners = [x];
        let spec = FactorSpec::new(&y_vars, &x_conditioners, &[], DomainRef::Observational);
        for (x_value, y_value, probability) in [(0.0, 0.0, 0.5), (0.0, 1.0, 0.5), (1.0, 0.0, 0.2)] {
            provider
                .insert_probability(
                    &spec,
                    &Assignment::from_pairs([(x, f(x_value)), (y, f(y_value))]),
                    probability,
                )
                .unwrap();
        }
        assert!(matches!(
            provider.snapshot_factors(&[requirement(&[y], &[x])]),
            Err(ProviderSnapshotError::MissingCell { factor: 0 })
        ));

        let complete = {
            let mut p = EmpiricalTableProvider::new();
            p.set_domain(y, [f(0.0), f(1.0)]);
            let y_vars = [y];
            let law = FactorSpec::new(&y_vars, &[], &[], DomainRef::Observational);
            for value in [0.0, 1.0] {
                p.insert_probability(&law, &Assignment::from_pairs([(y, f(value))]), 0.5).unwrap();
            }
            p
        };
        assert!(matches!(
            complete.snapshot_factors_with_limit(&[requirement(&[y], &[])], 1),
            Err(ProviderSnapshotError::CellLimit { requested: 2, limit: 1 })
        ));
    }

    #[test]
    fn empirical_table_missing_entry_errors() {
        // Domain declared but no `insert_probability` call for this cell: must
        // surface `MissingTableEntry` rather than silently yielding 0.0.
        let mut p = EmpiricalTableProvider::new();
        let y = v(0);
        p.set_domain(y, [f(0.0), f(1.0)]);
        let spec = FactorSpec {
            variables: &[y],
            conditioned_on: &[],
            intervention: &[],
            domain: DomainRef::Observational,
            population: "",
            regime: None,
        };
        let assignment = Assignment::from_pairs([(y, f(0.0))]);
        let err = p.probability(&spec, &assignment, &EvalContext::default()).unwrap_err();
        assert_eq!(err, EvalError::MissingTableEntry);
    }

    #[test]
    fn support_enumeration_is_memoized_ordered_and_vacuous_for_the_empty_query() {
        // Memoization, invalidation and Cartesian order.
        {
            // A repeated `support` query must be a cheap clone of the same shared
            // rows (memoization), and `set_domain` — the only mutation that can
            // change what `support` returns — must invalidate the cache.
            let mut p = EmpiricalTableProvider::new();
            let a = v(0);
            let b = v(1);
            p.set_domain(a, [f(0.0), f(1.0)]);
            p.set_domain(b, [f(0.0), f(1.0), f(2.0)]);
            let ctx = EvalContext::default();
            let first = p.support(&[a, b], &ctx).unwrap();
            assert_eq!(first.len(), 6);
            let second = p.support(&[a, b], &ctx).unwrap();
            assert!(Arc::ptr_eq(&first, &second), "cache hit must return the shared rows");
            p.set_domain(b, [f(0.0), f(1.0)]);
            let third = p.support(&[a, b], &ctx).unwrap();
            assert!(!Arc::ptr_eq(&first, &third), "set_domain must invalidate the cache");
            // Cartesian order (outer var major, domain order minor) is unchanged.
            let rows: Vec<Vec<f64>> =
                third.iter().map(|r| r.iter().map(|x| x.as_f64().unwrap()).collect()).collect();
            assert_eq!(rows, vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]]);
        }

        // The empty query has one empty row (vacuous-product convention).
        {
            // The empty query has one row (the empty assignment); the memoized
            // path must preserve that vacuous-product convention.
            let p = EmpiricalTableProvider::new();
            let rows = p.support(&[], &EvalContext::default()).unwrap();
            assert_eq!(rows.len(), 1);
            assert!(rows[0].is_empty());
        }
    }

    #[test]
    fn invalid_insertions_do_not_replace_existing_probability() {
        let mut provider = EmpiricalTableProvider::new();
        let y = v(0);
        provider.set_domain(y, [f(0.0), f(1.0)]);
        let variables = [y];
        let spec = FactorSpec::new(&variables, &[], &[], DomainRef::Observational);
        let zero = Assignment::from_pairs([(y, f(0.0))]);
        let one = Assignment::from_pairs([(y, f(1.0))]);
        provider.insert_probability(&spec, &zero, 0.75).unwrap();
        provider.insert_probability(&spec, &one, 0.25).unwrap();
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.1] {
            assert!(matches!(
                provider.insert_probability(&spec, &one, invalid),
                Err(EvalError::InvalidParameter(_))
            ));
        }
        let mut arena = crate::CausalExprArena::new();
        let ys = arena.intern_var_set([y]);
        let empty = arena.empty_var_set();
        let intervention = arena.empty_intervention_set();
        let law = arena.intern_distribution(ys, empty, intervention, DomainRef::Observational);
        let mean = arena.intern(crate::ExprNode::Expectation {
            function: crate::OutcomeExprId::identity(y),
            distribution: law,
        });
        let value = arena
            .compile(mean)
            .unwrap()
            .evaluate(&arena, &provider, &EvalContext::default())
            .unwrap();
        assert!((value - 0.25).abs() < 1e-12);
        provider.insert_probability(&spec, &one, 0.0).unwrap();
        provider.insert_probability(&spec, &one, 1.0).unwrap();
    }

    #[test]
    fn table_lookup_key_identity_covers_every_component() {
        // Borrowed lookup keys match owned inserts; any differing value row or domain misses.
        {
            // `probability` looks up via the borrowed `FactorKeyView`; it must hit
            // entries inserted via the owned `FactorKey` (same hash/equality
            // identity across every component) and still miss when any component
            // — value row or domain — differs.
            let mut p = EmpiricalTableProvider::new();
            let y = v(0);
            let z = v(1);
            let t = v(2);
            let interv = [InterventionAssignment { variable: t, value: f(1.0) }];
            let spec = FactorSpec {
                variables: &[y],
                conditioned_on: &[z],
                intervention: &interv,
                domain: DomainRef::Interventional,
                population: "",
                regime: None,
            };
            let assign = Assignment::from_pairs([(y, f(1.0)), (z, f(0.0))]);
            p.insert_probability(&spec, &assign, 0.25).unwrap();
            let ctx = EvalContext::default();
            assert!((p.probability(&spec, &assign, &ctx).unwrap() - 0.25).abs() < 1e-15);
            let other = Assignment::from_pairs([(y, f(1.0)), (z, f(1.0))]);
            assert_eq!(
                p.probability(&spec, &other, &ctx).unwrap_err(),
                EvalError::MissingTableEntry
            );
            let obs = FactorSpec { domain: DomainRef::Observational, ..spec.clone() };
            assert_eq!(
                p.probability(&obs, &assign, &ctx).unwrap_err(),
                EvalError::MissingTableEntry
            );
        }

        // Population and regime are part of the key.
        {
            // P^source(y) and P^target(y) share variables, domain and level; the table must keep
            // them apart instead of letting the last insert answer both.
            let mut p = EmpiricalTableProvider::new();
            let y = v(0);
            p.set_domain(y, [f(0.0), f(1.0)]);
            let ys = [y];
            let tagged = |population, regime| FactorSpec {
                variables: &ys,
                conditioned_on: &[],
                intervention: &[],
                domain: DomainRef::Observational,
                population,
                regime,
            };
            let assign = Assignment::from_pairs([(y, f(1.0))]);
            let ctx = EvalContext::default();
            let (r0, r1) = (Some(RegimeId::from_raw(0)), Some(RegimeId::from_raw(1)));
            p.insert_probability(&tagged("source", r0), &assign, 0.2).unwrap();
            p.insert_probability(&tagged("target", r0), &assign, 0.9).unwrap();
            assert_eq!(p.probability(&tagged("source", r0), &assign, &ctx), Ok(0.2));
            assert_eq!(p.probability(&tagged("target", r0), &assign, &ctx), Ok(0.9));
            assert_eq!(
                p.probability(&tagged("source", r1), &assign, &ctx),
                Err(EvalError::MissingTableEntry)
            );
            assert_eq!(
                p.probability(&tagged("", None), &assign, &ctx),
                Err(EvalError::MissingTableEntry)
            );
        }
    }

    #[test]
    fn gaussian_provider_refuses_unsupported_factor_kinds() {
        // Conditional queries are refused rather than returning the marginal.
        {
            // `GaussianDensityProvider` models independent Gaussians; it must error on a
            // conditional query (non-empty `conditioned_on`) rather than silently
            // returning the unconditional marginal P(variables).
            let mut p = GaussianDensityProvider::new();
            let y = v(0);
            let z = v(1);
            p.set_gaussian(y, 0.0, 1.0).unwrap();
            p.set_gaussian(z, 0.0, 1.0).unwrap();
            let spec = FactorSpec {
                variables: &[y],
                conditioned_on: &[z],
                intervention: &[],
                domain: DomainRef::Observational,
                population: "",
                regime: None,
            };
            let assignment = Assignment::from_pairs([(y, f(0.5)), (z, f(0.2))]);
            let err = p.probability(&spec, &assignment, &EvalContext::default()).unwrap_err();
            assert!(matches!(err, EvalError::UnsupportedConditioning(_)));
        }

        // Interventional and tagged factors are refused; the plain marginal still works.
        {
            let mut p = GaussianDensityProvider::new();
            let (y, t) = (v(0), v(1));
            p.set_gaussian(y, 0.0, 1.0).unwrap();
            let assign = Assignment::from_pairs([(y, f(0.0))]);
            let ctx = EvalContext::default();
            let ys = [y];
            let interv = [InterventionAssignment { variable: t, value: f(1.0) }];
            let under_do = FactorSpec {
                variables: &ys,
                conditioned_on: &[],
                intervention: &interv,
                domain: DomainRef::Interventional,
                population: "",
                regime: None,
            };
            assert!(matches!(
                p.probability(&under_do, &assign, &ctx),
                Err(EvalError::ProviderKind(_))
            ));
            let tagged = FactorSpec {
                population: "target",
                ..FactorSpec::new(&ys, &[], &[], DomainRef::Observational)
            };
            assert!(matches!(
                p.probability(&tagged, &assign, &ctx),
                Err(EvalError::ProviderKind(_))
            ));
            // The untagged observational marginal is still the standard normal density at 0.
            let plain = FactorSpec::new(&ys, &[], &[], DomainRef::Observational);
            let density = p.probability(&plain, &assign, &ctx).unwrap();
            assert!((density - 1.0 / (2.0 * std::f64::consts::PI).sqrt()).abs() < 1e-15);
        }
    }

    #[test]
    fn negative_zero_is_the_same_level_as_zero() {
        let mut p = EmpiricalTableProvider::new();
        let y = v(0);
        p.set_domain(y, [f(0.0), f(-0.0), f(1.0)]);
        let rows = p.support(&[y], &EvalContext::default()).unwrap();
        assert_eq!(rows.len(), 2, "0.0 and -0.0 are one level");
        let ys = [y];
        let spec = FactorSpec::new(&ys, &[], &[], DomainRef::Observational);
        p.insert_probability(&spec, &Assignment::from_pairs([(y, f(-0.0))]), 0.5).unwrap();
        let ctx = EvalContext::default();
        assert_eq!(p.probability(&spec, &Assignment::from_pairs([(y, f(0.0))]), &ctx), Ok(0.5));
        assert_eq!(p.probability(&spec, &Assignment::from_pairs([(y, f(-0.0))]), &ctx), Ok(0.5));
        // The same holds for an intervention level.
        let t = v(1);
        let neg = [InterventionAssignment { variable: t, value: f(-0.0) }];
        let pos = [InterventionAssignment { variable: t, value: f(0.0) }];
        let spec_neg = FactorSpec {
            variables: &[],
            conditioned_on: &[],
            intervention: &neg,
            domain: DomainRef::Interventional,
            population: "",
            regime: None,
        };
        let spec_pos = FactorSpec { intervention: &pos, ..spec_neg.clone() };
        p.insert_probability(&spec_neg, &Assignment::new(), 0.25).unwrap();
        assert_eq!(p.probability(&spec_pos, &Assignment::new(), &ctx), Ok(0.25));
    }

    #[test]
    fn set_gaussian_rejects_invalid_parameters_and_stores_nothing() {
        let mut p = GaussianDensityProvider::new();
        let y = v(0);
        for (mean, variance) in
            [(0.0, 0.0), (0.0, -1.0), (0.0, f64::NAN), (f64::NAN, 1.0), (0.0, f64::INFINITY)]
        {
            assert!(matches!(
                p.set_gaussian(y, mean, variance),
                Err(EvalError::InvalidParameter(_))
            ));
        }
        let ys = [y];
        let spec = FactorSpec::new(&ys, &[], &[], DomainRef::Observational);
        let assign = Assignment::from_pairs([(y, f(0.0))]);
        assert_eq!(
            p.probability(&spec, &assign, &EvalContext::default()),
            Err(EvalError::EmptySupport(y))
        );
    }

    #[test]
    fn a_dense_table_answers_as_the_same_cells_inserted_one_by_one() {
        let (y, x) = (v(0), v(1));
        let (y_vars, x_vars) = ([y], [x]);
        let spec = FactorSpec::new(&y_vars, &x_vars, &[], DomainRef::Observational);
        // `-0.0` declares the level `0.0`; one cell is out of range and so is absent.
        let cells = [0.25, 0.5, 0.75, 1.5, 0.0, f64::NAN];
        let mut dense = DenseTableProvider::new();
        let mut keyed = EmpiricalTableProvider::new();
        dense.set_domain(y, [f(-0.0), f(1.0), f(2.0)]);
        keyed.set_domain(y, [f(-0.0), f(1.0), f(2.0)]);
        dense.set_domain(x, [f(0.0), f(1.0)]);
        keyed.set_domain(x, [f(0.0), f(1.0)]);
        dense.insert_table(&spec, cells.to_vec()).unwrap();
        for (cell, &p) in cells.iter().enumerate() {
            let assignment =
                Assignment::from_pairs([(y, f((cell / 2) as f64)), (x, f((cell % 2) as f64))]);
            let _ = keyed.insert_probability(&spec, &assignment, p);
        }
        let ctx = EvalContext::default();
        for yv in [-0.0, 0.0, 1.0, 2.0, 3.0] {
            for xv in [0.0, -0.0, 1.0] {
                let assignment = Assignment::from_pairs([(y, f(yv)), (x, f(xv))]);
                assert_eq!(
                    dense.probability(&spec, &assignment, &ctx).map(f64::to_bits),
                    keyed.probability(&spec, &assignment, &ctx).map(f64::to_bits),
                    "y = {yv}, x = {xv}"
                );
            }
        }
        let unbound = Assignment::from_pairs([(y, f(1.0))]);
        assert_eq!(
            dense.probability(&spec, &unbound, &ctx),
            keyed.probability(&spec, &unbound, &ctx)
        );
        let other = FactorSpec::new(&x_vars, &[], &[], DomainRef::Observational);
        let at = Assignment::from_pairs([(x, f(0.0))]);
        assert_eq!(dense.probability(&other, &at, &ctx), keyed.probability(&other, &at, &ctx));
        assert_eq!(dense.support(&[y, x], &ctx).unwrap(), keyed.support(&[y, x], &ctx).unwrap());
        assert!(dense.insert_table(&spec, vec![0.5; 5]).is_err());
    }
}

#[cfg(test)]
mod assignment_last_wins_tests {
    use super::{Assignment, Value, VariableId};
    use std::collections::BTreeMap;

    #[test]
    fn fa7_from_pairs_matches_set_and_last_value_for_every_short_sequence() {
        let alphabet = [(0_u32, 0_i64), (0, 1), (1, 0), (1, 1)];
        for len in 0..=5_u32 {
            for mut code in 0..alphabet.len().pow(len) {
                let mut pairs = Vec::new();
                let mut expected = BTreeMap::new();
                let mut incremental = Assignment::new();
                for _ in 0..len {
                    let (raw, value) = alphabet[code % alphabet.len()];
                    code /= alphabet.len();
                    let id = VariableId::from_raw(raw);
                    pairs.push((id, Value::Int64(value)));
                    expected.insert(raw, value);
                    incremental.set(id, Value::Int64(value));
                }
                let combined = Assignment::from_pairs(pairs);
                assert_eq!(combined.entries(), incremental.entries());
                let actual = combined
                    .entries()
                    .iter()
                    .map(|(id, value)| {
                        let Value::Int64(value) = value else { unreachable!() };
                        (id.raw(), *value)
                    })
                    .collect::<BTreeMap<_, _>>();
                assert_eq!(actual, expected);
                for raw in 0..2 {
                    let expected_value = expected.get(&raw).copied().map(Value::Int64);
                    assert_eq!(combined.get(VariableId::from_raw(raw)), expected_value.as_ref());
                }
            }
        }
        let id = VariableId::from_raw(0);
        let repeated = Assignment::from_pairs([(id, Value::Int64(10)), (id, Value::Int64(20))]);
        assert_eq!(repeated.get(id), Some(&Value::Int64(20)));
    }
}
