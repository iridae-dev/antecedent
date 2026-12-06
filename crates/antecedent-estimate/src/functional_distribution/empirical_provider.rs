use super::{
    Arc, Assignment, CausalRng, DataError, DenseTableProvider, DiscreteColumn, DomainRef,
    EmpiricalTableProvider, EstimationError, ExecutionContext, FactorKey, FactorSignature,
    FactorSpec, HashMap, HashSet, InterventionAssignment, MAX_DISCRETE_LEVELS, Mutex,
    RetainedFactorFit, RowResampling, TableView, TabularData, Value, VariableId, eval_err,
};

/// Discrete columns pre-encoded to `u32` level codes.
///
/// Encoding once (per fit) turns every bootstrap replicate into an index gather and every
/// CPT count into integer arithmetic: no per-row `Value` clones, hashing or key allocation.
/// The level table is shared (`Arc`) across replicates; a replicate's own domain is the set
/// of codes that occur in it, in order of first appearance.
#[derive(Clone, Debug)]
pub(super) struct EncodedColumns {
    n: usize,
    pub(super) row_ids: Vec<usize>,
    columns: HashMap<VariableId, EncodedColumn>,
    /// Mixed-radix row keys by variable list, and the count slots each dense CPT cell reads
    /// by factor, computed on first use. They depend on the codes alone, so every weighted
    /// draw over these rows shares them.
    row_keys: RowKeys,
}

/// A row with a missing level under [`RowKeys`].
const NO_KEY: u32 = u32::MAX;

type OwnedFactorKey = (Vec<VariableId>, Vec<VariableId>);

#[derive(Debug, Default)]
struct RowKeys {
    keys: Mutex<HashMap<Vec<VariableId>, Arc<[u32]>>>,
    slots: Mutex<HashMap<OwnedFactorKey, Arc<CellSlots>>>,
}

/// For each cell of a dense `P(vars | cond)` table, in [`dense_cpt_cells`]' order, the slot of
/// its count in the factor's joint (or, unconditioned, variable) counts and the slot of its
/// conditioning count; `None` reads as a zero count. Fixed by the column layout (the level
/// tables and the observed codes), so built once and read by every draw.
#[derive(Debug)]
struct CellSlots {
    joint: Vec<Option<usize>>,
    cond: Vec<Option<usize>>,
}

impl Clone for RowKeys {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[derive(Clone, Debug)]
pub(super) struct EncodedColumn {
    /// Level index per row, or [`DiscreteColumn::MISSING`].
    pub(super) codes: Vec<u32>,
    /// Level value by code.
    pub(super) levels: Arc<[Value]>,
    /// [`Self::observed_codes`], computed on first use.
    observed: std::sync::OnceLock<Vec<u32>>,
}

impl EncodedColumns {
    /// Read `ids` through the shared discrete reader (missing = invalid or outside the
    /// analysis mask), failing closed on empty or oversized domains.
    pub(super) fn read(
        data: &TabularData,
        ids: &HashSet<VariableId>,
    ) -> Result<Self, EstimationError> {
        let n = data.row_count();
        let mut columns = HashMap::with_capacity(ids.len());
        for &id in ids {
            let col = data.discrete_column(id).map_err(|e| match e {
                DataError::TypeMismatch { .. } => EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("route_not_supported"),
                    "functional.distribution supports float64 / int64 / categorical columns only",
                ),
                other => EstimationError::from(other),
            })?;
            if col.codes.len() != n {
                return Err(EstimationError::data_msg("column length mismatch"));
            }
            if col.levels.is_empty() {
                return Err(EstimationError::data_msg("empty discrete domain"));
            }
            if col.levels.len() > MAX_DISCRETE_LEVELS.max(n / 4) {
                return Err(EstimationError::unsupported(
                    "variable exceeds discrete level cap for functional.distribution",
                ));
            }
            columns.insert(id, EncodedColumn::new(col.codes, Arc::from(col.levels)));
        }
        Ok(Self { n, row_ids: (0..n).collect(), columns, row_keys: RowKeys::default() })
    }

    /// Row count.
    pub(super) fn n(&self) -> usize {
        self.n
    }

    /// Rows where every column has a level.
    pub(super) fn complete_rows(&self) -> Vec<usize> {
        (0..self.n)
            .filter(|&row| self.columns.values().all(|c| c.codes[row] != DiscreteColumn::MISSING))
            .collect()
    }

    /// The rows `idx` (repeats allowed) as a new sample sharing the level tables.
    pub(super) fn gather(&self, idx: &[usize]) -> Self {
        let columns = self
            .columns
            .iter()
            .map(|(&id, col)| {
                let codes = idx
                    .iter()
                    .map(|&i| col.codes.get(i).copied().unwrap_or(DiscreteColumn::MISSING))
                    .collect();
                (id, EncodedColumn::new(codes, Arc::clone(&col.levels)))
            })
            .collect();
        Self {
            n: idx.len(),
            row_ids: idx.iter().map(|&i| self.row_ids[i]).collect(),
            columns,
            row_keys: RowKeys::default(),
        }
    }

    /// Whether every level any column observes is still held by a row of positive `weights`:
    /// the weighted table then declares the domains the gathered rows of those weights would,
    /// so reading it with the weights is reading the gathered table.
    pub(super) fn support_survives(&self, weights: &[f64]) -> bool {
        self.columns.values().all(|column| {
            let total = column.observed_codes().len();
            let mut seen = vec![false; column.levels.len()];
            let mut count = 0;
            for (&code, &weight) in column.codes.iter().zip(weights) {
                if code != DiscreteColumn::MISSING && weight > 0.0 && !seen[code as usize] {
                    seen[code as usize] = true;
                    count += 1;
                    if count == total {
                        break;
                    }
                }
            }
            count == total
        })
    }

    /// The variables held, ascending.
    pub(super) fn sorted_ids(&self) -> Vec<VariableId> {
        let mut ids: Vec<VariableId> = self.columns.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// A sample of `n` rows from explicit columns (row ids are positions).
    pub(super) fn from_columns(n: usize, columns: HashMap<VariableId, EncodedColumn>) -> Self {
        Self { n, row_ids: (0..n).collect(), columns, row_keys: RowKeys::default() }
    }

    /// Every column of `parts` as one sample, or `None` unless the parts hold the same source
    /// rows and agree on each column they share (codes and levels).
    pub(super) fn union(parts: &[&Self]) -> Option<Self> {
        let first = parts.first()?;
        let mut columns: HashMap<VariableId, EncodedColumn> = HashMap::new();
        for part in parts {
            if part.n != first.n || part.row_ids != first.row_ids {
                return None;
            }
            for (&id, column) in &part.columns {
                match columns.get(&id) {
                    Some(kept) if kept.codes != column.codes || kept.levels != column.levels => {
                        return None;
                    }
                    Some(_) => {}
                    None => {
                        columns.insert(
                            id,
                            EncodedColumn::new(column.codes.clone(), Arc::clone(&column.levels)),
                        );
                    }
                }
            }
        }
        Some(Self {
            n: first.n,
            row_ids: first.row_ids.clone(),
            columns,
            row_keys: RowKeys::default(),
        })
    }

    pub(super) fn column(&self, id: VariableId) -> Result<&EncodedColumn, EstimationError> {
        self.columns.get(&id).ok_or_else(|| EstimationError::data_msg("missing column"))
    }

    /// The mixed-radix key of every row over `ids` (first variable most significant), or
    /// [`NO_KEY`] where a level is missing; rows past the shortest column have no key.
    /// `cells` is the product of the columns' level counts, bounded by the caller.
    fn keys_over(
        &self,
        ids: &[VariableId],
        cols: &[&EncodedColumn],
        cells: usize,
    ) -> Result<Arc<[u32]>, EstimationError> {
        let mut cache =
            self.row_keys.keys.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(keys) = cache.get(ids) {
            return Ok(Arc::clone(keys));
        }
        if u32::try_from(cells).map_or(true, |cells| cells == NO_KEY) {
            return Err(EstimationError::data_msg("too many joint cells to key a CPT"));
        }
        let rows = cols.iter().map(|column| column.codes.len()).min().unwrap_or(self.n);
        let mut keys = vec![0_u32; rows];
        for column in cols {
            let radix = u32::try_from(column.levels.len())
                .map_err(|_| EstimationError::data_msg("too many joint cells to key a CPT"))?;
            for (key, &code) in keys.iter_mut().zip(&column.codes) {
                *key = if *key == NO_KEY || code == DiscreteColumn::MISSING {
                    NO_KEY
                } else {
                    *key * radix + code
                };
            }
        }
        let keys: Arc<[u32]> = Arc::from(keys);
        cache.insert(ids.to_vec(), Arc::clone(&keys));
        Ok(keys)
    }

    /// The [`CellSlots`] of `P(vars | cond)` over the declared domains `domains` (`vars` then
    /// `cond`), built by `build` on first use. `domains` must be these columns' observed codes,
    /// which they are for every caller, so one layout has one slot map.
    fn cell_slots(
        &self,
        vars: &[VariableId],
        cond: &[VariableId],
        build: impl FnOnce() -> Result<CellSlots, EstimationError>,
    ) -> Result<Arc<CellSlots>, EstimationError> {
        let key = (vars.to_vec(), cond.to_vec());
        let lock = || self.row_keys.slots.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(slots) = lock().get(&key) {
            return Ok(Arc::clone(slots));
        }
        let slots = Arc::new(build()?);
        lock().insert(key, Arc::clone(&slots));
        Ok(slots)
    }

    /// Test constructor from explicit cells (`None` = missing); levels in first-seen order.
    #[cfg(test)]
    pub(super) fn from_values(values: HashMap<VariableId, Vec<Option<Value>>>) -> Self {
        let n = values.values().next().map_or(0, Vec::len);
        let columns = values
            .into_iter()
            .map(|(id, cells)| {
                let mut levels: Vec<Value> = Vec::new();
                let codes = cells
                    .into_iter()
                    .map(|cell| match cell {
                        None => DiscreteColumn::MISSING,
                        Some(v) => {
                            let at = levels.iter().position(|l| *l == v).unwrap_or_else(|| {
                                levels.push(v);
                                levels.len() - 1
                            });
                            at as u32
                        }
                    })
                    .collect();
                (id, EncodedColumn::new(codes, Arc::from(levels)))
            })
            .collect();
        Self { n, row_ids: (0..n).collect(), columns, row_keys: RowKeys::default() }
    }

    /// Test view of one column as cells.
    #[cfg(test)]
    pub(super) fn values_of(&self, id: VariableId) -> Vec<Option<Value>> {
        let col = &self.columns[&id];
        col.codes
            .iter()
            .map(|&c| (c != DiscreteColumn::MISSING).then(|| col.levels[c as usize].clone()))
            .collect()
    }
}

impl EncodedColumn {
    pub(super) fn new(codes: Vec<u32>, levels: Arc<[Value]>) -> Self {
        Self { codes, levels, observed: std::sync::OnceLock::new() }
    }

    /// Codes that occur in the sample, in order of first appearance.
    pub(super) fn observed_codes(&self) -> Vec<u32> {
        self.observed
            .get_or_init(|| {
                let mut seen = vec![false; self.levels.len()];
                let mut order = Vec::new();
                for &code in &self.codes {
                    if code != DiscreteColumn::MISSING
                        && !std::mem::replace(&mut seen[code as usize], true)
                    {
                        order.push(code);
                    }
                }
                order
            })
            .clone()
    }
}

pub(super) fn provider_from_columns(
    columns: &EncodedColumns,
    n: usize,
    factors: &[FactorKey],
    signatures: &[FactorSignature],
    weights: Option<&[f64]>,
) -> Result<EmpiricalTableProvider, EstimationError> {
    let mut provider = EmpiricalTableProvider::new();
    for (&id, col) in &columns.columns {
        provider.set_domain(
            id,
            col.observed_codes().into_iter().map(|c| col.levels[c as usize].clone()),
        );
    }

    // Vacuous empty factor used by some ID edge cases.
    let empty_spec = FactorSpec {
        variables: &[],
        conditioned_on: &[],
        intervention: &[],
        domain: DomainRef::Observational,
        population: "",
        regime: None,
    };
    provider.insert_probability(&empty_spec, &Assignment::from_pairs([]), 1.0).map_err(eval_err)?;

    for (vars, cond) in factors {
        if vars.is_empty() && cond.is_empty() {
            continue;
        }
        // One row scan per (vars, cond); every alias below reads the same entries.
        let entries = cpt_entries(columns, n, vars, cond, weights)?;
        // Observational CPT.
        insert_cpt(&mut provider, vars, cond, &[], DomainRef::Observational, &entries)?;
        // Duplicate under every interventional signature with the same (vars, cond).
        for (s_vars, s_cond, interv, domain) in signatures {
            if s_vars.as_ref() != vars.as_ref() || s_cond.as_ref() != cond.as_ref() {
                continue;
            }
            if *domain == DomainRef::Observational && interv.is_empty() {
                continue;
            }
            // The intervention slot of an identified functional binds values; it does not
            // change the law the factor is read from. A factor that generates an intervened
            // variable (ID line 7 keeps `P(x | w, z)` on the napkin graph) is therefore the
            // observational conditional evaluated at the fixed value, not a point mass.
            insert_cpt(&mut provider, vars, cond, interv.as_ref(), *domain, &entries)?;
        }
    }

    Ok(provider)
}

/// [`provider_from_columns`] as dense tables: every factor (and each of its interventional
/// aliases) gets the same cells, the same absent cells and the same refusals, but a table is
/// one array over the declared domains instead of one keyed insert per cell. `None` while a
/// retained-fit cache scope is active, whose fits only the keyed construction records.
pub(super) fn dense_provider_from_columns(
    columns: &EncodedColumns,
    n: usize,
    factors: &[FactorKey],
    signatures: &[FactorSignature],
    weights: Option<&[f64]>,
) -> Result<Option<DenseTableProvider>, EstimationError> {
    dense_provider(columns, n, factors, signatures, weights, true)
}

/// Dense factor lookups with the keyed fit's exact row-by-row accumulation order.
pub(super) fn dense_provider_in_row_order(
    columns: &EncodedColumns,
    n: usize,
    factors: &[FactorKey],
    signatures: &[FactorSignature],
    weights: &[f64],
) -> Result<Option<DenseTableProvider>, EstimationError> {
    dense_provider(columns, n, factors, signatures, Some(weights), false)
}

fn dense_provider(
    columns: &EncodedColumns,
    n: usize,
    factors: &[FactorKey],
    signatures: &[FactorSignature],
    weights: Option<&[f64]>,
    use_joint_margins: bool,
) -> Result<Option<DenseTableProvider>, EstimationError> {
    if ACTIVE_FACTOR_CACHE.with(|active| active.borrow().is_some()) {
        return Ok(None);
    }
    let mut provider = DenseTableProvider::new();
    let mut declared: HashMap<VariableId, Vec<u32>> = HashMap::with_capacity(columns.columns.len());
    for (&id, col) in &columns.columns {
        let observed = col.observed_codes();
        // Two codes that are one provider level (`-0.0` and `0.0`) share keyed cells; only
        // the keyed construction resolves them.
        let canonical: Vec<Value> = observed
            .iter()
            .map(|&c| match &col.levels[c as usize] {
                Value::Float64(x) if *x == 0.0 => Value::Float64(0.0),
                other => other.clone(),
            })
            .collect();
        if canonical.iter().enumerate().any(|(i, level)| canonical[..i].contains(level)) {
            return Ok(None);
        }
        provider.set_domain(id, canonical);
        declared.insert(id, observed);
    }
    let empty_spec = FactorSpec {
        variables: &[],
        conditioned_on: &[],
        intervention: &[],
        domain: DomainRef::Observational,
        population: "",
        regime: None,
    };
    provider.insert_table(&empty_spec, vec![1.0]).map_err(eval_err)?;
    // One pass over the rows for the draw; every factor reads its margins.
    let joint =
        if use_joint_margins { WeightedJoint::draw(columns, n, factors, weights)? } else { None };
    for (vars, cond) in factors {
        if vars.is_empty() && cond.is_empty() {
            continue;
        }
        let cells: Arc<[f64]> = antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::FactorConstruction,
            || dense_cpt_cells(columns, n, vars, cond, weights, &declared, joint.as_ref()),
        )?;
        let mut insert = |intervention: &[InterventionAssignment], domain: DomainRef| {
            let spec = FactorSpec {
                variables: vars,
                conditioned_on: cond,
                intervention,
                domain,
                population: "",
                regime: None,
            };
            provider.insert_table(&spec, Arc::clone(&cells)).map_err(eval_err)
        };
        insert(&[], DomainRef::Observational)?;
        for (s_vars, s_cond, interv, domain) in signatures {
            if s_vars.as_ref() != vars.as_ref() || s_cond.as_ref() != cond.as_ref() {
                continue;
            }
            if *domain == DomainRef::Observational && interv.is_empty() {
                continue;
            }
            insert(interv.as_ref(), *domain)?;
        }
    }
    Ok(Some(provider))
}

/// One `Exp(1)` weight per row, or per contiguous block of rows of one dependent series.
pub(super) fn bayesian_bootstrap_row_weights(
    n: usize,
    block: Option<usize>,
    rng: &mut CausalRng,
) -> Vec<f64> {
    match block {
        None => antecedent_kernels::bayesian_bootstrap_weights(rng, n, false),
        Some(block) => {
            let block = block.clamp(1, n.max(1));
            let draws =
                antecedent_kernels::bayesian_bootstrap_weights(rng, n.div_ceil(block), false);
            (0..n).map(|row| draws[row / block]).collect()
        }
    }
}

// One random observational law per draw. All marginal/conditional factors and
// interventional aliases are derived from the same row masses, preserving
// probability identities even when the compiled expression reuses a kernel.
//
// With a block length the rows are one dependent series: one `Exp(1)` weight per
// contiguous block of rows, shared by every row of the block.
#[cfg(test)]
pub(super) fn provider_from_bayesian_bootstrap(
    columns: &EncodedColumns,
    n: usize,
    factors: &[FactorKey],
    signatures: &[FactorSignature],
    (block, rng): (Option<usize>, &mut CausalRng),
) -> Result<EmpiricalTableProvider, EstimationError> {
    let weights = bayesian_bootstrap_row_weights(n, block, rng);
    provider_from_columns(columns, n, factors, signatures, Some(&weights))
}

/// The frequentist bootstrap of a functional plug-in under its row resampling and
/// declared design: single rows, or circular blocks of one series' consecutive rows.
pub(super) fn resample_rows(
    (replicates, resampling, declared): (u32, RowResampling, crate::util::SamplingDeclaration),
    ctx: &ExecutionContext,
    stream_base: u64,
    n: usize,
    estimate: impl Fn(&[usize]) -> Result<Option<f64>, EstimationError> + Sync,
) -> Result<crate::util::BootstrapSeResult, EstimationError> {
    crate::util::bootstrap_by_design(
        crate::util::BootstrapDesign {
            clusters: None,
            series_block: resampling.block_length(n),
            declared,
        },
        replicates,
        ctx,
        stream_base,
        n,
        || (),
        |(), idx| estimate(idx),
    )
}

/// Every combination of one code per variable (first variable varies slowest).
fn cartesian_codes(domains: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let mut rows: Vec<Vec<u32>> = vec![Vec::new()];
    for domain in domains {
        let mut next = Vec::with_capacity(rows.len() * domain.len());
        for prefix in &rows {
            for &code in domain {
                let mut row = prefix.clone();
                row.push(code);
                next.push(row);
            }
        }
        rows = next;
    }
    rows
}

/// Mixed-radix key of one code per column, `None` on `u64` overflow.
fn pack_codes(radices: &[u64], codes: impl Iterator<Item = u32>) -> Option<u64> {
    let mut key = 0u64;
    for (radix, code) in radices.iter().zip(codes) {
        key = key.checked_mul(*radix)?.checked_add(u64::from(code))?;
    }
    Some(key)
}

/// Observed level codes of each column, numerically ordered (first-seen order breaks ties).
fn ordered_domains(cols: &[&EncodedColumn]) -> Result<Vec<Vec<u32>>, EstimationError> {
    cols.iter()
        .map(|c| {
            let mut domain = c.observed_codes();
            if domain.is_empty() {
                return Err(EstimationError::data_msg("empty domain in CPT insert"));
            }
            domain.sort_by(|&a, &b| {
                match (c.levels[a as usize].as_f64(), c.levels[b as usize].as_f64()) {
                    (Some(x), Some(y)) => x.total_cmp(&y),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => a.cmp(&b),
                }
            });
            Ok(domain)
        })
        .collect()
}

/// Conditional-probability table `P(vars | cond)` as `(assignment, probability)` entries.
///
/// Depends only on the rows and weights, not on the intervention slot or domain a
/// factor is later registered under, so it is computed once per `(vars, cond)`. Counts
/// are keyed by the mixed-radix integer of the rows' level codes.
/// Bounded retained empirical factor fits, shared only under an explicit execution scope.
#[derive(Default, Debug)]
pub struct EmpiricalFactorCache {
    state: Mutex<RetainedFactorFits>,
}

/// The retained fits in insertion order with their running cost, so eviction never re-sums.
#[derive(Default, Debug)]
struct RetainedFactorFits {
    entries: Vec<RetainedFactorFit>,
    cost: usize,
}
thread_local! {static ACTIVE_FACTOR_CACHE:std::cell::RefCell<Option<std::sync::Arc<EmpiricalFactorCache>>>=const{std::cell::RefCell::new(None)};}
impl EmpiricalFactorCache {
    /// Empty bounded retained factor cache.
    #[must_use]
    pub fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self::default())
    }
    /// Execute existing factor construction with exact physical identities and scoped reuse.
    pub fn scope<R>(self: &std::sync::Arc<Self>, work: impl FnOnce() -> R) -> R {
        struct Restore(Option<std::sync::Arc<EmpiricalFactorCache>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE_FACTOR_CACHE.with(|active| *active.borrow_mut() = self.0.take());
            }
        }
        let _restore = Restore(
            ACTIVE_FACTOR_CACHE.with(|active| active.replace(Some(std::sync::Arc::clone(self)))),
        );
        work()
    }
    /// Retained numeric factor identities; these are not identification supports.
    pub fn identities(&self) -> Vec<antecedent_core::recalc::StageIdentity> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .iter()
            .map(|entry| entry.0)
            .collect()
    }
}
/// The shared, immutable entries of one fitted factor.
type FactorEntries = Arc<Vec<(Assignment, f64)>>;

/// Most retained fits.
pub(super) const MAX_RETAINED_FITS: usize = 64;
/// Retained-cost budget, in stored values.
const MAX_RETAINED_VALUES: usize = 1 << 24;

pub(super) fn cpt_entries(
    columns: &EncodedColumns,
    n: usize,
    vars: &[VariableId],
    cond: &[VariableId],
    weights: Option<&[f64]>,
) -> Result<FactorEntries, EstimationError> {
    let active = ACTIVE_FACTOR_CACHE.with(|active| active.borrow().clone());
    let Some(active) = active else {
        return cpt_entries_uncached(columns, n, vars, cond, weights).map(Arc::new);
    };
    let identity = factor_identity(columns, vars, cond, weights)?;
    let lock =
        || active.state.lock().map_err(|_| EstimationError::data_msg("factor cache lock poisoned"));
    if let Some(entry) = lock()?.entries.iter().find(|entry| entry.0 == identity) {
        return Ok(Arc::clone(&entry.1));
    }
    // The fit runs unlocked: concurrent callers on other keys are not serialized behind it.
    // Two callers racing on one key both fit; the first to insert wins and both return the
    // same values.
    let result = Arc::new(cpt_entries_uncached(columns, n, vars, cond, weights)?);
    let cost = result
        .len()
        .saturating_mul(vars.len().saturating_add(cond.len()).saturating_mul(2).saturating_add(1));
    let mut state = lock()?;
    if let Some(entry) = state.entries.iter().find(|entry| entry.0 == identity) {
        return Ok(Arc::clone(&entry.1));
    }
    if cost <= MAX_RETAINED_VALUES {
        while !state.entries.is_empty()
            && (state.entries.len() >= MAX_RETAINED_FITS
                || state.cost.saturating_add(cost) > MAX_RETAINED_VALUES)
        {
            let (_, _, evicted) = state.entries.remove(0);
            state.cost -= evicted;
        }
        state.entries.push((identity, Arc::clone(&result), cost));
        state.cost = state.cost.saturating_add(cost);
    }
    Ok(result)
}

/// Content identity of one factor fit: its variables, the row ids and level codes it reads,
/// and its weights.
///
/// The digested bytes are the `Debug` text of each part (`[0, 1, 2]` for a code vector), so
/// retained identities are stable; the code lists are written directly instead of through
/// `format!`, which dominated a cache hit.
pub(super) fn factor_identity(
    columns: &EncodedColumns,
    vars: &[VariableId],
    cond: &[VariableId],
    weights: Option<&[f64]>,
) -> Result<antecedent_core::recalc::StageIdentity, EstimationError> {
    let mut pieces: Vec<Vec<u8>> = Vec::with_capacity(vars.len() + cond.len() + 2);
    let mut head = format!("{vars:?}:{cond:?}:").into_bytes();
    push_debug_list(&mut head, columns.row_ids.iter().map(|&row| row as u64));
    pieces.push(head);
    for &id in vars.iter().chain(cond) {
        let column = columns.column(id)?;
        let mut piece = format!("{:?}:", column.levels).into_bytes();
        push_debug_list(&mut piece, column.codes.iter().map(|&code| u64::from(code)));
        pieces.push(piece);
    }
    if let Some(weights) = weights {
        pieces.push(weights.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect());
    }
    Ok(antecedent_core::recalc::StageIdentity::of(
        "empirical.cpt.fit.v1",
        &pieces.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    ))
}

/// Append `values` as `{:?}` prints an integer vector: `[1, 20, 3]`.
fn push_debug_list(out: &mut Vec<u8>, values: impl ExactSizeIterator<Item = u64>) {
    out.reserve(2 + values.len() * 4);
    out.push(b'[');
    for (index, mut value) in values.enumerate() {
        if index > 0 {
            out.extend_from_slice(b", ");
        }
        let mut digits = [0u8; 20];
        let mut start = digits.len();
        loop {
            start -= 1;
            digits[start] = b'0' + (value % 10) as u8;
            value /= 10;
            if value == 0 {
                break;
            }
        }
        out.extend_from_slice(&digits[start..]);
    }
    out.push(b']');
}

pub(super) fn cpt_entries_uncached(
    columns: &EncodedColumns,
    n: usize,
    vars: &[VariableId],
    cond: &[VariableId],
    weights: Option<&[f64]>,
) -> Result<Vec<(Assignment, f64)>, EstimationError> {
    antecedent_core::execution_attempt::run_operation(
        antecedent_core::execution_attempt::Operation::FactorConstruction,
        || construct_cpt_entries(columns, n, vars, cond, weights),
    )
}

/// Weighted counts of one factor among complete cases, keyed by the rows' mixed-radix codes.
struct CptCounts<'c> {
    var_cols: Vec<&'c EncodedColumn>,
    cond_cols: Vec<&'c EncodedColumn>,
    var_radices: Vec<u64>,
    cond_radices: Vec<u64>,
    joint_radices: Vec<u64>,
    /// `(vars, cond)` counts at `var_key * cond_cells + cond_key`.
    joint: Vec<f64>,
    /// `cond` counts.
    marg: Vec<f64>,
    total: f64,
}

fn cpt_counts<'c>(
    columns: &'c EncodedColumns,
    n: usize,
    vars: &[VariableId],
    cond: &[VariableId],
    weights: Option<&[f64]>,
) -> Result<CptCounts<'c>, EstimationError> {
    let mut counts = CptCounts::empty(columns, vars, cond)?;
    let too_many = || EstimationError::data_msg("too many joint cells to key a CPT");
    // Count (vars, cond) joint and cond marginal among complete cases. The table is bounded
    // above, so counts are held densely under the rows' mixed-radix key: every cell
    // accumulates its rows in row order.
    let cond_cells = counts.marg.len();
    let var_cells = counts.joint.len() / cond_cells.max(1);
    let cond_keys = columns.keys_over(cond, &counts.cond_cols, cond_cells)?;
    let var_keys = columns.keys_over(vars, &counts.var_cols, var_cells)?;
    for (row, (&cond_key, &var_key)) in cond_keys.iter().zip(var_keys.iter()).enumerate().take(n) {
        let weight = weights.map_or(1.0, |w| w.get(row).copied().unwrap_or(0.0));
        if weight <= 0.0 || cond_key == NO_KEY || var_key == NO_KEY {
            continue;
        }
        let (cond_key, var_key) = (cond_key as usize, var_key as usize);
        *counts.marg.get_mut(cond_key).ok_or_else(too_many)? += weight;
        *counts.joint.get_mut(var_key * cond_cells + cond_key).ok_or_else(too_many)? += weight;
        counts.total += weight;
    }
    Ok(counts)
}

impl<'c> CptCounts<'c> {
    /// The zero table of `P(vars | cond)`, refusing a factor over the million-cell budget
    /// before either Cartesian domain is enumerated.
    fn empty(
        columns: &'c EncodedColumns,
        vars: &[VariableId],
        cond: &[VariableId],
    ) -> Result<Self, EstimationError> {
        let var_cols: Vec<&EncodedColumn> =
            vars.iter().map(|&v| columns.column(v)).collect::<Result<_, _>>()?;
        let cond_cols: Vec<&EncodedColumn> =
            cond.iter().map(|&v| columns.column(v)).collect::<Result<_, _>>()?;
        // Bound the complete table before enumerating either Cartesian domain.
        // The retained-cache budget cannot protect an uncached allocation.
        let cells = var_cols.iter().chain(&cond_cols).try_fold(1usize, |cells, column| {
            cells.checked_mul(column.levels.len()).filter(|&product| product <= FACTOR_CELL_BUDGET)
        });
        if cells.is_none() {
            return Err(EstimationError::refused_detail(
                antecedent_core::reason_code!("invalid_argument"),
                "functional.factor_cell_budget",
                "empirical factor exceeds one million Cartesian cells",
            ));
        }
        let radices = |cols: &[&EncodedColumn]| -> Vec<u64> {
            cols.iter().map(|c| c.levels.len() as u64).collect()
        };
        let (var_radices, cond_radices) = (radices(&var_cols), radices(&cond_cols));
        let joint_radices: Vec<u64> =
            var_radices.iter().chain(cond_radices.iter()).copied().collect();
        // Both products are bounded by the million-cell budget checked above.
        let as_cells = |radix: u64| usize::try_from(radix).unwrap_or(usize::MAX);
        let cond_cells: usize = cond_radices.iter().map(|&radix| as_cells(radix)).product();
        let var_cells: usize = var_radices.iter().map(|&radix| as_cells(radix)).product();
        Ok(Self {
            var_cols,
            cond_cols,
            var_radices,
            cond_radices,
            joint_radices,
            joint: vec![0.0_f64; var_cells * cond_cells],
            marg: vec![0.0_f64; cond_cells],
            total: 0.0,
        })
    }
}

/// Most Cartesian cells one empirical factor may hold.
const FACTOR_CELL_BUDGET: usize = 1_000_000;

/// One draw's weighted counts over every coordinate the functional's factors read.
///
/// Each row's cell over the union of the factors' variables is a mixed-radix code over those
/// variables' level domains (first variable most significant), computed once per sample and
/// shared by every draw ([`EncodedColumns::keys_over`]). A draw then makes one pass over the
/// rows, and every factor's counts are the margins of this joint: the same masses as one row
/// pass per factor, summed cell by cell instead of row by row.
pub(super) struct WeightedJoint {
    ids: Vec<VariableId>,
    /// Stride of each union variable in the cell code.
    strides: Vec<usize>,
    radices: Vec<usize>,
    counts: Vec<f64>,
}

impl WeightedJoint {
    /// The draw's joint, or `None` when it would not pay or not hold the same law: a union
    /// with more cells than rows (beyond a small floor) or past the factor budget, or a row
    /// missing a level on some union variable (each factor then keeps its own complete cases).
    pub(super) fn draw(
        columns: &EncodedColumns,
        n: usize,
        factors: &[FactorKey],
        weights: Option<&[f64]>,
    ) -> Result<Option<Self>, EstimationError> {
        let mut ids: Vec<VariableId> = Vec::new();
        for id in factors.iter().flat_map(|(vars, cond)| vars.iter().chain(cond.iter())) {
            if !ids.contains(id) {
                ids.push(*id);
            }
        }
        let cols: Vec<&EncodedColumn> =
            ids.iter().map(|&v| columns.column(v)).collect::<Result<_, _>>()?;
        let radices: Vec<usize> = cols.iter().map(|c| c.levels.len()).collect();
        let cap = n.clamp(MIN_JOINT_CELL_CAP, FACTOR_CELL_BUDGET);
        let Some(cells) = radices
            .iter()
            .try_fold(1usize, |cells, &radix| cells.checked_mul(radix).filter(|&c| c <= cap))
        else {
            return Ok(None);
        };
        let keys = columns.keys_over(&ids, &cols, cells)?;
        let mut counts = vec![0.0_f64; cells];
        for (row, &key) in keys.iter().enumerate().take(n) {
            let weight = weights.map_or(1.0, |w| w.get(row).copied().unwrap_or(0.0));
            if weight <= 0.0 {
                continue;
            }
            if key == NO_KEY {
                return Ok(None);
            }
            let cell = counts
                .get_mut(key as usize)
                .ok_or_else(|| EstimationError::data_msg("too many joint cells to key a CPT"))?;
            *cell += weight;
        }
        let mut strides = vec![1usize; radices.len()];
        for k in (0..radices.len().saturating_sub(1)).rev() {
            strides[k] = strides[k + 1] * radices[k + 1];
        }
        Ok(Some(Self { ids, strides, radices, counts }))
    }

    /// The counts of `P(vars | cond)` as margins of the joint.
    fn factor_counts<'c>(
        &self,
        columns: &'c EncodedColumns,
        vars: &[VariableId],
        cond: &[VariableId],
    ) -> Result<CptCounts<'c>, EstimationError> {
        let mut counts = CptCounts::empty(columns, vars, cond)?;
        let position = |id: &VariableId| {
            self.ids
                .iter()
                .position(|u| u == id)
                .ok_or_else(|| EstimationError::data_msg("missing column"))
        };
        let var_at: Vec<usize> = vars.iter().map(position).collect::<Result<_, _>>()?;
        let cond_at: Vec<usize> = cond.iter().map(position).collect::<Result<_, _>>()?;
        let cond_cells = counts.marg.len();
        let key_of = |cell: usize, at: &[usize]| {
            at.iter().fold(0usize, |key, &k| {
                key * self.radices[k] + (cell / self.strides[k]) % self.radices[k]
            })
        };
        let too_many = || EstimationError::data_msg("too many joint cells to key a CPT");
        for (cell, &mass) in self.counts.iter().enumerate() {
            if mass <= 0.0 {
                continue;
            }
            let (var_key, cond_key) = (key_of(cell, &var_at), key_of(cell, &cond_at));
            *counts.marg.get_mut(cond_key).ok_or_else(too_many)? += mass;
            *counts.joint.get_mut(var_key * cond_cells + cond_key).ok_or_else(too_many)? += mass;
            counts.total += mass;
        }
        Ok(counts)
    }
}

/// Fewest union cells a [`WeightedJoint`] may hold on a short sample: below this the margins
/// cost no more than one row pass.
const MIN_JOINT_CELL_CAP: usize = 1 << 12;

/// The cells of `P(vars | cond)` in row-major order over the declared (observed-code) domains
/// of `vars` then `cond`, last fastest: [`construct_cpt_entries`]'s probabilities, with an
/// unobserved conditioning cell absent (`NaN`).
fn dense_cpt_cells(
    columns: &EncodedColumns,
    n: usize,
    vars: &[VariableId],
    cond: &[VariableId],
    weights: Option<&[f64]>,
    declared: &HashMap<VariableId, Vec<u32>>,
    joint: Option<&WeightedJoint>,
) -> Result<Arc<[f64]>, EstimationError> {
    let counts = match joint {
        Some(joint) => joint.factor_counts(columns, vars, cond)?,
        None => cpt_counts(columns, n, vars, cond, weights)?,
    };
    let too_many = || EstimationError::data_msg("too many joint cells to key a CPT");
    let domains: Vec<&[u32]> = vars
        .iter()
        .chain(cond)
        .map(|id| {
            declared
                .get(id)
                .map(Vec::as_slice)
                .ok_or_else(|| EstimationError::data_msg("missing column"))
        })
        .collect::<Result<_, _>>()?;
    if domains.iter().any(|domain| domain.is_empty()) {
        return Err(EstimationError::data_msg("empty domain in CPT insert"));
    }
    if cond.is_empty() && counts.total <= 0.0 {
        return Err(EstimationError::data_msg("no complete cases for CPT"));
    }
    let count_at = |table: &[f64], slot: Option<usize>| -> f64 {
        slot.and_then(|slot| table.get(slot)).copied().unwrap_or(0.0)
    };
    // The slot every cell reads depends on the column layout alone: walking the Cartesian
    // product and packing its keys happens once, and each draw only refills the masses.
    let slots = columns.cell_slots(vars, cond, || {
        let size: usize = domains.iter().map(|domain| domain.len()).product();
        let mut slots = CellSlots {
            joint: Vec::with_capacity(size),
            cond: Vec::with_capacity(if cond.is_empty() { 0 } else { size }),
        };
        let mut index = vec![0usize; domains.len()];
        let split = vars.len();
        let slot = |key: u64| usize::try_from(key).ok();
        for _ in 0..size {
            let codes = || index.iter().zip(&domains).map(|(&at, domain)| domain[at]);
            if cond.is_empty() {
                slots
                    .joint
                    .push(slot(pack_codes(&counts.var_radices, codes()).ok_or_else(too_many)?));
            } else {
                slots.cond.push(slot(
                    pack_codes(&counts.cond_radices, codes().skip(split)).ok_or_else(too_many)?,
                ));
                slots
                    .joint
                    .push(slot(pack_codes(&counts.joint_radices, codes()).ok_or_else(too_many)?));
            }
            for k in (0..index.len()).rev() {
                index[k] += 1;
                if index[k] < domains[k].len() {
                    break;
                }
                index[k] = 0;
            }
        }
        Ok(slots)
    })?;
    let mut cells = Vec::with_capacity(slots.joint.len());
    for (cell, &joint_slot) in slots.joint.iter().enumerate() {
        let value = if cond.is_empty() {
            count_at(&counts.joint, joint_slot) / counts.total
        } else {
            let cond_count = count_at(&counts.marg, slots.cond[cell]);
            if cond_count <= 0.0 {
                f64::NAN
            } else {
                let p = count_at(&counts.joint, joint_slot) / cond_count;
                // The keyed construction refuses such a cell at insert.
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(eval_err(antecedent_expr::EvalError::InvalidParameter(
                        "probability must be finite and in [0, 1]",
                    )));
                }
                p
            }
        };
        if cond.is_empty() && (!value.is_finite() || !(0.0..=1.0).contains(&value)) {
            return Err(eval_err(antecedent_expr::EvalError::InvalidParameter(
                "probability must be finite and in [0, 1]",
            )));
        }
        cells.push(value);
    }
    antecedent_expr::execution_counts::note_static_work(
        antecedent_expr::execution_counts::StaticWork::FactorBuild,
    );
    Ok(Arc::from(cells))
}

fn construct_cpt_entries(
    columns: &EncodedColumns,
    n: usize,
    vars: &[VariableId],
    cond: &[VariableId],
    weights: Option<&[f64]>,
) -> Result<Vec<(Assignment, f64)>, EstimationError> {
    let CptCounts {
        var_cols,
        cond_cols,
        var_radices,
        cond_radices,
        joint_radices,
        joint,
        marg,
        total,
    } = cpt_counts(columns, n, vars, cond, weights)?;
    let too_many = || EstimationError::data_msg("too many joint cells to key a CPT");
    let count_at = |counts: &[f64], key: u64| -> f64 {
        usize::try_from(key).ok().and_then(|key| counts.get(key)).copied().unwrap_or(0.0)
    };

    let level_of = |cols: &[&EncodedColumn], k: usize, code: u32| -> Value {
        cols[k].levels[code as usize].clone()
    };

    let mut entries = Vec::new();
    let var_rows = cartesian_codes(&ordered_domains(&var_cols)?);
    if cond.is_empty() {
        if total <= 0.0 {
            return Err(EstimationError::data_msg("no complete cases for CPT"));
        }
        for var_codes in &var_rows {
            let key = pack_codes(&var_radices, var_codes.iter().copied()).ok_or_else(too_many)?;
            let count = count_at(&joint, key);
            let assign = Assignment::from_pairs(
                vars.iter()
                    .copied()
                    .zip(var_codes.iter().enumerate().map(|(k, &c)| level_of(&var_cols, k, c))),
            );
            entries.push((assign, count / total));
        }
    } else {
        let cond_rows = cartesian_codes(&ordered_domains(&cond_cols)?);
        for cond_codes in &cond_rows {
            let cond_key =
                pack_codes(&cond_radices, cond_codes.iter().copied()).ok_or_else(too_many)?;
            let cond_count = count_at(&marg, cond_key);
            // An unobserved conditioning cell is not P=0. Leave it absent so
            // `probability()` returns `MissingTableEntry` — the evaluator's
            // existing "can I evaluate this cell?" contract.
            if cond_count <= 0.0 {
                continue;
            }
            for var_codes in &var_rows {
                let joint_key =
                    pack_codes(&joint_radices, var_codes.iter().chain(cond_codes).copied())
                        .ok_or_else(too_many)?;
                let count = count_at(&joint, joint_key);
                let p = count / cond_count;
                let assign = Assignment::from_pairs(
                    vars.iter()
                        .copied()
                        .zip(var_codes.iter().enumerate().map(|(k, &c)| level_of(&var_cols, k, c)))
                        .chain(cond.iter().copied().zip(
                            cond_codes.iter().enumerate().map(|(k, &c)| level_of(&cond_cols, k, c)),
                        )),
                );
                entries.push((assign, p));
            }
        }
    }
    antecedent_expr::execution_counts::note_static_work(
        antecedent_expr::execution_counts::StaticWork::FactorBuild,
    );
    Ok(entries)
}

/// Register precomputed [`cpt_entries`] under one intervention slot and domain.
fn insert_cpt(
    provider: &mut EmpiricalTableProvider,
    vars: &[VariableId],
    cond: &[VariableId],
    intervention: &[InterventionAssignment],
    domain: DomainRef,
    entries: &[(Assignment, f64)],
) -> Result<(), EstimationError> {
    let spec = FactorSpec {
        variables: vars,
        conditioned_on: cond,
        intervention,
        domain,
        population: "",
        regime: None,
    };
    for (assign, probability) in entries {
        provider.insert_probability(&spec, assign, *probability).map_err(eval_err)?;
    }
    Ok(())
}

#[cfg(test)]
mod joint_tests {
    use super::*;

    /// Nine binary coordinates of a lag-aligned window, every factor conditioned on all the
    /// coordinates before it (the shape the window functional's ID expression reads).
    fn window_columns(n: usize, seed: u64) -> (EncodedColumns, Vec<FactorKey>) {
        let mut rng = CausalRng::from_seed(seed);
        let ids: Vec<VariableId> = (0..9).map(VariableId::from_raw).collect();
        let mut values: HashMap<VariableId, Vec<Option<Value>>> = HashMap::new();
        let mut previous = vec![0i64; n];
        for &id in &ids {
            let column: Vec<i64> = (0..n)
                .map(|row| {
                    // A coordinate that leans on the one before it, so cells are unequal.
                    i64::from(rng.next_f64() < if previous[row] == 1 { 0.75 } else { 0.3 })
                })
                .collect();
            previous.clone_from(&column);
            values.insert(id, column.into_iter().map(|v| Some(Value::Int64(v))).collect());
        }
        let factors = (0..ids.len()).map(|k| (Arc::from([ids[k]]), Arc::from(&ids[..k]))).collect();
        (EncodedColumns::from_values(values), factors)
    }

    fn declared(columns: &EncodedColumns) -> HashMap<VariableId, Vec<u32>> {
        columns.columns.iter().map(|(&id, col)| (id, col.observed_codes())).collect()
    }

    #[test]
    fn one_joint_pass_gives_every_factor_the_per_factor_tables() {
        let n = 6000;
        let (columns, factors) = window_columns(n, 11);
        let declared = declared(&columns);
        let mut rng = CausalRng::from_seed(3);
        let block = antecedent_data::circular_block_length(3, n);
        for weights in [None, Some(bayesian_bootstrap_row_weights(n, Some(block), &mut rng))] {
            let weights = weights.as_deref();
            let joint = WeightedJoint::draw(&columns, n, &factors, weights).unwrap().unwrap();
            assert_eq!(joint.counts.len(), 512);
            for (vars, cond) in &factors {
                let per_factor =
                    dense_cpt_cells(&columns, n, vars, cond, weights, &declared, None).unwrap();
                let from_joint =
                    dense_cpt_cells(&columns, n, vars, cond, weights, &declared, Some(&joint))
                        .unwrap();
                assert_eq!(per_factor.len(), from_joint.len());
                for (a, b) in per_factor.iter().zip(from_joint.iter()) {
                    if weights.is_none() {
                        // Unit weights are integer counts: exact in any summation order.
                        assert_eq!(a.to_bits(), b.to_bits(), "{vars:?} | {cond:?}");
                    } else if a.is_nan() {
                        assert!(b.is_nan(), "{vars:?} | {cond:?}");
                    } else {
                        // Block weights summed cell by cell instead of row by row.
                        assert!(
                            (a - b).abs() <= 1e-11 * a.abs().max(1e-300),
                            "{vars:?} | {cond:?}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    /// Cells read through the slot map frozen by an earlier draw are the bits of cells whose
    /// slots are packed afresh (a clone starts with no slot maps), draw after draw.
    #[test]
    fn frozen_cell_slots_give_the_freshly_packed_cells() {
        let n = 600;
        let (columns, factors) = window_columns(n, 7);
        let declared = declared(&columns);
        let mut rng = CausalRng::from_seed(11);
        for draw in 0..4 {
            let weights = (draw > 0).then(|| bayesian_bootstrap_row_weights(n, None, &mut rng));
            let weights = weights.as_deref();
            let fresh = columns.clone();
            for (vars, cond) in &factors {
                let frozen =
                    dense_cpt_cells(&columns, n, vars, cond, weights, &declared, None).unwrap();
                let packed =
                    dense_cpt_cells(&fresh, n, vars, cond, weights, &declared, None).unwrap();
                let bits = |cells: &[f64]| cells.iter().map(|c| c.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&frozen), bits(&packed), "draw {draw}: {vars:?} | {cond:?}");
            }
        }
        assert_eq!(columns.row_keys.slots.lock().unwrap().len(), factors.len());
    }

    #[test]
    fn a_union_wider_than_the_sample_or_a_missing_level_keeps_the_per_factor_pass() {
        let (columns, factors) = window_columns(64, 5);
        // 512 cells over 64 rows is under the small-sample floor: still one pass.
        assert!(WeightedJoint::draw(&columns, 64, &factors, None).unwrap().is_some());
        let mut values: HashMap<VariableId, Vec<Option<Value>>> = HashMap::new();
        let (a, b) = (VariableId::from_raw(0), VariableId::from_raw(1));
        values.insert(a, vec![Some(Value::Int64(0)), Some(Value::Int64(1)), None]);
        values.insert(b, vec![Some(Value::Int64(1)), Some(Value::Int64(0)), Some(Value::Int64(1))]);
        let columns = EncodedColumns::from_values(values);
        let factors: Vec<FactorKey> =
            vec![(Arc::from([a]), Arc::from([])), (Arc::from([b]), Arc::from([a]))];
        assert!(WeightedJoint::draw(&columns, 3, &factors, None).unwrap().is_none());
    }
}
