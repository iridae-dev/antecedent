//! Resampled laws of a discrete table as cell counts.
//!
//! A discrete empirical functional reads its rows only through the counts of rows in each joint
//! cell, so the resamples of the row law each have an exact law over the counts:
//!
//! - the iid bootstrap of `n` rows puts `Multinomial(n, p̂)` rows in the cells;
//! - the permutation of one column among the rows gives a contingency table with the column's
//!   and the remaining columns' margins fixed, drawn as sequential hypergeometric counts;
//! - a Bernoulli subset keeps `Binomial(c, p)` of the `c` rows of each cell;
//! - a subset of exactly `k` rows drawn without replacement keeps multivariate hypergeometric
//!   counts;
//! - the Bayesian bootstrap's Dirichlet row weights, summed by cell, are one `Gamma(c, 1)` mass
//!   per cell.
//!
//! Each is drawn at a cost in the number of cells, not rows, and evaluated on a weighted table
//! of the cells that hold rows.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::effect::FunctionalEvaluator;
use super::empirical_provider::EncodedColumn;
use super::{
    Arc, CausalRng, DiscreteColumn, EncodedColumns, EstimationError, FactorKey, FactorSignature,
    HashMap, PreparedFunctionalEffect, VariableId, dense_provider_from_columns,
    provider_from_columns,
};
use antecedent_kernels::{
    sample_binomial, sample_gamma, sample_hypergeometric, sample_multinomial,
};

/// The distinct joint cells of a complete discrete table with their row counts.
#[derive(Clone, Debug)]
struct CellTable {
    /// One row per cell.
    cells: EncodedColumns,
    /// Rows of the source table in each cell.
    counts: Vec<u64>,
    /// Source rows.
    n: u64,
    /// The cell of each source row, in source order; built only for a law that answers
    /// [`FunctionalCellLaw::kept_rows`].
    row_cells: Option<Vec<usize>>,
    /// `Some((rests, slots))` when cells are rest-major with `slots` cells of the split
    /// column per distinct tuple of the other columns.
    split: Option<(usize, usize)>,
}

impl CellTable {
    /// Cells of `columns`: the distinct row tuples, or, with `split`, every tuple of the other
    /// columns crossed with every observed level of `split` (so a permuted table has a cell for
    /// each combination it can produce). `None` when a value is missing, `split` is not a
    /// column, or the crossed table would have more cells than the source has rows.
    fn collapse(columns: &EncodedColumns, split: Option<VariableId>) -> Option<Self> {
        Self::collapse_rows(columns, split, true)
    }

    /// [`Self::collapse`], with the cell of every source row kept only when `with_rows`.
    fn collapse_rows(
        columns: &EncodedColumns,
        split: Option<VariableId>,
        with_rows: bool,
    ) -> Option<Self> {
        let n = columns.n();
        if n == 0 {
            return None;
        }
        let ids = columns.sorted_ids();
        let cols: Vec<&EncodedColumn> =
            ids.iter().map(|&id| columns.column(id).ok()).collect::<Option<_>>()?;
        if cols.iter().any(|c| c.codes.len() != n || c.codes.contains(&DiscreteColumn::MISSING)) {
            return None;
        }
        let split_at = match split {
            Some(variable) => Some(ids.iter().position(|&id| id == variable)?),
            None => None,
        };
        let others: Vec<usize> = (0..ids.len()).filter(|&j| Some(j) != split_at).collect();
        let slot_codes: Vec<u32> = split_at.map_or_else(Vec::new, |s| cols[s].observed_codes());
        let slot_of: HashMap<u32, usize> =
            slot_codes.iter().enumerate().map(|(slot, &code)| (code, slot)).collect();
        let slots = if split_at.is_some() { slot_codes.len() } else { 1 };
        // Each distinct tuple of the other columns is keyed by its mixed-radix code (first column
        // most significant) while the product of the level counts fits a u64, and by a reused
        // buffer of codes beyond it; no row allocates a key.
        let radices: Vec<u64> =
            others.iter().map(|&j| cols[j].levels.len().max(1) as u64).collect();
        let packable =
            radices.iter().try_fold(1_u64, |product, &r| product.checked_mul(r)).is_some();
        let mut packed_index: HashMap<u64, usize> = HashMap::new();
        let mut wide_index: HashMap<Vec<u32>, usize> = HashMap::new();
        let mut buffer: Vec<u32> = Vec::with_capacity(others.len());
        let mut rest_rows: Vec<Vec<u32>> = Vec::new();
        let mut counts: Vec<u64> = Vec::new();
        let mut row_cells: Vec<usize> = Vec::with_capacity(if with_rows { n } else { 0 });
        for row in 0..n {
            let mut packed = 0_u64;
            let found = if packable {
                packed = others
                    .iter()
                    .zip(&radices)
                    .fold(0_u64, |key, (&j, &r)| key * r + u64::from(cols[j].codes[row]));
                packed_index.get(&packed).copied()
            } else {
                buffer.clear();
                buffer.extend(others.iter().map(|&j| cols[j].codes[row]));
                wide_index.get(buffer.as_slice()).copied()
            };
            let rest = if let Some(rest) = found {
                rest
            } else {
                let rest = rest_rows.len();
                rest_rows.push(others.iter().map(|&j| cols[j].codes[row]).collect());
                counts.extend(std::iter::repeat_n(0, slots));
                if packable {
                    packed_index.insert(packed, rest);
                } else {
                    wide_index.insert(buffer.clone(), rest);
                }
                rest
            };
            let slot = split_at.map_or(0, |s| slot_of[&cols[s].codes[row]]);
            counts[rest * slots + slot] += 1;
            if with_rows {
                row_cells.push(rest * slots + slot);
            }
        }
        let rests = rest_rows.len();
        if rests.checked_mul(slots).is_none_or(|cells| cells > n) {
            return None;
        }
        let mut codes: Vec<Vec<u32>> = vec![Vec::with_capacity(rests * slots); ids.len()];
        for rest in &rest_rows {
            for slot in 0..slots {
                for (position, &j) in others.iter().enumerate() {
                    codes[j].push(rest[position]);
                }
                if let Some(s) = split_at {
                    codes[s].push(slot_codes[slot]);
                }
            }
        }
        let table = ids
            .iter()
            .zip(codes)
            .zip(&cols)
            .map(|((&id, codes), col)| (id, EncodedColumn::new(codes, Arc::clone(&col.levels))))
            .collect();
        Some(Self {
            cells: EncodedColumns::from_columns(rests * slots, table),
            counts,
            n: n as u64,
            row_cells: with_rows.then_some(row_cells),
            split: split_at.map(|_| (rests, slots)),
        })
    }

    fn same_cells(&self, other: &Self) -> bool {
        let ids = self.cells.sorted_ids();
        self.counts == other.counts
            && self.split == other.split
            && ids == other.cells.sorted_ids()
            && ids.iter().all(|&id| match (self.cells.column(id), other.cells.column(id)) {
                (Ok(a), Ok(b)) => a.codes == b.codes && a.levels == b.levels,
                _ => false,
            })
    }

    /// Keep each row of `counts` independently with probability `keep`.
    fn thin(counts: &[u64], keep: f64, rng: &mut CausalRng) -> Vec<u64> {
        counts.iter().map(|&c| sample_binomial(rng, c, keep)).collect()
    }

    /// Keep `kept` of the rows of `counts` without replacement (see
    /// [`FunctionalCellLaw::subset`]).
    fn subset(counts: &[u64], kept: u64, rng: &mut CausalRng) -> Vec<u64> {
        let mut population: u64 = counts.iter().sum();
        let mut draws = kept.min(population);
        counts
            .iter()
            .map(|&count| {
                let taken = sample_hypergeometric(rng, population, count, draws);
                population -= count;
                draws -= taken;
                taken
            })
            .collect()
    }

    /// Permute the split column among the rows of `counts` uniformly at random.
    fn permute(&self, counts: &[u64], rng: &mut CausalRng) -> Option<Vec<u64>> {
        let (rests, slots) = self.split?;
        let mut pool: Vec<u64> =
            (0..slots).map(|t| (0..rests).map(|r| counts[r * slots + t]).sum()).collect();
        let mut left: u64 = pool.iter().sum();
        let mut out = vec![0_u64; counts.len()];
        for r in 0..rests {
            let row = &counts[r * slots..(r + 1) * slots];
            let mut draws: u64 = row.iter().sum();
            let mut population = left;
            for t in 0..slots {
                let taken = if t + 1 == slots {
                    draws
                } else {
                    sample_hypergeometric(rng, population, pool[t], draws)
                };
                out[r * slots + t] = taken;
                draws -= taken;
                population -= pool[t];
                pool[t] -= taken;
            }
            left -= row.iter().sum::<u64>();
        }
        Some(out)
    }

    /// One Bayesian-bootstrap draw of the source rows as cell masses. The Dirichlet(1, ..., 1)
    /// weights of the rows, summed by cell, are independent `Gamma(c, 1)` masses, one per cell
    /// of `c` rows (Dirichlet aggregation); normalized they are `Dirichlet(counts)`, the law the
    /// row weights put on the cells. An empty cell keeps no mass.
    #[allow(clippy::cast_precision_loss, reason = "cell counts are far below 2^53")]
    fn bayesian_mass(counts: &[u64], rng: &mut CausalRng, out: &mut Vec<f64>) {
        out.clear();
        out.extend(
            counts
                .iter()
                .map(|&count| if count == 0 { 0.0 } else { sample_gamma(count as f64, 1.0, rng) }),
        );
    }

    /// The positive-mass cells as a sample with their masses as weights.
    fn massed(&self, mass: &[f64]) -> (EncodedColumns, Vec<f64>) {
        let present: Vec<usize> =
            mass.iter().enumerate().filter(|(_, m)| **m > 0.0).map(|(i, _)| i).collect();
        let weights = present.iter().map(|&i| mass[i]).collect();
        (self.cells.gather(&present), weights)
    }

    /// The cells holding rows of `counts`, gathered once for a run of draws: their positions and
    /// the sample they make (with the radix keys it caches), whose weights each draw sets.
    fn present(&self, counts: &[u64]) -> PresentCells {
        let cells: Vec<usize> =
            counts.iter().enumerate().filter(|(_, c)| **c > 0).map(|(i, _)| i).collect();
        PresentCells { columns: self.cells.gather(&cells), cells }
    }

    /// The positive-count cells as a sample with their counts as weights.
    fn weighted(&self, counts: &[u64]) -> (EncodedColumns, Vec<f64>) {
        let present: Vec<usize> =
            counts.iter().enumerate().filter(|(_, c)| **c > 0).map(|(i, _)| i).collect();
        let weights = present.iter().map(|&i| counts[i] as f64).collect();
        (self.cells.gather(&present), weights)
    }
}

/// The cells holding rows of a table, gathered once for a run of Bayesian draws: every draw
/// gives each of them a positive mass, so the sample and its cached keys are the draw's, and
/// only the weights change.
#[derive(Debug)]
pub(super) struct PresentCells {
    cells: Vec<usize>,
    columns: EncodedColumns,
}

impl PresentCells {
    /// Whether the cells holding rows in `counts` are exactly these.
    fn holds_exactly(&self, counts: &[u64]) -> bool {
        let mut held = self.cells.iter();
        for (cell, &count) in counts.iter().enumerate() {
            if count > 0 && held.next() != Some(&cell) {
                return false;
            }
        }
        held.next().is_none()
    }
}

/// Row counts of the cells of a [`FunctionalCellLaw`].
///
/// Internal to compiled execution; not a supported entry point.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellCounts(Vec<u64>);

impl CellCounts {
    /// Rows in the table.
    #[must_use]
    pub fn rows(&self) -> u64 {
        self.0.iter().sum()
    }

    /// The count of every cell, in cell order.
    #[must_use]
    pub fn as_slice(&self) -> &[u64] {
        &self.0
    }
}

/// The cell-count law of one or more prepared functionals over the same complete discrete table
/// (the levels of a response curve): the draws of the three resamples, and every functional
/// evaluated on one drawn table.
///
/// Internal to compiled execution; not a supported entry point.
#[doc(hidden)]
#[derive(Debug)]
pub struct FunctionalCellLaw<'a> {
    prepared: Fits<'a>,
    table: CellTable,
    base_weights: Vec<f64>,
    factors: Vec<FactorKey>,
    signatures: Vec<FactorSignature>,
    /// The cells of the source table that hold rows, gathered on first use.
    present: std::sync::OnceLock<PresentCells>,
}

/// The functionals a law evaluates: borrowed from the caller, or their evaluators shared by every
/// law of a family (they read nothing of a functional's rows once the cell table is built).
#[derive(Debug)]
enum Fits<'a> {
    Borrowed(Vec<&'a PreparedFunctionalEffect>),
    Shared(Arc<[FunctionalEvaluator]>),
}

impl Fits<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Borrowed(prepared) => prepared.len(),
            Self::Shared(evaluators) => evaluators.len(),
        }
    }

    fn evaluate_each(
        &self,
        provider: &dyn antecedent_expr::DistributionProvider,
    ) -> Vec<Result<f64, antecedent_expr::EvalError>> {
        match self {
            Self::Borrowed(prepared) => prepared.iter().map(|p| p.evaluate_on(provider)).collect(),
            Self::Shared(evaluators) => {
                evaluators.iter().map(|e| e.evaluate_on(provider)).collect()
            }
        }
    }
}

impl FunctionalCellLaw<'static> {
    /// [`Self::over_union`] owning its functionals, so the law outlives the caller's borrow (a
    /// refuter keeps it across its replicates).
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    #[must_use]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "The owned entry retains its public signature and returns a detached law."
    )]
    pub fn over_union_owned(
        prepared: Vec<PreparedFunctionalEffect>,
        permuted: Option<VariableId>,
    ) -> Option<Self> {
        Self::union_family(&prepared, &[permuted]).pop().flatten()
    }

    /// The laws of `prepared` over the union of the columns they read, one per entry of
    /// `permuted` (as in [`Self::over_union`]), all sharing the one evaluator set of the
    /// functionals and holding none of their rows. They answer no [`Self::kept_rows`]. An entry
    /// is `None` where its table cannot be built.
    #[must_use]
    pub fn union_family(
        prepared: &[PreparedFunctionalEffect],
        permuted: &[Option<VariableId>],
    ) -> Vec<Option<Self>> {
        let parts: Vec<&EncodedColumns> = prepared.iter().map(|p| &p.bootstrap_columns).collect();
        let Some(union) = EncodedColumns::union(&parts) else {
            return permuted.iter().map(|_| None).collect();
        };
        let evaluators: Arc<[FunctionalEvaluator]> =
            prepared.iter().map(PreparedFunctionalEffect::evaluator).collect();
        let refs: Vec<&PreparedFunctionalEffect> = prepared.iter().collect();
        let (factors, signatures) = union_of_factors(&refs);
        permuted
            .iter()
            .map(|&split| {
                let table = CellTable::collapse_rows(&union, split, false)?;
                Some(Self::over_table(
                    Fits::Shared(Arc::clone(&evaluators)),
                    table,
                    factors.clone(),
                    signatures.clone(),
                ))
            })
            .collect()
    }
}

/// The factors and signatures of `prepared`, each once.
fn union_of_factors(
    prepared: &[&PreparedFunctionalEffect],
) -> (Vec<FactorKey>, Vec<FactorSignature>) {
    let mut factors: Vec<FactorKey> = Vec::new();
    let mut signatures: Vec<FactorSignature> = Vec::new();
    for p in prepared {
        for factor in &p.bootstrap_factors {
            if !factors.contains(factor) {
                factors.push(factor.clone());
            }
        }
        for signature in &p.bootstrap_signatures {
            if !signatures.contains(signature) {
                signatures.push(signature.clone());
            }
        }
    }
    (factors, signatures)
}

impl<'a> FunctionalCellLaw<'a> {
    /// The cell law of `prepared`, or `None` unless every functional reads the same complete
    /// table. `permuted` names the column a [`Self::permute`] draw shuffles; it is crossed with
    /// the other columns' tuples, and without it the cells are the distinct rows.
    #[must_use]
    pub fn new(
        prepared: &[&'a PreparedFunctionalEffect],
        permuted: Option<VariableId>,
    ) -> Option<Self> {
        let first = prepared.first()?;
        let table = CellTable::collapse(&first.bootstrap_columns, permuted)?;
        for other in &prepared[1..] {
            if !table.same_cells(&CellTable::collapse(&other.bootstrap_columns, permuted)?) {
                return None;
            }
        }
        Some(Self::over_borrowed(prepared, table))
    }

    /// The cell law of `prepared` over the union of the columns they read: functionals that read
    /// different columns of the same rows (the completions of a graph class) are drawn on one
    /// table, each evaluated on its margin. `None` unless they read the same complete rows and
    /// agree on every column they share; `permuted` is as in [`Self::new`].
    #[must_use]
    pub fn over_union(
        prepared: &[&'a PreparedFunctionalEffect],
        permuted: Option<VariableId>,
    ) -> Option<Self> {
        let parts: Vec<&EncodedColumns> = prepared.iter().map(|p| &p.bootstrap_columns).collect();
        let table = CellTable::collapse(&EncodedColumns::union(&parts)?, permuted)?;
        Some(Self::over_borrowed(prepared, table))
    }

    fn over_borrowed(prepared: &[&'a PreparedFunctionalEffect], table: CellTable) -> Self {
        let (factors, signatures) = union_of_factors(prepared);
        Self::over_table(Fits::Borrowed(prepared.to_vec()), table, factors, signatures)
    }

    #[allow(clippy::cast_precision_loss, reason = "cell counts are far below 2^53")]
    fn over_table(
        prepared: Fits<'a>,
        table: CellTable,
        factors: Vec<FactorKey>,
        signatures: Vec<FactorSignature>,
    ) -> Self {
        let base_weights = table.counts.iter().map(|&c| c as f64).collect();
        Self {
            prepared,
            table,
            base_weights,
            factors,
            signatures,
            present: std::sync::OnceLock::new(),
        }
    }

    /// Functionals evaluated on each drawn table.
    #[must_use]
    pub fn levels(&self) -> usize {
        self.prepared.len()
    }

    /// Cells the draws are over.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.table.counts.len()
    }

    /// The counts of the source table itself.
    #[must_use]
    pub fn base(&self) -> CellCounts {
        CellCounts(self.table.counts.clone())
    }

    /// One iid bootstrap resample of the source rows into `out`.
    pub(super) fn draw_bootstrap(&self, rng: &mut CausalRng, out: &mut Vec<u64>) {
        sample_multinomial(rng, self.table.n, &self.base_weights, out);
    }

    /// One iid bootstrap resample of the source rows: `Multinomial(n, p̂)` over the cells.
    #[must_use]
    pub fn bootstrap(&self, rng: &mut CausalRng) -> CellCounts {
        let mut out = Vec::new();
        self.draw_bootstrap(rng, &mut out);
        CellCounts(out)
    }

    /// Keep each row of `counts` independently with probability `keep`: `Binomial(c, keep)`
    /// per cell.
    #[must_use]
    pub fn thin(&self, counts: &CellCounts, keep: f64, rng: &mut CausalRng) -> CellCounts {
        CellCounts(CellTable::thin(&counts.0, keep, rng))
    }

    /// The counts of the source rows `kept` selects, one flag per source row in source order:
    /// each kept row adds one to its cell. A row subset the caller drew row by row (a Bernoulli
    /// mask from its own stream) is the table of these counts. `None` unless `kept` has exactly
    /// one flag per source row.
    #[must_use]
    pub fn kept_rows(&self, kept: impl IntoIterator<Item = bool>) -> Option<CellCounts> {
        let mut counts = vec![0_u64; self.table.counts.len()];
        let mut cells = self.table.row_cells.as_ref()?.iter();
        for keep in kept {
            let &cell = cells.next()?;
            if keep {
                counts[cell] += 1;
            }
        }
        cells.next().is_none().then_some(CellCounts(counts))
    }

    /// Permute the split column among the rows of `counts` uniformly at random: every
    /// remaining-columns tuple keeps its row count, the split column keeps its margin, and the
    /// table between them is multivariate hypergeometric. `None` without a split column.
    #[must_use]
    pub fn permute(&self, counts: &CellCounts, rng: &mut CausalRng) -> Option<CellCounts> {
        self.table.permute(&counts.0, rng).map(CellCounts)
    }

    /// Every functional evaluated on the table of `counts`; `None` where one yields no finite
    /// value on it (an unobserved cell it needs, for instance).
    ///
    /// # Errors
    ///
    /// A factor the table cannot build.
    pub fn evaluate(&self, counts: &CellCounts) -> Result<Vec<Option<f64>>, EstimationError> {
        self.evaluate_counts(&counts.0)
    }

    /// Every functional evaluated on the table of `counts`, each with its own evaluation
    /// outcome (the error a row refit on that table reports, where one fails).
    ///
    /// # Errors
    ///
    /// A factor the table cannot build.
    #[allow(clippy::cast_precision_loss, reason = "cell counts are far below 2^53")]
    pub fn evaluate_each(
        &self,
        counts: &CellCounts,
    ) -> Result<Vec<Result<f64, antecedent_expr::EvalError>>, EstimationError> {
        let mass: Vec<f64> = counts.0.iter().map(|&count| count as f64).collect();
        self.evaluate_mass(&mass)
    }

    /// One Bayesian-bootstrap draw of the source rows as the masses of the cells into `out`:
    /// see [`CellTable::bayesian_mass`].
    pub(super) fn draw_bayesian(&self, rng: &mut CausalRng, out: &mut Vec<f64>) {
        CellTable::bayesian_mass(&self.table.counts, rng, out);
    }

    /// Keep `kept` of the rows of `counts`, drawn without replacement: every subset of that size
    /// is equally likely, so the kept counts are multivariate hypergeometric, drawn cell by cell
    /// as hypergeometric counts of the rows not yet passed.
    #[must_use]
    pub fn subset(&self, counts: &CellCounts, kept: u64, rng: &mut CausalRng) -> CellCounts {
        CellCounts(CellTable::subset(&counts.0, kept, rng))
    }

    /// The posterior mean of every functional under the Bayesian bootstrap of the rows of
    /// `counts`: `n_draws` draws of one `Gamma(c, 1)` mass per cell of `c` rows (the row
    /// Dirichlet weights summed by cell), each functional evaluated on every draw.
    ///
    /// # Errors
    ///
    /// No rows, an invalid draw count, a factor the table cannot build, or a draw on which a
    /// functional fails or is non-finite (as the row posterior refuses it).
    pub fn bayesian_means(
        &self,
        counts: &CellCounts,
        n_draws: usize,
        rng: &mut CausalRng,
    ) -> Result<Vec<f64>, EstimationError> {
        if counts.rows() == 0 {
            return Err(EstimationError::data_msg(
                "functional Bayesian requires complete discrete rows",
            ));
        }
        let draws = crate::require_bayesian_n_draws(n_draws)?;
        let mut sums = vec![0.0; self.prepared.len()];
        let mut mass = Vec::new();
        // The cells holding rows are the same on every draw; their sample is gathered once.
        let present = self.table.present(&counts.0);
        for _ in 0..draws {
            CellTable::bayesian_mass(&counts.0, rng, &mut mass);
            for (sum, value) in sums.iter_mut().zip(self.evaluate_mass_present(&present, &mass)?) {
                let value = value.map_err(super::eval_err)?;
                if !value.is_finite() {
                    return Err(EstimationError::stats_msg(
                        "functional Bayesian draw was non-finite",
                    ));
                }
                *sum += value;
            }
        }
        #[allow(clippy::cast_precision_loss, reason = "draw counts are far below 2^53")]
        let scale = draws as f64;
        Ok(sums.into_iter().map(|sum| sum / scale).collect())
    }

    /// The cells of the source table that hold rows, for [`Self::evaluate_mass_present`].
    pub(super) fn present_base(&self) -> &PresentCells {
        self.present.get_or_init(|| self.table.present(&self.table.counts))
    }

    /// [`Self::evaluate_mass`] for a draw whose `mass` is positive on every cell of `present`
    /// and zero elsewhere, on the sample gathered once for all the draws. A draw with a mass
    /// that underflowed to zero is rebuilt over the cells that kept one.
    ///
    /// # Errors
    ///
    /// A factor the table cannot build.
    pub(super) fn evaluate_mass_present(
        &self,
        present: &PresentCells,
        mass: &[f64],
    ) -> Result<Vec<Result<f64, antecedent_expr::EvalError>>, EstimationError> {
        let weights: Vec<f64> = present.cells.iter().map(|&i| mass[i]).collect();
        if weights.iter().any(|w| w.is_nan() || *w <= 0.0) {
            return self.evaluate_mass(mass);
        }
        self.evaluate_gathered(&present.columns, &weights)
    }

    /// Every functional evaluated on the table whose cells carry `mass`, each with its own
    /// evaluation outcome.
    ///
    /// # Errors
    ///
    /// A factor the table cannot build.
    pub(super) fn evaluate_mass(
        &self,
        mass: &[f64],
    ) -> Result<Vec<Result<f64, antecedent_expr::EvalError>>, EstimationError> {
        let (columns, weights) = self.table.massed(mass);
        self.evaluate_gathered(&columns, &weights)
    }

    fn evaluate_gathered(
        &self,
        columns: &EncodedColumns,
        weights: &[f64],
    ) -> Result<Vec<Result<f64, antecedent_expr::EvalError>>, EstimationError> {
        let rows = columns.n();
        let values = |provider: &dyn antecedent_expr::DistributionProvider| {
            self.prepared.evaluate_each(provider)
        };
        match dense_provider_from_columns(
            columns,
            rows,
            &self.factors,
            &self.signatures,
            Some(weights),
        )? {
            Some(provider) => Ok(values(&provider)),
            None => Ok(values(&provider_from_columns(
                columns,
                rows,
                &self.factors,
                &self.signatures,
                Some(weights),
            )?)),
        }
    }

    pub(super) fn evaluate_counts(
        &self,
        counts: &[u64],
    ) -> Result<Vec<Option<f64>>, EstimationError> {
        // A replicate holding rows in exactly the cells the source table holds (most of them,
        // for cells of a few rows or more) reads the sample gathered once for the source: the
        // domains a level of the table declares depend on which cells hold rows, so a replicate
        // that empties a cell gathers its own.
        let base = self.present_base();
        if base.holds_exactly(counts) {
            let weights: Vec<f64> = base.cells.iter().map(|&cell| counts[cell] as f64).collect();
            return Ok(self
                .evaluate_gathered(&base.columns, &weights)?
                .into_iter()
                .map(|value| value.ok().filter(|v| v.is_finite()))
                .collect());
        }
        let (columns, weights) = self.table.weighted(counts);
        let rows = columns.n();
        if rows == 0 {
            return Ok(vec![None; self.prepared.len()]);
        }
        let values = |provider: &dyn antecedent_expr::DistributionProvider| {
            self.prepared
                .evaluate_each(provider)
                .into_iter()
                .map(|value| value.ok().filter(|v| v.is_finite()))
                .collect()
        };
        match dense_provider_from_columns(
            &columns,
            rows,
            &self.factors,
            &self.signatures,
            Some(&weights),
        )? {
            Some(provider) => Ok(values(&provider)),
            None => Ok(values(&provider_from_columns(
                &columns,
                rows,
                &self.factors,
                &self.signatures,
                Some(&weights),
            )?)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Value;
    use super::*;
    use antecedent_core::CausalRng;

    fn ids() -> [VariableId; 3] {
        [VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2)]
    }

    /// A 90-row table over a binary treatment, a three-level covariate and a binary outcome,
    /// with unequal and dependent cell counts.
    fn table_rows() -> Vec<[u32; 3]> {
        let mut rows = Vec::new();
        let mut state = 7_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        for _ in 0..90 {
            let x = match next() % 10 {
                0..=4 => 0,
                5..=7 => 1,
                _ => 2,
            };
            let t = u32::from(next() % 10 < 3 + 2 * x);
            let y = u32::from(next() % 10 < 2 + 3 * t + x);
            rows.push([t, x, y]);
        }
        rows
    }

    fn columns(rows: &[[u32; 3]]) -> EncodedColumns {
        let [t, x, y] = ids();
        let column = |j: usize| -> Vec<Option<Value>> {
            rows.iter().map(|r| Some(Value::Float64(f64::from(r[j])))).collect()
        };
        EncodedColumns::from_values(HashMap::from([(t, column(0)), (x, column(1)), (y, column(2))]))
    }

    /// Counts of each (t, x, y) value tuple.
    fn by_value(rows: &[[u32; 3]]) -> HashMap<[u32; 3], u64> {
        let mut counts = HashMap::new();
        for row in rows {
            *counts.entry(*row).or_insert(0) += 1;
        }
        counts
    }

    fn table_by_value(table: &CellTable, counts: &[u64]) -> HashMap<[u32; 3], u64> {
        let [t, x, y] = ids();
        let value = |id: VariableId, cell: usize| -> u32 {
            let column = table.cells.column(id).unwrap();
            match &column.levels[column.codes[cell] as usize] {
                Value::Float64(v) => *v as u32,
                other => panic!("unexpected level {other:?}"),
            }
        };
        let mut out = HashMap::new();
        for (cell, &count) in counts.iter().enumerate() {
            if count > 0 {
                out.insert([value(t, cell), value(x, cell), value(y, cell)], count);
            }
        }
        out
    }

    /// Pearson homogeneity statistic of two samples of a count over bins of expected count >= 5,
    /// and its degrees of freedom.
    fn homogeneity(a: &[u64], b: &[u64]) -> (f64, usize) {
        let top = a.iter().chain(b).copied().max().unwrap() as usize;
        let hist = |sample: &[u64]| {
            let mut h = vec![0.0_f64; top + 1];
            for &v in sample {
                h[v as usize] += 1.0;
            }
            h
        };
        let (ha, hb) = (hist(a), hist(b));
        let (na, nb) = (a.len() as f64, b.len() as f64);
        let (mut stat, mut bins) = (0.0, 0_usize);
        let (mut pa, mut pb) = (0.0, 0.0);
        for v in 0..=top {
            pa += ha[v];
            pb += hb[v];
            if pa + pb >= 20.0 {
                let total = pa + pb;
                let (ea, eb) = (total * na / (na + nb), total * nb / (na + nb));
                stat += (pa - ea).powi(2) / ea + (pb - eb).powi(2) / eb;
                bins += 1;
                (pa, pb) = (0.0, 0.0);
            }
        }
        (stat, bins.max(2) - 1)
    }

    fn assert_same_law(a: &[u64], b: &[u64], what: &str) {
        let (stat, dof) = homogeneity(a, b);
        let d = dof as f64;
        let bound = d * (1.0 - 2.0 / (9.0 * d) + 3.72 * (2.0 / (9.0 * d)).sqrt()).powi(3);
        assert!(stat < bound, "{what}: chi-square {stat} over {dof} dof exceeds {bound}");
    }

    fn row_draw_counts(rows: &[[u32; 3]], rng: &mut CausalRng) -> HashMap<[u32; 3], u64> {
        let n = rows.len();
        let drawn: Vec<[u32; 3]> =
            (0..n).map(|_| rows[antecedent_kernels::unbiased_index(rng, n)]).collect();
        by_value(&drawn)
    }

    #[test]
    fn collapse_counts_every_distinct_row() {
        let rows = table_rows();
        let columns = columns(&rows);
        let plain = CellTable::collapse(&columns, None).unwrap();
        assert_eq!(table_by_value(&plain, &plain.counts), by_value(&rows));
        assert_eq!(plain.counts.iter().sum::<u64>(), 90);
        let crossed = CellTable::collapse(&columns, Some(ids()[0])).unwrap();
        assert_eq!(table_by_value(&crossed, &crossed.counts), by_value(&rows));
        assert_eq!(crossed.counts.len() % 2, 0, "every rest tuple crossed with both treatments");
    }

    #[test]
    fn every_source_row_is_recorded_in_the_cell_of_its_values() {
        let rows = table_rows();
        let columns = columns(&rows);
        for split in [None, Some(ids()[0])] {
            let table = CellTable::collapse(&columns, split).unwrap();
            assert_eq!(table.row_cells.as_ref().unwrap().len(), rows.len());
            // Counting any subset of rows through their cells gives that subset's table.
            let kept: Vec<[u32; 3]> = rows.iter().step_by(3).copied().collect();
            let mut counts = vec![0_u64; table.counts.len()];
            for &cell in table.row_cells.as_ref().unwrap().iter().step_by(3) {
                counts[cell] += 1;
            }
            assert_eq!(table_by_value(&table, &counts), by_value(&kept), "{split:?}");
        }
    }

    #[test]
    fn a_table_with_a_missing_value_has_no_cells() {
        let [t, x, y] = ids();
        let one = |v: Option<f64>| vec![Some(Value::Float64(0.0)), v.map(Value::Float64)];
        let columns = EncodedColumns::from_values(HashMap::from([
            (t, one(Some(1.0))),
            (x, one(None)),
            (y, one(Some(0.0))),
        ]));
        assert!(CellTable::collapse(&columns, None).is_none());
    }

    #[test]
    fn bootstrap_cell_counts_follow_the_law_of_row_draws() {
        let rows = table_rows();
        let table = CellTable::collapse(&columns(&rows), None).unwrap();
        let (mut cell_rng, mut row_rng) = (CausalRng::from_seed(21), CausalRng::from_seed(22));
        let reps = 20_000;
        let mut by_cell: Vec<HashMap<[u32; 3], u64>> = Vec::new();
        let mut out = Vec::new();
        for _ in 0..reps {
            sample_multinomial(
                &mut cell_rng,
                table.n,
                &table.counts.iter().map(|&c| c as f64).collect::<Vec<_>>(),
                &mut out,
            );
            assert_eq!(out.iter().sum::<u64>(), 90);
            by_cell.push(table_by_value(&table, &out));
        }
        let by_row: Vec<_> = (0..reps).map(|_| row_draw_counts(&rows, &mut row_rng)).collect();
        for (key, _) in by_value(&rows) {
            let pick = |draws: &[HashMap<[u32; 3], u64>]| -> Vec<u64> {
                draws.iter().map(|d| d.get(&key).copied().unwrap_or(0)).collect()
            };
            assert_same_law(&pick(&by_cell), &pick(&by_row), &format!("cell {key:?}"));
        }
        // A pair of cells jointly: their sum.
        let keys: Vec<_> = by_value(&rows).into_keys().take(2).collect();
        let pair = |draws: &[HashMap<[u32; 3], u64>]| -> Vec<u64> {
            draws
                .iter()
                .map(|d| keys.iter().map(|k| d.get(k).copied().unwrap_or(0)).sum())
                .collect()
        };
        assert_same_law(&pair(&by_cell), &pair(&by_row), "two cells together");
    }

    /// Two-sample Kolmogorov-Smirnov distance.
    fn ks(mut a: Vec<f64>, mut b: Vec<f64>) -> f64 {
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        let (mut i, mut j, mut distance) = (0, 0, 0.0_f64);
        while i < a.len() && j < b.len() {
            let x = a[i].min(b[j]);
            while i < a.len() && a[i] <= x {
                i += 1;
            }
            while j < b.len() && b[j] <= x {
                j += 1;
            }
            distance = distance.max((i as f64 / a.len() as f64 - j as f64 / b.len() as f64).abs());
        }
        distance
    }

    /// One gamma per cell and the Dirichlet(1, ..., 1) row weights summed by cell are one law,
    /// Dirichlet(counts) on the cells: both match every cell's exact Dirichlet mean and
    /// variance, and they agree in distribution on every cell's share and on a nonlinear
    /// functional of the shares.
    #[test]
    #[allow(clippy::cast_precision_loss, reason = "counts and draw counts far below 2^53")]
    fn cell_gamma_masses_are_the_summed_row_weights_in_distribution() {
        const DRAWS: usize = 20_000;
        let rows = table_rows();
        let table = CellTable::collapse(&columns(&rows), None).unwrap();
        assert!(table.counts.len() >= 4, "{} cells", table.counts.len());
        let (mut cell_rng, mut row_rng) =
            (CausalRng::from_seed(5_003), CausalRng::from_seed(70_001));
        let share = |mass: &[f64]| {
            let total: f64 = mass.iter().sum();
            mass.iter().map(|m| m / total).collect::<Vec<f64>>()
        };
        let mut mass = Vec::new();
        let by_cells: Vec<Vec<f64>> = (0..DRAWS)
            .map(|_| {
                CellTable::bayesian_mass(&table.counts, &mut cell_rng, &mut mass);
                share(&mass)
            })
            .collect();
        let by_rows: Vec<Vec<f64>> = (0..DRAWS)
            .map(|_| {
                let weights =
                    antecedent_kernels::bayesian_bootstrap_weights(&mut row_rng, rows.len(), false);
                let mut summed = vec![0.0; table.counts.len()];
                for (&cell, weight) in table.row_cells.as_ref().unwrap().iter().zip(weights) {
                    summed[cell] += weight;
                }
                share(&summed)
            })
            .collect();
        let n = rows.len() as f64;
        // KS critical distance of two samples of DRAWS at level 0.001.
        let critical = 1.95 * (2.0 / DRAWS as f64).sqrt();
        let column =
            |sample: &[Vec<f64>], cell: usize| sample.iter().map(|d| d[cell]).collect::<Vec<f64>>();
        for (cell, &count) in table.counts.iter().enumerate() {
            let k = count as f64;
            let (mean, variance) = (k / n, k * (n - k) / (n * n * (n + 1.0)));
            for (what, sample) in [("cells", &by_cells), ("rows", &by_rows)] {
                let values = column(sample, cell);
                let observed = values.iter().sum::<f64>() / DRAWS as f64;
                let spread = values.iter().map(|m| (m - observed).powi(2)).sum::<f64>()
                    / (DRAWS as f64 - 1.0);
                assert!(
                    (observed - mean).abs() < 6.0 * (variance / DRAWS as f64).sqrt(),
                    "{what} cell {cell}: mean {observed} against {mean}"
                );
                assert!(
                    (spread / variance - 1.0).abs() < 0.08,
                    "{what} cell {cell}: variance {spread} against {variance}"
                );
            }
            let distance = ks(column(&by_cells, cell), column(&by_rows, cell));
            assert!(distance < critical, "cell {cell}: KS {distance} >= {critical}");
        }
        let functional = |d: &Vec<f64>| d[0] * d[1] / (d[0] + d[2]) - d[3];
        let distance =
            ks(by_cells.iter().map(functional).collect(), by_rows.iter().map(functional).collect());
        assert!(distance < critical, "functional: KS {distance} >= {critical}");
    }

    #[test]
    fn thinned_cell_counts_follow_the_law_of_bernoulli_row_subsets() {
        let rows = table_rows();
        let table = CellTable::collapse(&columns(&rows), None).unwrap();
        let (mut cell_rng, mut row_rng) =
            (CausalRng::from_seed(3_101), CausalRng::from_seed(97_003));
        let reps = 20_000;
        let by_cell: Vec<_> = (0..reps)
            .map(|_| table_by_value(&table, &CellTable::thin(&table.counts, 0.8, &mut cell_rng)))
            .collect();
        let by_row: Vec<_> = (0..reps)
            .map(|_| {
                let kept: Vec<[u32; 3]> =
                    rows.iter().copied().filter(|_| row_rng.next_f64() < 0.8).collect();
                by_value(&kept)
            })
            .collect();
        for (key, _) in by_value(&rows) {
            let pick = |draws: &[HashMap<[u32; 3], u64>]| -> Vec<u64> {
                draws.iter().map(|d| d.get(&key).copied().unwrap_or(0)).collect()
            };
            assert_same_law(&pick(&by_cell), &pick(&by_row), &format!("cell {key:?}"));
        }
        let total = |draws: &[HashMap<[u32; 3], u64>]| -> Vec<u64> {
            draws.iter().map(|d| d.values().sum()).collect()
        };
        assert_same_law(&total(&by_cell), &total(&by_row), "kept rows");
    }

    #[test]
    fn exact_size_cell_subsets_follow_the_law_of_row_subsets_without_replacement() {
        let rows = table_rows();
        let table = CellTable::collapse(&columns(&rows), None).unwrap();
        let (mut cell_rng, mut row_rng) = (CausalRng::from_seed(5_303), CausalRng::from_seed(77));
        let (reps, kept) = (20_000, 72_u64);
        let by_cell: Vec<_> = (0..reps)
            .map(|_| {
                let counts = CellTable::subset(&table.counts, kept, &mut cell_rng);
                assert_eq!(counts.iter().sum::<u64>(), kept);
                assert!(counts.iter().zip(&table.counts).all(|(k, c)| k <= c));
                table_by_value(&table, &counts)
            })
            .collect();
        let by_row: Vec<_> = (0..reps)
            .map(|_| {
                let mut order: Vec<usize> = (0..rows.len()).collect();
                antecedent_kernels::shuffle(&mut row_rng, &mut order);
                let picked: Vec<[u32; 3]> =
                    order[..usize::try_from(kept).unwrap()].iter().map(|&i| rows[i]).collect();
                by_value(&picked)
            })
            .collect();
        for (key, _) in by_value(&rows) {
            let pick = |draws: &[HashMap<[u32; 3], u64>]| -> Vec<u64> {
                draws.iter().map(|d| d.get(&key).copied().unwrap_or(0)).collect()
            };
            assert_same_law(&pick(&by_cell), &pick(&by_row), &format!("cell {key:?}"));
        }
    }

    #[test]
    fn the_union_of_column_subsets_has_the_cells_of_the_whole_table() {
        let rows = table_rows();
        let whole = columns(&rows);
        let [t, x, y] = ids();
        let part = |keep: &[VariableId]| {
            let table = keep
                .iter()
                .map(|&id| {
                    let column = whole.column(id).unwrap();
                    (id, EncodedColumn::new(column.codes.clone(), Arc::clone(&column.levels)))
                })
                .collect();
            EncodedColumns::from_columns(whole.n(), table)
        };
        let (left, right) = (part(&[t, x]), part(&[x, y]));
        let union = EncodedColumns::union(&[&left, &right]).unwrap();
        for split in [None, Some(t), Some(y)] {
            let a = CellTable::collapse(&union, split).unwrap();
            let b = CellTable::collapse(&whole, split).unwrap();
            assert!(a.same_cells(&b), "split {split:?}");
            assert_eq!(a.row_cells, b.row_cells);
        }
        // Parts that disagree on a shared column, or hold other rows, have no union.
        let column = whole.column(x).unwrap();
        let mut codes = column.codes.clone();
        let other = (1..codes.len()).find(|&j| codes[j] != codes[0]).unwrap();
        codes.swap(0, other);
        let moved = EncodedColumns::from_columns(
            whole.n(),
            std::iter::once((x, EncodedColumn::new(codes, Arc::clone(&column.levels)))).collect(),
        );
        assert!(EncodedColumns::union(&[&left, &moved]).is_none());
        assert!(EncodedColumns::union(&[&left, &left.gather(&[0, 1, 2])]).is_none());
    }

    #[test]
    fn permuted_cell_counts_follow_the_law_of_row_permutations() {
        let rows = table_rows();
        let table = CellTable::collapse(&columns(&rows), Some(ids()[0])).unwrap();
        let (mut cell_rng, mut row_rng) = (CausalRng::from_seed(41), CausalRng::from_seed(42));
        let reps = 20_000;
        let by_cell: Vec<_> = (0..reps)
            .map(|_| {
                let counts = table.permute(&table.counts, &mut cell_rng).unwrap();
                assert_eq!(counts.iter().sum::<u64>(), 90);
                table_by_value(&table, &counts)
            })
            .collect();
        let by_row: Vec<_> = (0..reps)
            .map(|_| {
                let mut treatment: Vec<u32> = rows.iter().map(|r| r[0]).collect();
                antecedent_kernels::shuffle(&mut row_rng, &mut treatment);
                let placed: Vec<[u32; 3]> =
                    rows.iter().zip(&treatment).map(|(r, &t)| [t, r[1], r[2]]).collect();
                by_value(&placed)
            })
            .collect();
        // Every (t, x, y) tuple the permutation can produce, including those absent from the data.
        let mut keys: Vec<[u32; 3]> = Vec::new();
        for t in 0..2 {
            for x in 0..3 {
                for y in 0..2 {
                    keys.push([t, x, y]);
                }
            }
        }
        for key in keys {
            let pick = |draws: &[HashMap<[u32; 3], u64>]| -> Vec<u64> {
                draws.iter().map(|d| d.get(&key).copied().unwrap_or(0)).collect()
            };
            if pick(&by_row).iter().all(|&c| c == 0) && pick(&by_cell).iter().all(|&c| c == 0) {
                continue;
            }
            assert_same_law(&pick(&by_cell), &pick(&by_row), &format!("cell {key:?}"));
        }
    }

    #[test]
    fn a_table_without_a_split_column_cannot_be_permuted() {
        let table = CellTable::collapse(&columns(&table_rows()), None).unwrap();
        assert!(table.permute(&table.counts, &mut CausalRng::from_seed(1)).is_none());
    }
}
