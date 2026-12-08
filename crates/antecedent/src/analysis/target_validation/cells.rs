//! Cell-count refits of a discrete functional target.
//!
//! A refuter that permutes a column, subsets or bootstraps the rows of a table refits the whole
//! program on the perturbed rows. When the target the program publishes is a combination of
//! finite-discrete plug-in functionals of exchangeable rows, the program reads the perturbed
//! rows only through the counts of rows in each joint cell, and each perturbation has an exact
//! law over those counts ([`FunctionalCellLaw`]): a column permutation is a multivariate
//! hypergeometric table with both margins fixed, a subset of `k` rows drawn without replacement
//! is multivariate hypergeometric, and an iid bootstrap is multinomial. Such a refit draws the
//! perturbed counts and evaluates the same functionals on them, at a cost in cells rather than
//! rows, and its value has the law of the row refit's value.
//!
//! Whether a target is such a combination is read from the program itself, not from a list of
//! routes: the program is executed once on the unperturbed table while the functional fits it
//! runs are recorded (`capture`), and the refit is kept only when
//!
//! * every recorded fit resamples exchangeable rows (no blocked or windowed resampling);
//! * the value the program published is exactly the combination of the recorded fits' values
//!   (one fit, or a class route's own combination of its completions), so nothing else the
//!   program reads from the rows enters it;
//! * the table is complete and discrete, unmasked and unweighted, and its cells hold every row;
//! * the cell evaluation reproduces every recorded fit's plug-in on the unperturbed table.
//!
//! Anything else keeps the whole-program row refit.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use antecedent_core::{CausalRng, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::{
    CellCounts, EstimationError, FunctionalCellLaw, FunctionalDistributionWorkspace,
    FunctionalEffect, PreparedFunctionalEffect,
};

use super::{
    PreparedRefit, PreparedTargetData, TargetPerturbation, TargetRefitError, failed,
    result_target_values,
};
use crate::error::CausalError;

/// The seed of the functional Bayesian bootstrap's stream (as the row posterior draws it).
const BAYESIAN_STREAM: u64 = 0xF02E;

/// Relative agreement required between the cell evaluation and a fit's own plug-in on the
/// unperturbed table: the two sum the same counts in another order.
const PLUG_IN_AGREEMENT: f64 = 1e-9;

/// One functional fit a program ran while a capture was open.
struct CapturedFit {
    prepared: PreparedFunctionalEffect,
    /// The value the fit returned to its route (a plug-in, or a posterior mean).
    value: f64,
    /// The fit's plug-in on the rows it was prepared on.
    plug_in: f64,
    /// The fit resamples exchangeable rows.
    exchangeable: bool,
    /// Posterior draws of a Bayesian fit; `None` for a plug-in.
    n_draws: Option<usize>,
    /// The digest of every input the fit was prepared and run from, where its site holds them.
    identity: Option<[u8; 32]>,
}

type DisagreementPredicate = Box<dyn Fn(&[f64]) -> bool>;

/// How a class route combines its completions' values into the value it publishes: the first
/// completion where there is one or where the route reports no identified set for the values,
/// the weighted mean of all of them otherwise.
pub(in crate::analysis) struct ClassCombination {
    weights: Vec<f64>,
    disagree: DisagreementPredicate,
}

impl ClassCombination {
    /// The combination of a route whose completions carry `weights`, in the order the route
    /// fitted them, and which reports an identified set for the values `disagree` accepts.
    pub(in crate::analysis) fn new(weights: Vec<f64>, disagree: DisagreementPredicate) -> Self {
        Self { weights, disagree }
    }

    fn combine(&self, values: &[f64]) -> Option<f64> {
        if values.len() != self.weights.len() || values.is_empty() {
            return None;
        }
        if values.len() == 1 || !(self.disagree)(values) {
            return Some(values[0]);
        }
        let total: f64 = self.weights.iter().sum();
        let weighted: f64 =
            self.weights.iter().zip(values).map(|(weight, value)| weight * value).sum();
        Some(weighted / total)
    }
}

/// The value a program publishes from the values of its fits.
fn combine(class: Option<&ClassCombination>, values: &[f64]) -> Option<f64> {
    match class {
        Some(class) => class.combine(values),
        None => match values {
            [value] => Some(*value),
            _ => None,
        },
    }
}

#[derive(Default)]
struct Capture {
    fits: Vec<CapturedFit>,
    classes: Vec<ClassCombination>,
    /// `Some(outcome)` for a capture that reads only which variables the fits read for
    /// `outcome`: a fit then records its factor heads and nothing else.
    heads_of: Option<VariableId>,
    /// For each fit of a heads-only capture, the variables its factors read for the outcome.
    reads: Vec<Option<Vec<VariableId>>>,
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

/// Whether a capture is open on this thread: a fit site then records its fit.
pub(in crate::analysis) fn capturing() -> bool {
    CAPTURE.with(|slot| slot.borrow().is_some())
}

/// Record a functional fit: `prepared`, the fit `fitter` ran, returned `value` to its route.
/// `identity` is the digest of every input `prepared` was built from and run under, or `None`
/// where the site cannot name them (the refit's values are then never kept).
pub(in crate::analysis) fn record_fit(
    fitter: &FunctionalEffect,
    prepared: &PreparedFunctionalEffect,
    value: f64,
    n_draws: Option<usize>,
    identity: Option<[u8; 32]>,
    ctx: &ExecutionContext,
) {
    if !capturing() {
        return;
    }
    let heads_of = CAPTURE.with(|slot| slot.borrow().as_ref().and_then(|capture| capture.heads_of));
    if let Some(outcome) = heads_of {
        // Only the factor heads are read: no copy of the fit and no plug-in.
        let reads = prepared.conditioning_of(outcome);
        CAPTURE.with(|slot| {
            if let Some(capture) = slot.borrow_mut().as_mut() {
                capture.reads.push(reads);
            }
        });
        return;
    }
    let exchangeable = matches!(fitter.row_resampling, antecedent_estimate::RowResampling::Rows);
    let plug_in = FunctionalEffect::new()
        .estimate(prepared, &mut FunctionalDistributionWorkspace::default(), &ctx.with_point_only())
        .map_or(f64::NAN, |estimate| estimate.ate);
    let fit =
        CapturedFit { prepared: prepared.clone(), value, plug_in, exchangeable, n_draws, identity };
    CAPTURE.with(|slot| {
        if let Some(capture) = slot.borrow_mut().as_mut() {
            capture.fits.push(fit);
        }
    });
}

/// Record how a class route combined the fits it ran.
pub(in crate::analysis) fn record_class(class: ClassCombination) {
    CAPTURE.with(|slot| {
        if let Some(capture) = slot.borrow_mut().as_mut() {
            capture.classes.push(class);
        }
    });
}

/// Run `body` with a capture open, returning what it recorded; an enclosing capture is put
/// back afterwards, also when `body` unwinds.
fn capture<T>(body: impl FnOnce() -> T) -> (T, Capture) {
    capture_with(Capture::default(), body)
}

/// [`capture`] of the variables the program's fits read for `outcome` alone.
fn capture_reads<T>(outcome: VariableId, body: impl FnOnce() -> T) -> (T, Capture) {
    capture_with(Capture { heads_of: Some(outcome), ..Capture::default() }, body)
}

fn capture_with<T>(open: Capture, body: impl FnOnce() -> T) -> (T, Capture) {
    #[allow(
        clippy::option_option,
        reason = "The outer option marks restoration and the inner option describes the prior capture."
    )]
    struct Reopen(Option<Option<Capture>>);
    impl Drop for Reopen {
        fn drop(&mut self) {
            if let Some(previous) = self.0.take() {
                CAPTURE.with(|slot| *slot.borrow_mut() = previous);
            }
        }
    }
    let reopen = Reopen(Some(CAPTURE.with(|slot| slot.replace(Some(open)))));
    let value = body();
    let captured = CAPTURE.with(|slot| slot.borrow_mut().take()).unwrap_or_default();
    drop(reopen);
    (value, captured)
}

/// The cell laws of a program's functionals, one per column a perturbation permutes.
pub(super) struct CellRefit {
    pub(super) rows: FunctionalCellLaw<'static>,
    treatment: Option<FunctionalCellLaw<'static>>,
    outcome: Option<FunctionalCellLaw<'static>>,
    class: Option<ClassCombination>,
    n_draws: Option<usize>,
    /// What the program's fits read for the outcome, from the run that built these laws.
    outcome_reads: Option<Vec<VariableId>>,
    /// The digest of everything the laws are built from (every fit's identity, the permuted
    /// columns, the draw count); `None` where a fit has none, and the values are not kept.
    identity: Option<[u8; 32]>,
}

impl CellRefit {
    /// The refitted target on the counts `counts` of `law`'s cells; `kind` names which of the
    /// laws `law` is.
    ///
    /// The per-fit values are a function of the laws, the kind, the counts, the draw count and
    /// the context's numerical settings alone: the Bayesian stream is opened here from the
    /// context's seed, never taken from the caller's stream, so a handle's store serves them
    /// to a later refit of the same counts.
    pub(super) fn evaluate(
        &self,
        kind: &'static str,
        law: &FunctionalCellLaw<'static>,
        counts: &CellCounts,
        ctx: &ExecutionContext,
    ) -> Result<Vec<f64>, TargetRefitError> {
        let values = match self.identity {
            Some(identity) => crate::analysis::prepared::base_reuse::reuse_values(
                |key| {
                    key.bytes("laws", &identity)
                        .debug("kind", &kind)
                        .words("counts", counts.as_slice())
                        .context(ctx);
                },
                ctx,
                || self.values(law, counts, ctx),
            )?,
            None => self.values(law, counts, ctx)?,
        };
        combine(self.class.as_ref(), &values).map(|value| vec![value]).ok_or_else(|| {
            failed(&CausalError::Compile {
                message: "the cell refit lost a completion of its class combination".into(),
            })
        })
    }

    /// The value of every fit on the counts `counts` of `law`'s cells.
    fn values(
        &self,
        law: &FunctionalCellLaw<'static>,
        counts: &CellCounts,
        ctx: &ExecutionContext,
    ) -> Result<Vec<f64>, TargetRefitError> {
        let estimation = |error: EstimationError| failed(&CausalError::from(error));
        let values = match self.n_draws {
            Some(n_draws) => {
                let mut rng = ctx.rng.stream_for(StreamDomain::Estimate, BAYESIAN_STREAM);
                law.bayesian_means(counts, n_draws, &mut rng).map_err(estimation)?
            }
            None => law
                .evaluate_each(counts)
                .map_err(estimation)?
                .into_iter()
                .map(|value| value.map_err(|error| estimation(EstimationError::Evaluation(error))))
                .collect::<Result<Vec<f64>, _>>()?,
        };
        Ok(values)
    }
}

/// The union of the variables each fit read, or `None` where no fit has a factor of the outcome.
fn union_of_reads(fits: impl Iterator<Item = Option<Vec<VariableId>>>) -> Option<Vec<VariableId>> {
    let mut found = false;
    let mut read: Vec<VariableId> = Vec::new();
    for variables in fits.flatten() {
        found = true;
        read.extend(variables);
    }
    read.sort_unstable();
    read.dedup();
    found.then_some(read)
}

impl PreparedRefit<'_> {
    /// The cell-count refit of `perturbation`, or `None` where this program's refits stay on
    /// the rows (see the module documentation).
    pub(super) fn cell_refit(
        &self,
        data: &TabularData,
        perturbation: TargetPerturbation,
        rng: &mut CausalRng,
        ctx: &ExecutionContext,
    ) -> Option<Result<Vec<f64>, TargetRefitError>> {
        let laws = self.cells.get_or_init(|| self.cell_laws(data, ctx)).as_ref()?;
        let mut kind = "rows";
        let (law, counts) = match perturbation {
            TargetPerturbation::PlaceboTreatment { .. } => {
                let law = laws.treatment.as_ref()?;
                kind = "treatment";
                (law, law.permute(&law.base(), rng)?)
            }
            TargetPerturbation::PlaceboOutcome { .. } => {
                let law = laws.outcome.as_ref()?;
                kind = "outcome";
                (law, law.permute(&law.base(), rng)?)
            }
            TargetPerturbation::Subset { fraction, .. } => {
                let n = data.row_count();
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss,
                    reason = "the subset fraction lies in (0, 1), and the saturating cast is clamped into [1, n], as the row subset sizes it"
                )]
                let kept = ((fraction * n as f64).round() as usize).clamp(1, n);
                let law = &laws.rows;
                (law, law.subset(&law.base(), u64::try_from(kept).ok()?, rng))
            }
            TargetPerturbation::Bootstrap { .. } => {
                if self.change_populations(data.row_count()).is_some() {
                    return None;
                }
                (&laws.rows, laws.rows.bootstrap(rng))
            }
            _ => return None,
        };
        Some(laws.evaluate(kind, law, &counts, ctx))
    }

    /// The variables the program's own functional fits read for the outcome, from one run on
    /// the unperturbed table with the fits recorded: the union, over the fits, of the other
    /// variables of every factor of the outcome. `None` where no fit was recorded or none of
    /// them has a factor of the outcome (the caller falls back to the reference covariates).
    pub(super) fn outcome_fit_reads(
        &self,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Option<Vec<VariableId>> {
        // A refute that already captured the program holds what it read.
        if let Some(Some(refit)) = self.cells.get() {
            return refit.outcome_reads.clone();
        }
        let point = ctx.with_point_only();
        let (result, captured) =
            capture_reads(self.outcome, || self.prepared.estimate(data, &point));
        result.ok()?;
        union_of_reads(captured.reads.into_iter())
    }

    /// The cell laws of this program's target, when its refits are cell-count refits.
    pub(super) fn cell_laws(
        &self,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Option<CellRefit> {
        if !matches!(self.data, PreparedTargetData::Tabular(_))
            || self.member.is_some()
            || self.original.len() != 1
            || self.result.response().is_some()
        {
            return None;
        }
        let storage = data.storage();
        if data.row_count() < 2 || storage.analysis_mask().is_some() || storage.weights().is_some()
        {
            return None;
        }
        let point = ctx.with_point_only();
        let (result, mut captured) = capture(|| self.prepared.estimate(data, &point));
        let (_, _, published) = result_target_values(&result.ok()?).ok()?;
        let first = captured.fits.first()?;
        let n_draws = first.n_draws;
        if captured.classes.len() > 1
            || captured.fits.iter().any(|fit| !fit.exchangeable || fit.n_draws != n_draws)
        {
            return None;
        }
        let class = captured.classes.pop();
        let values: Vec<f64> = captured.fits.iter().map(|fit| fit.value).collect();
        // The published value is the program's own combination of the fits it ran.
        let combined = combine(class.as_ref(), &values)?;
        if published.len() != 1 || published[0].to_bits() != combined.to_bits() {
            return None;
        }
        let outcome_reads = union_of_reads(
            captured.fits.iter().map(|fit| fit.prepared.conditioning_of(self.outcome)),
        );
        let plug_ins: Vec<f64> = captured.fits.iter().map(|fit| fit.plug_in).collect();
        // The laws are built from the fits alone, in order, split on the treatment and the
        // outcome; the draw count is shared by every fit.
        let identity = captured
            .fits
            .iter()
            .map(|fit| fit.identity)
            .collect::<Option<Vec<[u8; 32]>>>()
            .and_then(|fits| {
                crate::analysis::prepared::base_reuse::identity("cell_refit.laws", |key| {
                    for fit in &fits {
                        key.bytes("fit", fit);
                    }
                    key.debug("treatment", &self.treatment)
                        .debug("outcome", &self.outcome)
                        .debug("n_draws", &n_draws);
                })
            });
        let prepared: Vec<PreparedFunctionalEffect> =
            captured.fits.into_iter().map(|fit| fit.prepared).collect();
        // One evaluator set serves the three laws, which hold none of the fits' rows.
        let [rows, treatment, outcome]: [Option<FunctionalCellLaw<'static>>; 3] =
            FunctionalCellLaw::union_family(
                &prepared,
                &[None, Some(self.treatment), Some(self.outcome)],
            )
            .try_into()
            .ok()?;
        let rows = rows?;
        if usize::try_from(rows.base().rows()).ok() != Some(data.row_count()) {
            return None;
        }
        let reproduced = rows.evaluate_each(&rows.base()).ok()?;
        let agrees = reproduced.iter().zip(&plug_ins).all(|(cell, plug_in)| {
            cell.as_ref().is_ok_and(|cell| {
                (cell - plug_in).abs() <= PLUG_IN_AGREEMENT * plug_in.abs().max(1.0)
            })
        });
        if reproduced.len() != plug_ins.len() || !agrees {
            return None;
        }
        Some(CellRefit { rows, treatment, outcome, class, n_draws, outcome_reads, identity })
    }
}
