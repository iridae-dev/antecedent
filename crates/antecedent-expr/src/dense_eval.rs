//! A compiled evaluator bound to the whole tables of one [`DenseTableProvider`].
//!
//! [`CompiledEvaluator::eval_slot`] asks the provider for every factor cell by its
//! [`FactorSpec`]: the provider finds the table whose identity describes the spec and the
//! level of every bound value in that table's domains, once per lookup. Bound to a dense
//! provider, the evaluator resolves each factor's table, and the table level of every level of
//! the provider's domains, once per evaluation; its scratch assignment holds level codes, and
//! a lookup is integer arithmetic and one indexed read.
//!
//! A checked program can retain the resolved layout of a small provider and reuse it with a
//! later law of the same shape. This resolves operands only: the current law supplies every cell
//! and each evaluation keeps its own scratch bindings and work counts.
//!
//! The evaluation is the same computation: the same operations in the same order on the same
//! [`Quantity`] arithmetic, the same support rows in the same order, and the same errors, so
//! its value is bit-identical to [`CompiledEvaluator::eval_slot`]'s on the same provider. A
//! binding the code form cannot hold exactly (an initial or intervention value that is not
//! one of its variable's declared levels, or a do-value read from a variable whose levels
//! are not all finite) declines the binding, and the generic evaluation runs instead.
//!
//! The work counters the provider's lookups record are tallied and recorded once per
//! evaluation, with the counts the per-lookup records would have reached. Both evaluations
//! read a hoisted slot (an aggregate an enclosing fold re-enters) back from a memo keyed by
//! its free variables' bindings, so they perform, and record, the same lookups.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use antecedent_core::execution_attempt::{Operation, record_operations};
use antecedent_core::{Value, VariableId};

use crate::eval::{CompiledEvaluator, EvalOp};
use crate::execution_counts::{StaticWork, note_static_work_times};
use crate::extended::{Quantity, QuantitySum};
use crate::provider::{
    Assignment, DenseTableProvider, DenseTableShape, EvalError, FactorSpec,
    MAX_EMPIRICAL_SUPPORT_ROWS, level_position,
};
use crate::{CausalExprArena, ContrastOp, InterventionAssignment};

/// Level code of a bound variable: its position in the provider's declared domain.
type Code = u32;

/// Scopes with at most this many bound variables save their prior codes inline.
const INLINE_SAVED: usize = 4;

/// The prior codes of the variables a scope rebinds, held inline up to [`INLINE_SAVED`] of
/// them (as the generic evaluator's scoped bindings are) so a scope allocates only when it
/// binds more.
struct SavedCodes {
    inline: [Option<Code>; INLINE_SAVED],
    spill: Vec<Option<Code>>,
}

impl SavedCodes {
    fn save(env: &[Option<Code>], locals: impl IntoIterator<Item = usize>) -> Self {
        let mut saved = Self { inline: [None; INLINE_SAVED], spill: Vec::new() };
        for (i, local) in locals.into_iter().enumerate() {
            if i < INLINE_SAVED {
                saved.inline[i] = env[local];
            } else {
                saved.spill.push(env[local]);
            }
        }
        saved
    }

    /// Put the saved codes back, over the same locals in the same order.
    fn restore(self, env: &mut [Option<Code>], locals: impl IntoIterator<Item = usize>) {
        for (i, local) in locals.into_iter().enumerate() {
            env[local] =
                if i < INLINE_SAVED { self.inline[i] } else { self.spill[i - INLINE_SAVED] };
        }
    }
}

/// Most do-value combinations a factor with symbolic interventions resolves tables for.
const MAX_SYMBOLIC_TABLES: usize = 4096;

/// One axis of a bound table: the variable and the table level of each provider level.
#[derive(Debug)]
struct Axis {
    local: usize,
    levels: Box<[Option<usize>]>,
    len: usize,
}

/// A factor's table, resolved.
#[derive(Debug)]
struct BoundTable {
    axes: Box<[Axis]>,
    index: usize,
}

/// One intervention of a factor: a declared level, or a do-value read from the assignment.
#[derive(Debug)]
struct BoundIntervention {
    local: usize,
    variable: VariableId,
    constant: Option<Code>,
}

/// Rows of a cartesian support over declared domains, or the error the provider's support
/// returns for them.
type Support = Result<Box<[usize]>, EvalError>;

#[derive(Debug)]
enum BoundOp {
    Distribution {
        /// The factor's variables then its conditioning variables, checked bound in order.
        checks: Box<[(usize, VariableId)]>,
        interventions: Box<[BoundIntervention]>,
        /// Radix of each symbolic intervention, in order; a table per combination of codes.
        symbolic_radices: Box<[usize]>,
        tables: Box<[Option<BoundTable>]>,
    },
    Fold {
        vars: Box<[usize]>,
        support: Support,
    },
    Expectation {
        outcome: usize,
        /// The distribution slot's free variables (sorted), each with whether the slot is a
        /// density in it.
        free: Box<[(usize, bool)]>,
    },
    Structural,
}

/// An evaluator and the current provider's cells, using the checked layout of its operands.
pub(crate) struct DenseBinding<'e, 'p> {
    evaluator: &'e CompiledEvaluator,
    arena: &'e CausalExprArena,
    provider: &'p DenseTableProvider,
    layout: Arc<DenseLayout>,
}

/// Layout of an immutable program resolved against one exact dense provider shape.
#[derive(Debug)]
struct DenseLayout {
    vars: Vec<VariableId>,
    domains: Vec<Option<Arc<[Value]>>>,
    outcomes: Vec<Box<[Option<f64>]>>,
    ops: Vec<BoundOp>,
    memo_keys: Vec<Option<Box<[usize]>>>,
}

/// One reusable layout per immutable functional program; it retains no provider values.
#[derive(Clone, Debug, Default)]
pub(crate) struct DenseBindingCache(Arc<OnceLock<(DenseTableShape, Arc<DenseLayout>)>>);

struct LayoutBuilder<'e, 'p> {
    evaluator: &'e CompiledEvaluator,
    arena: &'e CausalExprArena,
    provider: &'p DenseTableProvider,
    layout: DenseLayout,
}

/// Successful and failed factor lookups of one evaluation.
#[derive(Default)]
struct Tally {
    completed: u64,
    failed: u64,
}

impl Tally {
    fn flush(&self) {
        let lookups = self.completed.saturating_add(self.failed);
        note_static_work_times(StaticWork::ProviderCall, lookups);
        note_static_work_times(StaticWork::FactorEvaluation, lookups);
        record_operations(Operation::ProviderInvocation, self.completed, self.failed);
        record_operations(Operation::FactorEvaluation, self.completed, self.failed);
    }
}

impl<'e, 'p> DenseBinding<'e, 'p> {
    pub(crate) fn bind(
        evaluator: &'e CompiledEvaluator,
        arena: &'e CausalExprArena,
        provider: &'p DenseTableProvider,
        env: &Assignment,
        cache: Option<&DenseBindingCache>,
    ) -> Option<Self> {
        if let Some((shape, layout)) = cache.and_then(|cache| cache.0.get())
            && shape.matches(provider)
            && env.entries().iter().all(|(var, _)| layout.vars.binary_search(var).is_ok())
        {
            return Some(Self { evaluator, arena, provider, layout: Arc::clone(layout) });
        }
        let layout = Arc::new(LayoutBuilder::bind(evaluator, arena, provider, env)?);
        if let Some(cache) = cache
            && cache.0.get().is_none()
            && layout.is_small()
            && let Some(shape) = provider.small_shape()
        {
            let _ = cache.0.set((shape, Arc::clone(&layout)));
        }
        Some(Self { evaluator, arena, provider, layout })
    }

    /// Evaluate the root, declining an initial value outside the dense domains.
    pub(crate) fn evaluate(&self, env: &Assignment) -> Option<Result<f64, EvalError>> {
        let mut codes: Vec<Option<Code>> = vec![None; self.layout.vars.len()];
        for (v, value) in env.entries() {
            let local = self.layout.local(*v);
            codes[local] = Some(self.layout.code(local, value)?);
        }
        let mut run =
            Run { binding: self, env: codes, tally: Tally::default(), memo: HashMap::new() };
        let result = run.eval(self.evaluator.root, false).map(|q| q.value.to_f64());
        run.tally.flush();
        Some(result)
    }
}

impl<'e, 'p> LayoutBuilder<'e, 'p> {
    fn bind(
        evaluator: &'e CompiledEvaluator,
        arena: &'e CausalExprArena,
        provider: &'p DenseTableProvider,
        env: &Assignment,
    ) -> Option<DenseLayout> {
        let mut vars: Vec<VariableId> = env.entries().iter().map(|(v, _)| *v).collect();
        for op in &evaluator.ops {
            match op {
                EvalOp::Distribution { variables, conditioned_on, intervention, .. } => {
                    vars.extend_from_slice(arena.var_set(*variables));
                    vars.extend_from_slice(arena.var_set(*conditioned_on));
                    vars.extend(
                        arena.intervention_assignments(*intervention).iter().map(|a| a.variable),
                    );
                }
                EvalOp::SumOut { variables, .. } | EvalOp::IntegralOut { variables, .. } => {
                    vars.extend_from_slice(arena.var_set(*variables));
                }
                EvalOp::Expectation { function, .. } => vars.push(function.variable()),
                _ => {}
            }
        }
        for free in &evaluator.free_vars {
            vars.extend_from_slice(free);
        }
        vars.sort_by_key(|v| v.raw());
        vars.dedup();
        let domains: Vec<Option<Arc<[Value]>>> =
            vars.iter().map(|v| provider.domain_of(*v).cloned()).collect();
        let outcomes = domains
            .iter()
            .map(|d| d.as_deref().unwrap_or(&[]).iter().map(Value::as_f64).collect())
            .collect();
        let mut binding = Self {
            evaluator,
            arena,
            provider,
            layout: DenseLayout { vars, domains, outcomes, ops: Vec::new(), memo_keys: Vec::new() },
        };
        let mut ops = Vec::with_capacity(evaluator.ops.len());
        for op in &evaluator.ops {
            ops.push(binding.bind_op(op)?);
        }
        binding.layout.ops = ops;
        binding.layout.memo_keys = evaluator
            .hoisted
            .iter()
            .zip(&evaluator.free_vars)
            .map(|(&hoisted, free)| {
                hoisted.then(|| free.iter().map(|v| binding.layout.local(*v)).collect())
            })
            .collect();
        Some(binding.layout)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "The match binds each evaluator operation in one place."
    )]
    fn bind_op(&self, op: &EvalOp) -> Option<BoundOp> {
        let arena = self.arena;
        Some(match op {
            EvalOp::Distribution {
                variables,
                conditioned_on,
                intervention,
                domain,
                population,
                regime,
            } => {
                let variables = arena.var_set(*variables);
                let conditioned_on = arena.var_set(*conditioned_on);
                let assignments = arena.intervention_assignments(*intervention);
                let checks: Box<[(usize, VariableId)]> = variables
                    .iter()
                    .chain(conditioned_on)
                    .map(|&v| (self.layout.local(v), v))
                    .collect();
                let mut interventions = Vec::with_capacity(assignments.len());
                let mut symbolic_radices = Vec::new();
                for a in assignments {
                    let local = self.layout.local(a.variable);
                    let constant = if a.is_symbolic() {
                        let levels = self.layout.domains[local].as_deref()?;
                        // A do-value is read only when finite; a code form holds it exactly
                        // only when every level it can take is.
                        if levels.iter().any(|v| v.as_f64().is_some_and(|x| !x.is_finite())) {
                            return None;
                        }
                        symbolic_radices.push(levels.len());
                        None
                    } else {
                        Some(self.layout.code(local, &a.value)?)
                    };
                    interventions.push(BoundIntervention { local, variable: a.variable, constant });
                }
                let combinations: usize = symbolic_radices.iter().product();
                if combinations > MAX_SYMBOLIC_TABLES {
                    return None;
                }
                let mut tables = Vec::with_capacity(combinations);
                let mut resolved: Vec<InterventionAssignment> = assignments.to_vec();
                for combination in 0..combinations {
                    // Mixed radix over the symbolic interventions, the last fastest.
                    let mut rest = combination;
                    let mut digit = symbolic_radices.len();
                    for (a, bound) in resolved.iter_mut().zip(&interventions).rev() {
                        if bound.constant.is_none() {
                            digit -= 1;
                            let radix = symbolic_radices[digit];
                            let levels = self.layout.domains[bound.local].as_deref()?;
                            a.value = levels[rest % radix].clone();
                            rest /= radix;
                        }
                    }
                    let spec = FactorSpec {
                        variables,
                        conditioned_on,
                        intervention: &resolved,
                        domain: *domain,
                        population: arena.population(*population),
                        regime: *regime,
                    };
                    tables.push(self.provider.table_of(&spec).map(|(index, domains)| {
                        let axes = checks
                            .iter()
                            .zip(domains)
                            .map(|(&(local, _), table_levels)| Axis {
                                local,
                                levels: self.layout.domains[local]
                                    .as_deref()
                                    .unwrap_or(&[])
                                    .iter()
                                    .map(|level| level_position(table_levels, level))
                                    .collect(),
                                len: table_levels.len(),
                            })
                            .collect();
                        BoundTable { axes, index }
                    }));
                }
                BoundOp::Distribution {
                    checks,
                    interventions: interventions.into(),
                    symbolic_radices: symbolic_radices.into(),
                    tables: tables.into(),
                }
            }
            EvalOp::SumOut { variables, .. } | EvalOp::IntegralOut { variables, .. } => {
                let vars: Box<[usize]> =
                    arena.var_set(*variables).iter().map(|&v| self.layout.local(v)).collect();
                let support = self.layout.support(&vars);
                BoundOp::Fold { vars, support }
            }
            EvalOp::Expectation { function, distribution } => {
                let random = &self.evaluator.density_vars[*distribution];
                BoundOp::Expectation {
                    outcome: self.layout.local(function.variable()),
                    free: self.evaluator.free_vars[*distribution]
                        .iter()
                        .map(|v| (self.layout.local(*v), random.contains(v)))
                        .collect(),
                }
            }
            EvalOp::Kernel { .. }
            | EvalOp::Product { .. }
            | EvalOp::Ratio { .. }
            | EvalOp::Contrast { .. } => BoundOp::Structural,
        })
    }
}

impl DenseLayout {
    /// The provider's support over `vars`: one row per combination of declared levels, or the
    /// error its support returns.
    fn support(&self, vars: &[usize]) -> Support {
        let mut size = 1usize;
        let mut radices = Vec::with_capacity(vars.len());
        for &local in vars {
            let domain = self.domains[local]
                .as_deref()
                .filter(|d| !d.is_empty())
                .ok_or(EvalError::EmptySupport(self.vars[local]))?;
            size = size.saturating_mul(domain.len());
            if size > MAX_EMPIRICAL_SUPPORT_ROWS {
                return Err(EvalError::InvalidParameter(
                    "empirical support exceeds the supported number of joint rows",
                ));
            }
            radices.push(domain.len());
        }
        Ok(radices.into())
    }

    fn is_small(&self) -> bool {
        const MAX_LAYOUT_ENTRIES: usize = 256;
        self.vars.len() <= MAX_LAYOUT_ENTRIES
            && self.ops.len() <= MAX_LAYOUT_ENTRIES
            && self
                .ops
                .iter()
                .map(|op| match op {
                    BoundOp::Distribution { tables, .. } => tables.len(),
                    _ => 0,
                })
                .sum::<usize>()
                <= MAX_LAYOUT_ENTRIES
    }

    fn local(&self, var: VariableId) -> usize {
        self.vars.binary_search_by_key(&var.raw(), |v| v.raw()).expect("variable in universe")
    }

    fn code(&self, local: usize, value: &Value) -> Option<Code> {
        let domain = self.domains[local].as_deref()?;
        Code::try_from(domain.iter().position(|level| level == value)?).ok()
    }
}

type MemoKey = (usize, bool, Box<[Option<Code>]>);

/// One evaluation: the code-form scratch assignment, the lookup tally, and the values of
/// hoisted slots by slot, error-scale tracking and free-variable codes.
struct Run<'b, 'e, 'p> {
    binding: &'b DenseBinding<'e, 'p>,
    env: Vec<Option<Code>>,
    tally: Tally,
    memo: HashMap<MemoKey, Quantity>,
}

impl Run<'_, '_, '_> {
    /// `slot`'s value; a hoisted slot is read back for free-variable codes it has seen, as the
    /// generic evaluation reads its memo (so the lookups recorded agree too).
    fn eval(&mut self, slot: usize, track: bool) -> Result<Quantity, EvalError> {
        let binding = self.binding;
        let Some(locals) = &binding.layout.memo_keys[slot] else {
            return self.eval_op(slot, track);
        };
        let codes: Box<[Option<Code>]> = locals.iter().map(|&local| self.env[local]).collect();
        let key = (slot, track, codes);
        if let Some(value) = self.memo.get(&key) {
            return Ok(*value);
        }
        let value = self.eval_op(slot, track)?;
        self.memo.insert(key, value);
        Ok(value)
    }

    fn eval_op(&mut self, slot: usize, track: bool) -> Result<Quantity, EvalError> {
        let binding = self.binding;
        match (&binding.evaluator.ops[slot], &binding.layout.ops[slot]) {
            (
                EvalOp::Distribution { .. },
                BoundOp::Distribution { checks, interventions, symbolic_radices, tables },
            ) => {
                let mut table = 0usize;
                for (digit, bound) in
                    interventions.iter().filter(|b| b.constant.is_none()).enumerate()
                {
                    let code =
                        self.env[bound.local].ok_or(EvalError::MissingBinding(bound.variable))?;
                    table = table * symbolic_radices[digit] + code as usize;
                }
                // Interventions bind their targets for the lookup, restored after it.
                let saved = SavedCodes::save(&self.env, interventions.iter().map(|b| b.local));
                for bound in interventions {
                    if let Some(code) = bound.constant {
                        self.env[bound.local] = Some(code);
                    }
                }
                let density = self.lookup(checks, tables[table].as_ref());
                saved.restore(&mut self.env, interventions.iter().map(|b| b.local));
                match density {
                    Ok(value) => {
                        self.tally.completed += 1;
                        Ok(Quantity::leaf(value, track))
                    }
                    Err(error) => {
                        self.tally.failed += 1;
                        Err(error)
                    }
                }
            }
            (EvalOp::Kernel { body }, _) => self.eval(*body, track),
            (EvalOp::Product { children }, _) => {
                let mut product = Quantity::ONE;
                let mut missing = false;
                let mut zero = false;
                for &c in children.iter() {
                    match self.eval(c, track) {
                        Ok(factor) => {
                            zero |= factor.value.is_zero();
                            product = product.times(factor, track);
                        }
                        Err(EvalError::MissingTableEntry) => missing = true,
                        Err(error) => return Err(error),
                    }
                }
                if missing && !zero {
                    return Err(EvalError::MissingTableEntry);
                }
                Ok(product)
            }
            (
                EvalOp::SumOut { body, .. } | EvalOp::IntegralOut { body, .. },
                BoundOp::Fold { vars, .. },
            ) if vars.is_empty() => self.eval(*body, track),
            (EvalOp::SumOut { body, .. }, BoundOp::Fold { vars, support }) => {
                let radices = support.clone()?;
                self.fold(vars, &radices, *body, track)
            }
            (EvalOp::IntegralOut { body, .. }, BoundOp::Fold { vars, support }) => {
                // A dense provider has no quadrature: the counting measure over its support.
                let radices = support.clone().map_err(|e| match e {
                    EvalError::EmptySupport(_) => EvalError::UnsupportedIntegralOut,
                    other => other,
                })?;
                self.fold(vars, &radices, *body, track)
            }
            (EvalOp::Ratio { numerator, denominator }, _) => {
                let num = self.eval(*numerator, track)?;
                let den = self.eval(*denominator, true)?;
                let Some(quotient) = num.divide(den, track) else {
                    let assignment = self.assignment();
                    return Err(crate::provider::DistributionProvider::zero_denominator(
                        binding.provider,
                        binding.arena,
                        binding.evaluator.origins[slot],
                        &assignment,
                    ));
                };
                if !quotient.value.to_f64().is_finite() {
                    return Err(EvalError::NonFiniteRatio);
                }
                Ok(quotient)
            }
            (EvalOp::Expectation { distribution, .. }, BoundOp::Expectation { outcome, free }) => {
                let prior = self.env[*outcome].take();
                let result = self.expectation(*outcome, free, *distribution, track);
                self.env[*outcome] = prior;
                result
            }
            (EvalOp::Contrast { left, right, op }, _) => {
                let l = self.eval(*left, track)?;
                let r = self.eval(*right, track)?;
                match op {
                    ContrastOp::Difference => Ok(l.difference(r, track)),
                }
            }
            _ => unreachable!("every slot is bound by its own operation"),
        }
    }

    /// The cell of a bound factor under the current assignment.
    fn lookup(
        &self,
        checks: &[(usize, VariableId)],
        table: Option<&BoundTable>,
    ) -> Result<f64, EvalError> {
        // Bindings are checked before the factor, as the provider does.
        for &(local, var) in checks {
            if self.env[local].is_none() {
                return Err(EvalError::MissingBinding(var));
            }
        }
        let table = table.ok_or(EvalError::MissingTableEntry)?;
        let mut flat = 0usize;
        for axis in &table.axes {
            let code = self.env[axis.local].expect("checked bound") as usize;
            let level = axis.levels[code].ok_or(EvalError::MissingTableEntry)?;
            flat = flat * axis.len + level;
        }
        let value = self.binding.provider.table_cells(table.index)[flat];
        if value.is_nan() {
            return Err(EvalError::MissingTableEntry);
        }
        Ok(value)
    }

    /// Bind each support row over `vars` and sum `body` with a compensated sum, restoring the
    /// prior bindings on exit, as `fold_rows` does.
    fn fold(
        &mut self,
        vars: &[usize],
        radices: &[usize],
        body: usize,
        track: bool,
    ) -> Result<Quantity, EvalError> {
        let saved = SavedCodes::save(&self.env, vars.iter().copied());
        let result = self.fold_rows(vars, radices, track, |run, ()| run.eval(body, track));
        saved.restore(&mut self.env, vars.iter().copied());
        result
    }

    fn fold_rows(
        &mut self,
        vars: &[usize],
        radices: &[usize],
        track: bool,
        mut term: impl FnMut(&mut Self, ()) -> Result<Quantity, EvalError>,
    ) -> Result<Quantity, EvalError> {
        let rows: usize = radices.iter().product();
        let mut digits = vec![0usize; vars.len()];
        let mut total = QuantitySum::new(track);
        for _ in 0..rows {
            for (&local, &digit) in vars.iter().zip(&digits) {
                self.env[local] =
                    Some(Code::try_from(digit).expect("bound supports fit the code type"));
            }
            total.add(term(self, ())?);
            for position in (0..digits.len()).rev() {
                digits[position] += 1;
                if digits[position] < radices[position] {
                    break;
                }
                digits[position] = 0;
            }
        }
        Ok(total.total())
    }

    fn expectation(
        &mut self,
        outcome: usize,
        free: &[(usize, bool)],
        distribution: usize,
        track: bool,
    ) -> Result<Quantity, EvalError> {
        let binding = self.binding;
        if let Some(&(parameter, _)) =
            free.iter().find(|(local, random)| self.env[*local].is_none() && !random)
        {
            return Err(EvalError::MissingBinding(binding.layout.vars[parameter]));
        }
        // Locals are ordered by raw variable id, so sorting locals sorts the variables.
        let mut enum_vars: Vec<usize> =
            free.iter().map(|(local, _)| *local).filter(|l| self.env[*l].is_none()).collect();
        if !enum_vars.contains(&outcome) && self.env[outcome].is_none() {
            enum_vars.push(outcome);
        }
        enum_vars.sort_unstable();
        enum_vars.dedup();
        let weighted_outcome = |run: &mut Self| -> Result<Quantity, EvalError> {
            let dens = run.eval(distribution, track)?;
            let var = binding.layout.vars[outcome];
            let y = run.env[outcome]
                .and_then(|code| binding.layout.outcomes[outcome][code as usize])
                .ok_or(EvalError::MissingBinding(var))?;
            Ok(Quantity::leaf(y, track).times(dens, track))
        };
        if enum_vars.is_empty() {
            return weighted_outcome(self);
        }
        let radices = binding.layout.support(&enum_vars)?;
        let saved = SavedCodes::save(&self.env, enum_vars.iter().copied());
        let result = self.fold_rows(&enum_vars, &radices, track, |run, ()| weighted_outcome(run));
        saved.restore(&mut self.env, enum_vars.iter().copied());
        result
    }

    /// The scratch assignment in value form.
    fn assignment(&self) -> Assignment {
        let binding = self.binding;
        Assignment::from_pairs(self.env.iter().enumerate().filter_map(|(local, code)| {
            let levels = binding.layout.domains[local].as_deref()?;
            Some((binding.layout.vars[local], levels[(*code)? as usize].clone()))
        }))
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::execution_attempt::{Operation, observe_execution};
    use antecedent_core::{Value, VariableId};

    use crate::eval::{CompiledEvaluator, EvalOp};
    use crate::execution_counts::count_static_work;
    use crate::provider::{
        Assignment, DenseTableProvider, DistributionProvider, EvalContext, EvalError, FactorSpec,
    };
    use crate::test_variable as v;
    use crate::{
        CausalExprArena, DomainRef, ExprId, ExprNode, InterventionAssignment, OutcomeExprId,
    };

    fn f(x: f64) -> Value {
        Value::f64(x)
    }

    /// The dense provider without its tables exposed: the generic per-lookup evaluation.
    struct Generic<'a>(&'a DenseTableProvider);

    impl DistributionProvider for Generic<'_> {
        fn probability(
            &self,
            spec: &FactorSpec<'_>,
            assignment: &Assignment,
            ctx: &EvalContext,
        ) -> Result<f64, EvalError> {
            self.0.probability(spec, assignment, ctx)
        }
        fn support(
            &self,
            vars: &[VariableId],
            ctx: &EvalContext,
        ) -> Result<std::sync::Arc<[std::sync::Arc<[Value]>]>, EvalError> {
            self.0.support(vars, ctx)
        }
        fn outcome(
            &self,
            var: VariableId,
            assignment: &Assignment,
            ctx: &EvalContext,
        ) -> Result<f64, EvalError> {
            self.0.outcome(var, assignment, ctx)
        }
        fn n_draws(&self) -> Option<usize> {
            None
        }
    }

    /// Deterministic cells in `[0, 1]`, with absent (`NaN`) and zero cells mixed in.
    fn cells(len: usize, seed: &mut u64, holes: bool) -> Vec<f64> {
        (0..len)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (*seed >> 11) as f64 / (1u64 << 53) as f64;
                match (holes, (*seed >> 3) % 11) {
                    (true, 0) => f64::NAN,
                    (true, 1) => 0.0,
                    _ => u,
                }
            })
            .collect()
    }

    /// A dense provider declaring `levels` for every variable and holding one table for every
    /// factor `compiled` reads, each symbolic do-value resolved at every level.
    fn provider(
        arena: &CausalExprArena,
        compiled: &CompiledEvaluator,
        levels: &[(VariableId, Vec<Value>)],
        seed: u64,
        holes: bool,
    ) -> DenseTableProvider {
        let mut provider = DenseTableProvider::new();
        for (var, values) in levels {
            provider.set_domain(*var, values.iter().cloned());
        }
        let mut seed = seed;
        for op in &compiled.ops {
            let EvalOp::Distribution { variables, conditioned_on, intervention, domain, .. } = op
            else {
                continue;
            };
            let assignments = arena.intervention_assignments(*intervention);
            let mut resolved: Vec<Vec<InterventionAssignment>> = vec![Vec::new()];
            for a in assignments {
                let options: Vec<Value> = if a.is_symbolic() {
                    levels.iter().find(|(var, _)| *var == a.variable).unwrap().1.clone()
                } else {
                    vec![a.value.clone()]
                };
                resolved = resolved
                    .into_iter()
                    .flat_map(|prefix| {
                        options.iter().map(move |value| {
                            let mut next = prefix.clone();
                            next.push(InterventionAssignment {
                                variable: a.variable,
                                value: value.clone(),
                            });
                            next
                        })
                    })
                    .collect();
            }
            let vars = arena.var_set(*variables);
            let cond = arena.var_set(*conditioned_on);
            let len: usize = vars
                .iter()
                .chain(cond)
                .map(|var| levels.iter().find(|(v, _)| v == var).unwrap().1.len())
                .product();
            for intervention in &resolved {
                let spec = FactorSpec {
                    variables: vars,
                    conditioned_on: cond,
                    intervention,
                    domain: *domain,
                    population: "",
                    regime: None,
                };
                provider.insert_table(&spec, cells(len, &mut seed, holes)).unwrap();
            }
        }
        provider
    }

    type EvaluationSummary = (Result<u64, EvalError>, String, [(u64, u64, u64); 2]);

    /// Value, static work and operation counts of one evaluation.
    fn run(
        compiled: &CompiledEvaluator,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        env: &Assignment,
    ) -> EvaluationSummary {
        observed(|| compiled.evaluate_with(arena, provider, &EvalContext::default(), env))
    }

    fn observed(evaluate: impl FnOnce() -> Result<f64, EvalError>) -> EvaluationSummary {
        let attempt = observe_execution(|| Ok::<_, ()>(count_static_work(evaluate)));
        let (result, work) = attempt.result.unwrap();
        let counts = [Operation::ProviderInvocation, Operation::FactorEvaluation].map(|op| {
            let c = attempt.report.counts(op);
            (c.attempted, c.completed, c.failed)
        });
        (result.map(f64::to_bits), format!("{work:?}"), counts)
    }

    /// The observational g-formula `E_y[Σ_z P(y | x, z) P(z)]` with `P(y | x, z)` read as the
    /// ratio `P(y, x, z) / Σ_y P(y, x, z)`.
    fn g_formula(
        arena: &mut CausalExprArena,
        x: VariableId,
        y: VariableId,
        z: VariableId,
    ) -> ExprId {
        let none = arena.intern_var_set([]);
        let no_do = arena.intern_intervention_assignments([]);
        let yxz = arena.intern_var_set([y, x, z]);
        let ys = arena.intern_var_set([y]);
        let zs = arena.intern_var_set([z]);
        let joint = arena.intern_distribution(yxz, none, no_do, DomainRef::Observational);
        let margin = arena.intern(ExprNode::SumOut { variables: ys, expr: joint });
        let conditional = arena.intern(ExprNode::Ratio { numerator: joint, denominator: margin });
        let pz = arena.intern_distribution(zs, none, no_do, DomainRef::Observational);
        let list = arena.intern_list([conditional, pz]);
        let product = arena.intern(ExprNode::Product(list));
        let adjusted = arena.intern(ExprNode::SumOut { variables: zs, expr: product });
        arena.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(y),
            distribution: adjusted,
        })
    }

    /// `E[y | do(t)]` with a symbolic do-value read from the assignment.
    fn symbolic_mean(arena: &mut CausalExprArena, t: VariableId, y: VariableId) -> ExprId {
        let none = arena.intern_var_set([]);
        let ys = arena.intern_var_set([y]);
        let do_t = arena.intern_intervention_assignments([InterventionAssignment::symbolic(t)]);
        let law = arena.intern_distribution(ys, none, do_t, DomainRef::Interventional);
        arena.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(y),
            distribution: law,
        })
    }

    #[test]
    fn a_reused_layout_reads_the_current_law_and_preserves_execution_counts() {
        use crate::{FunctionalProgram, ProgramLimits, ProgramSchema, ProgramVariable};
        use std::sync::Arc;

        let (t, y) = (v(0), v(1));
        let mut arena = CausalExprArena::new();
        let root = symbolic_mean(&mut arena, t, y);
        let fresh = arena.compile(root).unwrap();
        let schema = ProgramSchema::new([
            (t, ProgramVariable { name: Arc::from("treatment") }),
            (y, ProgramVariable { name: Arc::from("outcome") }),
        ]);
        let program =
            FunctionalProgram::new(arena.clone(), schema, root, root, ProgramLimits::default())
                .unwrap()
                .compile()
                .unwrap();
        let env = Assignment::from_pairs([(t, f(1.0))]);
        let levels = [(t, vec![f(0.0), f(1.0)]), (y, vec![f(0.0), f(4.0)])];
        let reordered = [(t, vec![f(1.0), f(0.0)]), (y, vec![f(4.0), f(0.0)])];
        let cache = super::DenseBindingCache::default();
        for (i, domain) in [&levels, &levels, &reordered, &levels].into_iter().enumerate() {
            let current = provider(&arena, &fresh, domain, 712 + i as u64, i == 3);
            let expected = run(&fresh, &arena, &current, &env);
            let actual =
                observed(|| program.evaluate_with(&current, &EvalContext::default(), &env));
            assert_eq!(actual, expected);
            let binding =
                super::DenseBinding::bind(&fresh, &arena, &current, &env, Some(&cache)).unwrap();
            let (_, cached) = cache.0.get().unwrap();
            assert_eq!(Arc::ptr_eq(cached, &binding.layout), i != 2);
        }
    }

    /// Bound to a dense provider's tables, every functional evaluates bit-identically to the
    /// per-lookup evaluation, with the same errors and the same recorded work, on tables with
    /// absent and zero cells and from initial bindings inside and outside the declared levels.
    #[test]
    fn a_bound_evaluation_is_the_per_lookup_evaluation_bit_for_bit() {
        let (t, y, z, x) = (v(0), v(1), v(2), v(3));
        let three = vec![f(0.0), f(1.0), f(2.0)];
        let levels = vec![
            (t, vec![f(0.0), f(1.0)]),
            (y, vec![f(0.0), f(1.0), f(3.5)]),
            (z, three.clone()),
            (x, three),
        ];
        let mut arena = CausalExprArena::new();
        let roots = [
            arena.backdoor_ate(t, y, &[z], f(1.0), f(0.0)),
            arena.backdoor_ate(t, y, &[z, x], f(1.0), f(0.0)),
            g_formula(&mut arena, x, y, z),
            symbolic_mean(&mut arena, t, y),
        ];
        let envs = [
            Assignment::new(),
            Assignment::from_pairs([(x, f(1.0))]),
            Assignment::from_pairs([(t, f(1.0)), (x, f(2.0))]),
            // Outside the declared levels: the binding declines and the generic path runs.
            Assignment::from_pairs([(x, f(-0.0)), (t, f(7.0))]),
        ];
        let mut compared = 0;
        let mut bound = 0;
        for (r, &root) in roots.iter().enumerate() {
            let compiled = arena.compile(root).unwrap();
            for seed in 0..24u64 {
                let dense =
                    provider(&arena, &compiled, &levels, seed * 31 + r as u64, seed % 3 != 0);
                for env in &envs {
                    let fast = run(&compiled, &arena, &dense, env);
                    let slow = run(&compiled, &arena, &Generic(&dense), env);
                    assert_eq!(fast, slow, "root {r}, seed {seed}, env {env:?}");
                    compared += 1;
                    bound += usize::from(
                        super::DenseBinding::bind(&compiled, &arena, &dense, env, None)
                            .and_then(|b| b.evaluate(env))
                            .is_some(),
                    );
                    assert!(fast.2[0].0 > 0 || fast.0.is_err(), "root {r} read no cell");
                }
            }
        }
        // Every case but the out-of-level bindings runs bound; those exercise the decline.
        assert_eq!(bound * 4, compared * 3, "{bound} of {compared} bound");
    }

    /// Reading hoisted slots back from the memo changes no bit and no error of any evaluation,
    /// bound or generic, and removes the re-summed normalizer of the g-formula: its
    /// `Σ_y P(y, x, z)` is read once per `(x, z)` instead of once per `(x, y, z)`.
    #[test]
    fn hoisted_slots_evaluate_bit_for_bit_as_the_unhoisted_plan() {
        let (t, y, z, x) = (v(0), v(1), v(2), v(3));
        let three = vec![f(0.0), f(1.0), f(2.0)];
        let levels = vec![
            (t, vec![f(0.0), f(1.0)]),
            (y, vec![f(0.0), f(1.0), f(3.5)]),
            (z, three.clone()),
            (x, three),
        ];
        let mut arena = CausalExprArena::new();
        let roots = [
            arena.backdoor_ate(t, y, &[z], f(1.0), f(0.0)),
            arena.backdoor_ate(t, y, &[z, x], f(1.0), f(0.0)),
            g_formula(&mut arena, x, y, z),
            symbolic_mean(&mut arena, t, y),
        ];
        let envs = [
            Assignment::new(),
            Assignment::from_pairs([(x, f(1.0))]),
            Assignment::from_pairs([(t, f(1.0)), (x, f(2.0))]),
        ];
        for (r, &root) in roots.iter().enumerate() {
            let compiled = arena.compile(root).unwrap();
            let mut plain = compiled.clone();
            plain.hoisted.fill(false);
            for seed in 0..24u64 {
                let dense =
                    provider(&arena, &compiled, &levels, seed * 31 + r as u64, seed % 3 != 0);
                for env in &envs {
                    let hoisted = run(&compiled, &arena, &dense, env);
                    let unhoisted = run(&plain, &arena, &dense, env);
                    assert_eq!(hoisted.0, unhoisted.0, "root {r}, seed {seed}, env {env:?}");
                    let generic = run(&plain, &arena, &Generic(&dense), env);
                    assert_eq!(hoisted.0, generic.0, "root {r}, seed {seed}, env {env:?}");
                    assert!(hoisted.2[0].0 <= unhoisted.2[0].0);
                }
            }
        }
        let compiled = arena.compile(roots[2]).unwrap();
        assert_eq!(compiled.hoisted.iter().filter(|h| **h).count(), 1, "only the normalizer");
        let mut plain = compiled.clone();
        plain.hoisted.fill(false);
        let dense = provider(&arena, &compiled, &levels, 7, false);
        let env = Assignment::new();
        // E over (x, y), Σ over z: the joint, the normalizer's three cells and P(z) per row,
        // against the normalizer's three cells once per (x, z).
        assert_eq!(run(&plain, &arena, &dense, &env).2[0].0, 9 * 3 * (1 + 3 + 1));
        assert_eq!(run(&compiled, &arena, &dense, &env).2[0].0, 9 * 3 * 2 + 3 * 3 * 3);
    }

    /// A factor whose table is missing, and an unbound conditioning variable, fail as the
    /// provider's lookup fails.
    #[test]
    fn a_missing_table_or_binding_fails_as_the_lookup_does() {
        let (t, y, z) = (v(0), v(1), v(2));
        let mut arena = CausalExprArena::new();
        let root = arena.backdoor_ate(t, y, &[z], f(1.0), f(0.0));
        let compiled = arena.compile(root).unwrap();
        let mut dense = DenseTableProvider::new();
        for var in [t, y, z] {
            dense.set_domain(var, [f(0.0), f(1.0)]);
        }
        let env = Assignment::new();
        let fast = run(&compiled, &arena, &dense, &env);
        let slow = run(&compiled, &arena, &Generic(&dense), &env);
        assert_eq!(fast, slow);
        assert!(fast.0.is_err());

        let ys = arena.intern_var_set([y]);
        let zs = arena.intern_var_set([z]);
        let no_do = arena.intern_intervention_assignments([]);
        let conditional = arena.intern_distribution(ys, zs, no_do, DomainRef::Observational);
        let compiled = arena.compile(conditional).unwrap();
        let mut dense = provider(
            &arena,
            &compiled,
            &[(y, vec![f(0.0), f(1.0)]), (z, vec![f(0.0), f(1.0)])],
            5,
            false,
        );
        dense.set_domain(t, [f(0.0)]);
        let env = Assignment::from_pairs([(y, f(1.0))]);
        let fast = run(&compiled, &arena, &dense, &env);
        assert_eq!(fast, run(&compiled, &arena, &Generic(&dense), &env));
        assert_eq!(fast.0, Err(EvalError::MissingBinding(z)));
    }

    fn both(
        arena: &CausalExprArena,
        expr: ExprId,
        dense: &DenseTableProvider,
    ) -> Result<f64, EvalError> {
        let compiled = arena.compile(expr).unwrap();
        let fast = compiled.evaluate(arena, dense, &EvalContext::default());
        let slow = compiled.evaluate(arena, &Generic(dense), &EvalContext::default());
        assert_eq!(fast, slow);
        fast
    }

    #[test]
    fn dense_and_generic_replay_keeps_nested_scopes_and_zero_weights() {
        let mut scopes = crate::simplify::replay::nested_scopes();
        for root in [scopes.summed, scopes.integrated] {
            let simplified = scopes.arena.simplify(root).unwrap();
            assert_eq!(simplified, root);
            assert_eq!(both(&scopes.arena, root, &scopes.dense), Ok(1.0));
            assert_eq!(both(&scopes.arena, simplified, &scopes.dense), Ok(1.0));
        }
        let mut weight = crate::simplify::replay::zero_weight_scopes();
        let simplified = weight.arena.simplify(weight.original).unwrap();
        assert_eq!(both(&weight.arena, weight.original, &weight.dense), Ok(1.0));
        assert_eq!(both(&weight.arena, simplified, &weight.dense), Ok(1.0));
        assert_eq!(
            both(&weight.arena, weight.regrouped, &weight.dense),
            Err(EvalError::MissingTableEntry)
        );
    }

    #[test]
    fn dense_and_generic_replay_keeps_ratio_failures_and_missing_cells() {
        let mut zero = crate::simplify::replay::ratio_under_empty_binders(0.0);
        for root in [zero.summed, zero.integrated] {
            let simplified = zero.arena.simplify(root).unwrap();
            assert_eq!(simplified, zero.ratio);
            // The fast path calls `zero_denominator` on the table, so the typed error is what
            // both paths share. The generic path is where that call names the ratio node.
            assert_eq!(both(&zero.arena, root, &zero.dense), Err(EvalError::DivisionByZero));
            assert_eq!(both(&zero.arena, simplified, &zero.dense), Err(EvalError::DivisionByZero));
            let before = crate::simplify::replay::Locate {
                inner: &zero.dense,
                origins: std::cell::RefCell::new(Vec::new()),
                dense: None,
            };
            let after = crate::simplify::replay::Locate {
                inner: &zero.dense,
                origins: std::cell::RefCell::new(Vec::new()),
                dense: None,
            };
            assert_eq!(
                zero.arena.compile(root).unwrap().evaluate(
                    &zero.arena,
                    &before,
                    &EvalContext::default(),
                ),
                Err(EvalError::DivisionByZero)
            );
            assert_eq!(
                zero.arena.compile(simplified).unwrap().evaluate(
                    &zero.arena,
                    &after,
                    &EvalContext::default(),
                ),
                Err(EvalError::DivisionByZero)
            );
            assert_eq!(before.origins.borrow().as_slice(), &[zero.ratio]);
            assert_eq!(after.origins.borrow().as_slice(), &[zero.ratio]);
        }

        let mut overflow = crate::simplify::replay::ratio_under_empty_binders(f64::from_bits(1));
        for root in [overflow.summed, overflow.integrated] {
            let simplified = overflow.arena.simplify(root).unwrap();
            assert_eq!(simplified, overflow.ratio);
            assert_eq!(
                both(&overflow.arena, root, &overflow.dense),
                Err(EvalError::NonFiniteRatio)
            );
            assert_eq!(
                both(&overflow.arena, simplified, &overflow.dense),
                Err(EvalError::NonFiniteRatio)
            );
        }

        let mut missing = crate::simplify::replay::singleton_missing_cell();
        let simplified = missing.arena.simplify(missing.product).unwrap();
        assert_eq!(simplified, missing.factor);
        assert_eq!(
            both(&missing.arena, missing.product, &missing.dense),
            Err(EvalError::MissingTableEntry)
        );
        assert_eq!(
            both(&missing.arena, simplified, &missing.dense),
            Err(EvalError::MissingTableEntry)
        );

        let mut contrast = crate::simplify::replay::rebuilt_contrast();
        let simplified = contrast.arena.simplify(contrast.contrast).unwrap();
        assert_eq!(both(&contrast.arena, contrast.contrast, &contrast.dense), Ok(1.0));
        assert_eq!(both(&contrast.arena, simplified, &contrast.dense), Ok(1.0));
    }
}
