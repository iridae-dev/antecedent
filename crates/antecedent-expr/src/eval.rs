//! Compiled topological evaluators for causal expressions.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use antecedent_core::{Value, VariableId};

use crate::dense_eval::{DenseBinding, DenseBindingCache};
use crate::extended::{Quantity, QuantitySum};
use crate::provider::{Assignment, DistributionProvider, EvalContext, EvalError, FactorSpec};
use crate::{
    CausalExprArena, ContrastOp, DomainRef, ExprId, ExprNode, InterventionSetId, OutcomeExprId,
    PopulationKeyId, VarSetId,
};
use antecedent_core::RegimeId;

/// One step in a compiled evaluation plan (child references are slot indices).
#[derive(Clone, Debug)]
pub(crate) enum EvalOp {
    Distribution {
        variables: VarSetId,
        conditioned_on: VarSetId,
        intervention: InterventionSetId,
        domain: DomainRef,
        population: PopulationKeyId,
        regime: Option<RegimeId>,
    },
    Kernel {
        body: usize,
    },
    Product {
        children: Arc<[usize]>,
    },
    SumOut {
        variables: VarSetId,
        body: usize,
    },
    IntegralOut {
        variables: VarSetId,
        body: usize,
    },
    Ratio {
        numerator: usize,
        denominator: usize,
    },
    Expectation {
        function: OutcomeExprId,
        distribution: usize,
    },
    Contrast {
        left: usize,
        right: usize,
        op: ContrastOp,
    },
}

/// Topologically ordered compiled evaluator for repeated provider evaluation.
#[derive(Clone, Debug)]
pub struct CompiledEvaluator {
    pub(crate) ops: Vec<EvalOp>,
    pub(crate) origins: Vec<ExprId>,
    /// Sorted, deduplicated free variables per slot. A static property of the
    /// plan, computed once at compile time; `Expectation` evaluation reads it
    /// on every call instead of re-deriving it per evaluation.
    pub(crate) free_vars: Vec<Arc<[VariableId]>>,
    /// Sorted, deduplicated variables each slot is a density in; an `Expectation`
    /// integrates over these only.
    pub(crate) density_vars: Vec<Arc<[VariableId]>>,
    /// Aggregate slots (sums, integrals, expectations) that an enclosing fold re-enters with
    /// the same bindings of their free variables: some variable a fold above them binds per
    /// row is not free in them. A normalizing sum `Σ_y P(y, x, z)` under `E_y Σ_z` is one.
    /// Evaluation memoizes these per binding of their free variables.
    pub(crate) hoisted: Vec<bool>,
    pub(crate) root: usize,
}

/// Values of hoisted slots in one evaluation, keyed by slot, error-scale tracking, and the
/// bindings of the slot's free variables (in `free_vars` order).
type SlotMemo = RefCell<HashMap<(usize, bool, Vec<Option<Value>>), Quantity>>;

impl CausalExprArena {
    /// Compile `root` into a topological evaluation plan.
    ///
    /// Continuous [`ExprNode::IntegralOut`] compiles successfully; evaluation uses
    /// [`DistributionProvider::quadrature`] or discrete [`DistributionProvider::support`].
    pub fn compile(&self, root: ExprId) -> Result<CompiledEvaluator, EvalError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::ProgramCompilation,
            || CompiledEvaluator::compile(self, root),
        )
    }
}

impl CompiledEvaluator {
    pub(crate) fn evaluate_program(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
        env: &Assignment,
        cache: &DenseBindingCache,
    ) -> Result<f64, EvalError> {
        self.evaluate_bound(arena, provider, ctx, env, Some(cache))
    }

    /// Compile an expression DAG into slot-addressed ops (post-order).
    ///
    /// Continuous [`ExprNode::IntegralOut`] is supported (see [`CausalExprArena::compile`]).
    pub fn compile(arena: &CausalExprArena, root: ExprId) -> Result<Self, EvalError> {
        if root.raw() as usize >= arena.len() {
            return Err(EvalError::ProviderKind("expression id outside the arena"));
        }
        let mut ops = Vec::new();
        let mut expr_to_slot = HashMap::new();
        let root_slot = compile_rec(arena, root, &mut ops, &mut expr_to_slot)?;
        let free_vars = compute_free_vars(&ops, arena);
        let mut origins = vec![root; ops.len()];
        for (expression, slot) in expr_to_slot {
            origins[slot] = ExprId::from_raw(expression);
        }
        let density_vars = compute_density_vars(&ops, arena);
        let hoisted = compute_hoisted(&ops, arena, &free_vars, &density_vars);
        crate::execution_counts::note_static_work(
            crate::execution_counts::StaticWork::ProgramCompilation,
        );
        Ok(Self { ops, origins, free_vars, density_vars, hoisted, root: root_slot })
    }

    /// Evaluate once against a provider.
    ///
    /// # Errors
    ///
    /// Provider / numeric failures.
    pub fn evaluate(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        self.evaluate_with(arena, provider, ctx, &Assignment::new())
    }

    /// Evaluate with an initial variable binding (e.g. `do(X=x)` and outcome levels).
    ///
    /// # Errors
    ///
    /// Provider / numeric failures.
    pub fn evaluate_with(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
        env: &Assignment,
    ) -> Result<f64, EvalError> {
        self.evaluate_bound(arena, provider, ctx, env, None)
    }

    fn evaluate_bound(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
        env: &Assignment,
        cache: Option<&DenseBindingCache>,
    ) -> Result<f64, EvalError> {
        // The layout is reusable when the tables' domains and identities are the same.
        // Cell values and scratch state always belong to this particular evaluation.
        if let Some(dense) = provider.dense_tables()
            && let Some(binding) = DenseBinding::bind(self, arena, dense, env, cache)
            && let Some(result) = binding.evaluate(env)
        {
            return result;
        }
        // One clone per evaluation: `eval_slot` threads a single mutable
        // scratch assignment through the whole plan, with each scope binding
        // and restoring its own variables (see `with_scoped_bindings`) rather
        // than cloning the assignment per support row.
        let mut scratch = env.clone();
        let memo = SlotMemo::default();
        self.eval_slot(arena, provider, ctx, &memo, &mut scratch, self.root, false)
            .map(|result| result.value.to_f64())
    }

    /// Evaluate over all posterior draws (`provider.n_draws()`), or a single
    /// empirical evaluation when `n_draws` is `None`.
    ///
    /// # Errors
    ///
    /// Provider / numeric failures.
    pub fn evaluate_batch(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
    ) -> Result<Vec<f64>, EvalError> {
        match provider.n_draws() {
            None => Ok(vec![self.evaluate(arena, provider, &EvalContext::default())?]),
            Some(n) => {
                let mut out = Vec::with_capacity(n);
                for draw in 0..n {
                    let ctx = EvalContext { draw: Some(draw) };
                    out.push(self.evaluate(arena, provider, &ctx)?);
                }
                Ok(out)
            }
        }
    }

    /// Evaluate `slot`, returning its value with the magnitude its rounding error scales with.
    ///
    /// `track` asks for that error scale. It is required below a ratio's denominator, where it
    /// decides whether the denominator is zero to working precision, and skipped elsewhere.
    ///
    /// A hoisted slot (see [`CompiledEvaluator::hoisted`]) is evaluated once per binding of its
    /// free variables and read back from `memo` when an enclosing fold re-enters it: the same
    /// computation on the same bindings, so the same bits.
    #[allow(clippy::too_many_arguments, reason = "Evaluation context plus the slot to evaluate")]
    fn eval_slot(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
        memo: &SlotMemo,
        env: &mut Assignment,
        slot: usize,
        track: bool,
    ) -> Result<Quantity, EvalError> {
        if !self.hoisted[slot] {
            return self.eval_op(arena, provider, ctx, memo, env, slot, track);
        }
        let bindings =
            self.free_vars[slot].iter().map(|v| env.get(*v).cloned()).collect::<Vec<_>>();
        let key = (slot, track, bindings);
        if let Some(value) = memo.borrow().get(&key) {
            return Ok(*value);
        }
        let value = self.eval_op(arena, provider, ctx, memo, env, slot, track)?;
        memo.borrow_mut().insert(key, value);
        Ok(value)
    }

    /// One evaluation of `slot`'s operation; see [`Self::eval_slot`].
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "One dispatch keeps every operation's value and error-scale rule together"
    )]
    fn eval_op(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
        memo: &SlotMemo,
        env: &mut Assignment,
        slot: usize,
        track: bool,
    ) -> Result<Quantity, EvalError> {
        // Density / scalar under `env`. Expectations and contrasts are scalars;
        // other ops are densities in the free variables bound by `env`.
        match &self.ops[slot] {
            EvalOp::Distribution {
                variables,
                conditioned_on,
                intervention,
                domain,
                population,
                regime,
            } => {
                let original = arena.intervention_assignments(*intervention);
                let mut assignments = std::borrow::Cow::Borrowed(original);
                if original.iter().any(super::InterventionAssignment::is_symbolic) {
                    for assignment in assignments.to_mut() {
                        if assignment.is_symbolic() {
                            assignment.value = env
                                .get(assignment.variable)
                                .filter(|v| v.as_f64().is_none_or(f64::is_finite))
                                .cloned()
                                .ok_or(EvalError::MissingBinding(assignment.variable))?;
                        }
                    }
                }
                let spec = FactorSpec {
                    variables: arena.var_set(*variables),
                    conditioned_on: arena.var_set(*conditioned_on),
                    intervention: &assignments,
                    domain: *domain,
                    population: arena.population(*population),
                    regime: *regime,
                };
                // Interventions bind targets; bind them into the shared
                // scratch assignment for the lookup, restored on exit.
                let density = with_scoped_bindings(
                    env,
                    spec.intervention.iter().map(|a| a.variable),
                    |env| {
                        for a in spec.intervention {
                            env.set(a.variable, a.value.clone());
                        }
                        provider.probability(&spec, env, ctx)
                    },
                )?;
                Ok(Quantity::leaf(density, track))
            }
            EvalOp::Kernel { body } => {
                self.eval_slot(arena, provider, ctx, memo, env, *body, track)
            }
            EvalOp::Product { children } => {
                let mut product = Quantity::ONE;
                // A factor whose cell is not in the table makes the product unknown unless
                // another factor is exactly zero: a zero weight on that context means the
                // cell is never reached and the term contributes nothing. Every other error
                // propagates at once.
                let mut missing = false;
                let mut zero = false;
                for &c in children.iter() {
                    match self.eval_slot(arena, provider, ctx, memo, env, c, track) {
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
            EvalOp::SumOut { variables, body } => {
                self.eval_sum_out(arena, provider, ctx, memo, env, *variables, *body, track)
            }
            EvalOp::IntegralOut { variables, body } => {
                self.eval_integral_out(arena, provider, ctx, memo, env, *variables, *body, track)
            }
            EvalOp::Ratio { numerator, denominator } => {
                let num = self.eval_slot(arena, provider, ctx, memo, env, *numerator, track)?;
                // The denominator always carries its error scale: a difference, a signed sum,
                // or a product containing one is zero to working precision when its terms agree
                // to rounding error, and dividing by that residue returns a huge, meaningless
                // estimate.
                let den = self.eval_slot(arena, provider, ctx, memo, env, *denominator, true)?;
                let Some(quotient) = num.divide(den, track) else {
                    return Err(provider.zero_denominator(arena, self.origins[slot], env));
                };
                if !quotient.value.to_f64().is_finite() {
                    return Err(EvalError::NonFiniteRatio);
                }
                Ok(quotient)
            }
            EvalOp::Expectation { function, distribution } => {
                with_scoped_bindings(env, [function.variable()], |env| {
                    env.remove(function.variable());
                    self.eval_expectation(
                        arena,
                        provider,
                        ctx,
                        memo,
                        env,
                        function.variable(),
                        *distribution,
                        track,
                    )
                })
            }
            EvalOp::Contrast { left, right, op } => {
                let l = self.eval_slot(arena, provider, ctx, memo, env, *left, track)?;
                let r = self.eval_slot(arena, provider, ctx, memo, env, *right, track)?;
                match op {
                    ContrastOp::Difference => Ok(l.difference(r, track)),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, reason = "Evaluation context plus the slot to fold")]
    fn eval_sum_out(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
        memo: &SlotMemo,
        env: &mut Assignment,
        variables: VarSetId,
        body: usize,
        track: bool,
    ) -> Result<Quantity, EvalError> {
        let vars = arena.var_set(variables);
        if vars.is_empty() {
            return self.eval_slot(arena, provider, ctx, memo, env, body, track);
        }
        let rows = provider.support(vars, ctx)?;
        fold_rows(env, vars, rows.iter().map(|row| (&**row, 1.0)), track, |env, _| {
            self.eval_slot(arena, provider, ctx, memo, env, body, track)
        })
    }

    #[allow(clippy::too_many_arguments, reason = "Evaluation context plus the slot to fold")]
    fn eval_integral_out(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
        memo: &SlotMemo,
        env: &mut Assignment,
        variables: VarSetId,
        body: usize,
        track: bool,
    ) -> Result<Quantity, EvalError> {
        let vars = arena.var_set(variables);
        if vars.is_empty() {
            return self.eval_slot(arena, provider, ctx, memo, env, body, track);
        }
        if let Some(nodes) = provider.quadrature(vars, ctx)? {
            return fold_rows(
                env,
                vars,
                nodes.iter().map(|(row, weight)| (&**row, *weight)),
                track,
                |env, weight| {
                    let value = self.eval_slot(arena, provider, ctx, memo, env, body, track)?;
                    Ok(Quantity::leaf(weight, track).times(value, track))
                },
            );
        }
        // Discrete / counting-measure fallback (IntegralOut ≡ SumOut).
        let rows = provider.support(vars, ctx).map_err(|e| match e {
            EvalError::EmptySupport(_) => EvalError::UnsupportedIntegralOut,
            other => other,
        })?;
        fold_rows(env, vars, rows.iter().map(|row| (&**row, 1.0)), track, |env, _| {
            self.eval_slot(arena, provider, ctx, memo, env, body, track)
        })
    }

    #[allow(clippy::too_many_arguments, reason = "Evaluation context plus the slot to fold")]
    fn eval_expectation(
        &self,
        arena: &CausalExprArena,
        provider: &dyn DistributionProvider,
        ctx: &EvalContext,
        memo: &SlotMemo,
        env: &mut Assignment,
        outcome_var: VariableId,
        distribution: usize,
        track: bool,
    ) -> Result<Quantity, EvalError> {
        // E[f | D] = Σ_{x ∈ support(free(D))} f(x) · dens(D, x)
        // Free variables per slot are precomputed at compile time; only the
        // env-dependent filtering happens per evaluation.
        // Only variables the density is a density *in* are integrated. A free variable
        // that occurs only behind a conditioning bar (or as a symbolic do-value) is a
        // parameter of the expectation: summing over it is not a mean, so it must be bound.
        let free = &self.free_vars[distribution];
        let random = &self.density_vars[distribution];
        if let Some(parameter) = free.iter().find(|v| env.get(**v).is_none() && !random.contains(v))
        {
            return Err(EvalError::MissingBinding(*parameter));
        }
        let mut enum_vars: Vec<VariableId> =
            free.iter().copied().filter(|v| env.get(*v).is_none()).collect();
        if !enum_vars.contains(&outcome_var) && env.get(outcome_var).is_none() {
            enum_vars.push(outcome_var);
        }
        enum_vars.sort_by_key(|v| v.raw());
        enum_vars.dedup();

        let weighted_outcome = |env: &mut Assignment| -> Result<Quantity, EvalError> {
            let dens = self.eval_slot(arena, provider, ctx, memo, env, distribution, track)?;
            let y = provider.outcome(outcome_var, env, ctx)?;
            Ok(Quantity::leaf(y, track).times(dens, track))
        };
        if enum_vars.is_empty() {
            return weighted_outcome(env);
        }

        let rows = provider.support(&enum_vars, ctx)?;
        fold_rows(env, &enum_vars, rows.iter().map(|row| (&**row, 1.0)), track, |env, _| {
            weighted_outcome(env)
        })
    }
}

/// Bind each support row over `vars` into the shared scratch assignment and accumulate
/// `term(env, weight)` with a compensated sum, restoring prior bindings on exit.
///
/// The one loop behind `SumOut`, both forms of `IntegralOut`, and `Expectation`: a row whose
/// length is not `vars.len()` is refused before anything is bound from it.
fn fold_rows<'r>(
    env: &mut Assignment,
    vars: &[VariableId],
    rows: impl IntoIterator<Item = (&'r [Value], f64)>,
    track: bool,
    mut term: impl FnMut(&mut Assignment, f64) -> Result<Quantity, EvalError>,
) -> Result<Quantity, EvalError> {
    with_scoped_bindings(env, vars.iter().copied(), |env| {
        let mut total = QuantitySum::new(track);
        for (row, weight) in rows {
            if row.len() != vars.len() {
                return Err(EvalError::SupportShape { expected: vars.len(), actual: row.len() });
            }
            for (&v, value) in vars.iter().zip(row) {
                env.set(v, value.clone());
            }
            total.add(term(env, weight)?);
        }
        Ok(total.total())
    })
}

/// Scopes with at most this many bound variables save their prior bindings inline.
const INLINE_SCOPE: usize = 4;

/// Run `f` against the shared scratch assignment, then restore any prior
/// bindings of `vars` (removing bindings that did not exist before).
///
/// Evaluation bindings are strictly stack-scoped — sum/integral/expectation
/// rows and intervention targets shadow outer bindings only for the duration
/// of the nested evaluation — so saving and restoring just those variables is
/// observationally identical to the previous clone-per-row scheme, without the
/// per-row `Assignment` clone. Restoration also runs on the error path so a
/// failed inner evaluation leaves the scratch assignment as it found it.
/// Saved bindings live in an inline buffer, so a scope allocates only when it binds more than
/// [`INLINE_SCOPE`] variables.
pub(crate) fn with_scoped_bindings<T>(
    env: &mut Assignment,
    vars: impl IntoIterator<Item = VariableId>,
    f: impl FnOnce(&mut Assignment) -> Result<T, EvalError>,
) -> Result<T, EvalError> {
    type Saved = (VariableId, Option<Value>);
    let mut inline: [Option<Saved>; INLINE_SCOPE] = [const { None }; INLINE_SCOPE];
    let mut spill: Vec<Saved> = Vec::new();
    let mut used = 0;
    for v in vars {
        let saved = (v, env.get(v).cloned());
        if used < INLINE_SCOPE {
            inline[used] = Some(saved);
            used += 1;
        } else {
            spill.push(saved);
        }
    }
    let result = f(env);
    for (v, prev) in inline.into_iter().flatten().chain(spill) {
        match prev {
            Some(value) => env.set(v, value),
            None => {
                env.remove(v);
            }
        }
    }
    result
}

fn compile_rec(
    arena: &CausalExprArena,
    id: ExprId,
    ops: &mut Vec<EvalOp>,
    expr_to_slot: &mut HashMap<u32, usize>,
) -> Result<usize, EvalError> {
    if let Some(&slot) = expr_to_slot.get(&id.raw()) {
        return Ok(slot);
    }
    let op = match arena.node(id) {
        ExprNode::Distribution {
            variables,
            conditioned_on,
            intervention,
            domain,
            population,
            regime,
        } => EvalOp::Distribution {
            variables: *variables,
            conditioned_on: *conditioned_on,
            intervention: *intervention,
            domain: *domain,
            population: *population,
            regime: *regime,
        },
        ExprNode::Kernel { body, .. } => {
            let compiled = compile_rec(arena, *body, ops, expr_to_slot)?;
            EvalOp::Kernel { body: compiled }
        }
        ExprNode::Product(list) => {
            let mut children = Vec::new();
            for &c in arena.list(*list) {
                children.push(compile_rec(arena, c, ops, expr_to_slot)?);
            }
            EvalOp::Product { children: Arc::from(children) }
        }
        ExprNode::SumOut { variables, expr } => {
            let body = compile_rec(arena, *expr, ops, expr_to_slot)?;
            EvalOp::SumOut { variables: *variables, body }
        }
        ExprNode::IntegralOut { variables, expr } => {
            let body = compile_rec(arena, *expr, ops, expr_to_slot)?;
            EvalOp::IntegralOut { variables: *variables, body }
        }
        ExprNode::Ratio { numerator, denominator } => {
            let n = compile_rec(arena, *numerator, ops, expr_to_slot)?;
            let d = compile_rec(arena, *denominator, ops, expr_to_slot)?;
            EvalOp::Ratio { numerator: n, denominator: d }
        }
        ExprNode::Expectation { function, distribution } => {
            let dist = compile_rec(arena, *distribution, ops, expr_to_slot)?;
            EvalOp::Expectation { function: *function, distribution: dist }
        }
        ExprNode::Contrast { left, right, op } => {
            let l = compile_rec(arena, *left, ops, expr_to_slot)?;
            let r = compile_rec(arena, *right, ops, expr_to_slot)?;
            EvalOp::Contrast { left: l, right: r, op: *op }
        }
    };
    let slot = ops.len();
    ops.push(op);
    expr_to_slot.insert(id.raw(), slot);
    Ok(slot)
}

/// Whether each slot is an aggregate an enclosing fold re-enters unchanged: a `SumOut`,
/// `IntegralOut` or `Expectation` with some variable, bound per row by a fold above it, that
/// is not free in it. Such a slot's value is the same for every row of that fold that agrees
/// on its free variables.
///
/// Slots are post-order, so a parent's index exceeds its children's: one backward pass carries
/// the row variables of every fold above a slot, over all of its parents.
fn compute_hoisted(
    ops: &[EvalOp],
    arena: &CausalExprArena,
    free_vars: &[Arc<[VariableId]>],
    density_vars: &[Arc<[VariableId]>],
) -> Vec<bool> {
    let mut above: Vec<Vec<VariableId>> = vec![Vec::new(); ops.len()];
    let mut hoisted = vec![false; ops.len()];
    for slot in (0..ops.len()).rev() {
        let mut inherited = std::mem::take(&mut above[slot]);
        inherited.sort_by_key(|v| v.raw());
        inherited.dedup();
        let aggregate = matches!(
            ops[slot],
            EvalOp::SumOut { .. } | EvalOp::IntegralOut { .. } | EvalOp::Expectation { .. }
        );
        hoisted[slot] = aggregate && inherited.iter().any(|v| !free_vars[slot].contains(v));
        // Variables this slot binds per row: a fold's own variables, or for an expectation
        // the variables its distribution is a density in and the outcome (any other free
        // variable of the distribution must already be bound).
        let mut rows = inherited;
        match &ops[slot] {
            EvalOp::SumOut { variables, .. } | EvalOp::IntegralOut { variables, .. } => {
                rows.extend_from_slice(arena.var_set(*variables));
            }
            EvalOp::Expectation { function, distribution } => {
                rows.extend_from_slice(&density_vars[*distribution]);
                rows.push(function.variable());
            }
            _ => {}
        }
        let mut pass = |child: usize| above[child].extend_from_slice(&rows);
        match &ops[slot] {
            EvalOp::Distribution { .. } => {}
            EvalOp::Kernel { body }
            | EvalOp::SumOut { body, .. }
            | EvalOp::IntegralOut { body, .. } => pass(*body),
            EvalOp::Expectation { distribution, .. } => pass(*distribution),
            EvalOp::Product { children } => children.iter().for_each(|&c| pass(c)),
            EvalOp::Ratio { numerator: a, denominator: b }
            | EvalOp::Contrast { left: a, right: b, .. } => {
                pass(*a);
                pass(*b);
            }
        }
    }
    hoisted
}

/// Per-slot variables the slot is a density in (sorted, deduplicated): the `variables`
/// position of its factors, less what is summed or integrated out. A ratio is a density in
/// its numerator's variables. Expectations and contrasts are scalars.
fn compute_density_vars(ops: &[EvalOp], arena: &CausalExprArena) -> Vec<Arc<[VariableId]>> {
    let mut out: Vec<Arc<[VariableId]>> = Vec::with_capacity(ops.len());
    for op in ops {
        let mut vars: Vec<VariableId> = match op {
            EvalOp::Distribution { variables, .. } => {
                out.push(Arc::clone(&arena.var_sets[variables.raw() as usize]));
                continue;
            }
            EvalOp::Kernel { body } => {
                out.push(Arc::clone(&out[*body]));
                continue;
            }
            EvalOp::Product { children } => {
                children.iter().flat_map(|&c| out[c].iter().copied()).collect()
            }
            EvalOp::SumOut { variables, body } | EvalOp::IntegralOut { variables, body } => {
                let bound = arena.var_set(*variables);
                out[*body].iter().copied().filter(|v| !bound.contains(v)).collect()
            }
            EvalOp::Ratio { numerator, .. } => {
                out.push(Arc::clone(&out[*numerator]));
                continue;
            }
            EvalOp::Expectation { .. } | EvalOp::Contrast { .. } => Vec::new(),
        };
        vars.sort_by_key(|v| v.raw());
        vars.dedup();
        out.push(Arc::from(vars));
    }
    out
}

/// Per-slot free variables (sorted, deduplicated), computed once per compile.
///
/// Slots are emitted post-order by `compile_rec`, so every child index is
/// smaller than its parent's and a single forward pass suffices.
///
/// Distribution slots use the same free-coordinate rule as simplification.
fn compute_free_vars(ops: &[EvalOp], arena: &CausalExprArena) -> Vec<Arc<[VariableId]>> {
    let mut out: Vec<Arc<[VariableId]>> = Vec::with_capacity(ops.len());
    for op in ops {
        let mut vars: Vec<VariableId> = match op {
            EvalOp::Distribution { variables, conditioned_on, intervention, .. } => {
                out.push(crate::simplify::distribution_free_vars(
                    arena,
                    *variables,
                    *conditioned_on,
                    *intervention,
                ));
                continue;
            }
            EvalOp::Kernel { body } => {
                out.push(Arc::clone(&out[*body]));
                continue;
            }
            EvalOp::Product { children } => {
                children.iter().flat_map(|&c| out[c].iter().copied()).collect()
            }
            EvalOp::SumOut { variables, body } | EvalOp::IntegralOut { variables, body } => {
                let bound = arena.var_set(*variables);
                out[*body].iter().copied().filter(|v| !bound.contains(v)).collect()
            }
            EvalOp::Ratio { numerator, denominator } => {
                out[*numerator].iter().chain(out[*denominator].iter()).copied().collect()
            }
            EvalOp::Expectation { function, distribution } => {
                out[*distribution].iter().copied().filter(|v| *v != function.variable()).collect()
            }
            EvalOp::Contrast { left, right, .. } => {
                out[*left].iter().chain(out[*right].iter()).copied().collect()
            }
        };
        vars.sort_by_key(|v| v.raw());
        vars.dedup();
        out.push(Arc::from(vars));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{EmpiricalTableProvider, PosteriorDrawProvider};
    use crate::{InterventionAssignment, OutcomeExprId, SimplifyError};
    use antecedent_core::Value;

    use crate::test_variable as v;

    fn f(x: f64) -> Value {
        Value::f64(x)
    }

    /// Binary confounder Z, binary Y; backdoor ATE = 0.45.
    fn backdoor_provider(t: VariableId, y: VariableId, z: VariableId) -> EmpiricalTableProvider {
        let mut p = EmpiricalTableProvider::new();
        p.set_domain(z, [f(0.0), f(1.0)]);
        p.set_domain(y, [f(0.0), f(1.0)]);
        p.set_domain(t, [f(0.0), f(1.0)]);

        // P(Z)
        for (zval, prob) in [(0.0, 0.5), (1.0, 0.5)] {
            let spec = FactorSpec {
                variables: &[z],
                conditioned_on: &[],
                intervention: &[],
                domain: DomainRef::Observational,
                population: "",
                regime: None,
            };
            let assign = Assignment::from_pairs([(z, f(zval))]);
            p.insert_probability(&spec, &assign, prob).unwrap();
        }

        // P(Y | Z, do(T=t)) = P(Y | T=t, Z) under backdoor.
        // E[Y|T=1,Z=0]=0.8, E[Y|T=1,Z=1]=0.6, E[Y|T=0,Z=0]=0.3, E[Y|T=0,Z=1]=0.2
        let ey = |tlev: f64, zlev: f64| -> f64 {
            match (tlev.to_bits(), zlev.to_bits()) {
                (t, z) if t == 1.0f64.to_bits() && z == 0.0f64.to_bits() => 0.8,
                (t, z) if t == 1.0f64.to_bits() && z == 1.0f64.to_bits() => 0.6,
                (t, z) if t == 0.0f64.to_bits() && z == 0.0f64.to_bits() => 0.3,
                (t, z) if t == 0.0f64.to_bits() && z == 1.0f64.to_bits() => 0.2,
                _ => panic!("bad levels"),
            }
        };
        for tlev in [0.0, 1.0] {
            let interv = [InterventionAssignment { variable: t, value: f(tlev) }];
            for zlev in [0.0, 1.0] {
                let p_y1 = ey(tlev, zlev);
                for (yval, prob) in [(1.0, p_y1), (0.0, 1.0 - p_y1)] {
                    let spec = FactorSpec {
                        variables: &[y],
                        conditioned_on: &[z],
                        intervention: &interv,
                        domain: DomainRef::Interventional,
                        population: "",
                        regime: None,
                    };
                    let assign = Assignment::from_pairs([(y, f(yval)), (z, f(zlev))]);
                    p.insert_probability(&spec, &assign, prob).unwrap();
                }
            }
        }
        p
    }

    #[test]
    fn backdoor_ate_matches_closed_form_is_stable_and_survives_simplify() {
        let mut arena = CausalExprArena::new();
        let t = v(0);
        let y = v(1);
        let z = v(2);
        let expr = arena.backdoor_ate(t, y, &[z], f(1.0), f(0.0));
        let provider = backdoor_provider(t, y, z);
        let compiled = arena.compile(expr).unwrap();
        let ate = compiled.evaluate(&arena, &provider, &EvalContext::default()).unwrap();
        assert!((ate - 0.45).abs() < 1e-12, "ate={ate}");

        // Support memoization and the shared scratch assignment must leave repeated
        // evaluations bitwise identical (nested SumOut + Expectation exercise both caches).
        for call in 2..=3 {
            let again = compiled.evaluate(&arena, &provider, &EvalContext::default()).unwrap();
            assert_eq!(ate.to_bits(), again.to_bits(), "call {call} differs from the first");
        }

        // Simplification preserves the evaluated value.
        let simplified = arena.simplify(expr).unwrap();
        let after = arena
            .compile(simplified)
            .unwrap()
            .evaluate(&arena, &provider, &EvalContext::default())
            .unwrap();
        assert!((ate - after).abs() < 1e-12, "before={ate} after={after}");
        assert!((after - 0.45).abs() < 1e-12, "after={after}");
    }

    /// `E[Y | do(T=1), z]` keeps `z` free. Evaluating it without a value for `z` must be
    /// refused: enumerating `z` inside the expectation would return
    /// `E[Y|do(1),z=0] + E[Y|do(1),z=1] = 1.4`, which is not a mean of anything.
    #[test]
    fn unbound_free_variable_is_refused_not_summed() {
        let mut arena = CausalExprArena::new();
        let (t, y, z) = (v(0), v(1), v(2));
        let ys = arena.intern_var_set([y]);
        let zs = arena.intern_var_set([z]);
        let do_t = arena.intern_intervention_assignments([InterventionAssignment {
            variable: t,
            value: f(1.0),
        }]);
        let conditional = arena.intern_distribution(ys, zs, do_t, DomainRef::Interventional);
        let expr = arena.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(y),
            distribution: conditional,
        });
        let provider = backdoor_provider(t, y, z);
        let compiled = arena.compile(expr).unwrap();
        let ctx = EvalContext::default();
        assert_eq!(compiled.evaluate(&arena, &provider, &ctx), Err(EvalError::MissingBinding(z)));
        for (level, expected) in [(0.0, 0.8), (1.0, 0.6)] {
            let env = Assignment::from_pairs([(z, f(level))]);
            let value = compiled.evaluate_with(&arena, &provider, &ctx, &env).unwrap();
            assert!((value - expected).abs() < 1e-12, "z={level}: {value}");
        }
    }

    #[test]
    fn substitute_refuses_to_rename_the_outcome_of_a_backdoor_ate() {
        let mut arena = CausalExprArena::new();
        let t = v(0);
        let y = v(1);
        let z = v(2);
        let expr = arena.backdoor_ate(t, y, &[z], f(1.0), f(0.0));
        let y2 = v(7);
        assert!(arena.substitute(expr, &[(y, y2)]).is_err());
    }

    /// Empty adjustment (second Z set): simplify must preserve numeric eval.
    #[test]
    fn simplify_preserves_backdoor_empty_evaluation() {
        fn assert_simplify_preserves(
            arena: &mut CausalExprArena,
            expr: ExprId,
            provider: &EmpiricalTableProvider,
            expected: f64,
            label: &str,
        ) {
            let before = arena
                .compile(expr)
                .unwrap()
                .evaluate(arena, provider, &EvalContext::default())
                .unwrap();
            let simplified = arena.simplify(expr).unwrap();
            let after = arena
                .compile(simplified)
                .unwrap()
                .evaluate(arena, provider, &EvalContext::default())
                .unwrap();
            assert!((before - after).abs() < 1e-12, "{label}: before={before} after={after}");
            assert!((after - expected).abs() < 1e-12, "{label}: after={after}");
        }

        // Backdoor with empty Z: E[Y|do(1)]=0.7, E[Y|do(0)]=0.2 → ATE = 0.5.
        // Exercises simplify.empty_sum_out / singleton product on the adjustment set.
        let mut arena = CausalExprArena::new();
        let t = v(0);
        let y = v(1);
        let expr = arena.backdoor_ate(t, y, &[], f(1.0), f(0.0));
        let mut p = EmpiricalTableProvider::new();
        p.set_domain(y, [f(0.0), f(1.0)]);
        p.set_domain(t, [f(0.0), f(1.0)]);
        // Vacuous P(∅) factor from empty adjustment marginal.
        let empty_spec = FactorSpec {
            variables: &[],
            conditioned_on: &[],
            intervention: &[],
            domain: DomainRef::Observational,
            population: "",
            regime: None,
        };
        p.insert_probability(&empty_spec, &Assignment::from_pairs([]), 1.0).unwrap();
        for tlev in [0.0, 1.0] {
            let ey = if (tlev - 1.0_f64).abs() < f64::EPSILON { 0.7 } else { 0.2 };
            let interv = [InterventionAssignment { variable: t, value: f(tlev) }];
            for (yval, prob) in [(1.0, ey), (0.0, 1.0 - ey)] {
                let spec = FactorSpec {
                    variables: &[y],
                    conditioned_on: &[],
                    intervention: &interv,
                    domain: DomainRef::Interventional,
                    population: "",
                    regime: None,
                };
                p.insert_probability(&spec, &Assignment::from_pairs([(y, f(yval))]), prob).unwrap();
            }
        }
        assert_simplify_preserves(&mut arena, expr, &p, 0.5, "backdoor_empty_z");
    }

    #[test]
    fn shallow_frontdoor_evaluates() {
        // Minimal front-door: T→M→Y with no hidden confounding encoded in tables.
        // P(M|T=t); P(Y|M,T'); P(T').
        let mut arena = CausalExprArena::new();
        let t = v(0);
        let y = v(1);
        let m = v(2);
        let expr = arena.frontdoor_ate(t, y, &[m], f(1.0), f(0.0));

        let mut p = EmpiricalTableProvider::new();
        p.set_domain(t, [f(0.0), f(1.0)]);
        p.set_domain(y, [f(0.0), f(1.0)]);
        p.set_domain(m, [f(0.0), f(1.0)]);

        // P(T')
        for (tval, prob) in [(0.0, 0.5), (1.0, 0.5)] {
            let spec = FactorSpec {
                variables: &[t],
                conditioned_on: &[],
                intervention: &[],
                domain: DomainRef::Observational,
                population: "",
                regime: None,
            };
            p.insert_probability(&spec, &Assignment::from_pairs([(t, f(tval))]), prob).unwrap();
        }

        // P(M | T=t): P(M=1|T=1)=0.7, P(M=1|T=0)=0.3 (FD condition 2).
        for tlev in [0.0, 1.0] {
            let pm1 = if (tlev - 1.0_f64).abs() < f64::EPSILON { 0.7 } else { 0.3 };
            let interv = [InterventionAssignment { variable: t, value: f(tlev) }];
            for (mval, prob) in [(1.0, pm1), (0.0, 1.0 - pm1)] {
                let spec = FactorSpec {
                    variables: &[m],
                    conditioned_on: &[t],
                    intervention: &interv,
                    domain: DomainRef::Observational,
                    population: "",
                    regime: None,
                };
                p.insert_probability(
                    &spec,
                    &Assignment::from_pairs([(m, f(mval)), (t, f(tlev))]),
                    prob,
                )
                .unwrap();
            }
        }

        // P(Y | M, T'): E[Y|M=1,*]=0.9, E[Y|M=0,*]=0.1 (T' irrelevant)
        // Arena sorts m_and_t as [t, m] when t.raw() < m.raw().
        for tlev in [0.0, 1.0] {
            for mlev in [0.0, 1.0] {
                let py1 = if (mlev - 1.0_f64).abs() < f64::EPSILON { 0.9 } else { 0.1 };
                for (yval, prob) in [(1.0, py1), (0.0, 1.0 - py1)] {
                    let spec = FactorSpec {
                        variables: &[y],
                        conditioned_on: &[t, m],
                        intervention: &[],
                        domain: DomainRef::Observational,
                        population: "",
                        regime: None,
                    };
                    let assign = Assignment::from_pairs([(y, f(yval)), (m, f(mlev)), (t, f(tlev))]);
                    p.insert_probability(&spec, &assign, prob).unwrap();
                }
            }
        }

        // Front-door: E[Y|do(T=t)] = Σ_m P(m|t) Σ_t' P(y|m,t') P(t')
        // With P(Y|M) independent of T': E[Y|do(T=1)] = 0.7*0.9 + 0.3*0.1 = 0.66
        // E[Y|do(T=0)] = 0.3*0.9 + 0.7*0.1 = 0.34
        // ATE = 0.32
        let compiled = arena.compile(expr).unwrap();
        let ate = compiled.evaluate(&arena, &p, &EvalContext::default()).unwrap();
        assert!((ate - 0.32).abs() < 1e-12, "ate={ate}");

        let simplified = arena.simplify(expr).unwrap();
        let ate2 = arena
            .compile(simplified)
            .unwrap()
            .evaluate(&arena, &p, &EvalContext::default())
            .unwrap();
        assert!((ate - ate2).abs() < 1e-12);
    }

    #[test]
    fn discrete_integral_out_matches_sum_out() {
        let mut arena = CausalExprArena::new();
        let empty = arena.empty_var_set();
        let empty_i = arena.empty_intervention_set();
        let z = v(0);
        let zset = arena.intern_var_set([z]);
        let dist = arena.intern_distribution(zset, empty, empty_i, DomainRef::Observational);
        let sum = arena.intern(ExprNode::SumOut { variables: zset, expr: dist });
        let integ = arena.intern(ExprNode::IntegralOut { variables: zset, expr: dist });

        let mut p = EmpiricalTableProvider::new();
        p.set_domain(z, [f(0.0), f(1.0)]);
        for (zval, prob) in [(0.0, 0.3), (1.0, 0.7)] {
            let spec = FactorSpec {
                variables: &[z],
                conditioned_on: &[],
                intervention: &[],
                domain: DomainRef::Observational,
                population: "",
                regime: None,
            };
            p.insert_probability(&spec, &Assignment::from_pairs([(z, f(zval))]), prob).unwrap();
        }
        let s = arena.compile(sum).unwrap().evaluate(&arena, &p, &EvalContext::default()).unwrap();
        let i =
            arena.compile(integ).unwrap().evaluate(&arena, &p, &EvalContext::default()).unwrap();
        assert!((s - 1.0).abs() < 1e-12);
        assert!((i - s).abs() < 1e-12);
    }

    #[test]
    fn gaussian_integral_out_normalizes_single_and_nested() {
        use crate::provider::GaussianDensityProvider;
        // Single: ∫ φ over x.
        {
            let mut arena = CausalExprArena::new();
            let empty = arena.empty_var_set();
            let empty_i = arena.empty_intervention_set();
            let x = v(0);
            let xset = arena.intern_var_set([x]);
            let dist = arena.intern_distribution(xset, empty, empty_i, DomainRef::Observational);
            let integ = arena.intern(ExprNode::IntegralOut { variables: xset, expr: dist });
            let mut p = GaussianDensityProvider::new();
            p.set_gaussian(x, 0.0, 1.0).unwrap();
            let mass = arena
                .compile(integ)
                .unwrap()
                .evaluate(&arena, &p, &EvalContext::default())
                .unwrap();
            assert!((mass - 1.0).abs() < 1e-6, "single: ∫ φ = {mass}");
        }
        // Nested: ∫∫ of a product Gaussian over x then y.
        {
            let mut arena = CausalExprArena::new();
            let empty = arena.empty_var_set();
            let empty_i = arena.empty_intervention_set();
            let x = v(0);
            let y = v(1);
            let xset = arena.intern_var_set([x]);
            let yset = arena.intern_var_set([y]);
            let both = arena.intern_var_set([x, y]);
            let dist = arena.intern_distribution(both, empty, empty_i, DomainRef::Observational);
            let inner = arena.intern(ExprNode::IntegralOut { variables: yset, expr: dist });
            let outer = arena.intern(ExprNode::IntegralOut { variables: xset, expr: inner });
            let mut p = GaussianDensityProvider::new();
            p.set_gaussian(x, 1.0, 0.25).unwrap();
            p.set_gaussian(y, -0.5, 4.0).unwrap();
            let mass = arena
                .compile(outer)
                .unwrap()
                .evaluate(&arena, &p, &EvalContext::default())
                .unwrap();
            assert!((mass - 1.0).abs() < 1e-5, "nested: ∬ φ = {mass}");
        }
    }

    #[test]
    fn posterior_evaluate_batch() {
        let mut arena = CausalExprArena::new();
        let t = v(0);
        let y = v(1);
        let z = v(2);
        let expr = arena.backdoor_ate(t, y, &[z], f(1.0), f(0.0));

        let draw0 = backdoor_provider(t, y, z);
        // Perturb P(Z) in draw1 so ATE still 0.45 if conditionals unchanged...
        // Actually change E[Y|T=1,Z=*] so ATE differs.
        let mut draw1 = EmpiricalTableProvider::new();
        draw1.set_domain(z, [f(0.0), f(1.0)]);
        draw1.set_domain(y, [f(0.0), f(1.0)]);
        draw1.set_domain(t, [f(0.0), f(1.0)]);
        for (zval, prob) in [(0.0, 0.5), (1.0, 0.5)] {
            let spec = FactorSpec {
                variables: &[z],
                conditioned_on: &[],
                intervention: &[],
                domain: DomainRef::Observational,
                population: "",
                regime: None,
            };
            draw1.insert_probability(&spec, &Assignment::from_pairs([(z, f(zval))]), prob).unwrap();
        }
        // E[Y|T=1,*]=1.0, E[Y|T=0,*]=0.0 → ATE = 1.0
        for tlev in [0.0, 1.0] {
            let interv = [InterventionAssignment { variable: t, value: f(tlev) }];
            let py1 = tlev;
            for zlev in [0.0, 1.0] {
                for (yval, prob) in [(1.0, py1), (0.0, 1.0 - py1)] {
                    let spec = FactorSpec {
                        variables: &[y],
                        conditioned_on: &[z],
                        intervention: &interv,
                        domain: DomainRef::Interventional,
                        population: "",
                        regime: None,
                    };
                    draw1
                        .insert_probability(
                            &spec,
                            &Assignment::from_pairs([(y, f(yval)), (z, f(zlev))]),
                            prob,
                        )
                        .unwrap();
                }
            }
        }

        let posterior = PosteriorDrawProvider::from_draws(vec![draw0, draw1]);
        let compiled = arena.compile(expr).unwrap();
        let batch = compiled.evaluate_batch(&arena, &posterior).unwrap();
        assert_eq!(batch.len(), 2);
        assert!((batch[0] - 0.45).abs() < 1e-12, "draw0={}", batch[0]);
        assert!((batch[1] - 1.0).abs() < 1e-12, "draw1={}", batch[1]);

        let single0 =
            compiled.evaluate(&arena, &posterior, &EvalContext { draw: Some(0) }).unwrap();
        let single1 =
            compiled.evaluate(&arena, &posterior, &EvalContext { draw: Some(1) }).unwrap();
        assert!((single0 - batch[0]).abs() < 1e-15);
        assert!((single1 - batch[1]).abs() < 1e-15);
    }

    #[test]
    fn expectation_of_simple_marginal() {
        let mut arena = CausalExprArena::new();
        let y = v(0);
        let yset = arena.intern_var_set([y]);
        let empty = arena.empty_var_set();
        let empty_i = arena.empty_intervention_set();
        let dist = arena.intern_distribution(yset, empty, empty_i, DomainRef::Observational);
        let exp = arena.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(y),
            distribution: dist,
        });

        let mut p = EmpiricalTableProvider::new();
        p.set_domain(y, [f(0.0), f(2.0)]);
        let spec = FactorSpec {
            variables: &[y],
            conditioned_on: &[],
            intervention: &[],
            domain: DomainRef::Observational,
            population: "",
            regime: None,
        };
        p.insert_probability(&spec, &Assignment::from_pairs([(y, f(0.0))]), 0.25).unwrap();
        p.insert_probability(&spec, &Assignment::from_pairs([(y, f(2.0))]), 0.75).unwrap();

        let val =
            arena.compile(exp).unwrap().evaluate(&arena, &p, &EvalContext::default()).unwrap();
        // 0*0.25 + 2*0.75 = 1.5
        assert!((val - 1.5).abs() < 1e-12);
    }

    #[test]
    fn scoped_intervention_binding_restores_between_siblings() {
        // SumOut_z Product[ P(· | z, do(z:=1)), P(z) ]: the first factor binds
        // z:=1 for its own lookup only; the sibling P(z) must still see the
        // row's z. Correct scoping gives Σ_z 0.5 · P(z) = 0.5; a leaked
        // binding would give 0.5 · P(z=1) per row = 0.7.
        let mut arena = CausalExprArena::new();
        let z = v(0);
        let zset = arena.intern_var_set([z]);
        let empty = arena.empty_var_set();
        let empty_i = arena.empty_intervention_set();
        let do_z1 = arena.intern_intervention_assignments([InterventionAssignment {
            variable: z,
            value: f(1.0),
        }]);
        let shadowed = arena.intern_distribution(empty, zset, do_z1, DomainRef::Observational);
        let z_marginal = arena.intern_distribution(zset, empty, empty_i, DomainRef::Observational);
        let product = {
            let list = arena.intern_list([shadowed, z_marginal]);
            arena.intern(ExprNode::Product(list))
        };
        let sum = arena.intern(ExprNode::SumOut { variables: zset, expr: product });

        let mut p = EmpiricalTableProvider::new();
        p.set_domain(z, [f(0.0), f(1.0)]);
        let interv = [InterventionAssignment { variable: z, value: f(1.0) }];
        let shadow_spec = FactorSpec {
            variables: &[],
            conditioned_on: &[z],
            intervention: &interv,
            domain: DomainRef::Observational,
            population: "",
            regime: None,
        };
        p.insert_probability(&shadow_spec, &Assignment::from_pairs([(z, f(1.0))]), 0.5).unwrap();
        let marg_spec = FactorSpec {
            variables: &[z],
            conditioned_on: &[],
            intervention: &[],
            domain: DomainRef::Observational,
            population: "",
            regime: None,
        };
        p.insert_probability(&marg_spec, &Assignment::from_pairs([(z, f(0.0))]), 0.3).unwrap();
        p.insert_probability(&marg_spec, &Assignment::from_pairs([(z, f(1.0))]), 0.7).unwrap();

        let lowered = arena.simplify(sum).unwrap();
        for root in [sum, lowered] {
            let val =
                arena.compile(root).unwrap().evaluate(&arena, &p, &EvalContext::default()).unwrap();
            assert!((val - 0.5).abs() < 1e-12, "val={val}");
        }
    }

    #[test]
    fn a_zero_weight_context_with_no_table_entry_contributes_nothing() {
        // Σ_{z,y} P(y | z) P(z) with P(z=1) = 0 and no row of z = 1 at all: the cell
        // P(y | z=1) is not estimable, but its weight is exactly zero, so the term is zero and
        // the sum is the z = 0 term, 1.0. The missing factor is listed first on purpose.
        let mut arena = CausalExprArena::new();
        let (y, z) = (v(0), v(1));
        let yset = arena.intern_var_set([y]);
        let zset = arena.intern_var_set([z]);
        let yzset = arena.intern_var_set([y, z]);
        let empty = arena.empty_var_set();
        let empty_i = arena.empty_intervention_set();
        let y_given_z = arena.intern_distribution(yset, zset, empty_i, DomainRef::Observational);
        let z_marginal = arena.intern_distribution(zset, empty, empty_i, DomainRef::Observational);
        let list = arena.intern_list([y_given_z, z_marginal]);
        let product = arena.intern(ExprNode::Product(list));
        let sum = arena.intern(ExprNode::SumOut { variables: yzset, expr: product });

        let mut p = EmpiricalTableProvider::new();
        p.set_domain(y, [f(0.0), f(1.0)]);
        p.set_domain(z, [f(0.0), f(1.0)]);
        let cond_spec = FactorSpec {
            variables: &[y],
            conditioned_on: &[z],
            intervention: &[],
            domain: DomainRef::Observational,
            population: "",
            regime: None,
        };
        for (level, probability) in [(0.0, 0.25), (1.0, 0.75)] {
            p.insert_probability(
                &cond_spec,
                &Assignment::from_pairs([(y, f(level)), (z, f(0.0))]),
                probability,
            )
            .unwrap();
        }
        let marg_spec = FactorSpec {
            variables: &[z],
            conditioned_on: &[],
            intervention: &[],
            domain: DomainRef::Observational,
            population: "",
            regime: None,
        };
        p.insert_probability(&marg_spec, &Assignment::from_pairs([(z, f(0.0))]), 1.0).unwrap();
        p.insert_probability(&marg_spec, &Assignment::from_pairs([(z, f(1.0))]), 0.0).unwrap();
        // A positive weight on the unobserved context still refuses.
        let mut positive = p.clone();
        positive
            .insert_probability(&marg_spec, &Assignment::from_pairs([(z, f(1.0))]), 0.5)
            .unwrap();
        let lowered = arena.simplify(sum).unwrap();
        for root in [sum, lowered] {
            let executable = arena.compile(root).unwrap();
            assert_eq!(executable.evaluate_batch(&arena, &p), Ok(vec![1.0]));
            assert_eq!(
                executable.evaluate_batch(&arena, &positive),
                Err(EvalError::MissingTableEntry)
            );
        }
    }

    #[test]
    fn nested_binders_keep_their_provider_calls_in_the_executable() {
        struct SeparateDomains(EmpiricalTableProvider);

        impl DistributionProvider for SeparateDomains {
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
                variables: &[VariableId],
                ctx: &EvalContext,
            ) -> Result<Arc<[Arc<[Value]>]>, EvalError> {
                if variables.len() != 1 {
                    return Err(EvalError::InvalidParameter("joint support is unavailable"));
                }
                self.0.support(variables, ctx)
            }

            fn quadrature(
                &self,
                variables: &[VariableId],
                _: &EvalContext,
            ) -> Result<Option<crate::provider::QuadratureNodes>, EvalError> {
                assert!(!variables.is_empty());
                Ok(None)
            }

            fn outcome(
                &self,
                variable: VariableId,
                assignment: &Assignment,
                ctx: &EvalContext,
            ) -> Result<f64, EvalError> {
                self.0.outcome(variable, assignment, ctx)
            }

            fn n_draws(&self) -> Option<usize> {
                None
            }
        }

        let (x, y) = (v(0), v(1));
        let mut arena = CausalExprArena::new();
        let xs = arena.intern_var_set([x]);
        let ys = arena.intern_var_set([y]);
        let xy = arena.intern_var_set([x, y]);
        let empty = arena.empty_var_set();
        let empty_intervention = arena.empty_intervention_set();
        let joint =
            arena.intern_distribution(xy, empty, empty_intervention, DomainRef::Observational);
        let mut backing = EmpiricalTableProvider::new();
        backing.set_domain(x, [f(1.0)]);
        backing.set_domain(y, [f(2.0)]);
        backing
            .insert_probability(
                &FactorSpec {
                    variables: &[x, y],
                    conditioned_on: &[],
                    intervention: &[],
                    domain: DomainRef::Observational,
                    population: "",
                    regime: None,
                },
                &Assignment::from_pairs([(x, f(1.0)), (y, f(2.0))]),
                0.75,
            )
            .unwrap();
        let provider = SeparateDomains(backing);
        for integral in [false, true] {
            let bind = |variables, expr| {
                if integral {
                    ExprNode::IntegralOut { variables, expr }
                } else {
                    ExprNode::SumOut { variables, expr }
                }
            };
            let inner = arena.intern(bind(ys, joint));
            let original = arena.intern(bind(xs, inner));
            let lowered = arena.simplify(original).unwrap();
            let wrapped = arena.intern(bind(empty, original));
            assert_eq!(arena.simplify(wrapped).unwrap(), lowered);
            for root in [wrapped, original, lowered] {
                let program = arena.compile(root).unwrap();
                assert_eq!(program.evaluate_batch(&arena, &provider), Ok(vec![0.75]));
                assert_eq!(program.evaluate_batch(&arena, &provider.0), Ok(vec![0.75]));
            }
            // One joint support call is not the two scoped calls. Simplification keeps them apart.
            let merged = arena.intern(bind(xy, joint));
            assert_eq!(lowered, original);
            assert_ne!(lowered, merged);
            assert_eq!(
                arena.compile(merged).unwrap().evaluate_batch(&arena, &provider),
                Err(EvalError::InvalidParameter("joint support is unavailable")),
            );
        }
    }

    #[test]
    fn an_underflowed_positive_factor_cannot_hide_a_missing_table_entry() {
        let mut arena = CausalExprArena::new();
        let empty = arena.empty_var_set();
        let empty_i = arena.empty_intervention_set();
        let mut provider = EmpiricalTableProvider::new();
        let mut factors = Vec::new();
        let mut env = Assignment::new();
        for id in 0..3 {
            let variable = v(id);
            let variables = arena.intern_var_set([variable]);
            factors.push(arena.intern_distribution(
                variables,
                empty,
                empty_i,
                DomainRef::Observational,
            ));
            env.set(variable, f(0.0));
            if id < 2 {
                let spec = FactorSpec {
                    variables: &[variable],
                    conditioned_on: &[],
                    intervention: &[],
                    domain: DomainRef::Observational,
                    population: "",
                    regime: None,
                };
                provider.insert_probability(&spec, &env, 1e-200).unwrap();
            }
        }
        // This inner product is positive in the evaluator's extended arithmetic, even
        // though converting 1e-400 to f64 rounds to zero. Its context is still reachable.
        let inner_list = arena.intern_list([factors[0], factors[1]]);
        let inner = arena.intern(ExprNode::Product(inner_list));
        for children in [[factors[2], inner], [inner, factors[2]]] {
            let list = arena.intern_list(children);
            let product = arena.intern(ExprNode::Product(list));
            // Normalizing by the same tiny context makes the suppressed missing factor
            // observable as the bogus answer 1, rather than an underflowed final answer.
            let ratio = arena.intern(ExprNode::Ratio { numerator: product, denominator: inner });
            let result = arena.compile(ratio).unwrap().evaluate_with(
                &arena,
                &provider,
                &EvalContext::default(),
                &env,
            );
            assert_eq!(result, Err(EvalError::MissingTableEntry));
        }
    }

    #[test]
    fn expectation_respects_env_bound_conditioning() {
        // E[Y | z] with z pre-bound in the environment: the compile-time
        // free-variable set of the distribution slot is filtered against the
        // environment, so only Y is enumerated and the bound z selects the
        // right conditional column.
        let mut arena = CausalExprArena::new();
        let y = v(0);
        let z = v(1);
        let yset = arena.intern_var_set([y]);
        let zset = arena.intern_var_set([z]);
        let empty_i = arena.empty_intervention_set();
        let dist = arena.intern_distribution(yset, zset, empty_i, DomainRef::Observational);
        let exp = arena.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(y),
            distribution: dist,
        });

        let mut p = EmpiricalTableProvider::new();
        p.set_domain(y, [f(0.0), f(2.0)]);
        p.set_domain(z, [f(0.0), f(1.0)]);
        let spec = FactorSpec {
            variables: &[y],
            conditioned_on: &[z],
            intervention: &[],
            domain: DomainRef::Observational,
            population: "",
            regime: None,
        };
        for (yv, zv, prob) in [(0.0, 0.0, 0.25), (2.0, 0.0, 0.75), (0.0, 1.0, 1.0), (2.0, 1.0, 0.0)]
        {
            p.insert_probability(&spec, &Assignment::from_pairs([(y, f(yv)), (z, f(zv))]), prob)
                .unwrap();
        }
        let compiled = arena.compile(exp).unwrap();
        let env0 = Assignment::from_pairs([(z, f(0.0))]);
        let e0 = compiled.evaluate_with(&arena, &p, &EvalContext::default(), &env0).unwrap();
        assert!((e0 - 1.5).abs() < 1e-12, "E[Y|z=0]={e0}");
        let env1 = Assignment::from_pairs([(z, f(1.0))]);
        let e1 = compiled.evaluate_with(&arena, &p, &EvalContext::default(), &env1).unwrap();
        assert!(e1.abs() < 1e-12, "E[Y|z=1]={e1}");
        // The caller's environment is never mutated by evaluation.
        assert_eq!(env0.entries(), &[(z, f(0.0))]);
    }

    #[test]
    fn ratio_evaluation_refuses_zero_and_overflowing_denominators() {
        // `EvalOp::Ratio` must reject an exactly-zero denominator and a quotient that overflows
        // rather than returning `f64::INFINITY`/NaN. `iv_wald_is_ratio_of_instrument_contrasts`
        // (lib.rs) only checks the compiled shape, not this evaluation-time guard.
        let cases = [
            ("zero denominator", 0.0, EvalError::DivisionByZero),
            // 1 / the smallest positive subnormal overflows; the denominator is nonzero.
            ("overflowing quotient", f64::from_bits(1), EvalError::NonFiniteRatio),
        ];
        for (label, denominator_value, expected) in cases {
            let mut arena = CausalExprArena::new();
            let empty = arena.empty_var_set();
            let empty_i = arena.empty_intervention_set();
            // Two vacuous (no free variables) factors, distinguished by domain so they
            // hash-cons to distinct nodes with independently settable probabilities.
            let numerator =
                arena.intern_distribution(empty, empty, empty_i, DomainRef::Observational);
            let denominator =
                arena.intern_distribution(empty, empty, empty_i, DomainRef::Interventional);
            let ratio = arena.intern(ExprNode::Ratio { numerator, denominator });
            let mut p = EmpiricalTableProvider::new();
            for (domain, value) in
                [(DomainRef::Observational, 1.0), (DomainRef::Interventional, denominator_value)]
            {
                let spec = FactorSpec {
                    variables: &[],
                    conditioned_on: &[],
                    intervention: &[],
                    domain,
                    population: "",
                    regime: None,
                };
                p.insert_probability(&spec, &Assignment::new(), value).unwrap();
            }
            assert_eq!(
                arena.compile(ratio).unwrap().evaluate(&arena, &p, &EvalContext::default()),
                Err(expected),
                "{label}"
            );
        }
    }

    /// A genuine `do(T=NaN)` must not alias the symbolic wildcard. Wrapped in
    /// `SumOut(T, ·)`, a symbolic coordinate becomes `Σ_t E[Y|do(T=t)]`; a
    /// concrete NaN must not evaluate to that sum.
    #[test]
    fn nan_intervention_does_not_sum_over_treatment_support() {
        let mut arena = CausalExprArena::new();
        let (t, y) = (v(0), v(1));
        let mut p = EmpiricalTableProvider::new();
        p.set_domain(t, [f(0.0), f(1.0)]);
        p.set_domain(y, [f(0.0), f(1.0)]);
        for (tlev, ey) in [(0.0, 0.2), (1.0, 0.8)] {
            let interv = [InterventionAssignment { variable: t, value: f(tlev) }];
            for (yval, prob) in [(1.0, ey), (0.0, 1.0 - ey)] {
                let spec = FactorSpec {
                    variables: &[y],
                    conditioned_on: &[],
                    intervention: &interv,
                    domain: DomainRef::Interventional,
                    population: "",
                    regime: None,
                };
                let assign = Assignment::from_pairs([(y, f(yval))]);
                p.insert_probability(&spec, &assign, prob).unwrap();
            }
        }

        let ys = arena.intern_var_set([y]);
        let ts = arena.intern_var_set([t]);
        let empty = arena.empty_var_set();
        let ctx = EvalContext::default();

        // Σ_t E[Y|do(T=t)] via symbolic coordinate under SumOut.
        let do_sym = arena.intern_intervention_set([t]);
        let sym_dist = arena.intern_distribution(ys, empty, do_sym, DomainRef::Interventional);
        let sym_mean = arena.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(y),
            distribution: sym_dist,
        });
        let sym_sum = arena.intern(ExprNode::SumOut { variables: ts, expr: sym_mean });
        let sum_over_t = arena.compile(sym_sum).unwrap().evaluate(&arena, &p, &ctx).unwrap();
        assert!((sum_over_t - 1.0).abs() < 1e-12, "symbolic Σ_t E[Y|do(t)] = {sum_over_t}");

        // Same SumOut shape with concrete NaN must not yield that sum.
        let do_nan = arena.intern_intervention_assignments([InterventionAssignment {
            variable: t,
            value: f(f64::NAN),
        }]);
        assert!(!arena.intervention_assignments(do_nan)[0].is_symbolic());
        let nan_dist = arena.intern_distribution(ys, empty, do_nan, DomainRef::Interventional);
        let nan_mean = arena.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(y),
            distribution: nan_dist,
        });
        let nan_sum = arena.intern(ExprNode::SumOut { variables: ts, expr: nan_mean });
        let nan_result = arena.compile(nan_sum).unwrap().evaluate(&arena, &p, &ctx);
        assert_ne!(nan_result, Ok(sum_over_t), "NaN intervention aliased sum-over-T");
        assert_eq!(nan_result, Err(EvalError::MissingTableEntry));
    }

    #[test]
    fn literal_evaluation_counts_overlapping_binder_multiplicity_and_simplify_refuses() {
        // The inner x shadows the outer x: summing over outer (x,y) counts each inner
        // marginal twice, which is what the evaluator computes literally. Unioning the binders
        // would erase that multiplicity, so simplification must refuse rather than merge.
        for integral in [false, true] {
            let mut arena = CausalExprArena::new();
            let empty = arena.empty_var_set();
            let empty_i = arena.empty_intervention_set();
            let x = v(0);
            let y = v(1);
            let xset = arena.intern_var_set([x]);
            let xyset = arena.intern_var_set([x, y]);
            let dist = arena.intern_distribution(xyset, empty, empty_i, DomainRef::Observational);
            let inner = arena.intern(if integral {
                ExprNode::IntegralOut { variables: xset, expr: dist }
            } else {
                ExprNode::SumOut { variables: xset, expr: dist }
            });
            let root = arena.intern(if integral {
                ExprNode::IntegralOut { variables: xyset, expr: inner }
            } else {
                ExprNode::SumOut { variables: xyset, expr: inner }
            });
            // The outer x is entirely shadowed by the inner binder, so it is a dead binder:
            // simplification refuses instead of merging it into a well-looking SumOut{x,y}.
            let dead = if integral {
                SimplifyError::DeadIntegralOut { variables: vec![x] }
            } else {
                SimplifyError::DeadSumOut { variables: vec![x] }
            };
            assert_eq!(arena.simplify(root), Err(dead));
            let mut provider = EmpiricalTableProvider::new();
            provider.set_domain(x, [f(0.0), f(1.0)]);
            provider.set_domain(y, [f(0.0), f(1.0)]);
            let spec = FactorSpec {
                variables: &[x, y],
                conditioned_on: &[],
                intervention: &[],
                domain: DomainRef::Observational,
                population: "",
                regime: None,
            };
            for xv in [0.0, 1.0] {
                for yv in [0.0, 1.0] {
                    provider
                        .insert_probability(
                            &spec,
                            &Assignment::from_pairs([(x, f(xv)), (y, f(yv))]),
                            0.25,
                        )
                        .unwrap();
                }
            }
            {
                let expr = root;
                let value = arena
                    .compile(expr)
                    .unwrap()
                    .evaluate(&arena, &provider, &EvalContext::default())
                    .unwrap();
                assert!((value - 2.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn simplification_preserves_nested_ratio_zero_denominator() {
        let mut arena = CausalExprArena::new();
        let empty = arena.empty_var_set();
        let intervention = arena.empty_intervention_set();
        let one = arena.intern_distribution(empty, empty, intervention, DomainRef::Observational);
        let zero = arena.intern_distribution(empty, empty, intervention, DomainRef::Interventional);
        let inner = arena.intern(ExprNode::Ratio { numerator: one, denominator: zero });
        let outer = arena.intern(ExprNode::Ratio { numerator: one, denominator: inner });
        let simplified = arena.simplify(outer).unwrap();
        let mut provider = EmpiricalTableProvider::new();
        for (domain, value) in [(DomainRef::Observational, 1.0), (DomainRef::Interventional, 0.0)] {
            provider
                .insert_probability(
                    &FactorSpec {
                        variables: &[],
                        conditioned_on: &[],
                        intervention: &[],
                        domain,
                        population: "",
                        regime: None,
                    },
                    &Assignment::new(),
                    value,
                )
                .unwrap();
        }
        for expr in [outer, simplified] {
            assert_eq!(
                arena.compile(expr).unwrap().evaluate(&arena, &provider, &EvalContext::default()),
                Err(EvalError::DivisionByZero)
            );
        }
    }

    #[test]
    fn simplification_preserves_overflow_in_the_inner_quotient() {
        let mut arena = CausalExprArena::new();
        let empty = arena.empty_var_set();
        let intervention = arena.empty_intervention_set();
        let population = arena.intern_population("scaled");
        let one = arena.intern_distribution(empty, empty, intervention, DomainRef::Observational);
        let tiny = arena.intern_distribution(empty, empty, intervention, DomainRef::Interventional);
        let scale = arena.intern(ExprNode::Distribution {
            variables: empty,
            conditioned_on: empty,
            intervention,
            domain: DomainRef::Observational,
            population,
            regime: None,
        });
        let inner = arena.intern(ExprNode::Ratio { numerator: one, denominator: tiny });
        let divisor = arena.intern(ExprNode::Ratio { numerator: one, denominator: scale });
        let outer = arena.intern(ExprNode::Ratio { numerator: inner, denominator: divisor });
        let simplified = arena.simplify(outer).unwrap();
        let mut provider = EmpiricalTableProvider::new();
        for (domain, population, value) in [
            (DomainRef::Observational, "", 1.0),
            (DomainRef::Interventional, "", f64::from_bits(1)),
            (DomainRef::Observational, "scaled", 2.0_f64.powi(-100)),
        ] {
            provider
                .insert_probability(
                    &FactorSpec {
                        variables: &[],
                        conditioned_on: &[],
                        intervention: &[],
                        domain,
                        population,
                        regime: None,
                    },
                    &Assignment::new(),
                    value,
                )
                .unwrap();
        }
        // The intermediate 2^1074 overflows f64, even though the final 2^974 fits.
        for expr in [outer, simplified] {
            assert_eq!(
                arena.compile(expr).unwrap().evaluate(&arena, &provider, &EvalContext::default()),
                Err(EvalError::NonFiniteRatio)
            );
        }
    }

    /// Provider for the Wald functional over `t = v(0)`, `y = v(1)`, `z = v(2)` with binary
    /// levels and the given conditional means `E[·|Z=z]`.
    fn wald_provider(y_means: [f64; 2], t_means: [f64; 2]) -> EmpiricalTableProvider {
        let (t, y, z) = (v(0), v(1), v(2));
        let mut p = EmpiricalTableProvider::new();
        for var in [t, y, z] {
            p.set_domain(var, [f(0.0), f(1.0)]);
        }
        for (outcome, means) in [(y, y_means), (t, t_means)] {
            for (level, mean) in [0.0, 1.0].into_iter().zip(means) {
                let interv = [InterventionAssignment { variable: z, value: f(level) }];
                let spec = FactorSpec {
                    variables: &[outcome],
                    conditioned_on: &[z],
                    intervention: &interv,
                    domain: DomainRef::Observational,
                    population: "",
                    regime: None,
                };
                for (value, prob) in [(1.0, mean), (0.0, 1.0 - mean)] {
                    let assign = Assignment::from_pairs([(outcome, f(value)), (z, f(level))]);
                    p.insert_probability(&spec, &assign, prob).unwrap();
                }
            }
        }
        p
    }

    #[test]
    fn wald_ratio_of_a_cancelled_first_stage_is_a_zero_denominator() {
        // E[T|Z=1] = 0.1 + 0.2 and E[T|Z=0] = 0.3 are equal in exact arithmetic (an irrelevant
        // instrument); their floating-point difference is 5.55e-17. Dividing the reduced form
        // 0.9 - 0.4 by that residue would return ~9e15 as an effect estimate.
        let mut arena = CausalExprArena::new();
        let wald = arena.iv_wald(v(0), v(1), &[v(2)], &f(1.0), &f(0.0)).unwrap();
        let compiled = arena.compile(wald).unwrap();
        let irrelevant = wald_provider([0.4, 0.9], [0.3, 0.1 + 0.2]);
        assert_eq!(
            compiled.evaluate(&arena, &irrelevant, &EvalContext::default()),
            Err(EvalError::DivisionByZero)
        );
        // A genuine first stage of 0.5 gives the reduced form / first stage = 0.5 / 0.5.
        let relevant = wald_provider([0.4, 0.9], [0.2, 0.7]);
        let ratio = compiled.evaluate(&arena, &relevant, &EvalContext::default()).unwrap();
        assert!((ratio - 1.0).abs() < 1e-12, "ratio={ratio}");
    }

    fn scalar_leaf(arena: &mut CausalExprArena, domain: DomainRef) -> ExprId {
        let empty = arena.empty_var_set();
        let empty_i = arena.empty_intervention_set();
        arena.intern_distribution(empty, empty, empty_i, domain)
    }

    fn scalar_provider(levels: [(DomainRef, f64); 2]) -> EmpiricalTableProvider {
        let mut p = EmpiricalTableProvider::new();
        for (domain, value) in levels {
            let spec = FactorSpec {
                variables: &[],
                conditioned_on: &[],
                intervention: &[],
                domain,
                population: "",
                regime: None,
            };
            p.insert_probability(&spec, &Assignment::new(), value).unwrap();
        }
        p
    }

    #[test]
    fn ratio_of_underflowing_products_cancels_before_conversion() {
        // Both products are 1e-400 times a modest factor: each underflows to zero in plain
        // f64, yet their quotient is exactly the ratio of the modest factors.
        let mut arena = CausalExprArena::new();
        let tiny = scalar_leaf(&mut arena, DomainRef::Observational);
        let half = scalar_leaf(&mut arena, DomainRef::Interventional);
        let numerator_list = arena.intern_list([tiny, tiny, half]);
        let denominator_list = arena.intern_list([tiny, tiny]);
        let numerator = arena.intern(ExprNode::Product(numerator_list));
        let denominator = arena.intern(ExprNode::Product(denominator_list));
        let ratio = arena.intern(ExprNode::Ratio { numerator, denominator });
        let p =
            scalar_provider([(DomainRef::Observational, 1e-200), (DomainRef::Interventional, 0.5)]);
        let value =
            arena.compile(ratio).unwrap().evaluate(&arena, &p, &EvalContext::default()).unwrap();
        assert!((value - 0.5).abs() < 1e-15, "value={value}");
    }

    #[test]
    fn ratio_by_a_product_containing_a_cancelling_difference_is_a_zero_denominator() {
        // (0.1 + 0.2 - 0.3) * 0.7 is rounding residue, not a denominator.
        let mut arena = CausalExprArena::new();
        let a = scalar_leaf(&mut arena, DomainRef::Observational);
        let b = scalar_leaf(&mut arena, DomainRef::Interventional);
        let difference =
            arena.intern(ExprNode::Contrast { left: a, right: b, op: ContrastOp::Difference });
        let list = arena.intern_list([difference, b]);
        let product = arena.intern(ExprNode::Product(list));
        let ratio = arena.intern(ExprNode::Ratio { numerator: a, denominator: product });
        let p = scalar_provider([
            (DomainRef::Observational, 0.1 + 0.2),
            (DomainRef::Interventional, 0.3),
        ]);
        assert_eq!(
            arena.compile(ratio).unwrap().evaluate(&arena, &p, &EvalContext::default()),
            Err(EvalError::DivisionByZero)
        );
    }

    fn generic(
        arena: &CausalExprArena,
        expr: ExprId,
        provider: &dyn DistributionProvider,
    ) -> Result<f64, EvalError> {
        arena.compile(expr).unwrap().evaluate(arena, provider, &EvalContext::default())
    }

    #[test]
    fn regrouping_a_zero_weight_product_out_of_its_scope_is_rejected() {
        let mut scopes = crate::simplify::replay::zero_weight_scopes();
        let simplified = scopes.arena.simplify(scopes.original).unwrap();
        assert_eq!(simplified, scopes.original);
        assert_eq!(generic(&scopes.arena, scopes.original, &scopes.empirical), Ok(1.0));
        assert_eq!(generic(&scopes.arena, simplified, &scopes.empirical), Ok(1.0));
        assert_eq!(
            generic(&scopes.arena, scopes.regrouped, &scopes.empirical),
            Err(EvalError::MissingTableEntry)
        );
    }

    #[test]
    fn nested_counting_scopes_survive_simplification() {
        let mut scopes = crate::simplify::replay::nested_scopes();
        for root in [scopes.summed, scopes.integrated] {
            let simplified = scopes.arena.simplify(root).unwrap();
            assert_eq!(simplified, root);
            assert_eq!(generic(&scopes.arena, root, &scopes.empirical), Ok(1.0));
            assert_eq!(generic(&scopes.arena, simplified, &scopes.empirical), Ok(1.0));
        }
    }

    #[test]
    fn empty_binders_preserve_a_zero_denominator_and_its_origin() {
        let mut ratio = crate::simplify::replay::ratio_under_empty_binders(0.0);
        for root in [ratio.summed, ratio.integrated] {
            let simplified = ratio.arena.simplify(root).unwrap();
            assert_eq!(simplified, ratio.ratio);
            let before = crate::simplify::replay::Locate {
                inner: &ratio.empirical,
                origins: std::cell::RefCell::new(Vec::new()),
                dense: None,
            };
            let after = crate::simplify::replay::Locate {
                inner: &ratio.empirical,
                origins: std::cell::RefCell::new(Vec::new()),
                dense: None,
            };
            assert_eq!(generic(&ratio.arena, root, &before), Err(EvalError::DivisionByZero));
            assert_eq!(generic(&ratio.arena, simplified, &after), Err(EvalError::DivisionByZero));
            assert_eq!(before.origins.borrow().as_slice(), &[ratio.ratio]);
            assert_eq!(after.origins.borrow().as_slice(), &[ratio.ratio]);
        }
    }

    #[test]
    fn empty_binders_preserve_an_overflowing_quotient() {
        let mut ratio = crate::simplify::replay::ratio_under_empty_binders(f64::from_bits(1));
        for root in [ratio.summed, ratio.integrated] {
            let simplified = ratio.arena.simplify(root).unwrap();
            assert_eq!(simplified, ratio.ratio);
            assert_eq!(
                generic(&ratio.arena, root, &ratio.empirical),
                Err(EvalError::NonFiniteRatio)
            );
            assert_eq!(
                generic(&ratio.arena, simplified, &ratio.empirical),
                Err(EvalError::NonFiniteRatio)
            );
        }
    }

    #[test]
    fn a_singleton_product_preserves_a_missing_cell() {
        let mut missing = crate::simplify::replay::singleton_missing_cell();
        let simplified = missing.arena.simplify(missing.product).unwrap();
        assert_eq!(simplified, missing.factor);
        assert_eq!(
            generic(&missing.arena, missing.product, &missing.empirical),
            Err(EvalError::MissingTableEntry)
        );
        assert_eq!(
            generic(&missing.arena, simplified, &missing.empirical),
            Err(EvalError::MissingTableEntry)
        );
    }

    #[test]
    fn a_rebuilt_contrast_preserves_the_simplified_value() {
        let mut contrast = crate::simplify::replay::rebuilt_contrast();
        let simplified = contrast.arena.simplify(contrast.contrast).unwrap();
        assert_ne!(simplified, contrast.contrast);
        assert_eq!(generic(&contrast.arena, contrast.contrast, &contrast.empirical), Ok(1.0));
        assert_eq!(generic(&contrast.arena, simplified, &contrast.empirical), Ok(1.0));
    }
}
