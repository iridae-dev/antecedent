//! Algebraic simplification via worklist + memoization.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::VariableId;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use crate::{CausalExprArena, ExprId, ExprNode, VarSetId};

/// Errors surfaced by the crate's simplify entry points when they detect an ill-formed estimand instead of
/// silently rewriting it.
///
/// `eval_sum_out` / `eval_integral_out` (`crate::eval`) evaluate `SumOut` /
/// `IntegralOut` as a **literal, unnormalized** sum/integral over
/// `support(variables)`. A well-formed estimand always folds a `P(v|·)` factor into
/// the body for each bound variable `v`, so the body's free variables always
/// contain every variable in `variables`. If any bound variable is absent, the node
/// is malformed: that variable contributes a bare `|support(v)|` factor (`SumOut`)
/// or an unweighted integration measure (`IntegralOut`). Rather than guess,
/// `simplify` fails unsupported and reports the offending variables. The check runs
/// independently at each scope, including the body of a nested binder.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SimplifyError {
    /// A `SumOut` binds variable(s) that are absent from the free variables of its
    /// body.
    DeadSumOut {
        /// The bound variables that do not occur free in the summed body.
        variables: Vec<VariableId>,
    },
    /// An `IntegralOut` binds variable(s) that are absent from the free variables of
    /// its body.
    DeadIntegralOut {
        /// The bound variables that do not occur free in the integrated body.
        variables: Vec<VariableId>,
    },
}

impl fmt::Display for SimplifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeadSumOut { variables } => {
                write!(f, "SumOut binds variable(s) not free in its body: ")?;
                write_var_list(f, variables)
            }
            Self::DeadIntegralOut { variables } => {
                write!(f, "IntegralOut binds variable(s) not free in its body: ")?;
                write_var_list(f, variables)
            }
        }
    }
}

impl std::error::Error for SimplifyError {}

fn write_var_list(f: &mut fmt::Formatter<'_>, variables: &[VariableId]) -> fmt::Result {
    for (i, v) in variables.iter().enumerate() {
        if i > 0 {
            write!(f, ", ")?;
        }
        write!(f, "V{}", v.raw())?;
    }
    Ok(())
}

/// Free-variable lists (sorted, deduplicated) memoised per expression.
pub(crate) type FreeMemo = HashMap<ExprId, Arc<[VariableId]>>;

/// Simplify `root` bottom-up with memoization; returns a (possibly new) `ExprId`.
///
/// # Errors
///
/// [`SimplifyError`] if a `SumOut`/`IntegralOut` binds any variable absent from its
/// body's free variables (an ill-formed estimand; see [`SimplifyError`] docs).
pub(crate) fn simplify(arena: &mut CausalExprArena, root: ExprId) -> Result<ExprId, SimplifyError> {
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
    let mut free_memo: FreeMemo = HashMap::new();
    simplify_rec(arena, root, &mut memo, &mut free_memo)
}

fn simplify_rec(
    arena: &mut CausalExprArena,
    id: ExprId,
    memo: &mut HashMap<ExprId, ExprId>,
    free_memo: &mut FreeMemo,
) -> Result<ExprId, SimplifyError> {
    if let Some(&cached) = memo.get(&id) {
        return Ok(cached);
    }
    let rebuilt = rebuild_children(arena, id, memo, free_memo)?;
    let simplified = apply_local_rules(arena, rebuilt, free_memo)?;
    memo.insert(id, simplified);
    Ok(simplified)
}

fn rebuild_children(
    arena: &mut CausalExprArena,
    id: ExprId,
    memo: &mut HashMap<ExprId, ExprId>,
    free_memo: &mut FreeMemo,
) -> Result<ExprId, SimplifyError> {
    let node = arena.node(id).clone();
    let children = crate::walk::child_ids(arena, id);
    let mut simplified_children = Vec::with_capacity(children.len());
    for child in children {
        simplified_children.push(simplify_rec(arena, child, memo, free_memo)?);
    }
    let rebuilt = match node {
        // The evaluator hands the ratio's source node to the provider when
        // its denominator is zero. Keep that node and both original operands.
        ExprNode::Distribution { .. } | ExprNode::Ratio { .. } => id,
        ExprNode::Kernel { bound, population, regime, .. } => arena.intern(ExprNode::Kernel {
            body: simplified_children[0],
            bound,
            population,
            regime,
        }),
        ExprNode::Product(_) => {
            let list_id = arena.intern_list(simplified_children);
            arena.intern(ExprNode::Product(list_id))
        }
        ExprNode::SumOut { variables, .. } => {
            arena.intern(ExprNode::SumOut { variables, expr: simplified_children[0] })
        }
        ExprNode::IntegralOut { variables, .. } => {
            arena.intern(ExprNode::IntegralOut { variables, expr: simplified_children[0] })
        }
        ExprNode::Expectation { function, .. } => {
            arena.intern(ExprNode::Expectation { function, distribution: simplified_children[0] })
        }
        ExprNode::Contrast { op, .. } => arena.intern(ExprNode::Contrast {
            left: simplified_children[0],
            right: simplified_children[1],
            op,
        }),
    };
    if rebuilt != id
        && let Some(origin) = arena.derivation(id).cloned()
    {
        arena.set_derivation_if_absent(rebuilt, origin);
    }
    Ok(rebuilt)
}

fn apply_local_rules(
    arena: &CausalExprArena,
    id: ExprId,
    free_memo: &mut FreeMemo,
) -> Result<ExprId, SimplifyError> {
    match arena.node(id).clone() {
        ExprNode::SumOut { variables, expr } => {
            rewrite_binder(arena, id, variables, expr, free_memo, BinderKind::Sum)
        }
        ExprNode::IntegralOut { variables, expr } => {
            rewrite_binder(arena, id, variables, expr, free_memo, BinderKind::Integral)
        }
        ExprNode::Product(list) => match arena.list(list) {
            [only] => Ok(*only),
            // Grouping and order affect rounded multiplication, provider errors,
            // and which missing cells are suppressed by an exact zero.
            _ => Ok(id),
        },
        // Keep each ratio boundary so evaluation checks every denominator
        // and reports non-finite intermediate quotients at their original site.
        _ => Ok(id),
    }
}

/// The two marginalization binders distinguish dead-variable errors.
#[derive(Clone, Copy)]
enum BinderKind {
    Sum,
    Integral,
}

impl BinderKind {
    fn dead_error(self, variables: Vec<VariableId>) -> SimplifyError {
        match self {
            BinderKind::Sum => SimplifyError::DeadSumOut { variables },
            BinderKind::Integral => SimplifyError::DeadIntegralOut { variables },
        }
    }
}

fn rewrite_binder(
    arena: &CausalExprArena,
    id: ExprId,
    variables: VarSetId,
    expr: ExprId,
    free_memo: &mut FreeMemo,
    kind: BinderKind,
) -> Result<ExprId, SimplifyError> {
    if arena.var_set(variables).is_empty() {
        // An empty binder is the identity: its body is already an interned child.
        return Ok(expr);
    }
    let free = free_vars(arena, expr, free_memo);
    let dead = difference(arena.var_set(variables), &free);
    if !dead.is_empty() {
        // Ill-formed estimand (see `SimplifyError` docs) — fail closed rather than
        // silently eliminating the binder (dropping the sum's `|support(v)|` factor
        // or the integral's integration measure). Checked against the body's *free*
        // variables, so a binder that the inner binder already consumed is dead here
        // too and cannot be merged away.
        return Err(kind.dead_error(dead));
    }
    // Providers supply support and quadrature for each declared variable set.
    // There is no guarantee that a joint rule reproduces nesting, accumulation
    // order, or the errors from either scoped call.
    Ok(id)
}

/// Variables of `a` that are not in `b` (both sorted), in order.
fn difference(a: &[VariableId], b: &[VariableId]) -> Vec<VariableId> {
    a.iter().copied().filter(|v| b.binary_search(v).is_err()).collect()
}

/// Free variables of `id`, sorted and deduplicated. Reads the arena without interning, so it
/// needs only a shared borrow.
pub(crate) fn free_vars(
    arena: &CausalExprArena,
    id: ExprId,
    memo: &mut FreeMemo,
) -> Arc<[VariableId]> {
    crate::walk::fold_expr(arena, id, memo, &mut |arena, id, children| {
        free_var_step(arena, id, children)
    })
}

fn free_var_step(
    arena: &CausalExprArena,
    id: ExprId,
    children: &[Arc<[VariableId]>],
) -> Arc<[VariableId]> {
    let mut vars: Vec<VariableId> = match arena.node(id) {
        ExprNode::Distribution { variables, conditioned_on, intervention, .. } => {
            return distribution_free_vars(arena, *variables, *conditioned_on, *intervention);
        }
        ExprNode::Kernel { .. } => return Arc::clone(&children[0]),
        ExprNode::Product(_) => {
            let mut vars = Vec::new();
            for child in children {
                vars.extend_from_slice(child);
            }
            vars
        }
        ExprNode::SumOut { variables, .. } | ExprNode::IntegralOut { variables, .. } => {
            let bound = arena.var_set(*variables);
            children[0].iter().copied().filter(|v| bound.binary_search(v).is_err()).collect()
        }
        ExprNode::Ratio { .. } | ExprNode::Contrast { .. } => {
            let mut vars = children[0].to_vec();
            vars.extend_from_slice(&children[1]);
            vars
        }
        ExprNode::Expectation { function, .. } => {
            children[0].iter().copied().filter(|v| *v != function.variable()).collect()
        }
    };
    vars.sort_unstable();
    vars.dedup();
    Arc::from(vars)
}

/// Free coordinates of a factor. A fixed intervention removes its conditioning
/// coordinate, while a symbolic intervention introduces a free coordinate.
pub(crate) fn distribution_free_vars(
    arena: &CausalExprArena,
    variables: crate::VarSetId,
    conditioned_on: crate::VarSetId,
    intervention: crate::InterventionSetId,
) -> Arc<[VariableId]> {
    let conditioning = arena.var_set(conditioned_on);
    let assignments = arena.intervention_assignments(intervention);
    if conditioning.is_empty() && assignments.is_empty() {
        return Arc::clone(&arena.var_sets[variables.raw() as usize]);
    }
    let mut vars = arena.var_set(variables).to_vec();
    vars.extend(
        conditioning
            .iter()
            .copied()
            .filter(|v| !assignments.iter().any(|a| a.variable == *v && !a.is_symbolic())),
    );
    vars.extend(assignments.iter().filter(|a| a.is_symbolic()).map(|a| a.variable));
    vars.sort_unstable();
    vars.dedup();
    Arc::from(vars)
}

/// The free-variable recursion from before the shared fold, kept so a test can
/// require the fold to return the same lists.
#[cfg(test)]
pub(crate) fn free_vars_recursive(
    arena: &CausalExprArena,
    id: ExprId,
    memo: &mut FreeMemo,
) -> Arc<[VariableId]> {
    if let Some(cached) = memo.get(&id) {
        return Arc::clone(cached);
    }
    let mut vars: Vec<VariableId> = match arena.node(id) {
        ExprNode::Distribution { variables, conditioned_on, intervention, .. } => {
            let mut vars: Vec<VariableId> = arena.var_set(*variables).to_vec();
            let assignments = arena.intervention_assignments(*intervention);
            for &v in arena.var_set(*conditioned_on) {
                if !assignments.iter().any(|a| a.variable == v && !a.is_symbolic()) {
                    vars.push(v);
                }
            }
            vars.extend(assignments.iter().filter(|a| a.is_symbolic()).map(|a| a.variable));
            vars
        }
        ExprNode::Kernel { body, .. } => free_vars_recursive(arena, *body, memo).to_vec(),
        ExprNode::Product(list) => {
            let mut vars = Vec::new();
            for &c in arena.list(*list) {
                vars.extend_from_slice(&free_vars_recursive(arena, c, memo));
            }
            vars
        }
        ExprNode::SumOut { variables, expr } | ExprNode::IntegralOut { variables, expr } => {
            let bound = arena.var_set(*variables);
            free_vars_recursive(arena, *expr, memo)
                .iter()
                .copied()
                .filter(|v| bound.binary_search(v).is_err())
                .collect()
        }
        ExprNode::Ratio { numerator, denominator } => {
            let mut vars = free_vars_recursive(arena, *numerator, memo).to_vec();
            vars.extend_from_slice(&free_vars_recursive(arena, *denominator, memo));
            vars
        }
        ExprNode::Expectation { function, distribution } => {
            free_vars_recursive(arena, *distribution, memo)
                .iter()
                .copied()
                .filter(|v| *v != function.variable())
                .collect()
        }
        ExprNode::Contrast { left, right, .. } => {
            let mut vars = free_vars_recursive(arena, *left, memo).to_vec();
            vars.extend_from_slice(&free_vars_recursive(arena, *right, memo));
            vars
        }
    };
    vars.sort_unstable();
    vars.dedup();
    let result: Arc<[VariableId]> = Arc::from(vars);
    memo.insert(id, Arc::clone(&result));
    result
}

/// A ratio `Σ_A k / Σ_B k` of two marginals of one joint `k` with `A ⊊ B`: the conditional
/// distribution of `B∖A` given the remaining variables of `k`.
///
/// This is the one structural shape an exact evaluation may extend across a null conditioning
/// event (`Σ_B k = 0` forces every summand, hence `Σ_A k`, to zero). It is owned here beside the
/// rewrites that produce and reshape `SumOut` nests, so a rewrite cannot silently move a
/// conditional out of the shape the evaluator recognises.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct MarginalConditional {
    /// The joint both marginals are taken of.
    pub joint: ExprId,
    /// Variables summed out of the numerator (sorted; empty when the numerator is the joint).
    pub numerator_summed: Vec<VariableId>,
    /// Variables summed out of the denominator (sorted; a strict superset of the numerator's).
    pub denominator_summed: Vec<VariableId>,
}

/// Peel `Kernel` wrappers and nested `SumOut`/`IntegralOut` layers off `id`, returning the
/// innermost body and every variable summed on the way (sorted, deduplicated).
fn peel_marginalisation(arena: &CausalExprArena, mut id: ExprId) -> (ExprId, Vec<VariableId>) {
    let mut summed: Vec<VariableId> = Vec::new();
    loop {
        match arena.node(id) {
            ExprNode::Kernel { body, .. } => id = *body,
            ExprNode::SumOut { variables, expr } | ExprNode::IntegralOut { variables, expr } => {
                summed.extend_from_slice(arena.var_set(*variables));
                id = *expr;
            }
            _ => break,
        }
    }
    summed.sort_unstable();
    summed.dedup();
    (id, summed)
}

/// Recognise `numerator / denominator` as [`MarginalConditional`].
pub(crate) fn marginal_conditional(
    arena: &CausalExprArena,
    numerator: ExprId,
    denominator: ExprId,
) -> Option<MarginalConditional> {
    let (joint, numerator_summed) = peel_marginalisation(arena, numerator);
    let (denominator_joint, denominator_summed) = peel_marginalisation(arena, denominator);
    let strict_superset = denominator_summed.len() > numerator_summed.len()
        && numerator_summed.iter().all(|v| denominator_summed.binary_search(v).is_ok());
    (joint == denominator_joint && strict_superset).then_some(MarginalConditional {
        joint,
        numerator_summed,
        denominator_summed,
    })
}

/// Expressions and tables shared by the generic and dense evaluation tests.
#[cfg(test)]
pub(crate) mod replay {
    use std::cell::RefCell;

    use antecedent_core::{Value, VariableId};

    use crate::provider::{
        Assignment, DenseTableProvider, DistributionProvider, EmpiricalTableProvider, EvalError,
        FactorSpec,
    };
    use crate::{CausalExprArena, DomainRef, ExprId, ExprNode};

    fn level(x: f64) -> Value {
        Value::f64(x)
    }

    fn spec<'a>(
        variables: &'a [VariableId],
        conditioned_on: &'a [VariableId],
        domain: DomainRef,
    ) -> FactorSpec<'a> {
        FactorSpec {
            variables,
            conditioned_on,
            intervention: &[],
            domain,
            population: "",
            regime: None,
        }
    }

    fn scalar(arena: &mut CausalExprArena, domain: DomainRef) -> ExprId {
        let empty = arena.empty_var_set();
        let none = arena.empty_intervention_set();
        arena.intern_distribution(empty, empty, none, domain)
    }

    /// A sum of `P(y|z) P(z)` whose zero row suppresses a missing cell, and the product of
    /// those two sums.
    #[derive(Debug)]
    pub(crate) struct WeightScopes {
        pub arena: CausalExprArena,
        pub original: ExprId,
        pub regrouped: ExprId,
        pub empirical: EmpiricalTableProvider,
        pub dense: DenseTableProvider,
    }

    #[must_use]
    pub(crate) fn zero_weight_scopes() -> WeightScopes {
        let (y, z) = (VariableId::from_raw(0), VariableId::from_raw(1));
        let mut arena = CausalExprArena::new();
        let ys = arena.intern_var_set([y]);
        let zs = arena.intern_var_set([z]);
        let yz = arena.intern_var_set([y, z]);
        let empty = arena.empty_var_set();
        let none = arena.empty_intervention_set();
        let conditional = arena.intern_distribution(ys, zs, none, DomainRef::Observational);
        let marginal = arena.intern_distribution(zs, empty, none, DomainRef::Observational);
        let product = {
            let factors = arena.intern_list([conditional, marginal]);
            arena.intern(ExprNode::Product(factors))
        };
        let original = arena.intern(ExprNode::SumOut { variables: yz, expr: product });
        let sum_conditional = arena.intern(ExprNode::SumOut { variables: yz, expr: conditional });
        let sum_marginal = arena.intern(ExprNode::SumOut { variables: yz, expr: marginal });
        let regrouped = {
            let factors = arena.intern_list([sum_conditional, sum_marginal]);
            arena.intern(ExprNode::Product(factors))
        };

        let mut empirical = EmpiricalTableProvider::new();
        empirical.set_domain(y, [level(0.0), level(1.0)]);
        empirical.set_domain(z, [level(0.0), level(1.0)]);
        let y_only = [y];
        let z_only = [z];
        let conditional_spec = spec(&y_only, &z_only, DomainRef::Observational);
        // z = 1 has no conditional row. Its marginal weight is an exact zero.
        for (y_level, z_level, probability) in [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)] {
            empirical
                .insert_probability(
                    &conditional_spec,
                    &Assignment::from_pairs([(y, level(y_level)), (z, level(z_level))]),
                    probability,
                )
                .unwrap();
        }
        let marginal_spec = spec(&z_only, &[], DomainRef::Observational);
        for (z_level, probability) in [(0.0, 1.0), (1.0, 0.0)] {
            empirical
                .insert_probability(
                    &marginal_spec,
                    &Assignment::from_pairs([(z, level(z_level))]),
                    probability,
                )
                .unwrap();
        }

        let mut dense = DenseTableProvider::new();
        dense.set_domain(y, [level(0.0), level(1.0)]);
        dense.set_domain(z, [level(0.0), level(1.0)]);
        // Last axis fastest: index = y * |z| + z. The z = 1 column is absent.
        dense.insert_table(&conditional_spec, [1.0, f64::NAN, 0.0, f64::NAN]).unwrap();
        dense.insert_table(&marginal_spec, [1.0, 0.0]).unwrap();
        WeightScopes { arena, original, regrouped, empirical, dense }
    }

    /// Nested sums of one joint, each binder a single variable.
    #[derive(Debug)]
    pub(crate) struct NestedScopes {
        pub arena: CausalExprArena,
        pub summed: ExprId,
        pub integrated: ExprId,
        pub empirical: EmpiricalTableProvider,
        pub dense: DenseTableProvider,
    }

    #[must_use]
    pub(crate) fn nested_scopes() -> NestedScopes {
        let (y, z) = (VariableId::from_raw(0), VariableId::from_raw(1));
        let mut arena = CausalExprArena::new();
        let yz = arena.intern_var_set([y, z]);
        let ys = arena.intern_var_set([y]);
        let zs = arena.intern_var_set([z]);
        let empty = arena.empty_var_set();
        let none = arena.empty_intervention_set();
        let joint = arena.intern_distribution(yz, empty, none, DomainRef::Observational);
        let inner_sum = arena.intern(ExprNode::SumOut { variables: zs, expr: joint });
        let summed = arena.intern(ExprNode::SumOut { variables: ys, expr: inner_sum });
        let inner_integral = arena.intern(ExprNode::IntegralOut { variables: zs, expr: joint });
        let integrated =
            arena.intern(ExprNode::IntegralOut { variables: ys, expr: inner_integral });
        let mut empirical = EmpiricalTableProvider::new();
        empirical.set_domain(y, [level(0.0), level(1.0)]);
        empirical.set_domain(z, [level(0.0), level(1.0)]);
        let both = [y, z];
        let joint_spec = spec(&both, &[], DomainRef::Observational);
        for y_level in [0.0, 1.0] {
            for z_level in [0.0, 1.0] {
                empirical
                    .insert_probability(
                        &joint_spec,
                        &Assignment::from_pairs([(y, level(y_level)), (z, level(z_level))]),
                        0.25,
                    )
                    .unwrap();
            }
        }
        let mut dense = DenseTableProvider::new();
        dense.set_domain(y, [level(0.0), level(1.0)]);
        dense.set_domain(z, [level(0.0), level(1.0)]);
        dense.insert_table(&joint_spec, [0.25, 0.25, 0.25, 0.25]).unwrap();
        NestedScopes { arena, summed, integrated, empirical, dense }
    }

    /// An empty sum and an empty integral of one ratio.
    #[derive(Debug)]
    pub(crate) struct RatioUnderEmptyBinders {
        pub arena: CausalExprArena,
        pub summed: ExprId,
        pub integrated: ExprId,
        pub ratio: ExprId,
        pub empirical: EmpiricalTableProvider,
        pub dense: DenseTableProvider,
    }

    #[must_use]
    pub(crate) fn ratio_under_empty_binders(denominator: f64) -> RatioUnderEmptyBinders {
        let mut arena = CausalExprArena::new();
        let numerator = scalar(&mut arena, DomainRef::Observational);
        let denominator_factor = scalar(&mut arena, DomainRef::Interventional);
        let ratio = arena.intern(ExprNode::Ratio { numerator, denominator: denominator_factor });
        let empty = arena.empty_var_set();
        let summed = arena.intern(ExprNode::SumOut { variables: empty, expr: ratio });
        let integrated = arena.intern(ExprNode::IntegralOut { variables: empty, expr: ratio });
        let mut empirical = EmpiricalTableProvider::new();
        for (domain, value) in
            [(DomainRef::Observational, 1.0), (DomainRef::Interventional, denominator)]
        {
            empirical
                .insert_probability(&spec(&[], &[], domain), &Assignment::new(), value)
                .unwrap();
        }
        let mut dense = DenseTableProvider::new();
        dense.insert_table(&spec(&[], &[], DomainRef::Observational), [1.0]).unwrap();
        dense.insert_table(&spec(&[], &[], DomainRef::Interventional), [denominator]).unwrap();
        RatioUnderEmptyBinders { arena, summed, integrated, ratio, empirical, dense }
    }

    /// A one-factor product whose cell was never supplied.
    #[derive(Debug)]
    pub(crate) struct SingletonMissing {
        pub arena: CausalExprArena,
        pub product: ExprId,
        pub factor: ExprId,
        pub empirical: EmpiricalTableProvider,
        pub dense: DenseTableProvider,
    }

    #[must_use]
    pub(crate) fn singleton_missing_cell() -> SingletonMissing {
        let mut arena = CausalExprArena::new();
        let factor = scalar(&mut arena, DomainRef::Observational);
        let product = {
            let factors = arena.intern_list([factor]);
            arena.intern(ExprNode::Product(factors))
        };
        let empirical = EmpiricalTableProvider::new();
        let dense = DenseTableProvider::new();
        SingletonMissing { arena, product, factor, empirical, dense }
    }

    /// `(Σ_∅ 1) − (Π [0])`, which simplification rebuilds as `1 − 0`.
    #[derive(Debug)]
    pub(crate) struct RebuiltContrast {
        pub arena: CausalExprArena,
        pub contrast: ExprId,
        pub empirical: EmpiricalTableProvider,
        pub dense: DenseTableProvider,
    }

    #[must_use]
    pub(crate) fn rebuilt_contrast() -> RebuiltContrast {
        let mut arena = CausalExprArena::new();
        let one = scalar(&mut arena, DomainRef::Observational);
        let zero = scalar(&mut arena, DomainRef::Interventional);
        let empty = arena.empty_var_set();
        let summed = arena.intern(ExprNode::SumOut { variables: empty, expr: one });
        let product = {
            let factors = arena.intern_list([zero]);
            arena.intern(ExprNode::Product(factors))
        };
        let contrast = arena.intern(ExprNode::Contrast {
            left: summed,
            right: product,
            op: crate::ContrastOp::Difference,
        });
        let mut empirical = EmpiricalTableProvider::new();
        for (domain, value) in [(DomainRef::Observational, 1.0), (DomainRef::Interventional, 0.0)] {
            empirical
                .insert_probability(&spec(&[], &[], domain), &Assignment::new(), value)
                .unwrap();
        }
        let mut dense = DenseTableProvider::new();
        dense.insert_table(&spec(&[], &[], DomainRef::Observational), [1.0]).unwrap();
        dense.insert_table(&spec(&[], &[], DomainRef::Interventional), [0.0]).unwrap();
        RebuiltContrast { arena, contrast, empirical, dense }
    }

    /// Records the expression handed to a provider when a denominator is zero.
    pub(crate) struct Locate<'a, P: ?Sized> {
        pub inner: &'a P,
        pub origins: RefCell<Vec<ExprId>>,
        pub dense: Option<&'a DenseTableProvider>,
    }

    impl<P: DistributionProvider + ?Sized> DistributionProvider for Locate<'_, P> {
        fn probability(
            &self,
            spec: &FactorSpec<'_>,
            assignment: &Assignment,
            ctx: &crate::provider::EvalContext,
        ) -> Result<f64, EvalError> {
            self.inner.probability(spec, assignment, ctx)
        }

        fn support(
            &self,
            vars: &[VariableId],
            ctx: &crate::provider::EvalContext,
        ) -> Result<std::sync::Arc<[std::sync::Arc<[Value]>]>, EvalError> {
            self.inner.support(vars, ctx)
        }

        fn outcome(
            &self,
            var: VariableId,
            assignment: &Assignment,
            ctx: &crate::provider::EvalContext,
        ) -> Result<f64, EvalError> {
            self.inner.outcome(var, assignment, ctx)
        }

        fn n_draws(&self) -> Option<usize> {
            self.inner.n_draws()
        }

        fn zero_denominator(
            &self,
            _arena: &CausalExprArena,
            expression: ExprId,
            _assignment: &Assignment,
        ) -> EvalError {
            self.origins.borrow_mut().push(expression);
            EvalError::DivisionByZero
        }

        fn dense_tables(&self) -> Option<&DenseTableProvider> {
            self.dense
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContrastOp, DomainRef, OutcomeExprId};
    use antecedent_core::Value;

    #[test]
    fn empty_sum_out_eliminates() {
        let mut a = CausalExprArena::new();
        let empty = a.empty_var_set();
        let empty_i = a.empty_intervention_set();
        let dist = a.intern_distribution(empty, empty, empty_i, DomainRef::Observational);
        let summed = a.intern(ExprNode::SumOut { variables: empty, expr: dist });
        assert_eq!(simplify(&mut a, summed).unwrap(), dist);
    }

    #[test]
    fn nested_sum_out_retains_the_provider_scopes() {
        let mut a = CausalExprArena::new();
        let empty = a.empty_var_set();
        let empty_i = a.empty_intervention_set();
        let v1 = a.intern_var_set([VariableId::from_raw(1)]);
        let v2 = a.intern_var_set([VariableId::from_raw(2)]);
        let vars12 = a.intern_var_set([VariableId::from_raw(1), VariableId::from_raw(2)]);
        let dist = a.intern_distribution(vars12, empty, empty_i, DomainRef::Observational);
        let inner = a.intern(ExprNode::SumOut { variables: v2, expr: dist });
        let outer = a.intern(ExprNode::SumOut { variables: v1, expr: inner });
        assert_eq!(simplify(&mut a, outer), Ok(outer));
    }

    #[test]
    fn dead_binders_are_rejected_for_sum_out_and_integral_out() {
        // Fully dead SumOut.
        {
            // SumOut{z} over a body whose free variables are disjoint from {z} is an
            // ill-formed estimand (see `SimplifyError` docs): `eval_sum_out` evaluates it
            // as a literal `Σ_{z ∈ support(z)} dist`, so silently eliminating the SumOut
            // (the old, buggy behavior) would drop the `|support(z)|` multiplier and
            // divide the true value by it. `simplify` must reject it instead.
            let mut a = CausalExprArena::new();
            let empty = a.empty_var_set();
            let empty_i = a.empty_intervention_set();
            let y = a.intern_var_set([VariableId::from_raw(0)]);
            let z = a.intern_var_set([VariableId::from_raw(1)]);
            let dist = a.intern_distribution(y, empty, empty_i, DomainRef::Observational);
            let summed = a.intern(ExprNode::SumOut { variables: z, expr: dist });
            let err = simplify(&mut a, summed).unwrap_err();
            assert_eq!(err, SimplifyError::DeadSumOut { variables: vec![VariableId::from_raw(1)] });
        }

        // Partially dead SumOut reports only the dead binder.
        {
            // SumOut{w,z}(P(z)): z is live, w is dead and would multiply the result by |supp(w)|.
            let mut a = CausalExprArena::new();
            let empty = a.empty_var_set();
            let empty_i = a.empty_intervention_set();
            let z = a.intern_var_set([VariableId::from_raw(1)]);
            let wz = a.intern_var_set([VariableId::from_raw(0), VariableId::from_raw(1)]);
            let dist = a.intern_distribution(z, empty, empty_i, DomainRef::Observational);
            let summed = a.intern(ExprNode::SumOut { variables: wz, expr: dist });
            let err = simplify(&mut a, summed).unwrap_err();
            assert_eq!(err, SimplifyError::DeadSumOut { variables: vec![VariableId::from_raw(0)] });
        }

        // Merging cannot launder a dead outer SumOut.
        {
            // SumOut{w}(SumOut{z}(P(z))): the outer sum is fully dead. Merging into
            // SumOut{w,z}(P(z)) would make it look partially live.
            let mut a = CausalExprArena::new();
            let empty = a.empty_var_set();
            let empty_i = a.empty_intervention_set();
            let w = a.intern_var_set([VariableId::from_raw(0)]);
            let z = a.intern_var_set([VariableId::from_raw(1)]);
            let dist = a.intern_distribution(z, empty, empty_i, DomainRef::Observational);
            let inner = a.intern(ExprNode::SumOut { variables: z, expr: dist });
            let outer = a.intern(ExprNode::SumOut { variables: w, expr: inner });
            let err = simplify(&mut a, outer).unwrap_err();
            assert_eq!(err, SimplifyError::DeadSumOut { variables: vec![VariableId::from_raw(0)] });
        }

        // Partially dead and laundered IntegralOut.
        {
            let mut a = CausalExprArena::new();
            let empty = a.empty_var_set();
            let empty_i = a.empty_intervention_set();
            let w = a.intern_var_set([VariableId::from_raw(0)]);
            let z = a.intern_var_set([VariableId::from_raw(1)]);
            let wz = a.intern_var_set([VariableId::from_raw(0), VariableId::from_raw(1)]);
            let dist = a.intern_distribution(z, empty, empty_i, DomainRef::Observational);
            let partial = a.intern(ExprNode::IntegralOut { variables: wz, expr: dist });
            assert_eq!(
                simplify(&mut a, partial).unwrap_err(),
                SimplifyError::DeadIntegralOut { variables: vec![VariableId::from_raw(0)] }
            );
            let inner = a.intern(ExprNode::IntegralOut { variables: z, expr: dist });
            let outer = a.intern(ExprNode::IntegralOut { variables: w, expr: inner });
            assert_eq!(
                simplify(&mut a, outer).unwrap_err(),
                SimplifyError::DeadIntegralOut { variables: vec![VariableId::from_raw(0)] }
            );
        }

        // Fully dead IntegralOut.
        {
            // IntegralOut analogue of the dead SumOut case: collapsing IntegralOut{z}
            // to its z-independent body would drop the integration measure over z
            // entirely, which is worse than the SumOut case's scaling error. Must reject.
            let mut a = CausalExprArena::new();
            let empty = a.empty_var_set();
            let empty_i = a.empty_intervention_set();
            let y = a.intern_var_set([VariableId::from_raw(0)]);
            let z = a.intern_var_set([VariableId::from_raw(1)]);
            let dist = a.intern_distribution(y, empty, empty_i, DomainRef::Observational);
            let integrated = a.intern(ExprNode::IntegralOut { variables: z, expr: dist });
            let err = simplify(&mut a, integrated).unwrap_err();
            assert_eq!(
                err,
                SimplifyError::DeadIntegralOut { variables: vec![VariableId::from_raw(1)] }
            );
        }
    }

    #[test]
    fn marginal_conditional_recognises_nested_and_merged_shapes() {
        let mut a = CausalExprArena::new();
        let empty = a.empty_var_set();
        let none = a.empty_intervention_set();
        let v = VariableId::from_raw;
        let all = a.intern_var_set([v(0), v(1), v(2)]);
        let joint = a.intern_distribution(all, empty, none, DomainRef::Observational);
        let s2 = a.intern_var_set([v(2)]);
        let s12 = a.intern_var_set([v(1), v(2)]);
        let num = a.intern(ExprNode::SumOut { variables: s2, expr: joint });
        let den = a.intern(ExprNode::SumOut { variables: s12, expr: joint });
        // Σ_{v2} k / Σ_{v1,v2} k = P(v1 | v0).
        let found = marginal_conditional(&a, num, den).unwrap();
        assert_eq!(found.joint, joint);
        assert_eq!(found.numerator_summed, vec![v(2)]);
        assert_eq!(found.denominator_summed, vec![v(1), v(2)]);
        // k / Σ_{v1,v2} k has an empty numerator binder.
        let found = marginal_conditional(&a, joint, den).unwrap();
        assert!(found.numerator_summed.is_empty());
        // The recognizer handles nested binders and kernel wrappers.
        let inner = a.intern(ExprNode::SumOut { variables: s2, expr: joint });
        let s1 = a.intern_var_set([v(1)]);
        let nested = a.intern(ExprNode::SumOut { variables: s1, expr: inner });
        assert_eq!(
            marginal_conditional(&a, num, nested).unwrap().denominator_summed,
            vec![v(1), v(2)]
        );
        // Same binders on both sides, the reverse containment, or different joints do not match.
        assert!(marginal_conditional(&a, den, den).is_none());
        assert!(marginal_conditional(&a, den, num).is_none());
        let other = a.intern_distribution(all, empty, none, DomainRef::Interventional);
        let other_den = a.intern(ExprNode::SumOut { variables: s12, expr: other });
        assert!(marginal_conditional(&a, num, other_den).is_none());
        // Validation leaves the nested form available to the recognizer.
        let simplified = simplify(&mut a, nested).unwrap();
        assert_eq!(marginal_conditional(&a, num, simplified).unwrap().joint, joint);
    }

    #[test]
    fn product_simplification_keeps_evaluation_order_and_grouping() {
        // A singleton has only one result and one provider call.
        {
            let mut a = CausalExprArena::new();
            let empty = a.empty_var_set();
            let empty_i = a.empty_intervention_set();
            let v0 = a.intern_var_set([VariableId::from_raw(0)]);
            let v1 = a.intern_var_set([VariableId::from_raw(1)]);
            let d1 = a.intern_distribution(v0, empty, empty_i, DomainRef::Observational);
            let d2 = a.intern_distribution(v1, empty, empty_i, DomainRef::Observational);
            let inner = {
                let list = a.intern_list([d1]);
                a.intern(ExprNode::Product(list))
            };
            assert_eq!(simplify(&mut a, inner).unwrap(), d1);

            let nest = {
                let list_inner = a.intern_list([d1, d2]);
                let p_inner = a.intern(ExprNode::Product(list_inner));
                let list_outer = a.intern_list([p_inner, d1]);
                a.intern(ExprNode::Product(list_outer))
            };
            assert_eq!(simplify(&mut a, nest), Ok(nest));
        }

        // Products report their first hard refusal in operand order.
        {
            let mut a = CausalExprArena::new();
            let empty = a.empty_var_set();
            let empty_i = a.empty_intervention_set();
            let v0 = a.intern_var_set([VariableId::from_raw(0)]);
            let v1 = a.intern_var_set([VariableId::from_raw(1)]);
            let d1 = a.intern_distribution(v0, empty, empty_i, DomainRef::Observational);
            let d2 = a.intern_distribution(v1, empty, empty_i, DomainRef::Observational);
            let p1 = {
                let list = a.intern_list([d1, d2]);
                a.intern(ExprNode::Product(list))
            };
            let p2 = {
                let list = a.intern_list([d2, d1]);
                a.intern(ExprNode::Product(list))
            };
            assert_eq!(simplify(&mut a, p1), Ok(p1));
            assert_eq!(simplify(&mut a, p2), Ok(p2));
        }
    }

    #[test]
    fn simplify_idempotent() {
        let mut a = CausalExprArena::new();
        let id = a.backdoor_ate(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            &[VariableId::from_raw(2)],
            Value::f64(1.0),
            Value::f64(0.0),
        );
        let s1 = simplify(&mut a, id).unwrap();
        let s2 = simplify(&mut a, s1).unwrap();
        assert_eq!(s1, s2);
    }

    #[test]
    fn simplification_keeps_nested_ratio_boundaries() {
        let mut a = CausalExprArena::new();
        let empty = a.empty_var_set();
        let empty_i = a.empty_intervention_set();
        let v0 = a.intern_var_set([VariableId::from_raw(0)]);
        let v1 = a.intern_var_set([VariableId::from_raw(1)]);
        let v2 = a.intern_var_set([VariableId::from_raw(2)]);
        let da = a.intern_distribution(v0, empty, empty_i, DomainRef::Observational);
        let db = a.intern_distribution(v1, empty, empty_i, DomainRef::Observational);
        let dc = a.intern_distribution(v2, empty, empty_i, DomainRef::Observational);
        let ab = a.intern(ExprNode::Ratio { numerator: da, denominator: db });
        let nested = a.intern(ExprNode::Ratio { numerator: ab, denominator: dc });
        assert_eq!(simplify(&mut a, nested).unwrap(), nested);
    }

    #[test]
    fn contrast_rebuilds_children() {
        let mut a = CausalExprArena::new();
        let empty = a.empty_var_set();
        let empty_i = a.empty_intervention_set();
        let dist = a.intern_distribution(empty, empty, empty_i, DomainRef::Observational);
        let summed = a.intern(ExprNode::SumOut { variables: empty, expr: dist });
        let exp = a.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(VariableId::from_raw(0)),
            distribution: summed,
        });
        let contrast =
            a.intern(ExprNode::Contrast { left: exp, right: exp, op: ContrastOp::Difference });
        let s = simplify(&mut a, contrast).unwrap();
        match a.node(s) {
            ExprNode::Contrast { left, right, .. } => {
                match a.node(*left) {
                    ExprNode::Expectation { distribution, .. } => assert_eq!(*distribution, dist),
                    other => panic!("expected expectation, got {other:?}"),
                }
                assert_eq!(left, right);
            }
            other => panic!("expected contrast, got {other:?}"),
        }
    }

    #[test]
    fn shared_walk_matches_direct_recursion() {
        let mut arena = CausalExprArena::new();
        let v = VariableId::from_raw;
        let empty = arena.empty_var_set();
        let none = arena.empty_intervention_set();
        let symbolic = arena.intern_intervention_set([v(0)]);
        let y = arena.intern_var_set([v(1)]);
        let z = arena.intern_var_set([v(2)]);
        let yz = arena.intern_var_set([v(1), v(2)]);
        let dist = arena.intern_distribution(y, z, symbolic, DomainRef::Observational);
        let kernel = arena.intern_kernel(dist, z, "study", None);
        let integral = arena.intern(ExprNode::IntegralOut { variables: z, expr: kernel });
        let other = arena.intern_distribution(yz, empty, none, DomainRef::Interventional);
        let factors = arena.intern_list([integral, other]);
        let product = arena.intern(ExprNode::Product(factors));
        let ratio = arena.intern(ExprNode::Ratio { numerator: product, denominator: other });
        let expectation = arena.intern(ExprNode::Expectation {
            function: OutcomeExprId::identity(v(1)),
            distribution: ratio,
        });
        let summed = arena.intern(ExprNode::SumOut { variables: y, expr: other });
        let root = arena.intern(ExprNode::Contrast {
            left: expectation,
            right: summed,
            op: ContrastOp::Difference,
        });
        assert_same_values(&arena, root);
        let simplified = simplify(&mut arena, root).unwrap();
        assert_same_values(&arena, simplified);
        let renamed = arena.substitute(simplified, &[(v(0), v(3))]).unwrap();
        assert_same_values(&arena, renamed);
        assert_eq!(arena.distribution_leaves(root), leaves_recursive(&arena, root));
    }

    #[test]
    fn child_walk_keeps_the_rebuilt_derivation() {
        let mut arena = CausalExprArena::new();
        let empty = arena.empty_var_set();
        let none = arena.empty_intervention_set();
        let z = VariableId::from_raw(1);
        let zset = arena.intern_var_set([z]);
        let factor = arena.intern_distribution(zset, empty, none, DomainRef::Observational);
        let product = {
            let factors = arena.intern_list([factor]);
            arena.intern(ExprNode::Product(factors))
        };
        let summed = arena.intern(ExprNode::SumOut { variables: zset, expr: product });
        arena.set_derivation(summed, crate::DerivationMeta::rule("marginal", None));
        let kernel = arena.intern_kernel(summed, empty, "", None);
        arena.set_derivation(kernel, crate::DerivationMeta::rule("kernel", None));
        let simplified = simplify(&mut arena, kernel).unwrap();
        match arena.node(simplified) {
            ExprNode::Kernel { body, .. } => match arena.node(*body) {
                ExprNode::SumOut { variables, expr } => {
                    assert_eq!(*variables, zset);
                    assert_eq!(*expr, factor);
                }
                other => panic!("expected the unwrapped sum, got {other:?}"),
            },
            other => panic!("expected a kernel, got {other:?}"),
        }
        assert_eq!(arena.derivation(simplified).unwrap().rule.as_ref(), "kernel");
        let sum = match arena.node(simplified) {
            ExprNode::Kernel { body, .. } => *body,
            _ => unreachable!(),
        };
        assert_eq!(arena.derivation(sum).unwrap().rule.as_ref(), "marginal");
        assert!(arena.derivation(factor).is_none());
    }

    fn assert_same_values(arena: &CausalExprArena, id: ExprId) {
        let folded = free_vars(arena, id, &mut FreeMemo::new());
        let recursive = free_vars_recursive(arena, id, &mut FreeMemo::new());
        assert_eq!(folded.as_ref(), recursive.as_ref());
        assert_eq!(
            arena.pretty(id),
            crate::render::render_expr_recursive(arena, id, &crate::render::PRETTY)
        );
        assert_eq!(
            arena.latex(id),
            crate::render::render_expr_recursive(arena, id, &crate::render::LATEX)
        );
    }

    fn leaves_recursive(arena: &CausalExprArena, id: ExprId) -> Vec<ExprId> {
        fn walk(
            arena: &CausalExprArena,
            id: ExprId,
            out: &mut Vec<ExprId>,
            seen: &mut std::collections::HashSet<ExprId>,
        ) {
            if !seen.insert(id) {
                return;
            }
            match arena.node(id) {
                ExprNode::Distribution { .. } => out.push(id),
                ExprNode::Kernel { body, .. } => walk(arena, *body, out, seen),
                ExprNode::Product(list) => {
                    for &child in arena.list(*list) {
                        walk(arena, child, out, seen);
                    }
                }
                ExprNode::SumOut { expr, .. } | ExprNode::IntegralOut { expr, .. } => {
                    walk(arena, *expr, out, seen);
                }
                ExprNode::Ratio { numerator, denominator } => {
                    walk(arena, *numerator, out, seen);
                    walk(arena, *denominator, out, seen);
                }
                ExprNode::Expectation { distribution, .. } => walk(arena, *distribution, out, seen),
                ExprNode::Contrast { left, right, .. } => {
                    walk(arena, *left, out, seen);
                    walk(arena, *right, out, seen);
                }
            }
        }
        let mut out = Vec::new();
        walk(arena, id, &mut out, &mut std::collections::HashSet::new());
        out
    }
}
