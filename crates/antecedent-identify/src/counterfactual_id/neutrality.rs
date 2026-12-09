//! Whether the Dirichlet posterior mean of an identified contrast is its value on the
//! posterior-mean law.
//!
//! Under `Dirichlet(counts)` on the cells of the joint, the joint is completely neutral: for any
//! order of the variables grouped into consecutive blocks, the marginal of the first block and
//! the conditional of every later block given each configuration of the earlier ones are
//! mutually independent Dirichlet vectors, each with its empirical conditional as its mean. A
//! numerator that, divided by the probability of the conditioning event, is a sum of products
//! reading at most one entry of any one such vector therefore has the posterior mean of its
//! value on the empirical law, which is the posterior-mean law. The observed mean
//! `E[Y | X = x']` reads one aggregated conditional per level and always has that property.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    BTreeSet, CausalExprArena, CfTerm, CfValue, CounterfactualFunctional,
    CounterfactualIdDerivation, CounterfactualIdShape, ExprId, ExprNode, HashMap, VariableId,
};

/// Recursion-call equivalents one expanded product costs: its entries are cloned and compared
/// pairwise, so the products a numerator may expand into are the context's general-ID work limit
/// divided by this. At the default limit of `2^20` calls that is the 4096 products the analysis
/// has always admitted before it declines to decide.
const CALLS_PER_PRODUCT: u64 = 256;

/// Most products a numerator is expanded into before the analysis declines to decide.
fn product_limit() -> usize {
    usize::try_from(antecedent_core::numerical_admission::id_work_limit() / CALLS_PER_PRODUCT)
        .unwrap_or(usize::MAX)
}

/// A level an entry reads: a literal level (IEEE bits) or a symbol a sum binds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Level {
    Literal(u64),
    Symbol(u64),
}

/// One entry of one block conditional: block `block` at the levels `config` of the variables
/// of the earlier blocks, and the levels `value` of the block's own variables.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Entry {
    block: usize,
    config: Vec<Level>,
    value: Vec<Level>,
}

impl Entry {
    /// Whether the two entries belong to distinct conditional vectors for every value of the
    /// symbols: another block, or a configuration that differs at a literal level.
    fn surely_distinct_vector(&self, other: &Self) -> bool {
        self.block != other.block
            || self
                .config
                .iter()
                .zip(&other.config)
                .any(|pair| matches!(pair, (Level::Literal(a), Level::Literal(b)) if a != b))
    }
}

/// A product of entries.
type Product = Vec<Entry>;

/// The block structure every conditional of a derivation is read in.
struct Blocks {
    /// The chain of down-sets, strictly increasing, the empty set first.
    chain: Vec<BTreeSet<VariableId>>,
    /// Fresh symbols for variables a sum or the evaluator binds inside a term.
    next_symbol: u64,
}

impl Blocks {
    /// The chain of the sets `C` and `C ∪ A` of every conditional `P(A | C)` and of the
    /// conditioning event's variables, when they are totally ordered by inclusion.
    fn of(
        distributions: &[(BTreeSet<VariableId>, BTreeSet<VariableId>)],
        given: &BTreeSet<VariableId>,
    ) -> Option<Self> {
        let mut sets: Vec<BTreeSet<VariableId>> = vec![BTreeSet::new(), given.clone()];
        for (vars, cond) in distributions {
            sets.push(cond.clone());
            sets.push(cond.union(vars).copied().collect());
        }
        sets.sort_by_key(BTreeSet::len);
        sets.dedup();
        if sets
            .windows(2)
            .any(|pair| pair[0].len() == pair[1].len() || !pair[0].is_subset(&pair[1]))
        {
            return None;
        }
        Some(Self { chain: sets, next_symbol: 1 << 32 })
    }

    fn position(&self, set: &BTreeSet<VariableId>) -> Option<usize> {
        self.chain.iter().position(|candidate| candidate == set)
    }

    fn fresh(&mut self) -> Level {
        self.next_symbol += 1;
        Level::Symbol(self.next_symbol)
    }

    /// The entries `P(A | C)` reads at `bindings`: one per block between `C` and `C ∪ A`.
    fn conditional(
        &mut self,
        vars: &BTreeSet<VariableId>,
        cond: &BTreeSet<VariableId>,
        bindings: &mut HashMap<VariableId, Level>,
    ) -> Option<Product> {
        let low = self.position(cond)?;
        let high = self.position(&cond.union(vars).copied().collect())?;
        let mut level = |variable: VariableId, blocks: &mut Self| {
            *bindings.entry(variable).or_insert_with(|| blocks.fresh())
        };
        let mut product = Vec::with_capacity(high - low);
        for block in low + 1..=high {
            let before: Vec<VariableId> = self.chain[block - 1].iter().copied().collect();
            let own: Vec<VariableId> =
                self.chain[block].difference(&self.chain[block - 1]).copied().collect();
            let config = before.into_iter().map(|v| level(v, self)).collect();
            let value = own.into_iter().map(|v| level(v, self)).collect();
            product.push(Entry { block, config, value });
        }
        Some(product)
    }

    /// The products the expression at `id` sums, or `None` outside the algebra of sums and
    /// products of conditionals.
    fn expression(
        &mut self,
        arena: &CausalExprArena,
        id: ExprId,
        bindings: &mut HashMap<VariableId, Level>,
    ) -> Option<Vec<Product>> {
        match arena.node(id) {
            ExprNode::Distribution { variables, conditioned_on, .. } => {
                let vars: BTreeSet<VariableId> =
                    arena.var_set(*variables).iter().copied().collect();
                let cond: BTreeSet<VariableId> =
                    arena.var_set(*conditioned_on).iter().copied().collect();
                Some(vec![self.conditional(&vars, &cond, bindings)?])
            }
            ExprNode::Product(list) => {
                let mut products = vec![Vec::new()];
                for &factor in arena.list(*list) {
                    let expanded = self.expression(arena, factor, bindings)?;
                    products = multiply(&products, &expanded)?;
                }
                Some(products)
            }
            ExprNode::SumOut { variables, expr } => {
                let summed = arena.var_set(*variables).to_vec();
                let saved: Vec<(VariableId, Option<Level>)> = summed
                    .iter()
                    .map(|&variable| {
                        let fresh = self.fresh();
                        (variable, bindings.insert(variable, fresh))
                    })
                    .collect();
                let products = self.expression(arena, *expr, bindings);
                for (variable, before) in saved {
                    match before {
                        Some(level) => bindings.insert(variable, level),
                        None => bindings.remove(&variable),
                    };
                }
                products
            }
            ExprNode::Ratio { .. }
            | ExprNode::IntegralOut { .. }
            | ExprNode::Kernel { .. }
            | ExprNode::Expectation { .. }
            | ExprNode::Contrast { .. } => None,
        }
    }

    /// The products a district term sums, its intervention and event levels bound.
    fn term(&mut self, term: &CfTerm) -> Option<Vec<Product>> {
        let mut bindings: HashMap<VariableId, Level> = term
            .intervention
            .iter()
            .chain(&term.event)
            .map(|&(variable, value)| (VariableId::from_raw(variable), level_of(value)))
            .collect();
        self.expression(&term.arena, term.expression, &mut bindings)
    }

    /// The products a level's functional sums.
    fn functional(&mut self, functional: &CounterfactualFunctional) -> Option<Vec<Product>> {
        match functional {
            CounterfactualFunctional::One => Some(vec![Vec::new()]),
            CounterfactualFunctional::Zero => Some(Vec::new()),
            CounterfactualFunctional::Term(term) => self.term(term),
            CounterfactualFunctional::Sum { factors, .. } => {
                let mut products = vec![Vec::new()];
                for factor in factors {
                    let expanded = self.functional(factor)?;
                    products = multiply(&products, &expanded)?;
                }
                Some(products)
            }
            // `P_x(y) - P(y, x)` is clamped at zero: not a polynomial of the conditionals.
            CounterfactualFunctional::ConsistencyComplement { .. } => None,
        }
    }
}

fn level_of(value: CfValue) -> Level {
    match value {
        CfValue::Level(bits) => Level::Literal(bits),
        CfValue::Symbol(id) => Level::Symbol(u64::from(id)),
    }
}

/// Every product of one product of `left` and one of `right`, or `None` past the product limit.
fn multiply(left: &[Product], right: &[Product]) -> Option<Vec<Product>> {
    if left.len().checked_mul(right.len())? > product_limit() {
        return None;
    }
    Some(
        left.iter()
            .flat_map(|a| {
                right.iter().map(move |b| {
                    let mut product = a.clone();
                    product.extend(b.iter().cloned());
                    product
                })
            })
            .collect(),
    )
}

/// Every conditional `P(A | C)` the expression at `root` reads.
fn conditionals(
    arena: &CausalExprArena,
    root: ExprId,
    out: &mut Vec<(BTreeSet<VariableId>, BTreeSet<VariableId>)>,
) {
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id.raw()) {
            continue;
        }
        match arena.node(id) {
            ExprNode::Distribution { variables, conditioned_on, .. } => out.push((
                arena.var_set(*variables).iter().copied().collect(),
                arena.var_set(*conditioned_on).iter().copied().collect(),
            )),
            ExprNode::Product(list) => stack.extend(arena.list(*list).iter().copied()),
            ExprNode::SumOut { expr, .. } | ExprNode::IntegralOut { expr, .. } => stack.push(*expr),
            ExprNode::Ratio { numerator, denominator } => {
                stack.push(*numerator);
                stack.push(*denominator);
            }
            ExprNode::Kernel { body, .. } => stack.push(*body),
            ExprNode::Expectation { distribution, .. } => stack.push(*distribution),
            ExprNode::Contrast { left, right, .. } => {
                stack.push(*left);
                stack.push(*right);
            }
        }
    }
}

impl CounterfactualIdDerivation {
    /// Whether the posterior mean of the effect under `Dirichlet(counts)` on the cells is the
    /// effect on the posterior-mean law, the empirical law: every conditional the
    /// terms read is a product of block conditionals of one block order, the conditioning
    /// event `P(X = x')` is a product of block entries that every product of every numerator
    /// holds, and once it is cancelled no product reads two entries of one conditional vector.
    ///
    /// The analysis is a sufficient condition: `false` means the property is not shown, and
    /// the posterior mean is then the mean of the draws.
    #[must_use]
    pub fn neutral_under_dirichlet(&self) -> bool {
        if !matches!(self.shape, CounterfactualIdShape::EffectOnTreated { .. }) {
            return false;
        }
        let mut distributions = Vec::new();
        for term in self.terms() {
            conditionals(&term.arena, term.expression, &mut distributions);
        }
        let given: BTreeSet<VariableId> =
            self.given.iter().map(|&(variable, _)| VariableId::from_raw(variable)).collect();
        let Some(mut blocks) = Blocks::of(&distributions, &given) else {
            return false;
        };
        let Some(given_entries) = given_entries(&mut blocks, &self.given) else {
            return false;
        };
        self.numerators.iter().all(|(_, functional)| {
            blocks.functional(functional).is_some_and(|products| {
                products.into_iter().all(|product| neutral_product(product, &given_entries))
            })
        })
    }
}

/// The entries `P(X = x')` is the product of.
fn given_entries(blocks: &mut Blocks, given: &[(u32, u64)]) -> Option<Product> {
    let vars: BTreeSet<VariableId> =
        given.iter().map(|&(variable, _)| VariableId::from_raw(variable)).collect();
    let mut bindings: HashMap<VariableId, Level> = given
        .iter()
        .map(|&(variable, bits)| (VariableId::from_raw(variable), Level::Literal(bits)))
        .collect();
    blocks.conditional(&vars, &BTreeSet::new(), &mut bindings)
}

/// Whether `product`, with one occurrence of every entry of `P(X = x')` cancelled, reads at
/// most one entry of every conditional vector.
fn neutral_product(mut product: Product, given: &[Entry]) -> bool {
    for entry in given {
        match product.iter().position(|candidate| candidate == entry) {
            Some(index) => {
                product.swap_remove(index);
            }
            None => return false,
        }
    }
    product.iter().enumerate().all(|(index, entry)| {
        product[index + 1..].iter().all(|other| entry.surely_distinct_vector(other))
    })
}
