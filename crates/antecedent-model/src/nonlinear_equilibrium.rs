// SPDX-License-Identifier: MIT OR Apache-2.0
//! Nonlinear additive-noise equilibrium SCMs, compiled by SCCs.
//!
//! `x_i = intercept_i + activation_i(sum_j weight_ij x_j) + u_i`.
//! Built-ins have global derivative bounds, so a block infinity-norm bound below
//! one proves contraction on R^k for every fixed parent/noise input. A numerical
//! Newton result has no such interpretation. Likelihood uses the free-system
//! Jacobian; hard clamps retain the marginal, not conditional, disturbance law.

use self::invalid_equilibrium_input as invalid;
use crate::mechanism_expr::{MechanismEvaluation, MechanismTape, tanh_derivative};
use crate::sparse_equilibrium::{
    CsrMatrix, FactorError, SolveEvidence, SolverBudgetCode, SparseLu, infinity_condition_estimate,
    nonnegative_spectral_upper_bound,
};
use antecedent_core::ExecutionContext;
use antecedent_graph::{CyclicDigraph, DenseNodeId};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::time::Instant;
use thiserror::Error;

/// The former fixed bytes admitted for each dense `n x n` matrix. The dense disturbance
/// covariance is now admitted against the memory limit of the execution context.
#[deprecated(
    since = "3.1.0",
    note = "dense covariance is admitted against the context's memory limit; removed in 4.0"
)]
pub const MAX_DENSE_MATRIX_BYTES: usize = 128 << 20;

/// The former fixed model-order ceiling (4096), the largest `n` whose dense `f64` covariance
/// fit the former fixed matrix bytes. The order is now admitted against the memory limit by
/// [`admit_dense_order`].
#[deprecated(
    since = "3.1.0",
    note = "the order is admitted against the context's memory limit; removed in 4.0"
)]
pub const MAX_ORDER: usize = 4096;

/// Block size a sparse solve starts from when the caller declares none: a tuning default for
/// the dense work inside one block, not a bound on the model.
const DEFAULT_BLOCK_SIZE: usize = 4096;

/// Admit the dense `n x n` `f64` disturbance covariance of a model of order `n` against
/// `memory_limit` (no limit admits every order whose byte count is representable).
///
/// # Errors
/// The `solver_model_order_budget` refusal when the matrix exceeds the limit.
pub fn admit_dense_order_within(
    n: usize,
    memory_limit: Option<u64>,
) -> Result<(), EquilibriumError> {
    let bytes = (n as u128).saturating_mul(n as u128).saturating_mul(8);
    match memory_limit {
        Some(limit) if bytes > u128::from(limit) => {
            // The largest order whose matrix fits: floor(sqrt(limit / 8)).
            let fits = (limit / 8).isqrt();
            Err(SolverBudgetCode::ModelOrder.refusal(n as u64, fits))
        }
        None if bytes > u128::from(u64::MAX) => {
            Err(SolverBudgetCode::ModelOrder.refusal(n as u64, u64::from(u32::MAX)))
        }
        _ => Ok(()),
    }
}

/// [`admit_dense_order_within`] against the active workflow's memory limit.
///
/// # Errors
/// As [`admit_dense_order_within`].
pub fn admit_dense_order(n: usize) -> Result<(), EquilibriumError> {
    admit_dense_order_within(n, antecedent_core::numerical_admission::memory_limit_bytes())
}

/// Serializable scalar mechanisms with global Lipschitz constant one.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// Identity; the linear family is a specialization.
    Identity,
    /// Smooth bounded saturation.
    Tanh,
    /// Smooth non-monotone response.
    Sin,
    /// Piecewise-linear response; its almost-everywhere derivative uses zero at the kink.
    Relu,
}
impl Activation {
    pub(crate) fn value(self, x: f64) -> f64 {
        match self {
            Self::Identity => x,
            Self::Tanh => x.tanh(),
            Self::Sin => x.sin(),
            Self::Relu => x.max(0.0),
        }
    }
    pub(crate) fn derivative(self, x: f64) -> f64 {
        match self {
            Self::Identity => 1.0,
            Self::Tanh => tanh_derivative(x, x.tanh()),
            Self::Sin => x.cos(),
            Self::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Serializable mechanism. Row `i` is the mechanism for variable `i`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Equation {
    /// Stable mechanism identity, unique within a model.
    pub id: String,
    /// Additive intercept outside the activation.
    pub intercept: f64,
    /// Incoming coefficients in dense variable order, including self-feedback.
    pub weights: Vec<f64>,
    /// Scalar nonlinearity.
    pub activation: Activation,
    /// Optional compositional mechanism; legacy weights must be zero when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expression: Option<crate::mechanism_expr::MechanismExpression>,
    /// Local finite parameters for the compositional mechanism.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parameters: Vec<f64>,
}
impl Equation {
    /// Validate a mechanism independently of equilibrium or dynamic semantics.
    pub fn validate(&self, order: usize) -> Result<(), EquilibriumError> {
        if self.id.trim().is_empty()
            || self.id.len() > 256
            || !self.intercept.is_finite()
            || self.weights.len() != order
            || !finite(&self.weights)
            || !finite(&self.parameters)
        {
            return Err(invalid("mechanism identity, shape or coefficients"));
        }
        if let Some(expression) = &self.expression {
            if self.activation != Activation::Identity || self.weights.iter().any(|&x| x != 0.0) {
                return Err(invalid(
                    "compositional mechanism requires zero legacy weights and identity activation",
                ));
            }
            expression.compile(order, self.parameters.len())?;
        } else if !self.parameters.is_empty() {
            return Err(invalid("parameters require a compositional expression"));
        }
        Ok(())
    }
    /// Endogenous coordinates actually read by this mechanism.
    pub fn reads(&self) -> Result<Vec<usize>, EquilibriumError> {
        if let Some(expression) = &self.expression {
            Ok(expression.compile(self.weights.len(), self.parameters.len())?.reads().to_vec())
        } else {
            Ok(self
                .weights
                .iter()
                .enumerate()
                .filter_map(|(i, &w)| (w != 0.0).then_some(i))
                .collect())
        }
    }
    /// Scalar structural value before adding the joint disturbance.
    pub fn structural_value(&self, state: &[f64]) -> Result<f64, EquilibriumError> {
        if state.len() != self.weights.len() {
            return Err(invalid("mechanism state shape"));
        }
        let value = if let Some(expression) = &self.expression {
            expression
                .compile(state.len(), self.parameters.len())?
                .evaluate(state, &self.parameters)?
                .value()
        } else {
            self.activation.value(dot(&self.weights, state))
        };
        Ok(self.intercept + value)
    }
    /// Endogenous derivatives in original variable order.
    pub fn input_derivatives(&self, state: &[f64]) -> Result<Vec<f64>, EquilibriumError> {
        if state.len() != self.weights.len() {
            return Err(invalid("mechanism state shape"));
        }
        if let Some(expression) = &self.expression {
            Ok(expression
                .compile(state.len(), self.parameters.len())?
                .evaluate(state, &self.parameters)?
                .gradient()
                .to_vec())
        } else {
            let d = self.activation.derivative(dot(&self.weights, state));
            Ok(self.weights.iter().map(|w| d * w).collect())
        }
    }
    /// Absolute derivative bounds valid over all endogenous states.
    pub fn derivative_bounds(&self) -> Result<Vec<f64>, EquilibriumError> {
        if let Some(expression) = &self.expression {
            expression
                .compile(self.weights.len(), self.parameters.len())?
                .derivative_bounds(&self.parameters)
        } else {
            Ok(self.weights.iter().map(|w| w.abs()).collect())
        }
    }
}

/// Compiled mechanism tapes and one evaluation buffer shared by a pass of residual probes.
struct StructuralTapes<'a> {
    tapes: Cow<'a, [Option<MechanismTape>]>,
    scratch: MechanismEvaluation,
}

/// Specified structural model; construction/deserialization does not establish identification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EquilibriumModel {
    /// One equation per variable.
    pub equations: Vec<Equation>,
    /// Joint zero-mean Gaussian disturbance covariance, row-major.
    pub noise_covariance: Vec<f64>,
}

/// Hard-clamp intervention, not conditioning on observations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clamp {
    /// Dense variable index.
    pub variable: usize,
    /// Fixed structural value.
    pub value: f64,
}

/// Explicit numerical policy retained alongside an execution.
///
/// The budget fields are admission bounds, not numerical tolerances: a system that would
/// exceed one is refused before or during the solve with a distinct
/// [`SolverBudgetCode`], and is never silently truncated.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolvePolicy {
    /// Absolute equation-residual tolerance.
    pub tolerance: f64,
    /// Maximum iterations per block.
    pub max_iterations: usize,
    /// Require global block contraction; otherwise use damped Newton.
    pub require_contraction: bool,
    /// Maximum structural nonzeros of the free Jacobian.
    #[serde(default = "default_max_nnz", skip_serializing_if = "is_default_max_nnz")]
    pub max_nnz: usize,
    /// Maximum order of one strongly connected block.
    #[serde(default = "default_max_block_size", skip_serializing_if = "is_default_max_block_size")]
    pub max_block_size: usize,
    /// Maximum estimated solver memory in bytes. Unbounded by default: the execution's memory
    /// limit (admission pool) is the physical control; this is an additional declared bound.
    #[serde(default = "default_max_bytes", skip_serializing_if = "is_default_max_bytes")]
    pub max_bytes: u64,
    /// Maximum sparse-LU entries (fill-in included) of one factorization.
    #[serde(
        default = "default_max_factor_fill",
        skip_serializing_if = "is_default_max_factor_fill"
    )]
    pub max_factor_fill: usize,
    /// Maximum iterations summed over all blocks.
    #[serde(
        default = "default_max_total_iterations",
        skip_serializing_if = "is_default_max_total_iterations"
    )]
    pub max_total_iterations: usize,
    /// Wall-clock deadline in milliseconds; `None` is unbounded. `Some(0)` is already expired.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wall_clock_ms: Option<u64>,
    /// Condition estimate above which the result is flagged ill conditioned.
    #[serde(
        default = "default_condition_warning",
        skip_serializing_if = "is_default_condition_warning"
    )]
    pub condition_warning: f64,
    /// Power iterations for the spectral-radius bound of each block.
    #[serde(
        default = "default_spectral_iterations",
        skip_serializing_if = "is_default_spectral_iterations"
    )]
    pub spectral_iterations: usize,
}
#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicate")]
fn is_default_max_nnz(value: &usize) -> bool {
    *value == default_max_nnz()
}
#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicate")]
fn is_default_max_block_size(value: &usize) -> bool {
    *value == default_max_block_size()
}
#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicate")]
fn is_default_max_bytes(value: &u64) -> bool {
    *value == default_max_bytes()
}
#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicate")]
fn is_default_max_factor_fill(value: &usize) -> bool {
    *value == default_max_factor_fill()
}
#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicate")]
fn is_default_max_total_iterations(value: &usize) -> bool {
    *value == default_max_total_iterations()
}
#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicate")]
fn is_default_condition_warning(value: &f64) -> bool {
    value.to_bits() == default_condition_warning().to_bits()
}
#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicate")]
fn is_default_spectral_iterations(value: &usize) -> bool {
    *value == default_spectral_iterations()
}
fn default_max_nnz() -> usize {
    8_000_000
}
fn default_max_block_size() -> usize {
    DEFAULT_BLOCK_SIZE
}
fn default_max_bytes() -> u64 {
    // Unbounded by default: physical memory is owned by the execution admission pool.
    u64::MAX
}
fn default_max_factor_fill() -> usize {
    16_000_000
}
fn default_max_total_iterations() -> usize {
    10_000_000
}
fn default_condition_warning() -> f64 {
    1e8
}
fn default_spectral_iterations() -> usize {
    200
}
impl Default for SolvePolicy {
    fn default() -> Self {
        Self {
            tolerance: 1e-10,
            max_iterations: 1000,
            require_contraction: true,
            max_nnz: default_max_nnz(),
            max_block_size: default_max_block_size(),
            max_bytes: default_max_bytes(),
            max_factor_fill: default_max_factor_fill(),
            max_total_iterations: default_max_total_iterations(),
            max_wall_clock_ms: None,
            condition_warning: default_condition_warning(),
            spectral_iterations: default_spectral_iterations(),
        }
    }
}
impl SolvePolicy {
    /// Reject a malformed policy before any work.
    pub fn validate(&self) -> Result<(), EquilibriumError> {
        if !self.tolerance.is_finite()
            || self.tolerance <= 0.0
            || self.max_iterations == 0
            || self.max_nnz == 0
            || self.max_block_size == 0
            || self.max_bytes == 0
            || self.max_factor_fill == 0
            || self.max_total_iterations == 0
            || !self.condition_warning.is_finite()
            || self.condition_warning <= 1.0
            || self.spectral_iterations == 0
        {
            return Err(invalid("solve policy"));
        }
        Ok(())
    }
}

/// What the execution actually established.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EquilibriumResult {
    /// One equilibrium in dense order.
    pub values: Vec<f64>,
    /// Maximum free-equation residual.
    pub residual: f64,
    /// Total iterations, across blocks.
    pub iterations: usize,
    /// True only when every free block has a contraction or verified affine-bijection certificate.
    pub globally_unique: bool,
    /// Existence is proved by a structural certificate, independently of residual convergence.
    pub existence_certified: bool,
    /// True after a finite residual check; this alone proves neither existence nor uniqueness.
    pub numerical_converged: bool,
    /// No causal dynamics are declared by a static equilibrium SCM; stability is therefore absent.
    pub dynamic_stability: Option<bool>,
    /// Floating-point infinity-norm condition estimate of the full free residual Jacobian.
    /// Absent for an empty, singular or nonfinite system; not a rigorous conditioning bound.
    pub jacobian_condition_estimate: Option<f64>,
    /// SCCs of the intervened execution in source-before-sink order.
    pub blocks: Vec<Vec<usize>>,
    /// Sparse-solver evidence: block structure, resource accounting, existence/uniqueness and
    /// nonsingularity diagnostics. Unrecorded (default) for solvers that do not produce it, and
    /// then omitted from the serialized result.
    #[serde(default, skip_serializing_if = "SolveEvidence::is_unrecorded")]
    pub evidence: SolveEvidence,
}

/// A sampled equilibrium row and its known intervention regime.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegimeRow {
    /// Observed values in dense order.
    pub values: Vec<f64>,
    /// Replaced mechanisms.
    pub clamps: Vec<Clamp>,
}

/// Explicit failure; no failed solve becomes a causal answer.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum EquilibriumError {
    /// Malformed shape, non-finite input, duplicate identity, or invalid policy.
    #[error("invalid equilibrium input: {0}")]
    Invalid(String),
    /// A requested certificate was not earned.
    #[error("free block is not certified contractive (bound {bound})")]
    Uncertified {
        /// Computed global Lipschitz upper bound.
        bound: f64,
    },
    /// An iteration stopped without a verified root.
    #[error("equilibrium solver did not converge; residual {residual}")]
    Nonconvergence {
        /// Last free-equation residual.
        residual: f64,
    },
    /// A singular free-system Jacobian or covariance.
    #[error("singular equilibrium matrix")]
    Singular,
    /// Shared resource admission or cancellation failed.
    #[error("equilibrium resource refusal: {0}")]
    Resource(String),
    /// A foreign local-mechanism callback raised. The failure is structured data, so a
    /// host binding finds the exception it retained from the error chain; the text is the
    /// same as the [`Self::Invalid`] it replaces.
    #[error("invalid equilibrium input: local callback {mechanism}: {failure}")]
    CallbackFailed {
        /// The mechanism whose callback raised.
        mechanism: String,
        /// The structured failure.
        #[source]
        failure: antecedent_core::CallbackFailure,
    },
}

/// Construct an invalid equilibrium input error with the supplied message.
#[must_use]
pub(crate) fn invalid_equilibrium_input(message: &str) -> EquilibriumError {
    EquilibriumError::Invalid(message.into())
}
fn finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}
/// Disturbance-independent solve structure of a validated model under one clamp set.
#[derive(Clone, Debug)]
pub(crate) struct SolveShape {
    free: Vec<usize>,
    reads: Vec<Vec<usize>>,
    blocks: Vec<Vec<usize>>,
    jacobian_nnz: usize,
    largest_block: usize,
    tape_nodes: usize,
}
impl SolveShape {
    pub(crate) fn blocks(&self) -> &[Vec<usize>] {
        &self.blocks
    }
}
/// Cancellation and wall-clock admission, counted for resource accounting.
struct Budget<'a> {
    ctx: &'a ExecutionContext,
    started: Instant,
    wall_ms: Option<u64>,
    checks: usize,
}
impl Budget<'_> {
    fn tick(&mut self) -> Result<(), EquilibriumError> {
        self.checks += 1;
        check_cancel(self.ctx)?;
        if let Some(limit) = self.wall_ms {
            let elapsed = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
            if elapsed >= limit {
                return Err(SolverBudgetCode::WallClock.refusal(elapsed, limit));
            }
        }
        Ok(())
    }
}
/// Contraction bounds of one SCC block.
pub(crate) struct BlockCertificate {
    pub(crate) row_sum: f64,
    pub(crate) spectral: f64,
    pub(crate) spectral_iterations: usize,
    pub(crate) bound: f64,
}
pub(crate) fn local_positions(rows: &[usize]) -> HashMap<usize, usize> {
    rows.iter().copied().enumerate().map(|(a, i)| (i, a)).collect()
}
fn factor_failure(error: FactorError, residual: f64, max_fill: usize) -> EquilibriumError {
    match error {
        FactorError::Singular => EquilibriumError::Singular,
        FactorError::NonFinite => EquilibriumError::Nonconvergence { residual },
        FactorError::FillBudget(required) => {
            SolverBudgetCode::FactorFill.refusal(required as u64, max_fill as u64)
        }
        FactorError::Interrupted(error) => error,
    }
}
pub(crate) fn check_cancel(ctx: &ExecutionContext) -> Result<(), EquilibriumError> {
    if ctx.cancellation.is_cancelled() {
        Err(EquilibriumError::Resource("cancelled".into()))
    } else {
        Ok(())
    }
}

impl EquilibriumModel {
    /// Validate structural shape, unique mechanism ids and positive-definite joint noise.
    pub fn validate(&self) -> Result<(), EquilibriumError> {
        let n = self.equations.len();
        admit_dense_order(n)?;
        if n == 0 || self.noise_covariance.len() != n * n {
            return Err(invalid("model order/covariance shape"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for equation in &self.equations {
            equation.validate(n)?;
            if !ids.insert(&equation.id) {
                return Err(invalid("duplicate mechanism identity"));
            }
        }
        cholesky(&self.noise_covariance, n)?;
        Ok(())
    }

    /// Number of endogenous variables.
    #[must_use]
    pub fn order(&self) -> usize {
        self.equations.len()
    }

    /// Structural mean at one state; joint noise is added by the execution.
    pub fn mechanism_values(&self, state: &[f64]) -> Result<Vec<f64>, EquilibriumError> {
        self.validate()?;
        self.check_vector(state)?;
        self.equations.iter().map(|e| e.structural_value(state)).collect()
    }

    fn check_vector(&self, values: &[f64]) -> Result<(), EquilibriumError> {
        if values.len() != self.order() || !finite(values) {
            return Err(invalid("state/noise dimension or nonfinite"));
        }
        Ok(())
    }

    pub(crate) fn free_indices(&self, clamps: &[Clamp]) -> Result<Vec<usize>, EquilibriumError> {
        let n = self.order();
        let mut seen = vec![false; n];
        for c in clamps {
            if c.variable >= n || !c.value.is_finite() || seen[c.variable] {
                return Err(invalid("clamp target, value, or duplicate"));
            }
            seen[c.variable] = true;
        }
        Ok((0..n).filter(|&i| !seen[i]).collect())
    }

    /// Mechanism read sets, computed once for every equation.
    pub(crate) fn read_sets(&self) -> Result<Vec<Vec<usize>>, EquilibriumError> {
        self.equations.iter().map(Equation::reads).collect()
    }

    /// Compile the free-variable graph into SCC solve blocks.
    pub fn blocks(&self, clamps: &[Clamp]) -> Result<Vec<Vec<usize>>, EquilibriumError> {
        self.validate()?;
        let free = self.free_indices(clamps)?;
        let reads = self.read_sets()?;
        self.blocks_from_reads(&free, &reads)
    }

    /// SCC blocks of the free-variable graph from precomputed read sets, in
    /// source-before-sink order. Cost is linear in the structural nonzeros.
    pub(crate) fn blocks_from_reads(
        &self,
        free: &[usize],
        reads: &[Vec<usize>],
    ) -> Result<Vec<Vec<usize>>, EquilibriumError> {
        let count = u32::try_from(free.len()).map_err(|_| invalid("graph order"))?;
        let mut position = vec![usize::MAX; self.order()];
        for (at, &i) in free.iter().enumerate() {
            position[i] = at;
        }
        let mut graph = CyclicDigraph::with_variables(count);
        for (to, &i) in free.iter().enumerate() {
            for &j in &reads[i] {
                let from = position[j];
                if i != j && from != usize::MAX {
                    graph
                        .insert_directed(
                            DenseNodeId::from_raw(
                                u32::try_from(from).map_err(|_| invalid("node id"))?,
                            ),
                            DenseNodeId::from_raw(
                                u32::try_from(to).map_err(|_| invalid("node id"))?,
                            ),
                        )
                        .map_err(|e| invalid(&e.to_string()))?;
                }
            }
        }
        Ok(graph
            .condensation()
            .components()
            .iter()
            .map(|c| c.iter().map(|id| free[id.as_usize()]).collect())
            .collect())
    }

    /// Solve a specified noise realization. Initialization is numerical, not a selection law.
    /// Uncertified Newton roots are reported only as numerical solutions.
    ///
    /// The free Jacobian is sparse. Blocks are strongly connected components solved in
    /// topological order; a contractive block is iterated, any other block takes damped Newton
    /// steps whose linear systems are solved by sparse LU. Structural nonzeros, block order,
    /// estimated memory, factor fill, iteration count and wall-clock time are admitted against
    /// the [`SolvePolicy`], each with its own [`SolverBudgetCode`].
    pub fn solve(
        &self,
        noise: &[f64],
        clamps: &[Clamp],
        initial: &[f64],
        policy: SolvePolicy,
        ctx: &ExecutionContext,
    ) -> Result<EquilibriumResult, EquilibriumError> {
        self.validate()?;
        let shape = self.solve_shape(clamps)?;
        self.solve_shaped(&shape, noise, clamps, initial, policy, ctx)
    }

    /// The solve structure of the model under `clamps`: free variables, read sets, the SCC
    /// blocks, the Jacobian's structural nonzeros and the largest expression tape. None of it
    /// depends on the disturbance, the initial guess or the policy, so a plan that solves many
    /// draws computes it once. The model must already have validated.
    pub(crate) fn solve_shape(&self, clamps: &[Clamp]) -> Result<SolveShape, EquilibriumError> {
        let n = self.order();
        let free = self.free_indices(clamps)?;
        let reads = self.read_sets()?;
        let mut is_free = vec![false; n];
        for &i in &free {
            is_free[i] = true;
        }
        let jacobian_nnz: usize = free
            .iter()
            .map(|&i| reads[i].iter().filter(|&&j| j != i && is_free[j]).count() + 1)
            .sum();
        let blocks = self.blocks_from_reads(&free, &reads)?;
        let largest_block = blocks.iter().map(Vec::len).max().unwrap_or(0);
        let tape_nodes = self
            .equations
            .iter()
            .filter_map(|e| {
                e.expression
                    .as_ref()
                    .map(|expr| expr.compile(n, e.parameters.len()).map(|t| t.nodes()))
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .max()
            .unwrap_or(0);
        Ok(SolveShape { free, reads, blocks, jacobian_nnz, largest_block, tape_nodes })
    }

    /// [`Self::solve`] over a precomputed [`SolveShape`] of this validated model and `clamps`.
    #[allow(
        clippy::too_many_lines,
        reason = "one bounded SCC solve preserves contraction and numerical failure distinctions"
    )]
    pub(crate) fn solve_shaped(
        &self,
        shape: &SolveShape,
        noise: &[f64],
        clamps: &[Clamp],
        initial: &[f64],
        policy: SolvePolicy,
        ctx: &ExecutionContext,
    ) -> Result<EquilibriumResult, EquilibriumError> {
        self.check_vector(noise)?;
        self.check_vector(initial)?;
        policy.validate()?;
        let n = self.order();
        let SolveShape { free, reads, blocks, jacobian_nnz, largest_block, tape_nodes } = shape;
        let (jacobian_nnz, largest_block, tape_nodes) =
            (*jacobian_nnz, *largest_block, *tape_nodes);
        if jacobian_nnz > policy.max_nnz {
            return Err(
                SolverBudgetCode::JacobianNnz.refusal(jacobian_nnz as u64, policy.max_nnz as u64)
            );
        }
        if largest_block > policy.max_block_size {
            return Err(SolverBudgetCode::BlockSize
                .refusal(largest_block as u64, policy.max_block_size as u64));
        }
        let bytes =
            self.solve_bytes(n, free.len(), jacobian_nnz, largest_block, tape_nodes, policy)?;
        if bytes > policy.max_bytes {
            return Err(SolverBudgetCode::Memory.refusal(bytes, policy.max_bytes));
        }
        let _lease = ctx
            .acquire_serial_numerical_admission(bytes)
            .map_err(|e| EquilibriumError::Resource(e.to_string()))?;
        let mut budget =
            Budget { ctx, started: Instant::now(), wall_ms: policy.max_wall_clock_ms, checks: 0 };
        let mut evidence = SolveEvidence {
            free_variables: free.len(),
            block_count: blocks.len(),
            largest_block,
            jacobian_nnz,
            estimated_bytes: bytes,
            admitted_bytes: bytes,
            ..SolveEvidence::default()
        };
        let mut tapes = self.structural_tapes();
        let mut values = initial.to_vec();
        for c in clamps {
            values[c.variable] = c.value;
        }
        let mut total = 0;
        let mut globally_unique = true;
        let mut all_contractive = true;
        for block in blocks {
            budget.tick()?;
            let certificate = self.block_certificate(block, reads, policy.spectral_iterations);
            // Evidence is serialized, so an unbounded certificate is retained as the largest
            // finite value rather than as a non-finite number.
            let retained = |x: f64| if x.is_finite() { x } else { f64::MAX };
            evidence.row_sum_bound = evidence.row_sum_bound.max(retained(certificate.row_sum));
            evidence.spectral_bound = evidence.spectral_bound.max(retained(certificate.spectral));
            evidence.spectral_iterations += certificate.spectral_iterations;
            evidence.contraction_bound =
                evidence.contraction_bound.max(retained(certificate.bound));
            if block.len() > 1 || reads[block[0]].contains(&block[0]) {
                evidence.cyclic_block_count += 1;
            }
            let bound = certificate.bound;
            let contraction = bound < 1.0;
            all_contractive &= contraction;
            if !contraction {
                let remaining = policy.max_bytes.saturating_sub(bytes);
                globally_unique &= self.affine_certificate_checked(
                    block,
                    ctx,
                    policy.max_factor_fill,
                    remaining,
                    &mut || budget.tick(),
                )?;
            }
            if policy.require_contraction && !contraction {
                return Err(EquilibriumError::Uncertified { bound });
            }
            let mut converged = false;
            for _ in 0..policy.max_iterations {
                budget.tick()?;
                let residual = self.residual_with(&mut tapes, &values, noise, block);
                let norm = max_abs(&residual);
                if !norm.is_finite() {
                    return Err(EquilibriumError::Nonconvergence { residual: norm });
                }
                if norm <= policy.tolerance {
                    converged = true;
                    break;
                }
                total += 1;
                if total > policy.max_total_iterations {
                    return Err(SolverBudgetCode::IterationBudget
                        .refusal(total as u64, policy.max_total_iterations as u64));
                }
                if contraction {
                    evidence.contraction_iterations += 1;
                    for (&i, &r) in block.iter().zip(&residual) {
                        values[i] -= r;
                    }
                } else {
                    evidence.newton_steps += 1;
                    let local = local_positions(block);
                    let jac = self.sparse_jacobian(&values, block, reads, &local)?;
                    let lu = SparseLu::factor(&jac, policy.max_factor_fill, &mut || budget.tick())
                        .map_err(|e| factor_failure(e, norm, policy.max_factor_fill))?;
                    evidence.factorizations += 1;
                    evidence.peak_factor_fill = evidence.peak_factor_fill.max(lu.fill());
                    let step = lu.solve(&residual);
                    if !finite(&step) {
                        return Err(EquilibriumError::Nonconvergence { residual: norm });
                    }
                    let old = values.clone();
                    let mut accepted = false;
                    let mut scale = 1.0;
                    for _ in 0..40 {
                        for (&i, &delta) in block.iter().zip(&step) {
                            values[i] = old[i] - scale * delta;
                        }
                        let next = max_abs(&self.residual_with(&mut tapes, &values, noise, block));
                        if next.is_finite() && next < norm {
                            accepted = true;
                            break;
                        }
                        scale *= 0.5;
                    }
                    if !accepted {
                        return Err(EquilibriumError::Nonconvergence { residual: norm });
                    }
                }
            }
            let residual = max_abs(&self.residual_with(&mut tapes, &values, noise, block));
            if !converged && residual > policy.tolerance {
                return Err(EquilibriumError::Nonconvergence { residual });
            }
        }
        let residual = max_abs(&self.residual_with(&mut tapes, &values, noise, free));
        if !finite(&values) || !residual.is_finite() || residual > policy.tolerance {
            return Err(EquilibriumError::Nonconvergence { residual });
        }
        let (jacobian_condition_estimate, factored) =
            self.condition_at(&values, free, reads, policy, &mut budget, &mut evidence)?;
        evidence.jacobian_nonsingular_basis = if free.is_empty() {
            "not_applicable".into()
        } else if factored != "factorized" {
            factored.into()
        } else if all_contractive {
            "contraction".into()
        } else if evidence.jacobian_diagonal_dominance_margin.is_some_and(|m| m > 0.0) {
            "strict_diagonal_dominance".into()
        } else {
            "factorization".into()
        };
        let unique_basis = if !globally_unique {
            "none"
        } else if all_contractive {
            "contraction"
        } else {
            "affine_bijection"
        };
        evidence.unique_root_basis = unique_basis.into();
        evidence.ill_conditioned =
            jacobian_condition_estimate.is_some_and(|k| k > policy.condition_warning);
        evidence.budget_checks = budget.checks;
        Ok(EquilibriumResult {
            values,
            residual,
            iterations: total,
            globally_unique,
            existence_certified: globally_unique,
            numerical_converged: true,
            dynamic_stability: None,
            jacobian_condition_estimate,
            blocks: blocks.clone(),
            evidence,
        })
    }

    /// Estimated peak solver memory in bytes: the dense disturbance covariance and its
    /// Cholesky factor, per-variable vectors, the largest expression tape, two sparse copies
    /// of the free Jacobian and an estimate of sparse-LU fill (never above the policy bound).
    #[allow(clippy::unused_self, reason = "the method retains its established call structure")]
    fn solve_bytes(
        &self,
        n: usize,
        free: usize,
        nnz: usize,
        largest_block: usize,
        tape_nodes: usize,
        policy: SolvePolicy,
    ) -> Result<u64, EquilibriumError> {
        let fill =
            policy.max_factor_fill.min(nnz.saturating_mul(8).saturating_add(64 * largest_block));
        let total = 16usize
            .saturating_mul(n)
            .saturating_mul(n)
            .saturating_add(128 * n)
            .saturating_add(tape_nodes.saturating_mul(2 * n + 8).saturating_mul(8))
            .saturating_add(nnz.saturating_mul(32))
            .saturating_add((free + 1).saturating_mul(16))
            .saturating_add(fill.saturating_mul(24));
        u64::try_from(total).map_err(|_| invalid("resource size"))
    }

    /// Free-Jacobian conditioning and diagonal-dominance evidence at the returned state.
    /// Returns the infinity-norm condition estimate and the factorization status.
    fn condition_at(
        &self,
        values: &[f64],
        free: &[usize],
        reads: &[Vec<usize>],
        policy: SolvePolicy,
        budget: &mut Budget<'_>,
        evidence: &mut SolveEvidence,
    ) -> Result<(Option<f64>, &'static str), EquilibriumError> {
        if free.is_empty() {
            return Ok((None, "not_applicable"));
        }
        let local = local_positions(free);
        let jacobian = self.sparse_jacobian(values, free, reads, &local)?;
        evidence.jacobian_diagonal_dominance_margin =
            jacobian.diagonal_dominance_margin().filter(|m| m.is_finite());
        let factors = match SparseLu::factor(&jacobian, policy.max_factor_fill, &mut || {
            budget.tick()
        }) {
            Ok(lu) => SparseLu::factor(&jacobian.transpose(), policy.max_factor_fill, &mut || {
                budget.tick()
            })
            .map(|lut| (lu, lut)),
            Err(error) => Err(error),
        };
        match factors {
            Ok((lu, lut)) => {
                evidence.factorizations += 2;
                evidence.peak_factor_fill =
                    evidence.peak_factor_fill.max(lu.fill()).max(lut.fill());
                Ok((infinity_condition_estimate(&jacobian, &lu, &lut), "factorized"))
            }
            Err(FactorError::Singular) => Ok((None, "singular")),
            Err(FactorError::NonFinite) => Ok((None, "nonfinite")),
            Err(FactorError::FillBudget(_)) => Ok((None, "factor_fill_budget")),
            Err(FactorError::Interrupted(error)) => Err(error),
        }
    }

    /// `I - df/dx` over `rows_of`, local to that set. Entries come from the mechanism read sets.
    pub(crate) fn sparse_jacobian(
        &self,
        state: &[f64],
        rows_of: &[usize],
        reads: &[Vec<usize>],
        local: &HashMap<usize, usize>,
    ) -> Result<CsrMatrix, EquilibriumError> {
        Self::sparse_jacobian_with(
            rows_of,
            reads,
            |j| local.get(&j).copied(),
            |i| {
                self.equations[i]
                    .input_derivatives(state)
                    .unwrap_or_else(|_| vec![f64::NAN; state.len()])
            },
        )
    }

    fn sparse_jacobian_with(
        rows_of: &[usize],
        reads: &[Vec<usize>],
        local_column: impl Fn(usize) -> Option<usize>,
        mut derivatives: impl FnMut(usize) -> Vec<f64>,
    ) -> Result<CsrMatrix, EquilibriumError> {
        let mut rows = Vec::with_capacity(rows_of.len());
        for (a, &i) in rows_of.iter().enumerate() {
            let derivatives = derivatives(i);
            let mut row = Vec::with_capacity(reads[i].len() + 1);
            row.push((a, 1.0));
            for &j in &reads[i] {
                if let Some(b) = local_column(j) {
                    row.push((b, -derivatives[j]));
                }
            }
            rows.push(row);
        }
        CsrMatrix::from_rows(rows_of.len(), rows)
    }

    fn planned_block_jacobian(
        &self,
        state: &[f64],
        block: &[usize],
        reads: &[Vec<usize>],
        tapes: &mut StructuralTapes<'_>,
    ) -> Result<CsrMatrix, EquilibriumError> {
        // Condensation returns each block in ascending dense-id order.
        Self::sparse_jacobian_with(
            block,
            reads,
            |j| block.binary_search(&j).ok(),
            |i| {
                let equation = &self.equations[i];
                let derivatives = if let Some(tape) = &tapes.tapes[i] {
                    tape.evaluate_into(state, &equation.parameters, &mut tapes.scratch)
                        .map(|()| tapes.scratch.gradient().to_vec())
                } else {
                    equation.input_derivatives(state)
                };
                derivatives.unwrap_or_else(|_| vec![f64::NAN; state.len()])
            },
        )
    }

    /// Derivative-bound matrix of a block: entry `(a, b)` bounds `|d f_a / d x_b|` globally.
    fn block_bound_matrix(
        &self,
        block: &[usize],
        reads: &[Vec<usize>],
    ) -> Result<CsrMatrix, EquilibriumError> {
        let local = local_positions(block);
        let rows = block
            .iter()
            .map(|&i| match self.equations[i].derivative_bounds() {
                Ok(bounds) => reads[i]
                    .iter()
                    .filter_map(|&j| local.get(&j).map(|&b| (b, bounds[j])))
                    .collect(),
                Err(_) => (0..block.len()).map(|b| (b, f64::INFINITY)).collect(),
            })
            .collect();
        CsrMatrix::from_rows(block.len(), rows)
    }

    /// Contraction bounds of one block: the Gershgorin row-sum bound and, when that is not
    /// already below one, a rigorous Collatz-Wielandt spectral-radius bound. Either below one
    /// proves a contraction of the block map on R^k in a (weighted) max norm.
    pub(crate) fn block_certificate(
        &self,
        block: &[usize],
        reads: &[Vec<usize>],
        spectral_iterations: usize,
    ) -> BlockCertificate {
        // Positive summation error is bounded conservatively before comparing to one.
        let inflation = 1.0 + (block.len() + 1) as f64 * f64::EPSILON;
        let Ok(matrix) = self.block_bound_matrix(block, reads) else {
            return BlockCertificate {
                row_sum: f64::INFINITY,
                spectral: f64::INFINITY,
                spectral_iterations: 0,
                bound: f64::INFINITY,
            };
        };
        let row_sum = matrix.infinity_norm() * inflation;
        let (spectral, spectral_iterations) = if row_sum < 1.0 || block.len() == 1 {
            (row_sum, 0)
        } else {
            let found = nonnegative_spectral_upper_bound(&matrix, spectral_iterations);
            (found.upper.min(row_sum), found.iterations)
        };
        BlockCertificate { row_sum, spectral, spectral_iterations, bound: row_sum.min(spectral) }
    }

    // Executable paths distinguish an exhausted resource from a mathematical
    // failure of the certificate; the legacy context-free boolean remains.
    pub(crate) fn affine_certificate_checked(
        &self,
        block: &[usize],
        ctx: &ExecutionContext,
        requested_fill: usize,
        max_bytes: u64,
        tick: &mut dyn FnMut() -> Result<(), EquilibriumError>,
    ) -> Result<bool, EquilibriumError> {
        if block.iter().any(|&i| {
            self.equations[i].expression.is_some()
                || self.equations[i].activation != Activation::Identity
        }) {
            return Ok(false);
        }
        tick()?;
        let n = block.len();
        let square = n
            .checked_mul(n)
            .ok_or_else(|| EquilibriumError::Resource("affine certificate size overflow".into()))?;
        let fill = square
            .checked_mul(2)
            .and_then(|v| v.checked_add(n.checked_mul(2)?))
            .ok_or_else(|| EquilibriumError::Resource("affine certificate fill overflow".into()))?
            .min(requested_fill);
        // Dense inverse, interval and numeric rows, CSR, ordering and worst-case
        // fill, including allocation/header slack. Hold across the full check.
        let bytes = square
            .checked_mul(192)
            .and_then(|v| v.checked_add(fill.checked_mul(48)?))
            .and_then(|v| v.checked_add(n.checked_mul(1024)?))
            .and_then(|v| v.checked_add(4096))
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| EquilibriumError::Resource("affine certificate size overflow".into()))?;
        if bytes > max_bytes {
            return Err(SolverBudgetCode::Memory.refusal(bytes, max_bytes));
        }
        let _lease = ctx
            .acquire_admission(0, bytes)
            .map_err(|e| EquilibriumError::Resource(e.to_string()))?;
        let mut rows = Vec::with_capacity(n);
        for &i in block {
            tick()?;
            rows.push(
                block
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &node)| {
                        let weight = self.equations[i].weights[node];
                        (weight != 0.0).then_some((j, weight))
                    })
                    .collect(),
            );
        }
        crate::affine_certificate::certifies_sparse_affine_checked(&rows, n, fill, tick)
    }

    /// Tapes of every compositional mechanism, compiled once for the residual probes of one
    /// solve or likelihood pass instead of once per scalar residual.
    fn structural_tapes(&self) -> StructuralTapes<'static> {
        StructuralTapes {
            tapes: Cow::Owned(
                self.equations
                    .iter()
                    .map(|e| {
                        e.expression
                            .as_ref()
                            .and_then(|x| x.compile(e.weights.len(), e.parameters.len()).ok())
                    })
                    .collect(),
            ),
            scratch: MechanismEvaluation::empty(),
        }
    }

    /// [`Equation::structural_value`] for equation `i`, with its tape compiled in `tapes`. An
    /// uncompilable or unevaluable mechanism is NaN, as in the uncached path.
    fn structural_value_with(
        &self,
        tapes: &mut StructuralTapes<'_>,
        i: usize,
        state: &[f64],
    ) -> f64 {
        let e = &self.equations[i];
        if e.expression.is_none() {
            return e.structural_value(state).unwrap_or(f64::NAN);
        }
        let StructuralTapes { tapes, scratch } = tapes;
        match &tapes[i] {
            Some(tape)
                if state.len() == e.weights.len()
                    && tape.evaluate_into(state, &e.parameters, scratch).is_ok() =>
            {
                e.intercept + scratch.value()
            }
            _ => f64::NAN,
        }
    }

    fn residual_with(
        &self,
        tapes: &mut StructuralTapes<'_>,
        state: &[f64],
        noise: &[f64],
        free: &[usize],
    ) -> Vec<f64> {
        free.iter()
            .map(|&i| state[i] - self.structural_value_with(tapes, i, state) - noise[i])
            .collect()
    }

    /// Residual of the free equations at one state, with the tapes compiled for this call.
    pub(crate) fn residual(&self, state: &[f64], noise: &[f64], free: &[usize]) -> Vec<f64> {
        self.residual_with(&mut self.structural_tapes(), state, noise, free)
    }

    /// Recover additive structural noise from a fully observed factual state.
    /// This conditions on a specified model; it does not identify that model from data.
    pub fn abduce(&self, factual: &[f64]) -> Result<Vec<f64>, EquilibriumError> {
        let means = self.mechanism_values(factual)?;
        Ok(factual.iter().zip(means).map(|(x, m)| x - m).collect())
    }

    /// Abduce once and reuse the same disturbances in the intervention world.
    pub fn counterfactual(
        &self,
        factual: &[f64],
        clamps: &[Clamp],
        policy: SolvePolicy,
        ctx: &ExecutionContext,
    ) -> Result<EquilibriumResult, EquilibriumError> {
        self.solve(&self.abduce(factual)?, clamps, factual, policy, ctx)
    }

    /// Joint equilibrium log density conditional on known clamps. Includes
    /// `log |det(I - J_f,FF)|` and uses marginal Gaussian disturbance covariance.
    /// Global contraction is required here to avoid treating one inverse branch
    /// of a multiple-equilibrium system as a normalized density.
    pub fn log_likelihood(
        &self,
        rows: &[RegimeRow],
        ctx: &ExecutionContext,
    ) -> Result<f64, EquilibriumError> {
        self.log_likelihood_over(rows.iter(), ctx)
    }

    fn log_likelihood_over<'a>(
        &self,
        rows: impl Iterator<Item = &'a RegimeRow>,
        ctx: &ExecutionContext,
    ) -> Result<f64, EquilibriumError> {
        self.validate()?;
        let n = self.order();
        let reads = self.read_sets()?;
        let tape_nodes = self
            .equations
            .iter()
            .filter_map(|e| {
                e.expression
                    .as_ref()
                    .map(|expr| expr.compile(n, e.parameters.len()).map(|t| t.nodes()))
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .max()
            .unwrap_or(0);
        let _lease = ctx
            .acquire_serial_numerical_admission(
                u64::try_from(64 * n * n + 128 * n + tape_nodes * (2 * n + 8) * 8)
                    .map_err(|_| invalid("resource size"))?,
            )
            .map_err(|e| EquilibriumError::Resource(e.to_string()))?;
        // For legacy affine equations I - J is independent of observed values. Reuse
        // one regime's factors within this model evaluation, never across proposals.
        let affine = self
            .equations
            .iter()
            .all(|eq| eq.expression.is_none() && eq.activation == Activation::Identity);
        let mut cached: Option<RegimeLikelihoodFactors> = None;
        let zero_noise = vec![0.0; n];
        let mut tapes = self.structural_tapes();
        let mut sum = 0.0;
        for row in rows {
            check_cancel(ctx)?;
            self.check_vector(&row.values)?;
            let free = self.free_indices(&row.clamps)?;
            for c in &row.clamps {
                if row.values[c.variable].partial_cmp(&c.value) != Some(std::cmp::Ordering::Equal) {
                    return Err(invalid("observed value differs from known clamp"));
                }
            }
            if let Some(factors) = &cached
                && factors.free == free
            {
                let residual = self.residual_with(&mut tapes, &row.values, &zero_noise, &free);
                sum += factors.contribution(residual);
                continue;
            }
            // Release the previous regime's covariance factor before constructing another.
            drop(cached.take());
            let blocks = self.blocks_from_reads(&free, &reads)?;
            for block in &blocks {
                let bound = self.block_certificate(block, &reads, 200).bound;
                if bound >= 1.0
                    && !self.affine_certificate_checked(
                        block,
                        ctx,
                        usize::MAX,
                        u64::MAX,
                        &mut || check_cancel(ctx),
                    )?
                {
                    return Err(EquilibriumError::Uncertified { bound });
                }
            }
            if free.is_empty() {
                continue;
            }
            let k = free.len();
            let cov: Vec<_> = free
                .iter()
                .flat_map(|&i| free.iter().map(move |&j| self.noise_covariance[i * n + j]))
                .collect();
            let l = cholesky(&cov, k)?;
            let residual = self.residual_with(&mut tapes, &row.values, &zero_noise, &free);
            let noise_logdet = 2.0 * (0..k).map(|i| l[i * k + i].ln()).sum::<f64>();
            // The free Jacobian is block triangular in SCC order, so its determinant is the
            // product of the diagonal blocks' determinants; each block is factored sparsely.
            let mut logdet = 0.0;
            for block in &blocks {
                let local = local_positions(block);
                let jac = self.sparse_jacobian(&row.values, block, &reads, &local)?;
                let lu = SparseLu::factor(&jac, usize::MAX, &mut || check_cancel(ctx))
                    .map_err(|e| factor_failure(e, f64::NAN, usize::MAX))?;
                logdet += lu.log_abs_determinant();
            }
            let factors = RegimeLikelihoodFactors { free, lower: l, noise_logdet, logdet };
            sum += factors.contribution(residual);
            if affine {
                cached = Some(factors);
            }
        }
        if !sum.is_finite() {
            return Err(invalid("nonfinite likelihood"));
        }
        Ok(sum)
    }
}

/// What a likelihood over fixed rows does not recompute when only the parameter values of a model
/// change: its validated shape, expression tapes, admission size, read sets, and each regime's
/// free set, blocks and disturbance factor. Built once per fit by
/// [`EquilibriumModel::prepare_likelihood`] and read by
/// [`EquilibriumModel::log_likelihood_planned`].
///
/// Internal to compiled execution; not a supported entry point.
#[doc(hidden)]
pub struct LikelihoodPlan {
    order: usize,
    tape_nodes: usize,
    affine: bool,
    reads: Vec<Vec<usize>>,
    tapes: Vec<Option<MechanismTape>>,
    row_regime: Vec<usize>,
    regimes: Vec<PlannedRegime>,
}

/// One regime of a [`LikelihoodPlan`]: rows sharing a free set.
struct PlannedRegime {
    free: Vec<usize>,
    blocks: Vec<Vec<usize>>,
    lower: Vec<f64>,
    noise_logdet: f64,
}

impl EquilibriumModel {
    /// Validate the model and the rows once and keep what a parameter change cannot alter.
    ///
    /// # Errors
    /// The model and row errors of [`Self::log_likelihood`].
    ///
    /// Internal to compiled execution; not a supported entry point.
    #[doc(hidden)]
    pub fn prepare_likelihood(
        &self,
        rows: &[RegimeRow],
    ) -> Result<LikelihoodPlan, EquilibriumError> {
        self.validate()?;
        let n = self.order();
        let reads = self.read_sets()?;
        let tapes = self.structural_tapes().tapes.into_owned();
        let tape_nodes = tapes.iter().flatten().map(MechanismTape::nodes).max().unwrap_or(0);
        let affine = self
            .equations
            .iter()
            .all(|eq| eq.expression.is_none() && eq.activation == Activation::Identity);
        let mut regimes: Vec<PlannedRegime> = Vec::new();
        let mut row_regime = Vec::with_capacity(rows.len());
        for row in rows {
            self.check_vector(&row.values)?;
            let free = self.free_indices(&row.clamps)?;
            for c in &row.clamps {
                if row.values[c.variable].partial_cmp(&c.value) != Some(std::cmp::Ordering::Equal) {
                    return Err(invalid("observed value differs from known clamp"));
                }
            }
            if let Some(at) = regimes.iter().position(|r| r.free == free) {
                row_regime.push(at);
                continue;
            }
            let blocks = self.blocks_from_reads(&free, &reads)?;
            let k = free.len();
            let (lower, noise_logdet) = if k == 0 {
                (Vec::new(), 0.0)
            } else {
                let cov: Vec<_> = free
                    .iter()
                    .flat_map(|&i| free.iter().map(move |&j| self.noise_covariance[i * n + j]))
                    .collect();
                let l = cholesky(&cov, k)?;
                let logdet = 2.0 * (0..k).map(|i| l[i * k + i].ln()).sum::<f64>();
                (l, logdet)
            };
            row_regime.push(regimes.len());
            regimes.push(PlannedRegime { free, blocks, lower, noise_logdet });
        }
        Ok(LikelihoodPlan { order: n, tape_nodes, affine, reads, tapes, row_regime, regimes })
    }

    /// [`Self::log_likelihood`] of `rows` under a plan built from a model with the same
    /// structure, expression shape and disturbance covariance, evaluated by the same
    /// arithmetic in the same order, so the result is bit-identical. The contraction
    /// certificate, the Jacobian determinant and the read sets of legacy mechanisms depend on
    /// the parameter values and are computed here.
    ///
    /// # Errors
    /// The errors of [`Self::log_likelihood`]; a model or rows that do not match the plan are
    /// invalid.
    ///
    /// Internal to compiled execution; not a supported entry point.
    #[doc(hidden)]
    pub fn log_likelihood_planned(
        &self,
        plan: &LikelihoodPlan,
        rows: &[RegimeRow],
        ctx: &ExecutionContext,
    ) -> Result<f64, EquilibriumError> {
        let n = plan.order;
        if self.order() != n || rows.len() != plan.row_regime.len() {
            return Err(invalid("likelihood plan does not match the model or rows"));
        }
        let _lease = ctx
            .acquire_serial_numerical_admission(
                u64::try_from(64 * n * n + 128 * n + plan.tape_nodes * (2 * n + 8) * 8)
                    .map_err(|_| invalid("resource size"))?,
            )
            .map_err(|e| EquilibriumError::Resource(e.to_string()))?;
        // Legacy read sets follow the coefficients; an expression's reads are structural.
        let reads: Vec<Vec<usize>> = self
            .equations
            .iter()
            .zip(&plan.reads)
            .map(|(e, planned)| {
                if e.expression.is_some() {
                    planned.clone()
                } else {
                    e.weights
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &w)| (w != 0.0).then_some(i))
                        .collect()
                }
            })
            .collect();
        let reads_planned = reads == plan.reads;
        let mut rebuilt: Vec<Option<Vec<Vec<usize>>>> = vec![None; plan.regimes.len()];
        let mut certified = vec![false; plan.regimes.len()];
        let mut affine_logdet: Vec<Option<f64>> = vec![None; plan.regimes.len()];
        let zero_noise = vec![0.0; n];
        let mut tapes = StructuralTapes {
            tapes: Cow::Borrowed(&plan.tapes),
            scratch: MechanismEvaluation::empty(),
        };
        let mut lu = SparseLu::empty();
        let mut elimination = crate::sparse_equilibrium::SparseLuScratch::default();
        let mut sum = 0.0;
        for (row, &at) in rows.iter().zip(&plan.row_regime) {
            check_cancel(ctx)?;
            let regime = &plan.regimes[at];
            if !reads_planned && rebuilt[at].is_none() {
                rebuilt[at] = Some(self.blocks_from_reads(&regime.free, &reads)?);
            }
            let blocks = rebuilt[at].as_ref().unwrap_or(&regime.blocks);
            if !certified[at] {
                for block in blocks {
                    let bound = self.block_certificate(block, &reads, 200).bound;
                    if bound >= 1.0
                        && !self.affine_certificate_checked(
                            block,
                            ctx,
                            usize::MAX,
                            u64::MAX,
                            &mut || check_cancel(ctx),
                        )?
                    {
                        return Err(EquilibriumError::Uncertified { bound });
                    }
                }
                certified[at] = true;
            }
            if regime.free.is_empty() {
                continue;
            }
            let residual = self.residual_with(&mut tapes, &row.values, &zero_noise, &regime.free);
            let logdet = if let Some(logdet) = affine_logdet[at] {
                logdet
            } else {
                // The free Jacobian is block triangular in SCC order, so its determinant is the
                // product of the diagonal blocks' determinants.
                let mut logdet = 0.0;
                for block in blocks {
                    let jac =
                        self.planned_block_jacobian(&row.values, block, &reads, &mut tapes)?;
                    lu.refactor(&jac, usize::MAX, &mut || check_cancel(ctx), &mut elimination)
                        .map_err(|e| factor_failure(e, f64::NAN, usize::MAX))?;
                    logdet += lu.log_abs_determinant();
                }
                if plan.affine {
                    affine_logdet[at] = Some(logdet);
                }
                logdet
            };
            sum += gaussian_contribution(&regime.lower, regime.noise_logdet, logdet, residual);
        }
        if !sum.is_finite() {
            return Err(invalid("nonfinite likelihood"));
        }
        Ok(sum)
    }
}

/// Gaussian factors at one row. They can be reused for legacy affine mechanisms
/// while the free-variable set and the model parameters stay fixed.
struct RegimeLikelihoodFactors {
    free: Vec<usize>,
    lower: Vec<f64>,
    noise_logdet: f64,
    logdet: f64,
}

impl RegimeLikelihoodFactors {
    fn contribution(&self, z: Vec<f64>) -> f64 {
        gaussian_contribution(&self.lower, self.noise_logdet, self.logdet, z)
    }
}

/// One row's log density from its disturbance Cholesky factor and Jacobian determinant.
fn gaussian_contribution(lower: &[f64], noise_logdet: f64, logdet: f64, mut z: Vec<f64>) -> f64 {
    let k = z.len();
    for i in 0..k {
        for j in 0..i {
            z[i] -= lower[i * k + j] * z[j];
        }
        z[i] /= lower[i * k + i];
    }
    logdet - 0.5 * (dot(&z, &z) + noise_logdet + k as f64 * (2.0 * std::f64::consts::PI).ln())
}

/// The noise Cholesky factor and the dense Jacobian inverse of one row's free set.
struct ScoreFactors {
    free: Vec<usize>,
    lower: Vec<f64>,
    inverse: Vec<f64>,
}

/// Analytic likelihood score for each mechanism, conditional on the declared graph.
#[derive(Clone, Debug, PartialEq)]
pub struct MechanismLikelihoodScore {
    /// Score of the additive intercept.
    pub intercept: f64,
    /// Legacy coefficient scores; empty for a compositional mechanism.
    pub weights: Vec<f64>,
    /// Local compositional parameter scores; empty for a legacy mechanism.
    pub parameters: Vec<f64>,
}
impl EquilibriumModel {
    /// Joint likelihood and exact differentiation through its free-system Jacobian.
    /// The same contraction and surviving-disturbance conditions as `log_likelihood` apply.
    #[allow(
        clippy::too_many_lines,
        reason = "one score pass keeps free-system noise and Jacobian derivatives together"
    )]
    pub fn likelihood_score(
        &self,
        rows: &[RegimeRow],
        ctx: &ExecutionContext,
    ) -> Result<(f64, Vec<MechanismLikelihoodScore>), EquilibriumError> {
        self.likelihood_score_over(rows.iter(), ctx)
    }

    /// [`Self::likelihood_score`] over `rows[i]` for each `i` of `indices`, in that order,
    /// without copying the selected rows.
    ///
    /// # Errors
    ///
    /// An index outside `rows` is invalid; otherwise the errors of [`Self::likelihood_score`].
    ///
    /// Internal to compiled execution; not a supported entry point.
    #[doc(hidden)]
    pub fn likelihood_score_selected(
        &self,
        rows: &[RegimeRow],
        indices: &[usize],
        ctx: &ExecutionContext,
    ) -> Result<(f64, Vec<MechanismLikelihoodScore>), EquilibriumError> {
        if indices.iter().any(|&i| i >= rows.len()) {
            return Err(invalid("selected row index"));
        }
        self.likelihood_score_over(indices.iter().map(|&i| &rows[i]), ctx)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one score pass keeps free-system noise and Jacobian derivatives together"
    )]
    fn likelihood_score_over<'a>(
        &self,
        rows: impl Iterator<Item = &'a RegimeRow> + Clone,
        ctx: &ExecutionContext,
    ) -> Result<(f64, Vec<MechanismLikelihoodScore>), EquilibriumError> {
        let likelihood = self.log_likelihood_over(rows.clone(), ctx)?;
        let n = self.order();
        let reads = self.read_sets()?;
        let mut scores: Vec<_> = self
            .equations
            .iter()
            .map(|e| MechanismLikelihoodScore {
                intercept: 0.0,
                weights: if e.expression.is_none() { vec![0.0; n] } else { vec![] },
                parameters: vec![0.0; e.parameters.len()],
            })
            .collect();
        let tape_nodes = self
            .equations
            .iter()
            .filter_map(|e| {
                e.expression
                    .as_ref()
                    .map(|expression| expression.compile(n, e.parameters.len()).map(|t| t.nodes()))
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .max()
            .unwrap_or(0);
        let bytes = u64::try_from(96 * n * n + 128 * n + tape_nodes * (3 * n + 10) * 8)
            .map_err(|_| invalid("score resources"))?;
        let _lease = ctx
            .acquire_serial_numerical_admission(bytes)
            .map_err(|e| EquilibriumError::Resource(e.to_string()))?;
        let mut tapes = self.structural_tapes();
        // For legacy affine equations `I - J` does not depend on the row, so the noise factor
        // and the Jacobian inverse of one free set are the same numbers at every row of it:
        // they are reused while the free set is unchanged, as `log_likelihood` reuses its
        // factors.
        let affine = self
            .equations
            .iter()
            .all(|eq| eq.expression.is_none() && eq.activation == Activation::Identity);
        let mut cached: Option<ScoreFactors> = None;
        for row in rows {
            check_cancel(ctx)?;
            let free = self.free_indices(&row.clamps)?;
            let k = free.len();
            if k == 0 {
                continue;
            }
            let factors = match cached.take() {
                Some(factors) if factors.free == free => factors,
                _ => self.score_factors(row, free, &reads, ctx)?,
            };
            let ScoreFactors { free, lower, inverse } = &factors;
            let mut noise_score = self.residual_with(&mut tapes, &row.values, &vec![0.0; n], free);
            for i in 0..k {
                for j in 0..i {
                    noise_score[i] -= lower[i * k + j] * noise_score[j];
                }
                noise_score[i] /= lower[i * k + i];
            }
            for i in (0..k).rev() {
                for j in i + 1..k {
                    noise_score[i] -= lower[j * k + i] * noise_score[j];
                }
                noise_score[i] /= lower[i * k + i];
            }
            for (local_i, &i) in free.iter().enumerate() {
                let equation = &self.equations[i];
                let score = &mut scores[i];
                score.intercept += noise_score[local_i];
                let mut gradient_adjoint = vec![0.0; n];
                for (local_j, &j) in free.iter().enumerate() {
                    gradient_adjoint[j] = -inverse[local_j * k + local_i];
                }
                if let Some(expression) = &equation.expression {
                    let tape = expression.compile(n, equation.parameters.len())?;
                    let evaluation = tape.evaluate(&row.values, &equation.parameters)?;
                    let params =
                        tape.parameter_score(&evaluation, noise_score[local_i], &gradient_adjoint)?;
                    for (sum, value) in score.parameters.iter_mut().zip(params) {
                        *sum += value;
                    }
                } else {
                    let z = dot(&equation.weights, &row.values);
                    let first = equation.activation.derivative(z);
                    let second = match equation.activation {
                        Activation::Identity | Activation::Relu => 0.0,
                        Activation::Tanh => -2.0 * z.tanh() * first,
                        Activation::Sin => -z.sin(),
                    };
                    let contracted: f64 =
                        gradient_adjoint.iter().zip(&equation.weights).map(|(a, w)| a * w).sum();
                    for (j, adjoint) in gradient_adjoint.iter().enumerate() {
                        score.weights[j] += noise_score[local_i] * first * row.values[j]
                            + second * row.values[j] * contracted
                            + first * adjoint;
                    }
                }
            }
            if affine {
                cached = Some(factors);
            }
        }
        if scores.iter().any(|s| {
            !s.intercept.is_finite()
                || s.weights.iter().chain(&s.parameters).any(|v| !v.is_finite())
        }) {
            return Err(invalid("nonfinite likelihood score"));
        }
        Ok((likelihood, scores))
    }
}

impl EquilibriumModel {
    /// [`ScoreFactors`] of `row` over its free set `free`.
    fn score_factors(
        &self,
        row: &RegimeRow,
        free: Vec<usize>,
        reads: &[Vec<usize>],
        ctx: &ExecutionContext,
    ) -> Result<ScoreFactors, EquilibriumError> {
        let n = self.order();
        let k = free.len();
        let covariance: Vec<_> = free
            .iter()
            .flat_map(|&i| free.iter().map(move |&j| self.noise_covariance[i * n + j]))
            .collect();
        let lower = cholesky(&covariance, k)?;
        // Sparse LU of the free Jacobian; the dense row-major inverse is the adjoint
        // output (one dense row per equation), formed by sparse column solves.
        let local = local_positions(&free);
        let jacobian = self.sparse_jacobian(&row.values, &free, reads, &local)?;
        let lu = SparseLu::factor(&jacobian, usize::MAX, &mut || check_cancel(ctx))
            .map_err(|e| factor_failure(e, f64::NAN, usize::MAX))?;
        let mut inverse = vec![0.0; k * k];
        for c in 0..k {
            let mut unit = vec![0.0; k];
            unit[c] = 1.0;
            for (r, v) in lu.solve(&unit).into_iter().enumerate() {
                inverse[r * k + c] = v;
            }
        }
        Ok(ScoreFactors { free, lower, inverse })
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|x| if x.is_finite() { x.abs() } else { f64::INFINITY }).fold(0.0, f64::max)
}
pub(crate) fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>, EquilibriumError> {
    if a.len() != n * n || !finite(a) {
        return Err(invalid("covariance shape or nonfinite"));
    }
    let mut l = vec![0.0; n * n];
    // First column holding a nonzero in each lower-triangular row. The Cholesky factor has the
    // same envelope, so banded and diagonal covariances cost O(n * bandwidth^2), not O(n^3).
    let first: Vec<usize> = (0..n)
        .map(|i| (0..=i).find(|&j| a[i * n + j] != 0.0 || a[j * n + i] != 0.0).unwrap_or(i))
        .collect();
    for i in 0..n {
        for j in first[i]..=i {
            if (a[i * n + j] - a[j * n + i]).abs()
                > 1e-12 * (1.0 + a[i * n + j].abs().max(a[j * n + i].abs()))
            {
                return Err(invalid("asymmetric covariance"));
            }
            let start = first[i].max(first[j]);
            let residual =
                a[i * n + j] - (start..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            if i == j {
                if residual <= 0.0 {
                    return Err(EquilibriumError::Singular);
                }
                l[i * n + j] = residual.sqrt();
            } else {
                l[i * n + j] = residual / l[j * n + j];
            }
        }
    }
    Ok(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An affine model's score reuses one free set's noise factor and Jacobian inverse across
    /// its rows and refactors when the free set changes: the score over interleaved regimes is
    /// bit-identical to the row-by-row sum of scores that each factor their own row.
    #[test]
    fn affine_score_reuses_factors_bit_for_bit() {
        let equation = |id: &str, intercept: f64, weights: Vec<f64>| Equation {
            id: id.into(),
            intercept,
            weights,
            activation: Activation::Identity,
            expression: None,
            parameters: vec![],
        };
        let model = EquilibriumModel {
            equations: vec![
                equation("a", 0.3, vec![0.0, 0.5, -0.2]),
                equation("b", -0.1, vec![-0.4, 0.0, 0.3]),
                equation("c", 0.2, vec![0.1, 0.6, 0.0]),
            ],
            noise_covariance: vec![1.0, 0.2, 0.0, 0.2, 0.8, 0.1, 0.0, 0.1, 1.2],
        };
        let clamp = |value| vec![Clamp { variable: 0, value }];
        let rows = vec![
            RegimeRow { values: vec![0.2, -0.4, 0.9], clamps: vec![] },
            RegimeRow { values: vec![0.4, 0.7, -0.3], clamps: vec![] },
            RegimeRow { values: vec![1.0, 0.3, 0.2], clamps: clamp(1.0) },
            RegimeRow { values: vec![1.0, 0.5, -0.6], clamps: clamp(1.0) },
            RegimeRow { values: vec![-0.7, 0.1, 0.4], clamps: vec![] },
            RegimeRow { values: vec![1.0, -0.2, 0.8], clamps: clamp(1.0) },
        ];
        let ctx = ExecutionContext::for_tests(1);
        let (_, joint) = model.likelihood_score(&rows, &ctx).unwrap();
        let mut summed: Vec<MechanismLikelihoodScore> = joint
            .iter()
            .map(|s| MechanismLikelihoodScore {
                intercept: 0.0,
                weights: vec![0.0; s.weights.len()],
                parameters: vec![],
            })
            .collect();
        for row in &rows {
            let (_, single) = model.likelihood_score(std::slice::from_ref(row), &ctx).unwrap();
            for (total, part) in summed.iter_mut().zip(single) {
                total.intercept += part.intercept;
                for (t, p) in total.weights.iter_mut().zip(part.weights) {
                    *t += p;
                }
            }
        }
        let bits = |s: &MechanismLikelihoodScore| {
            std::iter::once(s.intercept)
                .chain(s.weights.iter().copied())
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        for (a, b) in joint.iter().zip(&summed) {
            assert_eq!(bits(a), bits(b));
        }
    }

    #[test]
    fn a_callback_failure_round_trips_through_the_equilibrium_error() {
        let failure =
            antecedent_core::CallbackFailure::new(Some(2), "cyclic callback raised", None);
        let error =
            EquilibriumError::CallbackFailed { mechanism: "a".into(), failure: failure.clone() };
        assert_eq!(
            error.to_string(),
            "invalid equilibrium input: local callback a: cyclic callback raised"
        );
        assert_eq!(antecedent_core::CallbackFailure::in_chain(&error), Some(&failure));
        assert!(antecedent_core::CallbackFailure::in_chain(&EquilibriumError::Singular).is_none());
    }

    #[test]
    fn tanh_mechanism_retains_derivatives_after_saturation() {
        let model = model(1.0, 0.0, Activation::Tanh);
        let equation = &model.equations[0];
        let reference = 1.699_341_702_116_635_5e-17_f64;
        for x in [-20.0, 20.0] {
            let derivative = equation.input_derivatives(&[0.0, x]).unwrap()[1];
            assert!(derivative.to_bits().abs_diff(reference.to_bits()) <= 2);
        }
        let derivative = equation.input_derivatives(&[0.0, 373.0]).unwrap()[1];
        assert_eq!(derivative.to_bits(), 1);
    }

    fn model(a: f64, b: f64, activation: Activation) -> EquilibriumModel {
        EquilibriumModel {
            equations: vec![
                Equation {
                    id: "a".into(),
                    intercept: 0.0,
                    weights: vec![0.0, a],
                    activation,
                    expression: None,
                    parameters: vec![],
                },
                Equation {
                    id: "b".into(),
                    intercept: 0.0,
                    weights: vec![b, 0.0],
                    activation,
                    expression: None,
                    parameters: vec![],
                },
            ],
            noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
        }
    }
    #[test]
    fn executable_affine_certificate_surfaces_limits_and_interruptions() {
        let model = model(2.0, -2.0, Activation::Identity);
        let ctx = ExecutionContext::for_tests(1);
        assert!(
            model.affine_certificate_checked(&[0, 1], &ctx, 100, u64::MAX, &mut || Ok(())).unwrap()
        );
        let limited = ExecutionContext::for_tests(1).with_memory_limit(Some(1));
        assert!(matches!(
            model.affine_certificate_checked(&[0, 1], &limited, 100, u64::MAX, &mut || Ok(())),
            Err(EquilibriumError::Resource(_))
        ));
        assert!(matches!(
            model.affine_certificate_checked(&[0, 1], &ctx, 1, u64::MAX, &mut || Ok(())),
            Err(EquilibriumError::Resource(_))
        ));
        let mut ticks = 0;
        let result = model.affine_certificate_checked(&[0, 1], &ctx, 100, u64::MAX, &mut || {
            ticks += 1;
            if ticks >= 5 { Err(EquilibriumError::Resource("cancelled".into())) } else { Ok(()) }
        });
        assert!(matches!(result, Err(EquilibriumError::Resource(_))));
    }

    #[test]
    fn nonlinear_equilibrium_linear_truth_clamps_and_shared_noise() {
        let m = model(0.4, 0.5, Activation::Identity);
        let ctx = ExecutionContext::for_tests(1);
        let r = m.solve(&[1.0, 0.0], &[], &[0.0; 2], SolvePolicy::default(), &ctx).unwrap();
        assert!((r.values[1] - 0.625).abs() < 1e-9);
        assert!(r.globally_unique);
        let cf = m
            .counterfactual(
                &r.values,
                &[Clamp { variable: 0, value: 2.0 }],
                SolvePolicy::default(),
                &ctx,
            )
            .unwrap();
        assert!((cf.values[1] - 1.0).abs() < 1e-9);
        assert_eq!(cf.blocks, vec![vec![1]]);
        let no_action = m.counterfactual(&r.values, &[], SolvePolicy::default(), &ctx).unwrap();
        assert!(no_action.values.iter().zip(r.values).all(|(a, b)| (a - b).abs() < 1e-9));
    }
    #[test]
    fn nonlinear_equilibrium_saturation_and_dag_limit() {
        let m = model(0.4, 0.5, Activation::Tanh);
        let r = m
            .solve(
                &[0.7, -0.2],
                &[],
                &[10.0, -10.0],
                SolvePolicy::default(),
                &ExecutionContext::for_tests(2),
            )
            .unwrap();
        assert_eq!(r.blocks, vec![vec![0, 1]]);
        let means = m.mechanism_values(&r.values).unwrap();
        assert!((r.values[0] - means[0] - 0.7).abs() < 1e-9);
        let mut dag = m;
        dag.equations[0].weights[1] = 0.0;
        let r = dag
            .solve(
                &[0.7, -0.2],
                &[],
                &[0.0; 2],
                SolvePolicy::default(),
                &ExecutionContext::for_tests(3),
            )
            .unwrap();
        assert_eq!(r.blocks, vec![vec![0], vec![1]]);
        assert!((r.values[1] - (0.35_f64.tanh() - 0.2)).abs() < 1e-10);
    }
    #[test]
    fn nonlinear_equilibrium_noncontractive_affine_bijection_has_an_independent_certificate() {
        let m = model(2.0, -2.0, Activation::Identity);
        let ctx = ExecutionContext::for_tests(3);
        assert!(matches!(
            m.solve(&[1.0, 0.0], &[], &[0.0; 2], SolvePolicy::default(), &ctx),
            Err(EquilibriumError::Uncertified { .. })
        ));
        let p = SolvePolicy { require_contraction: false, ..SolvePolicy::default() };
        let r = m.solve(&[1.0, 0.0], &[], &[0.0; 2], p, &ctx).unwrap();
        assert!(r.globally_unique);
        assert!(r.existence_certified);
        assert!(r.numerical_converged);
        assert_eq!(r.dynamic_stability, None);
        assert!((r.jacobian_condition_estimate.unwrap() - 1.8).abs() < 1e-12);
        assert!((r.values[0] - 0.2).abs() < 1e-12);
        assert!((r.values[1] + 0.4).abs() < 1e-12);
    }
    #[test]
    fn nonlinear_equilibrium_likelihood_keeps_jacobian_and_marginal_noise() {
        let mut m = model(0.4, 0.5, Activation::Identity);
        m.noise_covariance = vec![1.0, 0.6, 0.6, 1.0];
        let ctx = ExecutionContext::for_tests(4);
        let ll =
            m.log_likelihood(&[RegimeRow { values: vec![0.0; 2], clamps: vec![] }], &ctx).unwrap();
        let expected = 0.8_f64.ln() - (2.0 * std::f64::consts::PI).ln() - 0.5 * 0.64_f64.ln();
        assert!((ll - expected).abs() < 1e-12);
        let ll = m
            .log_likelihood(
                &[RegimeRow {
                    values: vec![2.0, 2.0],
                    clamps: vec![Clamp { variable: 0, value: 2.0 }],
                }],
                &ctx,
            )
            .unwrap();
        assert!((ll + 0.5 * (1.0 + (2.0 * std::f64::consts::PI).ln())).abs() < 1e-12);
    }
    #[test]
    fn likelihood_batches_match_individual_rows_across_clamp_sets() {
        let ctx = ExecutionContext::for_tests(47);
        for activation in [Activation::Identity, Activation::Tanh] {
            let mut m = model(0.4, 0.5, activation);
            m.noise_covariance = vec![1.0, 0.6, 0.6, 1.0];
            let mut rows = Vec::new();
            for mask in [0, 1, 2, 3, 1] {
                for x in [-1.25, 0.5, 3.0] {
                    let values = vec![x, 0.2 - x];
                    let clamps = (0..2)
                        .filter(|i| mask & (1 << i) != 0)
                        .map(|i| Clamp { variable: i, value: values[i] })
                        .collect();
                    rows.push(RegimeRow { values, clamps });
                }
            }
            let expected: f64 = rows
                .iter()
                .map(|row| m.log_likelihood(std::slice::from_ref(row), &ctx).unwrap())
                .sum();
            assert_eq!(m.log_likelihood(&rows, &ctx).unwrap().to_bits(), expected.to_bits());
            rows.last_mut().unwrap().clamps[0].value += 1.0;
            assert!(matches!(m.log_likelihood(&rows, &ctx), Err(EquilibriumError::Invalid(_))));
        }
    }
    #[test]
    fn nonlinear_equilibrium_multiroots_do_not_gain_density_support() {
        let m = model(2.0, 2.0, Activation::Tanh);
        let ctx = ExecutionContext::for_tests(5);
        let p = SolvePolicy { require_contraction: false, ..SolvePolicy::default() };
        let positive = m.solve(&[0.0; 2], &[], &[1.0; 2], p, &ctx).unwrap();
        let negative = m.solve(&[0.0; 2], &[], &[-1.0; 2], p, &ctx).unwrap();
        assert!(positive.values[0] > 0.9 && negative.values[0] < -0.9);
        assert!(!positive.globally_unique);
        assert!(matches!(
            m.log_likelihood(&[RegimeRow { values: positive.values, clamps: vec![] }], &ctx),
            Err(EquilibriumError::Uncertified { .. })
        ));
    }
    #[test]
    fn nonlinear_equilibrium_invalid_cancelled_budget_and_nonconvergence() {
        let mut m = model(0.4, 0.5, Activation::Identity);
        let ctx = ExecutionContext::for_tests(6);
        let p = SolvePolicy { max_iterations: 1, ..SolvePolicy::default() };
        assert!(matches!(
            m.solve(&[1.0, 0.0], &[], &[0.0; 2], p, &ctx),
            Err(EquilibriumError::Nonconvergence { .. })
        ));
        assert!(
            m.solve(&[0.0; 2], &[Clamp { variable: 0, value: 0.0 }; 2], &[0.0; 2], p, &ctx)
                .is_err()
        );
        let short = ExecutionContext::for_tests(1)
            .with_admission(antecedent_core::execution::AdmissionPool::fixed(1, 1));
        assert!(matches!(
            m.solve(&[0.0; 2], &[], &[0.0; 2], p, &short),
            Err(EquilibriumError::Resource(_))
        ));
        ctx.cancellation.cancel();
        assert!(matches!(
            m.solve(&[0.0; 2], &[], &[0.0; 2], p, &ctx),
            Err(EquilibriumError::Resource(_))
        ));
        m.equations[0].weights[0] = f64::NAN;
        assert!(m.validate().is_err());
    }
}

/// A numerical/certificate failure retained in its original world/draw position.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EquilibriumSolveFailure {
    /// `uncertified`, `nonconvergence`, or `singular`; none means nonexistence.
    pub failure: String,
    /// Numerical/certificate diagnostic, not a mathematical impossibility claim.
    pub detail: String,
}

/// Draw-aligned answer that never drops failed or uncertified response mass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[allow(clippy::large_enum_variant, reason = "the outcome retains its established owned API")]
pub enum EquilibriumOutcome {
    /// A solved state with its actual certificate/iteration diagnostics.
    Solved(EquilibriumResult),
    /// A retained unsuccessful attempt; no renormalization over successful draws.
    Failed(EquilibriumSolveFailure),
}
impl EquilibriumModel {
    /// Attempt one response while retaining numerical/certificate failures.
    /// Malformed input, cancellation and resource refusals still abort the run.
    pub fn solve_outcome(
        &self,
        noise: &[f64],
        clamps: &[Clamp],
        initial: &[f64],
        policy: SolvePolicy,
        ctx: &ExecutionContext,
    ) -> Result<EquilibriumOutcome, EquilibriumError> {
        retain_numerical_failure(self.solve(noise, clamps, initial, policy, ctx))
    }
}

/// Keep a numerical or certificate failure as an outcome aligned with its draw; malformed
/// input, cancellation and resource refusals stay errors.
pub(crate) fn retain_numerical_failure(
    result: Result<EquilibriumResult, EquilibriumError>,
) -> Result<EquilibriumOutcome, EquilibriumError> {
    match result {
        Ok(solution) => Ok(EquilibriumOutcome::Solved(solution)),
        Err(
            error @ (EquilibriumError::Uncertified { .. }
            | EquilibriumError::Nonconvergence { .. }
            | EquilibriumError::Singular),
        ) => {
            let failure = match &error {
                EquilibriumError::Uncertified { .. } => "uncertified",
                EquilibriumError::Nonconvergence { .. } => "nonconvergence",
                _ => "singular",
            };
            Ok(EquilibriumOutcome::Failed(EquilibriumSolveFailure {
                failure: failure.into(),
                detail: error.to_string(),
            }))
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod compositional_tests {
    use super::*;
    use crate::mechanism_expr::MechanismExpression as E;
    fn expression() -> E {
        E::Multiply {
            factors: vec![
                E::Parameter { parameter: 0 },
                E::Tanh {
                    argument: Box::new(E::Add {
                        terms: vec![
                            E::Multiply {
                                factors: vec![
                                    E::Parameter { parameter: 1 },
                                    E::Variable { variable: 0 },
                                ],
                            },
                            E::Multiply {
                                factors: vec![
                                    E::Parameter { parameter: 2 },
                                    E::Variable { variable: 1 },
                                ],
                            },
                        ],
                    }),
                },
            ],
        }
    }
    fn model() -> EquilibriumModel {
        EquilibriumModel {
            equations: vec![
                Equation {
                    id: "self-and-cross".into(),
                    intercept: 0.1,
                    weights: vec![0.0; 2],
                    activation: Activation::Identity,
                    expression: Some(expression()),
                    parameters: vec![0.3, 0.2, -0.4],
                },
                Equation {
                    id: "return".into(),
                    intercept: -0.2,
                    weights: vec![0.5, 0.1],
                    activation: Activation::Sin,
                    expression: None,
                    parameters: vec![],
                },
            ],
            noise_covariance: vec![1.0, 0.3, 0.3, 0.8],
        }
    }
    #[test]
    fn composed_self_feedback_scores_include_free_system_jacobian_and_joint_noise() {
        let ctx = ExecutionContext::for_tests(19);
        let m = model();
        let rows = vec![
            RegimeRow { values: vec![0.4, -0.7], clamps: vec![] },
            RegimeRow { values: vec![-0.2, 1.0], clamps: vec![Clamp { variable: 1, value: 1.0 }] },
        ];
        let (_, scores) = m.likelihood_score(&rows, &ctx).unwrap();
        for (i, score) in scores.iter().enumerate() {
            for j in 0..=(score.parameters.len() + score.weights.len()) {
                let mut high = m.clone();
                let mut low = m.clone();
                let expected = if j == 0 {
                    high.equations[i].intercept += 1e-6;
                    low.equations[i].intercept -= 1e-6;
                    score.intercept
                } else if !score.parameters.is_empty() {
                    high.equations[i].parameters[j - 1] += 1e-6;
                    low.equations[i].parameters[j - 1] -= 1e-6;
                    score.parameters[j - 1]
                } else {
                    high.equations[i].weights[j - 1] += 1e-6;
                    low.equations[i].weights[j - 1] -= 1e-6;
                    score.weights[j - 1]
                };
                let numerical = (high.log_likelihood(&rows, &ctx).unwrap()
                    - low.log_likelihood(&rows, &ctx).unwrap())
                    / 2e-6;
                assert!(
                    (expected - numerical).abs() < 2e-8,
                    "equation {i} coordinate {j}: analytic {expected} numerical {numerical}"
                );
            }
        }
        let result = m.solve(&[0.1, -0.1], &[], &[0.0; 2], SolvePolicy::default(), &ctx).unwrap();
        assert!(result.globally_unique);
        assert!(result.residual < 1e-9);
        let singleton = EquilibriumModel {
            equations: vec![Equation {
                id: "self".into(),
                intercept: 1.0,
                weights: vec![0.5],
                activation: Activation::Identity,
                expression: None,
                parameters: vec![],
            }],
            noise_covariance: vec![1.0],
        };
        let plan = crate::system_compile::compile_equilibrium(&singleton, &[]).unwrap();
        assert!(matches!(
            plan.blocks[0],
            crate::system_compile::ExecutionBlock::SimultaneousEquations { .. }
        ));
        assert!(
            (singleton.solve(&[0.0], &[], &[0.0], SolvePolicy::default(), &ctx).unwrap().values[0]
                - 2.0)
                .abs()
                < 1e-8
        );
    }
}

#[cfg(test)]
mod invalid_equilibrium_input_tests {
    use super::{EquilibriumError, invalid_equilibrium_input};

    #[test]
    fn invalid_input_preserves_variant_and_exact_message() {
        for message in ["", "line\nbreak: \"quoted\""] {
            assert_eq!(
                invalid_equilibrium_input(message),
                EquilibriumError::Invalid(message.into())
            );
        }
    }
}

#[cfg(test)]
mod likelihood_plan_tests {
    use super::*;

    fn equation(id: &str, intercept: f64, weights: Vec<f64>, activation: Activation) -> Equation {
        Equation {
            id: id.into(),
            intercept,
            weights,
            activation,
            expression: None,
            parameters: vec![],
        }
    }

    fn rows() -> Vec<RegimeRow> {
        let clamp = |value| vec![Clamp { variable: 0, value }];
        vec![
            RegimeRow { values: vec![0.2, -0.4, 0.9], clamps: vec![] },
            RegimeRow { values: vec![1.0, 0.3, 0.2], clamps: clamp(1.0) },
            RegimeRow { values: vec![0.4, 0.7, -0.3], clamps: vec![] },
            RegimeRow { values: vec![1.0, 0.5, -0.6], clamps: clamp(1.0) },
            RegimeRow { values: vec![-0.7, 0.1, 0.4], clamps: vec![] },
            RegimeRow { values: vec![0.0, -0.2, 0.8], clamps: clamp(0.0) },
        ]
    }

    /// The plan is the same arithmetic as the unplanned likelihood: every proposal, affine or
    /// not, and including a coefficient of exactly zero that removes a read, is bit-identical.
    #[test]
    fn a_planned_likelihood_equals_the_unplanned_likelihood_bit_for_bit() {
        let ctx = ExecutionContext::for_tests(1);
        let covariance = vec![1.0, 0.2, 0.0, 0.2, 0.8, 0.1, 0.0, 0.1, 1.2];
        let rows = rows();
        for activation in [Activation::Identity, Activation::Tanh] {
            let template = EquilibriumModel {
                equations: vec![
                    equation("a", 0.3, vec![0.0, 0.5, -0.2], activation),
                    equation("b", -0.1, vec![-0.4, 0.0, 0.3], Activation::Identity),
                    equation("c", 0.2, vec![0.1, 0.6, 0.0], Activation::Identity),
                ],
                noise_covariance: covariance.clone(),
            };
            let plan = template.prepare_likelihood(&rows).expect("plan");
            for weight in [0.5, 0.0, -0.35, 0.2, 3.0] {
                for intercept in [0.3, -1.2] {
                    let mut model = template.clone();
                    model.equations[0].weights[1] = weight;
                    model.equations[0].intercept = intercept;
                    let planned = model.log_likelihood_planned(&plan, &rows, &ctx);
                    let direct = model.log_likelihood(&rows, &ctx);
                    match (planned, direct) {
                        (Ok(a), Ok(b)) => assert_eq!(a.to_bits(), b.to_bits(), "{weight}"),
                        (Err(a), Err(b)) => assert_eq!(a, b, "{weight}"),
                        (a, b) => panic!("planned {a:?} against direct {b:?} at {weight}"),
                    }
                }
            }
        }
    }

    #[test]
    fn planned_expression_jacobians_match_direct_evaluation() {
        use crate::mechanism_expr::MechanismExpression as Expr;

        let mut a = equation("a", 0.3, vec![0.0; 3], Activation::Identity);
        a.expression = Some(Expr::Tanh {
            argument: Box::new(Expr::Multiply {
                factors: vec![Expr::Parameter { parameter: 0 }, Expr::Variable { variable: 1 }],
            }),
        });
        a.parameters = vec![0.2];
        let mut b = equation("b", -0.1, vec![0.0; 3], Activation::Identity);
        b.expression = Some(Expr::Sin {
            argument: Box::new(Expr::Multiply {
                factors: vec![Expr::Parameter { parameter: 0 }, Expr::Variable { variable: 0 }],
            }),
        });
        b.parameters = vec![-0.4];
        let mut model = EquilibriumModel {
            equations: vec![a, b, equation("c", 0.2, vec![0.1, 0.0, 0.0], Activation::Identity)],
            noise_covariance: vec![1.0, 0.2, 0.0, 0.2, 0.8, 0.1, 0.0, 0.1, 1.2],
        };
        let rows = rows();
        let ctx = ExecutionContext::for_tests(1);
        let plan = model.prepare_likelihood(&rows).unwrap();
        for parameter in [0.2, -0.3, 0.0, 0.6] {
            model.equations[0].parameters[0] = parameter;
            let planned = model.log_likelihood_planned(&plan, &rows, &ctx).unwrap();
            let direct = model.log_likelihood(&rows, &ctx).unwrap();
            assert_eq!(planned.to_bits(), direct.to_bits());
        }
    }

    /// Rows that do not match the plan are refused, not evaluated against another regime.
    #[test]
    fn a_plan_refuses_other_rows() {
        let ctx = ExecutionContext::for_tests(1);
        let model = EquilibriumModel {
            equations: vec![
                equation("a", 0.0, vec![0.0, 0.5, 0.0], Activation::Identity),
                equation("b", 0.0, vec![0.2, 0.0, 0.0], Activation::Identity),
                equation("c", 0.0, vec![0.0, 0.0, 0.0], Activation::Identity),
            ],
            noise_covariance: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        };
        let rows = rows();
        let plan = model.prepare_likelihood(&rows).expect("plan");
        assert!(model.log_likelihood_planned(&plan, &rows[..3], &ctx).is_err());
    }
}
