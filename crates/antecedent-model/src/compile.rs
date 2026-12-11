//! Compiled topological execution plans.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::VariableId;
use antecedent_graph::{Dag, DenseNodeId, NodeRef};

use crate::basis::ParentBasis;
use crate::error::ModelError;
use crate::tree::TreeEnsemble;

/// Plan for gathering parent values into an aligned buffer for one child node.
#[derive(Clone, Debug)]
pub struct ParentGatherPlan {
    /// Child dense id.
    pub child: DenseNodeId,
    /// Parent dense ids in gather order.
    pub parents: Arc<[DenseNodeId]>,
}

impl ParentGatherPlan {
    /// Number of parents.
    #[must_use]
    pub fn n_parents(&self) -> usize {
        self.parents.len()
    }

    /// Gather parent columns from a column-major value buffer into `out`
    /// (`parent * n_rows + row`).
    pub fn gather(&self, values: &[f64], n_rows: usize, out: &mut [f64]) {
        debug_assert!(out.len() >= self.parents.len().saturating_mul(n_rows));
        for (pi, &p) in self.parents.iter().enumerate() {
            let src = p.as_usize() * n_rows;
            let dst = pi * n_rows;
            out[dst..dst + n_rows].copy_from_slice(&values[src..src + n_rows]);
        }
    }
}

/// Layout of sampled outputs.
#[derive(Clone, Debug)]
pub struct ModelOutputLayout {
    /// Dense node order (same as compile topo order).
    pub node_order: Arc<[DenseNodeId]>,
    /// Variable id per dense node (static graphs).
    pub variables: Arc<[VariableId]>,
}

/// What the noise column of a [`DynamicMechanism`] means.
///
/// The meaning decides how engines that handle noise without running the mechanism treat
/// it: the reference value they substitute for it, the check applied to a noise value a
/// caller fixes, and which soft overrides the node accepts.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum DynamicNoiseMeaning {
    /// An additive-style residual: any finite value is valid and `0` is the reference.
    Residual,
    /// A uniform draw on the open unit interval, as for a categorical node: a value outside
    /// `(0, 1)` is not a valid draw and `0.5` is the reference.
    UnitUniform,
}

/// Slow-path dynamic mechanism.
///
/// Built-ins stay on concrete [`MechanismSlot`] variants; user/Python wrappers
/// implement this trait and live in [`MechanismSlot::Dynamic`].
pub trait DynamicMechanism: Send + Sync {
    /// Sample structural noise into `output` (length ≥ `n_rows`).
    ///
    /// # Errors
    ///
    /// Shape / unsupported.
    fn sample_noise_column(
        &self,
        n_rows: usize,
        rng: &mut antecedent_core::CausalRng,
        output: &mut [f64],
    ) -> Result<(), ModelError>;

    /// Evaluate `x = f(parents, noise)` into `output`.
    ///
    /// # Errors
    ///
    /// Shape / unsupported.
    fn evaluate_column(
        &self,
        parents: crate::batch::ParentBatch<'_>,
        noise: &[f64],
        output: &mut [f64],
        workspace: &mut crate::batch::MechanismWorkspace,
    ) -> Result<(), ModelError>;

    /// Infer exogenous noise under an additive-noise assumption:
    /// `noise = y − f(parents, 0)`.
    ///
    /// Override for non-additive mechanisms.
    ///
    /// # Errors
    ///
    /// Shape / evaluation failures.
    fn infer_noise_column(
        &self,
        value: &[f64],
        parents: crate::batch::ParentBatch<'_>,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        let n = parents.n_rows;
        if value.len() < n || output.len() < n {
            return Err(ModelError::Shape {
                message: "dynamic infer_noise buffers too short".into(),
            });
        }
        let zeros = vec![0.0; n];
        let mut ws = crate::batch::MechanismWorkspace::default();
        // Evaluate the zero-noise mean straight into `output`, then turn it into the residual.
        self.evaluate_column(parents, &zeros, &mut output[..n], &mut ws)?;
        for (slot, &observed) in output[..n].iter_mut().zip(value) {
            *slot = observed - *slot;
        }
        Ok(())
    }

    /// What the noise column of this mechanism means.
    ///
    /// The default is [`DynamicNoiseMeaning::Residual`], which is how every mechanism that
    /// does not override it has always been treated.
    fn noise_meaning(&self) -> DynamicNoiseMeaning {
        DynamicNoiseMeaning::Residual
    }

    /// [`Self::infer_noise_column`] with a random stream, for a mechanism whose recovery of
    /// its noise is a posterior draw. Returns how the noise was recovered.
    ///
    /// The default runs [`Self::infer_noise_column`], ignores the stream and reports
    /// [`Self::noise_inference_mode`]. A mechanism that reports
    /// [`crate::NoiseInferenceMode::Posterior`] overrides this to draw from the posterior.
    ///
    /// # Errors
    ///
    /// Shape / evaluation failures.
    fn infer_noise_column_rng(
        &self,
        value: &[f64],
        parents: crate::batch::ParentBatch<'_>,
        output: &mut [f64],
        _rng: &mut antecedent_core::CausalRng,
    ) -> Result<crate::mechanism::NoiseInferenceMode, ModelError> {
        self.infer_noise_column(value, parents, output)?;
        Ok(self.noise_inference_mode())
    }

    /// Whether this mechanism can recover its noise from an observation.
    ///
    /// The default is `true`: the additive inversion of [`Self::infer_noise_column`]. A
    /// mechanism whose noise is not recoverable returns `false`, so every operation that
    /// needs abduction (counterfactuals, replay of observed rows) is refused with a typed
    /// error that names the mechanism and the operation, while evaluation, sampling and
    /// likelihood stay available wherever they are declared.
    fn supports_noise_inference(&self) -> bool {
        true
    }

    /// How [`Self::infer_noise_column`] recovers noise.
    ///
    /// The default is [`crate::NoiseInferenceMode::Invertible`], matching the
    /// default additive inversion. A mechanism that overrides
    /// `infer_noise_column` with a many-to-one map (posterior draws, not exact
    /// inversion) must override this to
    /// [`crate::NoiseInferenceMode::Posterior`], so results are labelled with the
    /// assumption they rest on.
    fn noise_inference_mode(&self) -> crate::mechanism::NoiseInferenceMode {
        crate::mechanism::NoiseInferenceMode::Invertible
    }

    /// Log-density of observed values under additive `N(0,1)` residual noise.
    ///
    /// Override for non-Gaussian / non-additive mechanisms.
    ///
    /// The default scores the additive noise recovered by [`Self::infer_noise_column`] as a
    /// standard normal draw. That is a modelling convention, not a recovery of an arbitrary
    /// custom mechanism's noise law: a mechanism whose noise is not `N(0, 1)` must override
    /// this method before it is used in a likelihood-sensitive operation.
    ///
    /// # Errors
    ///
    /// Shape / evaluation failures.
    fn log_prob_column(
        &self,
        values: &[f64],
        parents: crate::batch::ParentBatch<'_>,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        let n = parents.n_rows;
        if values.len() < n || output.len() < n {
            return Err(ModelError::Shape { message: "dynamic log_prob buffers too short".into() });
        }
        let mut resid = vec![0.0; n];
        self.infer_noise_column(values, parents, &mut resid)?;
        // Convention: the inferred additive noise is scored as standard normal.
        standard_normal_log_density(&resid, &mut output[..n])
    }
}

/// `ln N(r; 0, 1)` of each residual `r` into `output`: the density the default
/// [`DynamicMechanism::log_prob_column`] assigns to inferred additive noise.
///
/// # Errors
///
/// `output` and `residuals` differ in length.
pub fn standard_normal_log_density(
    residuals: &[f64],
    output: &mut [f64],
) -> Result<(), ModelError> {
    antecedent_kernels::gaussian_log_density_common_mean(residuals, 0.0, 1.0, output)
        .map_err(|e| ModelError::Shape { message: e.to_string() })
}

/// How a Gaussian-process mechanism was fit.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GaussianProcessFit {
    /// The exact grid search over every training row.
    Exact,
    /// The inducing-point (deterministic training conditional) approximation, chosen when the
    /// exact search exceeded the execution's fit work or memory budget. The slot's training
    /// rows are the inducing points, even when they number as many as the fitted rows.
    InducingPoints,
}

/// Mechanism slot filled by fitting / registry.
#[derive(Clone, Default)]
pub enum MechanismSlot {
    /// Unassigned.
    #[default]
    Vacant,
    /// Assigned family id pending fit.
    Pending {
        /// Family registry id.
        family_id: Arc<str>,
    },
    /// Fitted linear Gaussian: intercept + parent coeffs + residual σ.
    LinearGaussian {
        /// Intercept.
        intercept: f64,
        /// Coefficients aligned with [`ParentGatherPlan::parents`].
        coeffs: Arc<[f64]>,
        /// Residual standard deviation.
        sigma: f64,
    },
    /// Discrete categorical over finite support.
    ///
    /// Unconditional when `logit_coeffs` is `None` (use `probs`).
    /// Parent-conditional when `logit_coeffs` is `Some`: softmax over
    /// `support.len()` rows of length `1 + n_parents` (intercept + parent coeffs).
    /// Coefficients are baseline-category multinomial-logit MLEs (reference category
    /// index 0 is pinned to zero).
    Discrete {
        /// Support values.
        support: Arc<[f64]>,
        /// Unconditional probabilities (same length as support); ignored when
        /// `logit_coeffs` is set.
        probs: Arc<[f64]>,
        /// Optional softmax logit coefficients, row-major `[k * (1 + p)]`.
        logit_coeffs: Option<Arc<[f64]>>,
    },
    /// Constant mechanism.
    Constant {
        /// Fixed value.
        value: f64,
    },
    /// Linear Gaussian in a [`ParentBasis`] expansion of the parents.
    ///
    /// `y = intercept + Σ coeffs[t] · φ_t(pa) + ε`, with additive Gaussian `ε`.
    /// The expansion touches the conditional mean only, so abduction is exact:
    /// `ε = y − f(pa)` exactly as for [`Self::LinearGaussian`].
    LinearBasis {
        /// Intercept.
        intercept: f64,
        /// Deterministic expansion of the parent row.
        basis: ParentBasis,
        /// One coefficient per expanded column, aligned with
        /// [`ParentBasis::terms`].
        coeffs: Arc<[f64]>,
        /// Residual standard deviation.
        sigma: f64,
    },
    /// Discrete categorical whose logits are linear in a [`ParentBasis`]
    /// expansion of the parents.
    ///
    /// The baseline-category convention matches [`Self::Discrete`]: `logit_coeffs`
    /// is row-major `[k * (1 + basis.n_terms())]` and category 0 is pinned to zero.
    DiscreteBasis {
        /// Support values, ascending.
        support: Arc<[f64]>,
        /// Marginal probabilities (same length as support), for reporting.
        probs: Arc<[f64]>,
        /// Deterministic expansion of the parent row.
        basis: ParentBasis,
        /// Softmax logit coefficients, row-major `[k * (1 + n_terms)]`.
        logit_coeffs: Arc<[f64]>,
    },
    /// Hierarchical linear Gaussian (partial-pooling / ridge toward prior mean 0).
    HierarchicalLinear {
        /// Intercept.
        intercept: f64,
        /// Parent coefficients (shrunk).
        coeffs: Arc<[f64]>,
        /// Residual standard deviation.
        sigma: f64,
        /// Shrinkage strength used at fit (`λ` on diagonal of `XtX`).
        shrinkage: f64,
    },
    /// Bayesian VAR-style linear Gaussian on parent lags (single-equation).
    Bvar {
        /// Intercept.
        intercept: f64,
        /// Parent / lag coefficients.
        coeffs: Arc<[f64]>,
        /// Residual standard deviation.
        sigma: f64,
    },
    /// Linear Gaussian state-space observation mechanism (1-D LGSSM).
    ///
    /// Latent: `x_t = a x_{t-1} + σ_proc ε`; observation: `y_t = x_t + σ_obs η`.
    /// Parents unused at evaluate time (state evolves from shared noise).
    LinearGaussianStateSpace {
        /// AR coefficient.
        a: f64,
        /// Process noise std.
        process_std: f64,
        /// Observation noise std.
        obs_std: f64,
        /// Initial latent mean.
        initial_mean: f64,
    },
    /// Parent-dependent linear mean plus a scalar LGSSM residual.
    ///
    /// `y_t = intercept + coeffs' parents_t + x_t + obs_std * eta_t`,
    /// with the same latent process as [`Self::LinearGaussianStateSpace`].
    ConditionalLinearGaussianStateSpace {
        /// Conditional-mean intercept.
        intercept: f64,
        /// Coefficients in compiled parent order.
        coeffs: Arc<[f64]>,
        /// Latent AR coefficient.
        a: f64,
        /// Process noise standard deviation (also initial latent standard deviation).
        process_std: f64,
        /// Observation noise standard deviation.
        obs_std: f64,
        /// Initial latent residual mean.
        initial_mean: f64,
    },
    /// Gaussian-process mechanism (RBF dual form); requires `gaussian-process` feature to fit.
    GaussianProcess {
        /// Length scale.
        length_scale: f64,
        /// Signal variance.
        variance: f64,
        /// Observation noise std.
        noise_std: f64,
        /// Prior mean the surface reverts to away from the training rows (the
        /// outcome's sample mean for a fitted mechanism).
        mean: f64,
        /// Training parent rows, row-major `[n_train * n_parents]`.
        x_train: Arc<[f64]>,
        /// Training rows.
        n_train: usize,
        /// Parent arity.
        n_parents: usize,
        /// Dual coefficients `α = (K + σ²I)^{-1} (y − mean)`.
        alpha: Arc<[f64]>,
        /// The route the fit took: the exact grid search, or the inducing-point approximation
        /// whose training rows are the inducing points.
        fit: GaussianProcessFit,
    },
    /// Additive-noise regression on a tree ensemble.
    ///
    /// `y = f(pa) + ε`, `ε ~ N(0, sigma²)`, with `f` the ensemble's conditional mean
    /// (piecewise constant, flat beyond the training support) and `sigma` the
    /// root-mean-square of its out-of-fold residuals. The disturbance is additive,
    /// so abduction is exact: `ε = y − f(pa)`.
    TreeAdditive {
        /// Conditional-mean ensemble over the parents, in compiled parent order.
        ensemble: TreeEnsemble,
        /// Residual standard deviation.
        sigma: f64,
    },
    /// Categorical mechanism whose class probabilities come from tree classifiers.
    ///
    /// The conditional law is a categorical over `support` (ascending). A binary
    /// support carries one classifier scoring `P(support[1])`; `k > 2` levels carry
    /// one one-vs-rest classifier per level, renormalised row by row. The noise is
    /// `u ~ U(0,1)` read through the inverse CDF, and abduction draws from the
    /// observed category's CDF bin, exactly as for [`Self::Discrete`].
    TreeCategorical {
        /// Support values, ascending.
        support: Arc<[f64]>,
        /// Marginal probabilities (same length as support), for reporting.
        probs: Arc<[f64]>,
        /// One classifier (binary support) or one per level.
        classifiers: Arc<[TreeEnsemble]>,
    },
    /// Explicit slow-path dynamic / user mechanism (not serializable).
    Dynamic {
        /// Stable label for diagnostics (e.g. variable name).
        id: Arc<str>,
        /// Object-safe mechanism implementation.
        mechanism: Arc<dyn DynamicMechanism>,
    },
}

impl MechanismSlot {
    /// Whether the fitted conditional mean is additive and linear in every parent,
    /// so a hard intervention on one parent shifts this node's value by a constant
    /// that does not depend on the unit's other parent values or disturbance.
    ///
    /// `true` admits *no* effect modification: there is no parent × parent product
    /// and no nonlinearity in any parent. `false` means the family can (not must)
    /// modify the effect — a parent-conditional softmax, a GP surface, or a
    /// user-supplied dynamic mechanism. Unfitted slots answer `false`: nothing has
    /// been selected yet, so nothing is known.
    #[must_use]
    pub fn admits_no_effect_modification(&self) -> bool {
        match self {
            // `Constant` / `LinearGaussianStateSpace` do not read the parents at
            // all; the rest are `intercept + coeffs' parents` (+ additive noise).
            Self::Constant { .. }
            | Self::LinearGaussianStateSpace { .. }
            | Self::LinearGaussian { .. }
            | Self::HierarchicalLinear { .. }
            | Self::Bvar { .. }
            | Self::ConditionalLinearGaussianStateSpace { .. } => true,
            // Parent-conditional softmax bends with the parent configuration;
            // an unconditional categorical ignores the parents entirely.
            Self::Discrete { logit_coeffs, .. } => logit_coeffs.is_none(),
            // A basis expansion modifies the effect exactly when some column
            // multiplies two different parents: without one the conditional
            // mean is additively separable, so intervening on a parent shifts
            // this node by an amount independent of the unit's other parents.
            Self::LinearBasis { basis, .. } => !basis.has_cross_parent_product(),
            // Nonlinear, or unknown. `DiscreteBasis`: the logits are additively
            // separable, but the softmax is not — a category's probability moves
            // with the whole linear predictor, so the contrast depends on the
            // unit's other parents regardless.
            Self::DiscreteBasis { .. }
            | Self::GaussianProcess { .. }
            // Piecewise constant in the parents, with splits free to combine them.
            | Self::TreeAdditive { .. }
            | Self::TreeCategorical { .. }
            | Self::Dynamic { .. }
            | Self::Pending { .. }
            | Self::Vacant => false,
        }
    }
}

impl std::fmt::Debug for MechanismSlot {
    #[allow(clippy::too_many_lines, reason = "one arm per mechanism family")]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vacant => write!(f, "Vacant"),
            Self::Pending { family_id } => {
                f.debug_struct("Pending").field("family_id", family_id).finish()
            }
            Self::LinearGaussian { intercept, coeffs, sigma } => f
                .debug_struct("LinearGaussian")
                .field("intercept", intercept)
                .field("coeffs", coeffs)
                .field("sigma", sigma)
                .finish(),
            Self::Discrete { support, probs, logit_coeffs } => f
                .debug_struct("Discrete")
                .field("support", support)
                .field("probs", probs)
                .field("logit_coeffs", logit_coeffs)
                .finish(),
            Self::Constant { value } => f.debug_struct("Constant").field("value", value).finish(),
            Self::LinearBasis { intercept, basis, coeffs, sigma } => f
                .debug_struct("LinearBasis")
                .field("intercept", intercept)
                .field("terms", &basis.terms())
                .field("coeffs", coeffs)
                .field("sigma", sigma)
                .finish(),
            Self::DiscreteBasis { support, probs, basis, logit_coeffs } => f
                .debug_struct("DiscreteBasis")
                .field("support", support)
                .field("probs", probs)
                .field("terms", &basis.terms())
                .field("logit_coeffs", logit_coeffs)
                .finish(),
            Self::HierarchicalLinear { intercept, coeffs, sigma, shrinkage } => f
                .debug_struct("HierarchicalLinear")
                .field("intercept", intercept)
                .field("coeffs", coeffs)
                .field("sigma", sigma)
                .field("shrinkage", shrinkage)
                .finish(),
            Self::Bvar { intercept, coeffs, sigma } => f
                .debug_struct("Bvar")
                .field("intercept", intercept)
                .field("coeffs", coeffs)
                .field("sigma", sigma)
                .finish(),
            Self::LinearGaussianStateSpace { a, process_std, obs_std, initial_mean } => f
                .debug_struct("LinearGaussianStateSpace")
                .field("a", a)
                .field("process_std", process_std)
                .field("obs_std", obs_std)
                .field("initial_mean", initial_mean)
                .finish(),
            Self::ConditionalLinearGaussianStateSpace {
                intercept,
                coeffs,
                a,
                process_std,
                obs_std,
                initial_mean,
            } => f
                .debug_struct("ConditionalLinearGaussianStateSpace")
                .field("intercept", intercept)
                .field("coeffs", coeffs)
                .field("a", a)
                .field("process_std", process_std)
                .field("obs_std", obs_std)
                .field("initial_mean", initial_mean)
                .finish(),
            Self::GaussianProcess {
                length_scale,
                variance,
                noise_std,
                mean,
                n_train,
                n_parents,
                fit,
                ..
            } => {
                let mut debug = f.debug_struct("GaussianProcess");
                debug
                    .field("length_scale", length_scale)
                    .field("variance", variance)
                    .field("noise_std", noise_std)
                    .field("mean", mean)
                    .field("n_train", n_train)
                    .field("n_parents", n_parents);
                // An exact fit prints as it always has; only the approximation is added.
                if matches!(fit, GaussianProcessFit::InducingPoints) {
                    debug.field("fit", fit);
                }
                debug.finish()
            }
            Self::TreeAdditive { ensemble, sigma } => f
                .debug_struct("TreeAdditive")
                .field("learner", &ensemble.learner())
                .field("n_parents", &ensemble.n_parents())
                .field("sigma", sigma)
                .finish(),
            Self::TreeCategorical { support, probs, classifiers } => f
                .debug_struct("TreeCategorical")
                .field("support", support)
                .field("probs", probs)
                .field("n_classifiers", &classifiers.len())
                .finish(),
            Self::Dynamic { id, .. } => f
                .debug_struct("Dynamic")
                .field("id", id)
                .field("mechanism", &"<dyn DynamicMechanism>")
                .finish(),
        }
    }
}

/// Per-node mechanism storage for a compiled model.
#[derive(Clone, Debug)]
pub struct CompiledMechanismStore {
    /// Slot per dense node id (index = dense raw).
    pub slots: Arc<[MechanismSlot]>,
}

impl CompiledMechanismStore {
    /// Vacant slots for `n` nodes.
    #[must_use]
    pub fn vacant(n: usize) -> Self {
        Self { slots: Arc::from(vec![MechanismSlot::Vacant; n]) }
    }

    /// Slot for dense id.
    #[must_use]
    pub fn get(&self, id: DenseNodeId) -> &MechanismSlot {
        &self.slots[id.as_usize()]
    }

    /// Replace the slot at `id`, returning a new store (copy-on-write).
    ///
    /// # Errors
    ///
    /// Out-of-range dense id.
    pub fn with_replaced(&self, id: DenseNodeId, slot: MechanismSlot) -> Result<Self, ModelError> {
        let idx = id.as_usize();
        if idx >= self.slots.len() {
            return Err(ModelError::Shape { message: "mechanism slot index out of range".into() });
        }
        let mut slots = self.slots.as_ref().to_vec();
        slots[idx] = slot;
        Ok(Self { slots: Arc::from(slots) })
    }
}

/// Immutable compiled causal model plan.
#[derive(Clone, Debug)]
pub struct CompiledCausalModel {
    /// Topological dense node order.
    pub node_order: Arc<[DenseNodeId]>,
    /// Parent gather plans aligned with `node_order`.
    pub parent_gathers: Arc<[ParentGatherPlan]>,
    /// Mechanisms per dense node.
    pub mechanisms: CompiledMechanismStore,
    /// Output layout.
    pub output_layout: ModelOutputLayout,
    /// Source DAG (shared; never cloned per intervention).
    pub graph: Arc<Dag>,
    /// Variable → dense-id map backing [`CompiledCausalModel::dense_of`]
    /// (first occurrence wins, matching the historical linear scan).
    var_to_dense: Arc<std::collections::HashMap<VariableId, DenseNodeId>>,
    /// Dense id → index into `parent_gathers`, backing
    /// [`CompiledCausalModel::gather_for`] without a per-call linear scan.
    gather_slot: Arc<[u32]>,
}

impl CompiledCausalModel {
    /// Compile a static DAG into a topological execution plan.
    ///
    /// Mechanisms start vacant; assignment/fit fills them .
    ///
    /// # Errors
    ///
    /// Cyclic graph or non-static nodes.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "node ids are u32 by construction (DenseNodeId), so every node position fits u32"
    )]
    pub fn compile(graph: Dag) -> Result<Self, ModelError> {
        Self::compile_shared(Arc::new(graph))
    }

    /// Compile a static DAG that the caller already shares, without copying it.
    ///
    /// The compiled model keeps the same `Arc`, so a caller that refits one frozen graph
    /// many times pays no per-fit graph clone.
    ///
    /// # Errors
    ///
    /// Cyclic graph or non-static nodes.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "node ids are u32 by construction (DenseNodeId), so every node position fits u32"
    )]
    pub fn compile_shared(graph: Arc<Dag>) -> Result<Self, ModelError> {
        let order = graph.topological_order().ok_or_else(|| ModelError::NotDag {
            message: crate::scc_compile::dag_support_refusal(),
        })?;
        let n = graph.node_count();
        let mut variables = Vec::with_capacity(n);
        for i in 0..n {
            let id = DenseNodeId::from_raw(i as u32);
            match graph.nodes().get(i) {
                Some(NodeRef::Static(v)) => variables.push(*v),
                Some(other) => {
                    return Err(ModelError::Unsupported {
                        message: format!(
                            "CompiledCausalModel requires Static nodes, got {other:?}"
                        ),
                    });
                }
                None => {
                    return Err(ModelError::Shape { message: "node missing".into() });
                }
            }
            let _ = id;
        }
        let mut gathers = Vec::with_capacity(order.len());
        let mut gather_slot = vec![0u32; n];
        for (gi, &child) in order.iter().enumerate() {
            gather_slot[child.as_usize()] = gi as u32;
            gathers.push(ParentGatherPlan { child, parents: Arc::from(graph.parents(child)) });
        }
        let mut var_to_dense = std::collections::HashMap::with_capacity(n);
        for (i, &v) in variables.iter().enumerate() {
            // First occurrence wins, like the linear `position` scan it replaces.
            var_to_dense.entry(v).or_insert_with(|| DenseNodeId::from_raw(i as u32));
        }
        let node_order = Arc::from(order);
        Ok(Self {
            output_layout: ModelOutputLayout {
                node_order: Arc::clone(&node_order),
                variables: Arc::from(variables),
            },
            node_order,
            parent_gathers: Arc::from(gathers),
            mechanisms: CompiledMechanismStore::vacant(n),
            graph,
            var_to_dense: Arc::new(var_to_dense),
            gather_slot: Arc::from(gather_slot),
        })
    }

    /// Number of nodes.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.graph.node_count()
    }

    /// Dense id for a variable, if present (O(1) via the compile-time map).
    #[must_use]
    pub fn dense_of(&self, var: VariableId) -> Option<DenseNodeId> {
        self.var_to_dense.get(&var).copied()
    }

    /// Replace mechanism store (fit / assignment).
    #[must_use]
    pub fn with_mechanisms(mut self, mechanisms: CompiledMechanismStore) -> Self {
        self.mechanisms = mechanisms;
        self
    }

    /// Gather plan for a child dense id (O(1) via the compile-time index).
    #[must_use]
    pub fn gather_for(&self, child: DenseNodeId) -> Option<&ParentGatherPlan> {
        self.gather_slot.get(child.as_usize()).map(|&gi| &self.parent_gathers[gi as usize])
    }
}

/// Probabilistic causal model (PCM): observational mechanisms without required invertibility.
#[derive(Clone, Debug)]
pub struct ProbabilisticCausalModel {
    /// Compiled plan.
    pub compiled: CompiledCausalModel,
}

impl ProbabilisticCausalModel {
    /// Wrap a compiled plan.
    #[must_use]
    pub fn new(compiled: CompiledCausalModel) -> Self {
        Self { compiled }
    }
}

/// Invertible SCM supporting abduction (noise inference).
#[derive(Clone, Debug)]
pub struct InvertibleStructuralCausalModel {
    /// Compiled plan.
    pub compiled: CompiledCausalModel,
}

impl InvertibleStructuralCausalModel {
    /// Wrap; caller ensures mechanisms are invertible families.
    #[must_use]
    pub fn new(compiled: CompiledCausalModel) -> Self {
        Self { compiled }
    }
}

/// General semantic execution schedules; the DAG compiler remains a specialization.
pub use crate::system_compile::{
    CompiledSystemPlan, ExecutionBlock, SystemSemantics, compile_constraints, compile_equilibria,
    compile_equilibrium, compile_ode, compile_ou,
};

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::VariableId;
    use antecedent_graph::Dag;

    #[test]
    fn compile_chain_topo_order() {
        let mut g = Dag::with_variables(3);
        let a = DenseNodeId::from_raw(0);
        let b = DenseNodeId::from_raw(1);
        let c = DenseNodeId::from_raw(2);
        g.insert_directed(a, b).unwrap();
        g.insert_directed(b, c).unwrap();
        let plan = CompiledCausalModel::compile(g).unwrap();
        assert_eq!(plan.n_nodes(), 3);
        assert_eq!(plan.node_order.as_ref(), &[a, b, c]);
        assert_eq!(plan.gather_for(c).unwrap().n_parents(), 1);
        assert_eq!(plan.dense_of(VariableId::from_raw(1)), Some(b));
    }
}
