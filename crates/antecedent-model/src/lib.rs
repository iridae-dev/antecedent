//! Probabilistic and structural causal models.
//!
//! Compiles DAGs to topological execution plans; sampling uses intervention
//! overlays rather than cloning models.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod affine_certificate;
#[doc(hidden)]
pub mod aggregate;
pub mod basis;
pub mod batch;
pub mod callback_cyclic;
pub mod compile;
mod complex_schur;
pub mod compose;
pub mod continuous_cyclic;
pub mod cyclic_actions;
pub mod cyclic_component;
pub mod cyclic_world;
pub mod discretized_scm;
pub mod discretized_scm_artifact;
pub mod do_sampler;
pub mod equation_system;
pub mod equilibrium_polynomial;
pub mod error;
pub mod evaluate;
pub mod external_mechanism;
pub mod falsify;
pub mod history_operators;
pub mod information_time;
pub mod intervention_request;
pub mod lgssm;
pub(crate) mod linear_algebra;
pub mod linear_moments;
pub mod linear_solution;
pub mod local_cyclic;
pub mod mechanism;
pub mod mechanism_expr;
pub mod mechanism_transport;
pub mod noise_replay;
pub mod nonlinear_equilibrium;
pub mod nonlinear_sde;
pub mod observation_query;
pub mod observation_uncertainty;
pub mod overlay;
pub mod program;
pub mod provider_law;
#[doc(hidden)]
pub mod reconcile;
pub mod registry;
pub mod sample;
pub mod scc_compile;
pub mod sparse_equilibrium;
#[doc(hidden)]
pub mod statespace;
pub mod temporal_rollout;
pub mod tree;
pub mod typed_mechanism_transport;

pub use basis::{BasisTerm, ParentBasis};
pub use batch::{
    MechanismWorkspace, NoiseBatch, NoiseBatchMut, ParentBatch, ValueBatch, ValueBatchMut,
};
pub use compile::{
    CompiledCausalModel, CompiledMechanismStore, DynamicMechanism, DynamicNoiseMeaning,
    GaussianProcessFit, InvertibleStructuralCausalModel, MechanismSlot, ModelOutputLayout,
    ParentGatherPlan, ProbabilisticCausalModel, standard_normal_log_density,
};
pub use cyclic_component::{
    CYCLE_GATE_NEXT_ATTEMPT, ComponentDependency, ComponentOrder, CycleGateError, CyclicComponent,
    CyclicComponentError, ModelBinding, ProvenanceCitation, ProvenanceOrder,
    check_component_composition, check_provenance_chain,
};
pub use do_sampler::{
    DEFAULT_ROOT_MATCH_TOLERANCE, DoSampleResult, KdeDoSampler, McmcDoSampler, WeightingDoSampler,
    interventional_mean,
};
pub use error::{DeclaredRegionKind, ModelError};
pub use evaluate::{ModelEvaluationReport, ModelEvaluator};
pub use falsify::{
    DEFAULT_MAX_CI_TESTS, GraphFalsificationConfig, GraphFalsificationOutcome,
    GraphFalsificationReport, GraphUninformativeReason, MAX_ENUMERATED_RELABELLINGS,
    MarkovImplicationTest, falsify_graph,
};
pub use lgssm::{kalman_filter, rts_smooth};
pub use linear_solution::{
    Conditioning, ConsistencyWitness, FREE_BLOCK_EQUATION, FactorDescription, FamilyCertificate,
    HardClamp, ILL_CONDITIONED_KAPPA, IdentificationStatus, LinearSolutionError,
    LinearStructuralMap, NextAttempt, PhysicalStability, QueryBlock, SingularBlock,
    SolutionAssessment, SolverConvergence, Uniqueness, assess,
};
pub use mechanism::{
    NoiseInferenceMode, evaluate_batch_topo, evaluate_column, infer_noise_column,
    infer_noise_column_rng, log_prob_column, noise_inference_mode_of, reference_noise,
    reference_noise_of, sample_noise_column,
};
pub use noise_replay::{
    NOISE_REPLAY_STREAM_DOMAIN, NOISE_ROW_BLOCK, NoiseFix, NoiseOrigin, NoiseReplayer, NoiseSource,
    NoiseTable, ReplayOutcome,
};
pub use overlay::{InterventionOverlay, ModelView};
pub use program::{
    NodeProgram, PolicyRefusal, PolicyRoute, PolicySupport, ProgramKind, RouteDecision,
    apply_node_program, history_slot, policy_support,
};
pub use provider_law::{LawExecutor, ProviderFailure};
pub use registry::{
    MechanismAssignment, MechanismCandidate, MechanismFamily, MechanismRegistry, MechanismTyping,
    NodeFamilyConstraint, SelectionOptions, SelectionPolicy, SelectionProvenance, SelectionRule,
    ValidationSplits,
};
pub use sample::{
    ConditionEvidence, ConditionalSampleMethod, ConditionalSampleReport, EssShortfall,
    PredictiveDraws, refuse_cross_family_soft, sample_conditional_interventional,
    sample_conditional_interventional_reported, sample_interventional, sample_observational,
    sample_observational_into, sample_posterior_predictive, sample_stochastic, sample_with_overlay,
    sample_with_overlay_into, soft_to_slot,
};
pub use sample::{NodeEvaluation, NodeNoise, evaluate_node, evaluate_node_from_world};
pub use temporal_rollout::{
    TemporalNoise, TemporalPath, TemporalPlan, rollout_temporal,
    rollout_temporal_with_history_availability,
};
pub use tree::TreeEnsemble;

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Semantic mechanism, simultaneous-equation and dynamic execution compiler.
pub mod system_compile;
