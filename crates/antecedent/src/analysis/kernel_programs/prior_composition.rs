//! External prior composition and the transport of external priors, as compiled program
//! families.
//!
//! A declared set of external prior sources, each with its power-prior discount (and optional
//! mixture weight), composes with a baseline prior into one prior: Gaussian coefficient sources
//! by the precision sum (or a moment-matched mixture), Beta-Binomial count sources by adding the
//! discounted successes and failures, Gamma-Poisson count sources by adding the discounted
//! counts and exposure. These compile to the `ExternalPriorComposition` route. Moving the
//! sources toward a target population before composing — a tag-defined target under a declared
//! invariance policy and an optional unit reweighting, a target declared as a weighting over the
//! source rows, and the sensitivity of a kernel-weighted target to its bandwidth — compiles to
//! the `ExternalPriorTransport` route.
//!
//! Compiling binds the digest of the declared input into a six-layer program. The digest is
//! the input's canonical encoding: every prior set and external source by its prior-bank
//! identity wire, every other field framed in turn with reals by their IEEE bits. The sources,
//! population tags, rows and bandwidths are ordered inputs (the kernels sum, list and report
//! them in the declared order), so reordering them changes the identity.
//! Every run passes the support gate of the route's unit and then calls the very kernel
//! function the direct path calls (`antecedent_prob::compose_external_priors`,
//! `compose_beta_power_priors`, `compose_gamma_power_priors`, `apply_transport`,
//! `compose_with_transport`, `apply_weighted_target_transport`,
//! `compose_with_weighted_target_transport`, `kernel_bandwidth_sensitivity`) with the same
//! arguments, so every composed mean, variance, discount, effective sample size, transported
//! source, overlap diagnostic and sensitivity row is the direct path's bit for bit. Nothing
//! here reads the context's seed.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::DataClassification;
use antecedent_core::{CanonicalWriter, ExecutionContext, NotSupported};
use antecedent_prob::{
    BandwidthSensitivityRow, BetaHyperparameters, ComposedPrior, ConflictSummary,
    ExternalPriorSource, GammaHyperparameters, KernelFamily, PriorSet, ProbError, TargetOverlap,
    TransportAdjustment, TransportContext, TransportError, TransportKernel, TransportOutcome,
    TransportPolicy, WeightedTarget, apply_transport, apply_weighted_target_transport,
    compose_beta_power_priors, compose_external_priors, compose_external_priors_with_alphas_kernel,
    compose_gamma_power_priors, compose_with_transport, compose_with_weighted_target_transport,
    kernel_bandwidth_sensitivity,
};
use antecedent_validate::{
    ConflictPolicy, ConflictSignals, ValidationError, apply_conflict_and_compose_kernel,
};

use super::{KernelProgram, KernelProgramShape, KernelRealization};
use crate::analysis::Study;
use crate::analysis::supplied_identity::{Canonical, Declaration, Wire};
use crate::error::CausalError;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, FunctionalKind, LoweredProgram, ProgramCell, UncertaintyReading,
};

const COMPOSITION_DESIGN: &str = "declared external prior sources composed with a baseline at \
                                  their declared power-prior discounts";

const TRANSPORT_DESIGN: &str = "declared external prior sources moved toward a declared target \
                                population before composition";

/// Gaussian coefficient sources: the power-prior precision sum or the moment-matched mixture.
const GAUSSIAN_COMPOSITION: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ExternalPriorComposition,
    plan_id: "prior.external_composition.gaussian",
    functional: FunctionalKind::Association,
    evaluator: "gaussian_external_prior_power_or_mixture_composition",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::PriorArtifact,
    graph_class: "none",
    data: DataClassification::Tabular,
    design: COMPOSITION_DESIGN,
};

/// Gaussian coefficient sources composed, shrunk by their declared conflict signals under a
/// declared policy, and composed again.
const CONFLICT_COMPOSITION: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ExternalPriorComposition,
    plan_id: "prior.external_composition.conflict_shrunk",
    functional: FunctionalKind::Association,
    evaluator: "gaussian_external_prior_conflict_shrunk_composition",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::PriorArtifact,
    graph_class: "none",
    data: DataClassification::Tabular,
    design: COMPOSITION_DESIGN,
};

/// Beta-Binomial count sources: `Beta(a + sum alpha k, b + sum alpha (n - k))`.
const BETA_COMPOSITION: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ExternalPriorComposition,
    plan_id: "prior.external_composition.beta_counts",
    functional: FunctionalKind::Association,
    evaluator: "beta_binomial_count_power_prior_composition",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::PriorArtifact,
    graph_class: "none",
    data: DataClassification::Tabular,
    design: COMPOSITION_DESIGN,
};

/// Gamma-Poisson count sources: `Gamma(s + sum alpha S, r + sum alpha E)`.
const GAMMA_COMPOSITION: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ExternalPriorComposition,
    plan_id: "prior.external_composition.gamma_counts",
    functional: FunctionalKind::Association,
    evaluator: "gamma_poisson_count_power_prior_composition",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::PriorArtifact,
    graph_class: "none",
    data: DataClassification::Tabular,
    design: COMPOSITION_DESIGN,
};

/// A tag-defined target under a declared invariance policy and an optional unit reweighting.
const TAG_TRANSPORT: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ExternalPriorTransport,
    plan_id: "prior.external_transport.population_tag",
    functional: FunctionalKind::Association,
    evaluator: "external_prior_population_tag_transport",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::TransportSource,
    graph_class: "none",
    data: DataClassification::MultiEnvironment,
    design: TRANSPORT_DESIGN,
};

/// A target declared as a weighting over the source rows, checked for overlap.
const WEIGHTED_TARGET_TRANSPORT: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ExternalPriorTransport,
    plan_id: "prior.external_transport.weighted_target",
    functional: FunctionalKind::Association,
    evaluator: "external_prior_weighted_target_transport",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::TransportSource,
    graph_class: "none",
    data: DataClassification::MultiEnvironment,
    design: TRANSPORT_DESIGN,
};

/// The kernel-weighted transported mean and its overlap across declared bandwidths.
const BANDWIDTH_SENSITIVITY: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ExternalPriorTransport,
    plan_id: "prior.external_transport.kernel_bandwidth_sensitivity",
    functional: FunctionalKind::Association,
    evaluator: "kernel_weighted_target_bandwidth_sensitivity",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::TransportSource,
    graph_class: "none",
    data: DataClassification::MultiEnvironment,
    design: TRANSPORT_DESIGN,
};

/// The declared Gaussian composition: sources, baseline, and the requested and applied alphas
/// when they are declared apart from the sources' own.
#[derive(Clone, Debug)]
struct GaussianCompositionInput {
    sources: Vec<ExternalPriorSource>,
    baseline: PriorSet,
    alphas: Option<(Vec<f64>, Vec<f64>)>,
}

/// The declared conflict-shrunk Gaussian composition: sources, baseline, the policy and one
/// signal per source (a source with no signal is read as no evidence of conflict).
#[derive(Clone, Debug)]
struct ConflictCompositionInput {
    sources: Vec<ExternalPriorSource>,
    baseline: PriorSet,
    policy: ConflictPolicy,
    signals: Vec<ConflictSignals>,
}

/// The declared Beta count composition: base and `(successes, trials, alpha)` sources.
#[derive(Clone, Debug)]
struct BetaCompositionInput {
    base: BetaHyperparameters,
    sources: Vec<(u64, u64, f64)>,
}

/// The declared Gamma count composition: base and `(total count, exposure, alpha)` sources.
#[derive(Clone, Debug)]
struct GammaCompositionInput {
    base: GammaHyperparameters,
    sources: Vec<(u64, f64, f64)>,
}

/// The owned parts of a [`TransportContext`].
#[derive(Clone, Debug)]
struct OwnedTransportContext {
    source_populations: Vec<Option<String>>,
    target_population: Option<String>,
    policy: Option<TransportPolicy>,
    adjustment: Option<TransportAdjustment>,
    coef_index: Option<usize>,
}

impl OwnedTransportContext {
    fn of(context: &TransportContext<'_>) -> Self {
        Self {
            source_populations: context
                .source_populations
                .iter()
                .copied()
                .map(|population| population.map(str::to_owned))
                .collect(),
            target_population: context.target_population.map(str::to_owned),
            policy: context.policy,
            adjustment: context.adjustment.cloned(),
            coef_index: context.coef_index,
        }
    }

    /// The source population tags as the borrowed slice a [`TransportContext`] reads.
    fn populations(&self) -> Vec<Option<&str>> {
        self.source_populations.iter().map(Option::as_deref).collect()
    }

    /// The context the kernel reads, over `populations` (from [`Self::populations`]).
    fn view<'a>(&'a self, populations: &'a [Option<&'a str>]) -> TransportContext<'a> {
        TransportContext {
            source_populations: populations,
            target_population: self.target_population.as_deref(),
            policy: self.policy,
            adjustment: self.adjustment.as_ref(),
            coef_index: self.coef_index,
        }
    }
}

/// The declared tag-defined transport: sources, baseline and transport context.
#[derive(Clone, Debug)]
struct TagTransportInput {
    sources: Vec<ExternalPriorSource>,
    baseline: PriorSet,
    context: OwnedTransportContext,
}

/// The declared weighted-target transport: sources, baseline, policy, target and coefficient.
#[derive(Clone, Debug)]
struct WeightedTargetTransportInput {
    sources: Vec<ExternalPriorSource>,
    baseline: PriorSet,
    policy: TransportPolicy,
    target: WeightedTarget,
    coef_index: Option<usize>,
}

/// The declared bandwidth sensitivity: kernel family, bandwidths, rows and the overlap floor.
#[derive(Clone, Debug)]
struct BandwidthSensitivityInput {
    family: KernelFamily,
    bandwidths: Vec<f64>,
    distances: Vec<f64>,
    unit_effects: Vec<f64>,
    min_ess_fraction: f64,
}

/// A compiled composition of external Gaussian coefficient priors with a baseline.
#[derive(Clone, Debug)]
pub struct CompiledExternalPriorComposition {
    program: KernelProgram<GaussianCompositionInput>,
}

/// A compiled composition of external Gaussian coefficient priors shrunk by conflict signals.
#[derive(Clone, Debug)]
pub struct CompiledConflictPriorComposition {
    program: KernelProgram<ConflictCompositionInput>,
}

/// A compiled composition of Beta-Binomial count sources into one Beta power prior.
#[derive(Clone, Debug)]
pub struct CompiledBetaPowerPriorComposition {
    program: KernelProgram<BetaCompositionInput>,
}

/// A compiled composition of Gamma-Poisson count sources into one Gamma power prior.
#[derive(Clone, Debug)]
pub struct CompiledGammaPowerPriorComposition {
    program: KernelProgram<GammaCompositionInput>,
}

/// A compiled transport of external priors toward a tag-defined target population.
#[derive(Clone, Debug)]
pub struct CompiledPriorTagTransport {
    program: KernelProgram<TagTransportInput>,
}

/// A compiled transport of external priors toward a target declared as a row weighting.
#[derive(Clone, Debug)]
pub struct CompiledPriorWeightedTargetTransport {
    program: KernelProgram<WeightedTargetTransportInput>,
}

/// A compiled sensitivity of a kernel-weighted target transport to its bandwidth.
#[derive(Clone, Debug)]
pub struct CompiledKernelBandwidthSensitivity {
    program: KernelProgram<BandwidthSensitivityInput>,
}

/// The identity digest of a declared input: its canonical encoding under the family's tag.
fn canonical_identity(tag: &str, input: &impl Canonical) -> [u8; 32] {
    let mut declaration = Declaration::new(tag);
    declaration.field("input", input);
    declaration.finish()
}

/// External sources in declared order (the kernels sum, mix and report them in that order),
/// each by its prior-bank identity wire: id, mapped prior, discount, mixture weight and ESS.
struct Sources<'a>(&'a [ExternalPriorSource]);

impl Canonical for Sources<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        Wire(&antecedent_io::external_compose_identity(self.0, None).sources).encode(out);
    }
}

/// A prior set by its prior-bank identity wire (specs in declaration order, contrast,
/// categorical predictors and restriction ids).
struct Prior<'a>(&'a PriorSet);

impl Canonical for Prior<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        Wire(&antecedent_io::prior_set_identity(self.0)).encode(out);
    }
}

/// A unit reweighting: the effects and weights, row aligned, in row order.
struct Adjustment<'a>(&'a TransportAdjustment);

impl Canonical for Adjustment<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.reals(&self.0.unit_effects).reals(&self.0.target_weights);
    }
}

/// A transport kernel: its family's stable id and its bandwidth.
struct Kernel(TransportKernel);

impl Canonical for Kernel {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(self.0.family().id()).real(self.0.bandwidth());
    }
}

impl Canonical for GaussianCompositionInput {
    fn encode(&self, out: &mut CanonicalWriter) {
        Sources(&self.sources).encode(out);
        Prior(&self.baseline).encode(out);
        if let Some((requested, applied)) = &self.alphas {
            out.text("alphas").reals(requested).reals(applied);
        }
    }
}

impl Canonical for ConflictCompositionInput {
    fn encode(&self, out: &mut CanonicalWriter) {
        Sources(&self.sources).encode(out);
        Prior(&self.baseline).encode(out);
        out.real(self.policy.p_min).real(self.policy.kl_scale);
        // Ordered: the signals are aligned with the sources.
        out.word(self.signals.len() as u64);
        for signal in &self.signals {
            signal.p_value.encode(out);
            signal.kl.encode(out);
        }
    }
}

impl Canonical for BetaCompositionInput {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.real(self.base.alpha).real(self.base.beta).word(self.sources.len() as u64);
        for &(successes, trials, alpha) in &self.sources {
            out.word(successes).word(trials).real(alpha);
        }
    }
}

impl Canonical for GammaCompositionInput {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.real(self.base.shape).real(self.base.rate).word(self.sources.len() as u64);
        for &(total, exposure, alpha) in &self.sources {
            out.word(total).real(exposure).real(alpha);
        }
    }
}

impl Canonical for OwnedTransportContext {
    fn encode(&self, out: &mut CanonicalWriter) {
        // Ordered: the population tags are aligned with the sources.
        self.source_populations.encode(out);
        self.target_population.encode(out);
        self.policy.map(TransportPolicy::id).encode(out);
        self.adjustment.as_ref().map(Adjustment).encode(out);
        self.coef_index.encode(out);
    }
}

impl Canonical for TagTransportInput {
    fn encode(&self, out: &mut CanonicalWriter) {
        Sources(&self.sources).encode(out);
        Prior(&self.baseline).encode(out);
        self.context.encode(out);
    }
}

impl Canonical for WeightedTargetTransportInput {
    fn encode(&self, out: &mut CanonicalWriter) {
        Sources(&self.sources).encode(out);
        Prior(&self.baseline).encode(out);
        out.text(self.policy.id());
        // The target: its row-aligned effects and weights, the kernel the weights came from,
        // and its ESS-fraction floor.
        out.reals(self.target.unit_effects()).reals(self.target.weights());
        self.target.kernel().map(Kernel).encode(out);
        out.real(self.target.min_ess_fraction());
        self.coef_index.encode(out);
    }
}

impl Canonical for BandwidthSensitivityInput {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(self.family.id())
            .reals(&self.bandwidths)
            .reals(&self.distances)
            .reals(&self.unit_effects)
            .real(self.min_ess_fraction);
    }
}

/// The support refusal's message, led by its namespaced detail.
fn unit_refusal_message(refusal: &NotSupported) -> String {
    format!(
        "{}: {}",
        antecedent_core::reason_details::prior_composition::UNIT_NOT_SUPPORTED,
        refusal.message()
    )
}

/// The support refusal as a probability refusal (`not_supported`, detail
/// `prior_composition.unit_not_supported`).
fn prob_refusal(refusal: &NotSupported) -> ProbError {
    ProbError::Refused { code: refusal.code(), message: unit_refusal_message(refusal) }
}

/// The support refusal as a transport refusal, under the same code and detail as
/// [`prob_refusal`].
fn transport_refusal(refusal: &NotSupported) -> TransportError {
    TransportError::Refused { code: refusal.code(), message: unit_refusal_message(refusal) }
}

impl Study {
    /// Compile the composition of external Gaussian coefficient priors with a baseline (the
    /// inputs of `compose_external_priors`) under the `ExternalPriorComposition` route.
    /// Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_external_prior_composition(
        sources: Vec<ExternalPriorSource>,
        baseline: PriorSet,
        ctx: &ExecutionContext,
    ) -> Result<CompiledExternalPriorComposition, CausalError> {
        let input = GaussianCompositionInput { sources, baseline, alphas: None };
        let canonical = canonical_identity("antecedent.prior_composition.gaussian.v2", &input);
        let program = KernelProgram::compile(&GAUSSIAN_COMPOSITION, input, &canonical, ctx)?;
        Ok(CompiledExternalPriorComposition { program })
    }

    /// Compile the composition of external Gaussian coefficient priors with a baseline when the
    /// requested and the applied alphas differ from the sources' own (the inputs of
    /// `compose_external_priors_with_alphas`) under the `ExternalPriorComposition` route.
    /// `alphas_applied[k]` overrides `sources[k]`'s alpha for the composition, and the sources'
    /// mixture-weight mode is kept. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_external_prior_composition_with_alphas(
        sources: Vec<ExternalPriorSource>,
        alphas_requested: Vec<f64>,
        alphas_applied: Vec<f64>,
        baseline: PriorSet,
        ctx: &ExecutionContext,
    ) -> Result<CompiledExternalPriorComposition, CausalError> {
        let input = GaussianCompositionInput {
            sources,
            baseline,
            alphas: Some((alphas_requested, alphas_applied)),
        };
        let canonical = canonical_identity("antecedent.prior_composition.gaussian.v2", &input);
        let program = KernelProgram::compile(&GAUSSIAN_COMPOSITION, input, &canonical, ctx)?;
        Ok(CompiledExternalPriorComposition { program })
    }

    /// Compile the composition of external Gaussian coefficient priors with a baseline, shrunk
    /// by per-source conflict `signals` under `policy` (the inputs of
    /// `apply_conflict_and_compose`) under the `ExternalPriorComposition` route. Compiling
    /// executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_conflict_prior_composition(
        sources: Vec<ExternalPriorSource>,
        baseline: PriorSet,
        policy: ConflictPolicy,
        signals: Vec<ConflictSignals>,
        ctx: &ExecutionContext,
    ) -> Result<CompiledConflictPriorComposition, CausalError> {
        let input = ConflictCompositionInput { sources, baseline, policy, signals };
        let canonical = canonical_identity("antecedent.prior_composition.conflict.v1", &input);
        let program = KernelProgram::compile(&CONFLICT_COMPOSITION, input, &canonical, ctx)?;
        Ok(CompiledConflictPriorComposition { program })
    }

    /// Compile the composition of Beta-Binomial count sources `(successes, trials, alpha)` with
    /// a base Beta prior (the inputs of `compose_beta_power_priors`) under the
    /// `ExternalPriorComposition` route. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_beta_power_prior_composition(
        base: BetaHyperparameters,
        sources: Vec<(u64, u64, f64)>,
        ctx: &ExecutionContext,
    ) -> Result<CompiledBetaPowerPriorComposition, CausalError> {
        let input = BetaCompositionInput { base, sources };
        let canonical = canonical_identity("antecedent.prior_composition.beta_counts.v2", &input);
        let program = KernelProgram::compile(&BETA_COMPOSITION, input, &canonical, ctx)?;
        Ok(CompiledBetaPowerPriorComposition { program })
    }

    /// Compile the composition of Gamma-Poisson count sources `(total count, exposure, alpha)`
    /// with a base Gamma prior (the inputs of `compose_gamma_power_priors`) under the
    /// `ExternalPriorComposition` route. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_gamma_power_prior_composition(
        base: GammaHyperparameters,
        sources: Vec<(u64, f64, f64)>,
        ctx: &ExecutionContext,
    ) -> Result<CompiledGammaPowerPriorComposition, CausalError> {
        let input = GammaCompositionInput { base, sources };
        let canonical = canonical_identity("antecedent.prior_composition.gamma_counts.v2", &input);
        let program = KernelProgram::compile(&GAMMA_COMPOSITION, input, &canonical, ctx)?;
        Ok(CompiledGammaPowerPriorComposition { program })
    }

    /// Compile the transport of external priors toward a tag-defined target population (the
    /// inputs of `apply_transport` and, with the baseline, of `compose_with_transport`) under
    /// the `ExternalPriorTransport` route. The context's population tags and reweighting are
    /// copied into the program. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_prior_tag_transport(
        sources: Vec<ExternalPriorSource>,
        baseline: PriorSet,
        context: &TransportContext<'_>,
        ctx: &ExecutionContext,
    ) -> Result<CompiledPriorTagTransport, CausalError> {
        let input =
            TagTransportInput { sources, baseline, context: OwnedTransportContext::of(context) };
        let canonical = canonical_identity("antecedent.prior_transport.population_tag.v2", &input);
        let program = KernelProgram::compile(&TAG_TRANSPORT, input, &canonical, ctx)?;
        Ok(CompiledPriorTagTransport { program })
    }

    /// Compile the transport of external priors toward a target declared as a weighting over
    /// the source rows (the inputs of `apply_weighted_target_transport` and, with the baseline,
    /// of `compose_with_weighted_target_transport`) under the `ExternalPriorTransport` route.
    /// Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_prior_weighted_target_transport(
        sources: Vec<ExternalPriorSource>,
        baseline: PriorSet,
        policy: TransportPolicy,
        target: WeightedTarget,
        coef_index: Option<usize>,
        ctx: &ExecutionContext,
    ) -> Result<CompiledPriorWeightedTargetTransport, CausalError> {
        let input = WeightedTargetTransportInput { sources, baseline, policy, target, coef_index };
        let canonical = canonical_identity("antecedent.prior_transport.weighted_target.v2", &input);
        let program = KernelProgram::compile(&WEIGHTED_TARGET_TRANSPORT, input, &canonical, ctx)?;
        Ok(CompiledPriorWeightedTargetTransport { program })
    }

    /// Compile the sensitivity of a kernel-weighted target transport to its bandwidth (the
    /// inputs of `kernel_bandwidth_sensitivity`) under the `ExternalPriorTransport` route.
    /// Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_kernel_bandwidth_sensitivity(
        family: KernelFamily,
        bandwidths: Vec<f64>,
        distances: Vec<f64>,
        unit_effects: Vec<f64>,
        min_ess_fraction: f64,
        ctx: &ExecutionContext,
    ) -> Result<CompiledKernelBandwidthSensitivity, CausalError> {
        let input = BandwidthSensitivityInput {
            family,
            bandwidths,
            distances,
            unit_effects,
            min_ess_fraction,
        };
        let canonical =
            canonical_identity("antecedent.prior_transport.bandwidth_sensitivity.v2", &input);
        let program = KernelProgram::compile(&BANDWIDTH_SENSITIVITY, input, &canonical, ctx)?;
        Ok(CompiledKernelBandwidthSensitivity { program })
    }
}

impl CompiledExternalPriorComposition {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate and compose, as `compose_external_priors` does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the
    /// unit is not supported, and the refusals of the composition.
    pub fn compose(&self, ctx: &ExecutionContext) -> Result<ComposedPrior, ProbError> {
        let publication = self.program.gate(ctx).map_err(|refusal| prob_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(match &input.alphas {
            None => compose_external_priors(&input.sources, &input.baseline),
            Some((requested, applied)) => compose_external_priors_with_alphas_kernel(
                &input.sources,
                requested,
                applied,
                &input.baseline,
            ),
        })
    }
}

impl CompiledConflictPriorComposition {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate, shrink each source's discount by its conflict signals and
    /// compose, as `apply_conflict_and_compose` does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the unit is not
    /// supported, an invalid conflict policy, and the refusals of the composition.
    pub fn compose(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(ComposedPrior, ConflictSummary), ValidationError> {
        let publication = self
            .program
            .gate(ctx)
            .map_err(|refusal| ValidationError::Prob(prob_refusal(&refusal)))?;
        let input = self.program.input();
        publication.finish(apply_conflict_and_compose_kernel(
            &input.sources,
            &input.baseline,
            &input.policy,
            &input.signals,
        ))
    }
}

impl CompiledBetaPowerPriorComposition {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate and compose, as `compose_beta_power_priors` does.
    ///
    /// # Errors
    ///
    /// As [`CompiledExternalPriorComposition::compose`].
    pub fn compose(&self, ctx: &ExecutionContext) -> Result<BetaHyperparameters, ProbError> {
        let publication = self.program.gate(ctx).map_err(|refusal| prob_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(compose_beta_power_priors(input.base, &input.sources))
    }
}

impl CompiledGammaPowerPriorComposition {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate and compose, as `compose_gamma_power_priors` does.
    ///
    /// # Errors
    ///
    /// As [`CompiledExternalPriorComposition::compose`].
    pub fn compose(&self, ctx: &ExecutionContext) -> Result<GammaHyperparameters, ProbError> {
        let publication = self.program.gate(ctx).map_err(|refusal| prob_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(compose_gamma_power_priors(input.base, &input.sources))
    }
}

impl CompiledPriorTagTransport {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate and transport the sources, as `apply_transport` does: each
    /// source whose population differs from the target takes the declared policy, the
    /// reweighted coefficient moments, or a discount forced to zero with its reason.
    ///
    /// # Errors
    ///
    /// The support refusal in a release build when the unit is not
    /// supported (`TransportError::Refused`, code `not_supported`, detail
    /// `prior_composition.unit_not_supported`), and
    /// the refusals of the transport.
    pub fn apply_transport(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<ExternalPriorSource>, Vec<TransportOutcome>), TransportError> {
        let publication = self.program.gate(ctx).map_err(|refusal| transport_refusal(&refusal))?;
        let input = self.program.input();
        let populations = input.context.populations();
        publication.finish(apply_transport(&input.sources, &input.context.view(&populations)))
    }

    /// Pass the support gate, transport the sources and compose them with the baseline, as
    /// `compose_with_transport` does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the
    /// unit is not supported, and the refusals of the transport and the composition.
    pub fn compose_with_transport(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(ComposedPrior, Vec<TransportOutcome>), ProbError> {
        let publication = self.program.gate(ctx).map_err(|refusal| prob_refusal(&refusal))?;
        let input = self.program.input();
        let populations = input.context.populations();
        publication.finish(compose_with_transport(
            &input.sources,
            &input.baseline,
            &input.context.view(&populations),
        ))
    }
}

impl CompiledPriorWeightedTargetTransport {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// The declared target weighting.
    #[must_use]
    pub fn target(&self) -> &WeightedTarget {
        &self.program.input().target
    }

    /// Pass the support gate, check the target's overlap and transport the sources, as
    /// `apply_weighted_target_transport` does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the
    /// unit is not supported, the overlap refusal and the refusals of the transport.
    pub fn apply_weighted_target_transport(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<ExternalPriorSource>, TargetOverlap), ProbError> {
        let publication = self.program.gate(ctx).map_err(|refusal| prob_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(apply_weighted_target_transport(
            &input.sources,
            input.policy,
            &input.target,
            input.coef_index,
        ))
    }

    /// Pass the support gate, transport the sources toward the target and compose them with
    /// the baseline, as `compose_with_weighted_target_transport` does.
    ///
    /// # Errors
    ///
    /// As [`Self::apply_weighted_target_transport`], and the refusals of the composition.
    pub fn compose_with_weighted_target_transport(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(ComposedPrior, TargetOverlap), ProbError> {
        let publication = self.program.gate(ctx).map_err(|refusal| prob_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(compose_with_weighted_target_transport(
            &input.sources,
            &input.baseline,
            input.policy,
            &input.target,
            input.coef_index,
        ))
    }
}

impl CompiledKernelBandwidthSensitivity {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate and report the kernel-weighted mean, its sampling variance and
    /// the overlap at every declared bandwidth, as `kernel_bandwidth_sensitivity` does.
    ///
    /// # Errors
    ///
    /// The support refusal in a release build when the unit is not
    /// supported (`TransportError::Refused`, code `not_supported`, detail
    /// `prior_composition.unit_not_supported`), and
    /// the refusals of the sensitivity.
    pub fn sensitivity(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<Vec<BandwidthSensitivityRow>, TransportError> {
        let publication = self.program.gate(ctx).map_err(|refusal| transport_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(kernel_bandwidth_sensitivity(
            input.family,
            &input.bandwidths,
            &input.distances,
            &input.unit_effects,
            input.min_ess_fraction,
        ))
    }
}

#[cfg(all(test, not(feature = "development")))]
mod tests {
    use super::{ProbError, TransportError, prob_refusal, transport_refusal};

    #[test]
    fn a_unit_refusal_keeps_its_not_supported_code_and_detail_on_both_error_types() {
        let refusal = antecedent_core::support_gate::require_supported_unscoped(
            "ExternalPriorTransport",
            &["scientific_record"],
        )
        .expect_err("a release build refuses the missing evidence");
        let detail = antecedent_core::reason_details::prior_composition::UNIT_NOT_SUPPORTED;
        let not_supported = refusal.code();
        match transport_refusal(&refusal) {
            TransportError::Refused { code, message } => {
                assert_eq!(code, not_supported);
                assert!(message.starts_with(&format!("{detail}: ")), "{message}");
                assert!(message.contains(refusal.message()), "{message}");
            }
            other => panic!("expected the refused variant, got {other:?}"),
        }
        assert_eq!(transport_refusal(&refusal).code(), not_supported);
        // Through the probability error the code and the detail-led message are unchanged.
        match ProbError::from(transport_refusal(&refusal)) {
            ProbError::Refused { code, message } => {
                assert_eq!(code, not_supported);
                assert!(message.starts_with(&format!("{detail}: ")), "{message}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
        match prob_refusal(&refusal) {
            ProbError::Refused { code, message } => {
                assert_eq!(code, not_supported);
                assert!(message.starts_with(&format!("{detail}: ")), "{message}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod identity_tests {
    use std::sync::Arc;

    use antecedent_prob::{
        BetaHyperparameters, ExternalPriorSource, ExternalPriorWeight, GaussianCoefficientPrior,
        KernelFamily, PriorSet, PriorSpec, TransportPolicy, WeightedTarget,
    };

    use super::{
        BandwidthSensitivityInput, BetaCompositionInput, GaussianCompositionInput,
        WeightedTargetTransportInput, canonical_identity,
    };

    const TAG: &str = "antecedent.prior_composition.identity_test";

    fn prior(mean: f64) -> PriorSet {
        PriorSet {
            specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
                mean: Arc::from([mean]),
                variance: Arc::from([1.0]),
            })],
            ..PriorSet::default()
        }
    }

    fn source(id: &str, mean: f64, alpha: f64) -> ExternalPriorSource {
        ExternalPriorSource {
            id: Arc::from(id),
            prior: prior(mean),
            weight: ExternalPriorWeight { alpha, mixture_weight: None },
            ess: None,
        }
    }

    fn gaussian(sources: Vec<ExternalPriorSource>) -> [u8; 32] {
        canonical_identity(
            TAG,
            &GaussianCompositionInput { sources, baseline: prior(0.0), alphas: None },
        )
    }

    fn beta(sources: Vec<(u64, u64, f64)>) -> [u8; 32] {
        let base = BetaHyperparameters { alpha: 1.0, beta: 1.0 };
        canonical_identity(TAG, &BetaCompositionInput { base, sources })
    }

    #[test]
    fn compiled_alpha_vectors_bind_their_source_positions() {
        let ctx = antecedent_core::ExecutionContext::for_tests(7);
        let mut cases = Vec::new();
        for swap_requested in [false, true] {
            for swap_applied in [false, true] {
                let mut requested = vec![0.2, 0.8];
                let mut applied = vec![0.3, 0.7];
                if swap_requested {
                    requested.reverse();
                }
                if swap_applied {
                    applied.reverse();
                }
                let compiled = crate::Study::compile_external_prior_composition_with_alphas(
                    vec![source("a", 1.0, 0.5), source("b", 2.0, 0.5)],
                    requested,
                    applied,
                    prior(0.0),
                    &ctx,
                )
                .unwrap();
                compiled.compose(&ctx).unwrap();
                cases.push(((swap_requested, swap_applied), compiled.lowered().identity()));
            }
        }
        for (left_key, left) in &cases {
            for (right_key, right) in &cases {
                assert_eq!(left == right, left_key == right_key);
            }
        }
        let invalid = crate::Study::compile_external_prior_composition_with_alphas(
            vec![source("a", 1.0, 0.5), source("b", 2.0, 0.5)],
            vec![0.2],
            vec![0.3, 0.7],
            prior(0.0),
            &ctx,
        )
        .unwrap();
        assert!(matches!(invalid.compose(&ctx), Err(antecedent_prob::ProbError::Shape { .. })));
    }

    #[test]
    fn the_same_declaration_has_the_same_identity() {
        let sources = || vec![source("a", 0.5, 0.5), source("b", 1.0, 0.25)];
        assert_eq!(gaussian(sources()), gaussian(sources()));
        assert_eq!(beta(vec![(3, 10, 0.5)]), beta(vec![(3, 10, 0.5)]));
    }

    #[test]
    fn a_changed_declaration_changes_the_identity() {
        let base = gaussian(vec![source("a", 0.5, 0.5)]);
        assert_ne!(base, gaussian(vec![source("b", 0.5, 0.5)]));
        assert_ne!(base, gaussian(vec![source("a", 0.75, 0.5)]));
        assert_ne!(base, gaussian(vec![source("a", 0.5, 0.25)]));
        assert_ne!(beta(vec![(3, 10, 0.5)]), beta(vec![(4, 10, 0.5)]));
    }

    #[test]
    fn reordering_the_sources_changes_the_identity() {
        assert_ne!(
            gaussian(vec![source("a", 0.5, 0.5), source("b", 1.0, 0.25)]),
            gaussian(vec![source("b", 1.0, 0.25), source("a", 0.5, 0.5)])
        );
        assert_ne!(beta(vec![(3, 10, 0.5), (1, 4, 1.0)]), beta(vec![(1, 4, 1.0), (3, 10, 0.5)]));
    }

    #[test]
    fn negative_zero_is_not_zero() {
        assert_ne!(gaussian(vec![source("a", 0.0, 0.5)]), gaussian(vec![source("a", -0.0, 0.5)]));
        assert_ne!(beta(vec![(3, 10, 0.0)]), beta(vec![(3, 10, -0.0)]));
        let bandwidths = |first: f64| {
            canonical_identity(
                TAG,
                &BandwidthSensitivityInput {
                    family: KernelFamily::Gaussian,
                    bandwidths: vec![first, 1.0],
                    distances: vec![0.0, 1.0],
                    unit_effects: vec![1.0, 2.0],
                    min_ess_fraction: 0.05,
                },
            )
        };
        assert_ne!(bandwidths(0.0), bandwidths(-0.0));
    }

    #[test]
    fn adjustment_and_compiled_weighted_target_bind_row_associations() {
        use antecedent_prob::TransportAdjustment;
        let mut cases = Vec::new();
        for swap_effects in [false, true] {
            for swap_weights in [false, true] {
                for invalid in [false, true] {
                    let mut effects = vec![1.0_f64, 2.0];
                    let mut weights = vec![1.0_f64, 3.0];
                    if swap_effects {
                        effects.reverse();
                    }
                    if swap_weights {
                        weights.reverse();
                    }
                    if invalid {
                        weights.pop();
                    }
                    let key = if invalid {
                        Err("unit_effects and target_weights length mismatch")
                    } else {
                        Ok((swap_effects, swap_weights))
                    };
                    cases.push(((effects, weights), key));
                }
            }
        }
        let refusal = |error| match error {
            antecedent_prob::TransportError::InvalidWeights { message } => message,
            other => panic!("unexpected transport refusal: {other:?}"),
        };
        antecedent_core::identity_collection_laws::compare_admission_cases(
            &cases,
            |(effects, weights)| {
                let adjustment =
                    TransportAdjustment::new(effects.clone(), weights.clone()).map_err(refusal)?;
                assert_eq!(adjustment.unit_effects.as_ref(), effects.as_slice());
                Ok(canonical_identity(TAG, &super::Adjustment(&adjustment)))
            },
        );
        antecedent_core::identity_collection_laws::compare_admission_cases(
            &cases,
            |(effects, weights)| {
                let target = WeightedTarget::from_row_weights(effects.clone(), weights.clone())
                    .map_err(refusal)?;
                assert_eq!(target.weights(), weights.as_slice());
                let compiled = crate::Study::compile_prior_weighted_target_transport(
                    vec![source("a", 0.5, 0.5)],
                    prior(0.0),
                    TransportPolicy::InvariantConditionalOutcome,
                    target,
                    None,
                    &antecedent_core::ExecutionContext::for_tests(1),
                )
                .expect("valid weighted target compiles");
                Ok(compiled.lowered().identity())
            },
        );
    }

    #[test]
    fn the_weighted_target_enters_by_its_effects_weights_and_floor() {
        let identity = |effects: [f64; 2], floor: Option<f64>| {
            let mut target = WeightedTarget::from_row_weights(effects, [1.0, 2.0]).unwrap();
            if let Some(floor) = floor {
                target = target.with_min_ess_fraction(floor).unwrap();
            }
            canonical_identity(
                TAG,
                &WeightedTargetTransportInput {
                    sources: vec![source("a", 0.5, 0.5)],
                    baseline: prior(0.0),
                    policy: TransportPolicy::InvariantConditionalOutcome,
                    target,
                    coef_index: None,
                },
            )
        };
        let base = identity([1.0, 2.0], None);
        assert_eq!(base, identity([1.0, 2.0], None));
        assert_ne!(base, identity([2.0, 1.0], None));
        assert_ne!(base, identity([1.0, 2.0], Some(0.5)));
    }
}

#[cfg(test)]
mod site_tests {
    use std::sync::Arc;

    use antecedent_prob::{
        BetaHyperparameters, ExternalPriorSource, ExternalPriorWeight, GammaHyperparameters,
        GaussianCoefficientPrior, KernelFamily, PriorSet, PriorSpec, TransportPolicy,
    };

    use super::{
        BandwidthSensitivityInput, BetaCompositionInput, GammaCompositionInput,
        GaussianCompositionInput, OwnedTransportContext, TagTransportInput, canonical_identity,
    };
    use crate::identity_laws::{
        ADVERSARIAL_TEXT, all_distinct, bit_exact, injective, ordered_laws,
    };

    const TAG: &str = "antecedent.prior_composition.site_test";

    fn prior(mean: f64) -> PriorSet {
        PriorSet {
            specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
                mean: Arc::from([mean]),
                variance: Arc::from([1.0]),
            })],
            ..PriorSet::default()
        }
    }

    fn source(id: &str, mean: f64) -> ExternalPriorSource {
        ExternalPriorSource {
            id: Arc::from(id),
            prior: prior(mean),
            weight: ExternalPriorWeight { alpha: 0.5, mixture_weight: None },
            ess: None,
        }
    }

    fn tag_transport(populations: &[Option<&str>], target: Option<&str>) -> [u8; 32] {
        let sources = populations.iter().map(|_| source("s", 0.5)).collect();
        canonical_identity(
            TAG,
            &TagTransportInput {
                sources,
                baseline: prior(0.0),
                context: OwnedTransportContext {
                    source_populations: populations
                        .iter()
                        .map(|population| population.map(str::to_owned))
                        .collect(),
                    target_population: target.map(str::to_owned),
                    policy: Some(TransportPolicy::InvariantConditionalOutcome),
                    adjustment: None,
                    coef_index: None,
                },
            },
        )
    }

    /// `canonical_identity`: every family's sources are ordered (the kernels sum, mix and report
    /// them in declared order, and a floating sum follows that order), the population tags are
    /// aligned with the sources and framed, the bandwidth grid and its rows are ordered, reals
    /// by their bits, and the family tag separates the families.
    #[test]
    fn site_prior_composition_sources_and_grids_are_ordered() {
        ordered_laws(&[("a", 0.5), ("b", 1.0), ("c", 2.0)], |sources| {
            let sources = sources.iter().map(|&(id, mean)| source(id, mean)).collect();
            Some(canonical_identity(
                TAG,
                &GaussianCompositionInput { sources, baseline: prior(0.0), alphas: None },
            ))
        });
        ordered_laws(&[(3_u64, 10_u64, 0.5), (1, 4, 1.0), (2, 5, 0.25)], |sources| {
            let base = BetaHyperparameters { alpha: 1.0, beta: 1.0 };
            Some(canonical_identity(TAG, &BetaCompositionInput { base, sources: sources.to_vec() }))
        });
        ordered_laws(&[(3_u64, 10.0, 0.5), (1, 4.0, 1.0), (2, 5.0, 0.25)], |sources| {
            let base = GammaHyperparameters { shape: 1.0, rate: 1.0 };
            Some(canonical_identity(
                TAG,
                &GammaCompositionInput { base, sources: sources.to_vec() },
            ))
        });
        let bandwidths = |bandwidths: &[f64]| {
            canonical_identity(
                TAG,
                &BandwidthSensitivityInput {
                    family: KernelFamily::Gaussian,
                    bandwidths: bandwidths.to_vec(),
                    distances: vec![0.0, 1.0],
                    unit_effects: vec![1.0, 2.0],
                    min_ess_fraction: 0.05,
                },
            )
        };
        ordered_laws(&[0.5, 1.0, 2.0], |grid| Some(bandwidths(grid)));
        ordered_laws(&[Some("p"), None, Some("q")], |populations| {
            Some(tag_transport(populations, Some("t")))
        });
        injective(
            &ADVERSARIAL_TEXT,
            |parts| *parts,
            |&(a, b)| Some(tag_transport(&[Some(a), Some(b)], None)),
        );
        let gaussian = GaussianCompositionInput {
            sources: vec![source("a", 0.5)],
            baseline: prior(0.0),
            alphas: None,
        };
        all_distinct(&[
            tag_transport(&[Some("p")], None),
            tag_transport(&[Some("p")], Some("")),
            tag_transport(&[None], Some("p")),
            canonical_identity("antecedent.prior_composition.other_site_test", &gaussian),
            canonical_identity(TAG, &gaussian),
        ]);
        bit_exact(|x| Some(bandwidths(&[x, 1.0])));
    }

    #[test]
    fn fa7_beta_count_sources_keep_ordered_triples() {
        let cases = [
            vec![],
            vec![(1, 4, 0.5)],
            vec![(1, 4, 0.5), (2, 5, 0.25)],
            vec![(2, 5, 0.25), (1, 4, 0.5)],
            vec![(1, 4, 0.25), (2, 5, 0.5)],
            vec![(1, 4, 0.5), (1, 4, 0.5)],
        ];
        let key = |rows: &[(u64, u64, f64)]| {
            rows.iter().map(|&(s, t, a)| (s, t, a.to_bits())).collect::<Vec<_>>()
        };
        let digest = |rows: &Vec<(u64, u64, f64)>| {
            canonical_identity(
                TAG,
                &BetaCompositionInput {
                    base: BetaHyperparameters { alpha: 1.0, beta: 2.0 },
                    sources: rows.clone(),
                },
            )
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }

    #[test]
    fn fa7_gamma_count_sources_keep_ordered_triples() {
        let cases = [
            vec![],
            vec![(1, 4.0, 0.5)],
            vec![(1, 4.0, 0.5), (2, 5.0, 0.25)],
            vec![(2, 5.0, 0.25), (1, 4.0, 0.5)],
            vec![(1, 4.0, 0.25), (2, 5.0, 0.5)],
            vec![(1, 4.0, 0.5), (1, 4.0, 0.5)],
        ];
        let key = |rows: &[(u64, f64, f64)]| {
            rows.iter().map(|&(s, e, a)| (s, e.to_bits(), a.to_bits())).collect::<Vec<_>>()
        };
        let digest = |rows: &Vec<(u64, f64, f64)>| {
            canonical_identity(
                TAG,
                &GammaCompositionInput {
                    base: GammaHyperparameters { shape: 1.0, rate: 2.0 },
                    sources: rows.clone(),
                },
            )
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }

    #[test]
    fn fa7_conflict_signals_remain_aligned_to_sources() {
        type Case<'a> = (Vec<&'a str>, Vec<(Option<f64>, Option<f64>)>);
        use super::{ConflictCompositionInput, ConflictPolicy, ConflictSignals};
        let cases = [
            (vec!["a", "b"], vec![(Some(0.1_f64), Some(0.2_f64)), (Some(0.3), None)]),
            (vec!["b", "a"], vec![(Some(0.3), None), (Some(0.1), Some(0.2))]),
            (vec!["a", "b"], vec![(Some(0.3), None), (Some(0.1), Some(0.2))]),
            (vec!["a", "b"], vec![(Some(0.1), None), (Some(0.3), None)]),
            (vec!["a", "a"], vec![(Some(0.1), Some(0.2)), (Some(0.3), None)]),
        ];
        let key = |(ids, signals): &Case<'_>| {
            (
                ids.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>(),
                signals
                    .iter()
                    .map(|(p, k)| (p.map(f64::to_bits), k.map(f64::to_bits)))
                    .collect::<Vec<_>>(),
            )
        };
        let digest = |(ids, signals): &Case<'_>| {
            let input = ConflictCompositionInput {
                sources: ids.iter().map(|id| source(id, 0.5)).collect(),
                baseline: prior(0.0),
                policy: ConflictPolicy::new(),
                signals: signals
                    .iter()
                    .map(|&(p_value, kl)| ConflictSignals { p_value, kl })
                    .collect(),
            };
            canonical_identity(TAG, &input)
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }
}
