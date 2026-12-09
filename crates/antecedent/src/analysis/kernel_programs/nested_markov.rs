//! The binary nested-Markov Fisher interval and posterior as compiled program families.
//!
//! A declared ADMG with its regime counts and fit options is everything the binary
//! nested-Markov producers read. Compiling one binds the digest of that declaration (with the
//! nominal level for the Fisher interval, or the prior and sampler for the posterior) into a
//! six-layer program under the `NestedMarkovFisherInterval` or `NestedMarkovPosterior` route.
//! Running passes the support gate of the route's unit and then calls the producer the direct
//! path calls with the same arguments: `NestedFisherArtifact::build` / `build_measured` or the
//! Bayesian `Artifact::build` / `build_measured`. The artifact, every number in it and the
//! measured scalars with their calibration slots are the direct path's.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::DataClassification;
use antecedent_core::execution::{
    CheckpointBinding, CheckpointEligibility, CheckpointRefusal, DETAIL_MALFORMED,
    ReductionGuarantee, StreamGuarantee, WorkUnitGuarantee,
};
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime,
};
use antecedent_io::IoError;
use antecedent_io::measured_inference::MeasuredInference;
use antecedent_io::nested_markov_artifact::{
    NestedFisherArtifact, NestedGraphWire, NestedOptionsWire, NestedRegimeWire,
};
use antecedent_io::nested_markov_bayesian_artifact::Artifact as NestedPosteriorArtifact;
use antecedent_io::nested_markov_bayesian_artifact::sampler_refusal;
use antecedent_learn::nested_markov_bayesian::{self, ChainDraws, OUTPUTS, Options, Prior};
use serde::Serialize;

use super::unit_checkpoint::{self, PendingUnits, RetainedUnits};
use super::{KernelProgram, KernelProgramShape, KernelRealization, canonical_cbor, io_refusal};
use crate::analysis::Study;
use crate::error::CausalError;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, FunctionalKind, LoweredProgram, ProgramCell, UncertaintyReading,
};

const FISHER: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::NestedMarkovFisherInterval,
    plan_id: "identify.binary_nested_markov_fisher",
    functional: FunctionalKind::InterventionalDistribution,
    evaluator: "binary_verma_expected_fisher_delta",
    realization: KernelRealization::Score,
    uncertainty: UncertaintyReading::Sampling,
    role: EvidenceRole::Observations,
    graph_class: "admg",
    data: DataClassification::Tabular,
    design: "constrained nested-Markov likelihood over declared regime counts",
};

const POSTERIOR: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::NestedMarkovPosterior,
    plan_id: "identify.binary_nested_markov",
    functional: FunctionalKind::InterventionalDistribution,
    evaluator: "binary_verma_continuous_beta_slice_posterior",
    realization: KernelRealization::Posterior,
    uncertainty: UncertaintyReading::Posterior,
    role: EvidenceRole::Observations,
    graph_class: "admg",
    data: DataClassification::Tabular,
    design: "nested-Markov posterior over declared regime counts",
};

/// The declared graph as the kernel reads it, which is the form the artifacts store: the
/// variables in coordinate order, the directed edges sorted and each once, and the bidirected
/// edges as unordered pairs (lower endpoint first), sorted and each once. The kernel compares
/// and fits that canonical form, so two spellings of one graph are one declaration.
fn canonical_graph(graph: &AdmgDeclaration) -> NestedGraphWire {
    let mut directed = graph.directed.clone();
    directed.sort_unstable();
    directed.dedup();
    let mut bidirected: Vec<(usize, usize)> =
        graph.bidirected.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
    bidirected.sort_unstable();
    bidirected.dedup();
    NestedGraphWire { variables: graph.variables.clone(), directed, bidirected }
}

/// The declared graph, regime counts and fit options, as the artifacts store them.
#[derive(Serialize)]
struct Declaration {
    graph: NestedGraphWire,
    regimes: Vec<NestedRegimeWire>,
    options: NestedOptionsWire,
}

impl Declaration {
    fn of(input: &NestedMarkovInput, options: &FitOptions) -> Self {
        Self {
            graph: canonical_graph(&input.graph),
            regimes: input
                .regimes
                .iter()
                .map(|counts| {
                    let (regime, fixed) = match &counts.regime {
                        Regime::Observational => ("observational", Vec::new()),
                        Regime::Interventional(fixed) => ("interventional", fixed.clone()),
                    };
                    NestedRegimeWire {
                        regime: regime.into(),
                        fixed,
                        levels: counts.levels.clone(),
                        cells: counts.cells.clone(),
                    }
                })
                .collect(),
            options: NestedOptionsWire {
                max_iterations: options.max_iterations,
                tolerance: options.tolerance,
                refuse_constraint_residual_above: options.refuse_constraint_residual_above,
            },
        }
    }
}

/// The input of a compiled Fisher interval.
#[derive(Clone, Debug)]
struct FisherInput {
    input: NestedMarkovInput,
    options: FitOptions,
    nominal_level: f64,
}

/// The input of a compiled nested-Markov posterior.
#[derive(Clone, Debug)]
struct PosteriorInput {
    input: NestedMarkovInput,
    options: FitOptions,
    prior: Prior,
    sampler: Options,
}

/// A compiled binary nested-Markov Fisher interval: the declaration and the program that binds
/// it.
#[derive(Clone, Debug)]
pub struct CompiledNestedMarkovFisher {
    program: KernelProgram<FisherInput>,
}

/// A compiled binary nested-Markov posterior: the declaration, the prior, the sampler and the
/// program that binds them.
#[derive(Clone, Debug)]
pub struct CompiledNestedMarkovPosterior {
    program: KernelProgram<PosteriorInput>,
}

impl Study {
    /// Compile the binary nested-Markov Fisher interval of `input` under the
    /// `NestedMarkovFisherInterval` route. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, cancellation, or a declaration that does not
    /// encode.
    pub fn compile_nested_markov_fisher(
        input: NestedMarkovInput,
        options: FitOptions,
        nominal_level: f64,
        ctx: &ExecutionContext,
    ) -> Result<CompiledNestedMarkovFisher, CausalError> {
        #[derive(Serialize)]
        struct Canonical {
            declaration: Declaration,
            nominal_level: f64,
        }
        let canonical = canonical_cbor(&Canonical {
            declaration: Declaration::of(&input, &options),
            nominal_level,
        })?;
        let program = KernelProgram::compile(
            &FISHER,
            FisherInput { input, options, nominal_level },
            &canonical,
            ctx,
        )?;
        Ok(CompiledNestedMarkovFisher { program })
    }

    /// Compile the binary nested-Markov posterior of `input` under `prior` and `sampler` under
    /// the `NestedMarkovPosterior` route. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, cancellation, or a declaration that does not
    /// encode.
    pub fn compile_nested_markov_posterior(
        input: NestedMarkovInput,
        options: FitOptions,
        prior: Prior,
        sampler: Options,
        ctx: &ExecutionContext,
    ) -> Result<CompiledNestedMarkovPosterior, CausalError> {
        #[derive(Serialize)]
        struct Canonical<'a> {
            declaration: Declaration,
            prior: &'a Prior,
            sampler: &'a Options,
        }
        let canonical = canonical_cbor(&Canonical {
            declaration: Declaration::of(&input, &options),
            prior: &prior,
            sampler: &sampler,
        })?;
        let program = KernelProgram::compile(
            &POSTERIOR,
            PosteriorInput { input, options, prior, sampler },
            &canonical,
            ctx,
        )?;
        Ok(CompiledNestedMarkovPosterior { program })
    }
}

impl CompiledNestedMarkovFisher {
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

    /// Pass the support gate and build the Fisher candidate artifact, as
    /// `NestedFisherArtifact::build` does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the unit is not supported,
    /// and the refusals of the producer.
    pub fn fit(&self, ctx: &ExecutionContext) -> Result<NestedFisherArtifact, IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(NestedFisherArtifact::build_kernel(
            &input.input,
            &input.options,
            input.nominal_level,
            ctx,
        ))
    }

    /// Pass the support gate, build the Fisher candidate and authorize every reported scalar
    /// from the coverage records, as `NestedFisherArtifact::build_measured` does.
    ///
    /// # Errors
    ///
    /// As [`Self::fit`], and labels over the measured byte bound. A fit protocol outside the
    /// measured one is reported with calibration `not_measured`.
    pub fn measure(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(NestedFisherArtifact, MeasuredInference), IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(NestedFisherArtifact::build_measured_kernel(
            &input.input,
            &input.options,
            input.nominal_level,
            ctx,
        ))
    }
}

impl CompiledNestedMarkovPosterior {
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

    /// Pass the support gate and fit the posterior candidate artifact, as the Bayesian
    /// `Artifact::build` does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the unit is not supported,
    /// and the refusals of the producer.
    pub fn fit(&self, ctx: &ExecutionContext) -> Result<NestedPosteriorArtifact, IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(NestedPosteriorArtifact::build_kernel(
            &input.input,
            &input.options,
            input.prior.clone(),
            input.sampler.clone(),
            ctx,
        ))
    }

    /// Pass the support gate, fit the posterior candidate and authorize every reported scalar
    /// from the coverage records, as the Bayesian `Artifact::build_measured` does.
    ///
    /// # Errors
    ///
    /// As [`Self::fit`], and labels over the measured byte bound.
    pub fn measure(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(NestedPosteriorArtifact, MeasuredInference), IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        let input = self.program.input();
        publication.finish(NestedPosteriorArtifact::build_measured_kernel(
            &input.input,
            &input.options,
            input.prior.clone(),
            input.sampler.clone(),
            ctx,
        ))
    }
}

/// The sampler's work, streams and reduction: chain `c` draws from the stream `(seed, c)` alone
/// and the posterior reduces the chains in chain order.
const CHAIN_ELIGIBILITY: CheckpointEligibility = CheckpointEligibility {
    operation: "nested_markov_posterior_chains",
    work_unit: "one independently seeded chain",
    units: WorkUnitGuarantee::Indexed,
    streams: StreamGuarantee::PerUnit,
    reduction: ReductionGuarantee::OriginalUnitOrder,
    stages: &["checkpoint_restore", "chains", "reduce"],
};

/// A bounded step of a checkpointed nested-Markov posterior with its measured scalars.
#[doc(hidden)]
#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "A public step enum; the completed posterior is moved out once and boxing would change the public variant payload."
)]
pub enum MeasuredPosteriorStep {
    /// Chains remain. The state carries computation and no posterior.
    Pending(PendingUnits),
    /// Every chain contributed in chain order; the posterior and its measured scalars.
    Complete(NestedPosteriorArtifact, MeasuredInference),
}

/// A bounded step of a checkpointed nested-Markov posterior.
#[doc(hidden)]
#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "A public step enum; the completed posterior is moved out once and boxing would change the public variant payload."
)]
pub enum PosteriorStep {
    /// Chains remain. The state carries computation and no posterior.
    Pending(PendingUnits),
    /// Every chain contributed in chain order and the posterior candidate is published.
    Complete(NestedPosteriorArtifact),
}

fn encode_chain(draws: &ChainDraws) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + draws.rows.len() * OUTPUTS * 8);
    bytes.extend_from_slice(&(draws.proposals as u64).to_le_bytes());
    for value in draws.rows.iter().flatten() {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    bytes
}

fn malformed(message: &str) -> IoError {
    unit_checkpoint::refusal(&CheckpointRefusal {
        detail: DETAIL_MALFORMED,
        message: message.to_owned(),
    })
}

fn decode_chain(payload: &[u8], draws: usize, max_proposals: usize) -> Result<ChainDraws, IoError> {
    let wrong = || malformed("a chain payload has the wrong shape");
    if payload.len() != 8 + draws * OUTPUTS * 8 {
        return Err(wrong());
    }
    let (head, body) = payload.split_at(8);
    let proposals = usize::try_from(u64::from_le_bytes(head.try_into().map_err(|_| wrong())?))
        .map_err(|_| wrong())?;
    if proposals > max_proposals {
        return Err(malformed("a chain reports more proposals than the declared limit"));
    }
    let mut values = body
        .chunks_exact(8)
        .map(|chunk| f64::from_bits(u64::from_le_bytes(chunk.try_into().expect("8 bytes"))));
    let mut rows = Vec::with_capacity(draws);
    for _ in 0..draws {
        let mut row = [0.0; OUTPUTS];
        for slot in &mut row {
            *slot = values.next().ok_or_else(wrong)?;
        }
        if row.iter().any(|value| !value.is_finite()) {
            return Err(malformed("a chain holds a non-finite draw"));
        }
        let (probabilities, contrast) = row.split_at(OUTPUTS - 1);
        if probabilities.iter().any(|value| !(0.0..=1.0).contains(value))
            || contrast[0].to_bits() != (row[OUTPUTS - 2] - row[OUTPUTS - 3]).to_bits()
        {
            return Err(malformed("a chain holds a draw outside the posterior's range"));
        }
        rows.push(row);
    }
    Ok(ChainDraws { rows, proposals })
}

impl CompiledNestedMarkovPosterior {
    /// The checkpoint guarantees of the compiled sampler.
    #[must_use]
    pub const fn checkpoint_eligibility(&self) -> CheckpointEligibility {
        CHAIN_ELIGIBILITY
    }

    /// Run at most `work` chains not yet held (every chain not yet held when `work` is `None`),
    /// resuming the retained `deliveries`, and either return the state of the chains completed
    /// or, when every chain is held, reduce them in chain order and publish the posterior
    /// candidate [`Self::fit`] publishes.
    /// `implementation` identifies the executable that produced the state. Deliveries of one
    /// chain contribute once.
    ///
    /// # Errors
    ///
    /// The support refusal, no work, an invalid sampler request, state that is not the retained
    /// state of this program, input and implementation, two payloads of one chain, cancellation
    /// before publication, and the refusals of [`Self::fit`].
    pub fn advance(
        &self,
        work: Option<u64>,
        implementation: &[u8; 32],
        deliveries: &[RetainedUnits<'_>],
        ctx: &ExecutionContext,
    ) -> Result<PosteriorStep, IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        let step = self.advance_units(work, implementation, deliveries, ctx);
        if matches!(step, Ok(PosteriorStep::Pending(_))) {
            publication.finish_without_product(step)
        } else {
            publication.finish(step)
        }
    }

    /// As [`Self::advance`], but when every chain is held publish the posterior and the measured
    /// scalars [`Self::measure`] publishes.
    ///
    /// # Errors
    ///
    /// As [`Self::advance`], and the refusals of [`Self::measure`]'s authorization.
    pub fn advance_measured(
        &self,
        work: Option<u64>,
        implementation: &[u8; 32],
        deliveries: &[RetainedUnits<'_>],
        ctx: &ExecutionContext,
    ) -> Result<MeasuredPosteriorStep, IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        let step =
            self.advance_units(work, implementation, deliveries, ctx).and_then(|step| match step {
                PosteriorStep::Pending(pending) => Ok(MeasuredPosteriorStep::Pending(pending)),
                PosteriorStep::Complete(artifact) => {
                    let measured = artifact.authorize_measured()?;
                    Ok(MeasuredPosteriorStep::Complete(artifact, measured))
                }
            });
        if matches!(step, Ok(MeasuredPosteriorStep::Pending(_))) {
            publication.finish_without_product(step)
        } else {
            publication.finish(step)
        }
    }

    fn advance_units(
        &self,
        work: Option<u64>,
        implementation: &[u8; 32],
        deliveries: &[RetainedUnits<'_>],
        ctx: &ExecutionContext,
    ) -> Result<PosteriorStep, IoError> {
        let eligibility = CHAIN_ELIGIBILITY;
        unit_checkpoint::admit(&eligibility, work)?;
        unit_checkpoint::check_cancelled(ctx)?;
        let input = self.program.input();
        let sampler = &input.sampler;
        let (point, counts) = NestedPosteriorArtifact::pilot(&input.input, &input.options, ctx)?;
        nested_markov_bayesian::check_request(&counts, &input.prior, sampler)
            .map_err(|refused| sampler_refusal(&refused))?;
        let _admitted = nested_markov_bayesian::admission(sampler, ctx)
            .map_err(|refused| sampler_refusal(&refused))?;
        let total = u64::try_from(sampler.chains).unwrap_or(u64::MAX);
        let input_identity =
            CanonicalWriter::new("antecedent.nested_markov_posterior.checkpoint_input")
                .text(&point.premises_digest)
                .text(&point.data_digest)
                .words(&counts)
                .finish();
        let program = self.plan_view().identity();
        let binding = CheckpointBinding::new(
            eligibility.operation,
            program.as_bytes(),
            &input_identity,
            implementation,
            nested_markov_bayesian::RNG,
            total,
        );
        let payload_bytes = 8 + sampler.draws * OUTPUTS * 8;
        let mut state = unit_checkpoint::restore(binding, deliveries, payload_bytes)?;
        eligibility.report_units(ctx, state.completed(), total);
        for unit in unit_checkpoint::runnable(&state, work) {
            unit_checkpoint::check_cancelled(ctx)?;
            let chain = usize::try_from(unit).unwrap_or(usize::MAX);
            let draws = nested_markov_bayesian::fit_chain(
                &counts,
                &input.prior,
                sampler,
                chain,
                sampler.max_proposals,
                ctx,
            )
            .map_err(|refused| {
                if ctx.cancellation.is_cancelled() {
                    unit_checkpoint::cancelled()
                } else {
                    sampler_refusal(&refused)
                }
            })?;
            state
                .record(unit, encode_chain(&draws))
                .map_err(|refused| unit_checkpoint::refusal(&refused))?;
            eligibility.report_units(ctx, state.completed(), total);
        }
        unit_checkpoint::check_cancelled(ctx)?;
        let Some(payloads) = state.ordered_payloads() else {
            return Ok(PosteriorStep::Pending(PendingUnits::of(&state)));
        };
        let chains = payloads
            .into_iter()
            .map(|payload| decode_chain(payload, sampler.draws, sampler.max_proposals))
            .collect::<Result<Vec<_>, _>>()?;
        let posterior = nested_markov_bayesian::assemble(chains, sampler, ctx)
            .map_err(|refused| sampler_refusal(&refused))?;
        unit_checkpoint::check_cancelled(ctx)?;
        eligibility.report_reduced(ctx);
        Ok(PosteriorStep::Complete(NestedPosteriorArtifact::from_posterior(
            point,
            input.prior.clone(),
            sampler.clone(),
            posterior,
        )?))
    }
}

#[cfg(test)]
mod site_tests {
    use antecedent_core::SemanticDigest;
    use antecedent_estimate::nested_markov_binary::RegimeCounts;

    use super::*;
    use crate::identity_laws::{all_distinct, ordered_laws, set_laws};

    fn input(graph: AdmgDeclaration, cells: Vec<f64>) -> NestedMarkovInput {
        NestedMarkovInput {
            graph,
            regimes: vec![RegimeCounts {
                regime: Regime::Observational,
                levels: vec![2, 2, 2, 2],
                cells,
            }],
        }
    }

    fn cells() -> Vec<f64> {
        (1..=16).map(f64::from).collect()
    }

    fn fisher(graph: AdmgDeclaration, cells: Vec<f64>, level: f64) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        Study::compile_nested_markov_fisher(input(graph, cells), FitOptions::default(), level, &ctx)
            .unwrap()
            .lowered()
            .identity()
    }

    fn posterior(graph: AdmgDeclaration, prior: Prior) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        Study::compile_nested_markov_posterior(
            input(graph, cells()),
            FitOptions::default(),
            prior,
            Options::default(),
            &ctx,
        )
        .unwrap()
        .lowered()
        .identity()
    }

    fn with_edges(directed: &[(usize, usize)], bidirected: &[(usize, usize)]) -> AdmgDeclaration {
        AdmgDeclaration {
            directed: directed.to_vec(),
            bidirected: bidirected.to_vec(),
            ..AdmgDeclaration::selected()
        }
    }

    /// `compile_nested_markov_fisher`: the graph's edges are sets (the kernel reads the sorted,
    /// deduplicated, unordered-bidirected form), the variables and the cells are ordered
    /// (coordinate order, `x1` most significant), the level by its bits.
    #[test]
    fn site_nested_markov_fisher_edges_are_sets() {
        let bidirected = [(1, 3)];
        set_laws(&[(0, 1), (1, 2), (2, 3)], |directed| {
            Some(fisher(with_edges(directed, &bidirected), cells(), 0.95))
        });
        let directed = [(0, 1), (1, 2), (2, 3)];
        set_laws(&[(1, 3), (0, 2)], |bidirected| {
            Some(fisher(with_edges(&directed, bidirected), cells(), 0.95))
        });
        assert_eq!(
            fisher(with_edges(&directed, &[(3, 1)]), cells(), 0.95),
            fisher(with_edges(&directed, &[(1, 3)]), cells(), 0.95),
            "a bidirected edge is an unordered pair"
        );
        ordered_laws(&["X1", "X2", "X3", "X4"], |names| {
            let graph = AdmgDeclaration {
                variables: names.iter().map(|name| (*name).to_owned()).collect(),
                ..AdmgDeclaration::selected()
            };
            Some(fisher(graph, cells(), 0.95))
        });
        let mut swapped = cells();
        swapped.swap(0, 15);
        assert_ne!(
            fisher(AdmgDeclaration::selected(), swapped, 0.95),
            fisher(AdmgDeclaration::selected(), cells(), 0.95),
            "the cells are ordered"
        );
        assert_ne!(
            fisher(AdmgDeclaration::selected(), cells(), 0.9),
            fisher(AdmgDeclaration::selected(), cells(), 0.95),
            "the level is read"
        );
    }

    /// `compile_nested_markov_posterior`: the same canonical graph, and the prior is read.
    #[test]
    fn site_nested_markov_posterior_edges_are_sets() {
        set_laws(&[(0, 1), (1, 2), (2, 3)], |directed| {
            Some(posterior(with_edges(directed, &[(1, 3)]), Prior::default()))
        });
        let mut other = Prior::default();
        other.alpha[0] = 2.0;
        all_distinct(&[
            posterior(AdmgDeclaration::selected(), Prior::default()),
            posterior(AdmgDeclaration::selected(), other),
        ]);
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use antecedent_estimate::nested_markov_binary::RegimeCounts;

    use super::*;

    const IMPLEMENTATION: [u8; 32] = [9; 32];

    fn compiled(ctx: &ExecutionContext) -> CompiledNestedMarkovPosterior {
        let input = NestedMarkovInput {
            graph: AdmgDeclaration::selected(),
            regimes: vec![RegimeCounts {
                regime: Regime::Observational,
                levels: vec![2; 4],
                cells: vec![1.0; 16],
            }],
        };
        let sampler = Options { seed: 817, ..Options::default() };
        Study::compile_nested_markov_posterior(
            input,
            FitOptions::default(),
            Prior::default(),
            sampler,
            ctx,
        )
        .unwrap()
    }

    fn pending(step: PosteriorStep) -> PendingUnits {
        match step {
            PosteriorStep::Pending(pending) => pending,
            PosteriorStep::Complete(_) => panic!("expected an unfinished checkpoint"),
        }
    }

    fn detail(error: &IoError) -> &str {
        match error {
            IoError::Refused { message, .. } => message,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn chains_interrupted_and_resumed_equal_the_uninterrupted_posterior() {
        let ctx = ExecutionContext::for_tests(0);
        let compiled = compiled(&ctx);
        let direct = compiled.fit(&ctx).unwrap();
        let first = pending(compiled.advance(Some(1), &IMPLEMENTATION, &[], &ctx).unwrap());
        assert_eq!((first.completed, first.total), (1, 4));
        let held = [(first.bytes.as_slice(), first.identity.as_str())];
        let second = pending(compiled.advance(Some(2), &IMPLEMENTATION, &held, &ctx).unwrap());
        assert_eq!(second.completed, 3);
        // Chain 0 is delivered again beside the later state: it contributes once.
        let held = [
            (second.bytes.as_slice(), second.identity.as_str()),
            (first.bytes.as_slice(), first.identity.as_str()),
        ];
        let PosteriorStep::Complete(resumed) =
            compiled.advance(Some(4), &IMPLEMENTATION, &held, &ctx).unwrap()
        else {
            panic!("every chain is held");
        };
        assert_eq!(resumed.export().unwrap(), direct.export().unwrap());
        assert_eq!(resumed.posterior, direct.posterior);
    }

    /// The reference runs each chain straight through the sampler and reduces the chains in
    /// chain order, with no checkpoint, program or step between the chains and the reduction.
    #[test]
    fn resumed_posterior_equals_the_chains_fitted_directly() {
        let ctx = ExecutionContext::for_tests(0);
        let compiled = compiled(&ctx);
        let sampler = Options { seed: 817, ..Options::default() };
        let counts = [1_u64; 16];
        let chains = (0..sampler.chains)
            .map(|chain| {
                nested_markov_bayesian::fit_chain(
                    &counts,
                    &Prior::default(),
                    &sampler,
                    chain,
                    sampler.max_proposals,
                    &ctx,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let reference = nested_markov_bayesian::assemble(chains, &sampler, &ctx).unwrap();
        let first = pending(compiled.advance(Some(3), &IMPLEMENTATION, &[], &ctx).unwrap());
        let held = [(first.bytes.as_slice(), first.identity.as_str())];
        let PosteriorStep::Complete(resumed) =
            compiled.advance(None, &IMPLEMENTATION, &held, &ctx).unwrap()
        else {
            panic!("every chain is held");
        };
        assert_eq!(resumed.posterior, reference);
        let PosteriorStep::Complete(whole) =
            compiled.advance(None, &IMPLEMENTATION, &[], &ctx).unwrap()
        else {
            panic!("no limit runs every chain");
        };
        assert_eq!(whole.posterior, reference);
    }

    #[test]
    fn resumed_measured_scalars_equal_the_uninterrupted_measured_scalars() {
        let ctx = ExecutionContext::for_tests(0);
        let compiled = compiled(&ctx);
        let (_, direct) = compiled.measure(&ctx).unwrap();
        let first = pending_measured(
            compiled.advance_measured(Some(2), &IMPLEMENTATION, &[], &ctx).unwrap(),
        );
        assert_eq!((first.completed, first.total), (2, 4));
        let held = [(first.bytes.as_slice(), first.identity.as_str())];
        let MeasuredPosteriorStep::Complete(_, resumed) =
            compiled.advance_measured(Some(4), &IMPLEMENTATION, &held, &ctx).unwrap()
        else {
            panic!("every chain is held");
        };
        assert_eq!(format!("{resumed:?}"), format!("{direct:?}"));
    }

    fn pending_measured(step: MeasuredPosteriorStep) -> PendingUnits {
        match step {
            MeasuredPosteriorStep::Pending(pending) => pending,
            MeasuredPosteriorStep::Complete(..) => panic!("chains remain"),
        }
    }

    #[test]
    fn tampered_state_and_cancellation_before_publication_are_refused() {
        let ctx = ExecutionContext::for_tests(0);
        let compiled = compiled(&ctx);
        let first = pending(compiled.advance(Some(1), &IMPLEMENTATION, &[], &ctx).unwrap());
        let mut edited = first.bytes.clone();
        *edited.last_mut().unwrap() ^= 1;
        let held = [(edited.as_slice(), first.identity.as_str())];
        let error = compiled.advance(Some(1), &IMPLEMENTATION, &held, &ctx).unwrap_err();
        assert!(
            detail(&error)
                .starts_with(antecedent_core::reason_details::unit_checkpoint::BINDING_MISMATCH),
            "{error:?}"
        );
        let held = [(first.bytes.as_slice(), first.identity.as_str())];
        let error = compiled.advance(Some(1), &[1; 32], &held, &ctx).unwrap_err();
        assert!(
            detail(&error)
                .starts_with(antecedent_core::reason_details::unit_checkpoint::BINDING_MISMATCH),
            "{error:?}"
        );
        let cancelled = ExecutionContext::for_tests(0);
        cancelled.cancellation.cancel();
        let error = compiled.advance(Some(3), &IMPLEMENTATION, &held, &cancelled).unwrap_err();
        assert!(
            detail(&error).starts_with(antecedent_core::reason_details::unit_checkpoint::CANCELLED),
            "{error:?}"
        );
    }

    /// A checkpoint of every unit under the genuine binding of `header` (the first 40 bytes of a
    /// state this program produced) holding the forged `payloads`, resealed under its own
    /// identity, so the seal verifies and only the payload decoder can refuse it.
    fn resealed(header: &[u8], payloads: &[Vec<u8>]) -> (Vec<u8>, String) {
        let mut bytes = header[..40].to_vec();
        bytes.extend_from_slice(&(payloads.len() as u64).to_le_bytes());
        for (unit, payload) in payloads.iter().enumerate() {
            bytes.extend_from_slice(&(unit as u64).to_le_bytes());
            bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            bytes.extend_from_slice(payload);
        }
        let identity = antecedent_core::CanonicalWriter::digest_bytes_hex(
            antecedent_core::execution::UNIT_CHECKPOINT_TAG,
            &bytes,
        );
        (bytes, identity)
    }

    #[test]
    fn adversarial_resealed_forged_chain_payloads_are_refused_typed() {
        let ctx = ExecutionContext::for_tests(0);
        let compiled = compiled(&ctx);
        let first = pending(compiled.advance(Some(1), &IMPLEMENTATION, &[], &ctx).unwrap());
        let draws = Options::default().draws;
        let mut base = 0_u64.to_le_bytes().to_vec();
        for _ in 0..draws {
            for column in 0..OUTPUTS {
                let value = if column == OUTPUTS - 1 { 0.0_f64 } else { 0.5_f64 };
                base.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        let with = |at: usize, bytes: [u8; 8]| {
            let mut forged = base.clone();
            forged[at..at + 8].copy_from_slice(&bytes);
            forged
        };
        let max_proposals = u64::try_from(Options::default().max_proposals).unwrap();
        let forged = [
            with(0, u64::MAX.to_le_bytes()),
            with(0, (max_proposals + 1).to_le_bytes()),
            with(8, f64::NAN.to_bits().to_le_bytes()),
            with(8, 2.0_f64.to_bits().to_le_bytes()),
            with(8 + (OUTPUTS - 1) * 8, 0.25_f64.to_bits().to_le_bytes()),
            base[..base.len() - 8].to_vec(),
        ];
        for payload in forged {
            let (bytes, identity) = resealed(&first.bytes, &vec![payload; 4]);
            let held = [(bytes.as_slice(), identity.as_str())];
            let error = compiled.advance(Some(1), &IMPLEMENTATION, &held, &ctx).unwrap_err();
            assert!(
                detail(&error)
                    .starts_with(antecedent_core::reason_details::unit_checkpoint::MALFORMED),
                "{error:?}"
            );
            let error =
                compiled.advance_measured(Some(1), &IMPLEMENTATION, &held, &ctx).unwrap_err();
            assert!(
                detail(&error)
                    .starts_with(antecedent_core::reason_details::unit_checkpoint::MALFORMED),
                "{error:?}"
            );
        }
    }
}
