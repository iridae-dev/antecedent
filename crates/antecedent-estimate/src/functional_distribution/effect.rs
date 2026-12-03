use super::{
    Arc, Assignment, AssumptionSet, CausalExprArena, CausalSchema, CompiledEvaluator,
    DistributionProvider, DomainRef, EmpiricalDistributionFactorSnapshot,
    EmpiricalProviderProvenance, EmpiricalTableProvider, EncodedColumns, EstimandMethod,
    EstimationError, EvalContext, EvalError, ExecutionContext, FactorKey, FactorRequirement,
    FactorSignature, FunctionalDistributionWorkspace, FunctionalProgram, HashSet,
    IdentifiedEstimand, OverlapPolicy, ProgramEvaluator, RowResampling, StreamDomain, TableView,
    TabularData, VariableId, average_over_free_variables, bayesian_bootstrap_row_weights,
    build_empirical_provider, collect_factor_signatures, collect_observational_factors,
    dense_provider_from_columns, eval_err, functional_free_variables, functional_posterior,
    functional_program, provider_from_columns, require_method, resample_rows,
};

/// Prepared scalar functional (ATE / path-specific NE contrast).
#[derive(Clone, Debug)]
pub struct PreparedFunctionalEffect {
    semantic_schema: CausalSchema,
    vars_needed: HashSet<VariableId>,
    /// Identified estimand.
    pub estimand: IdentifiedEstimand,
    /// Arena owning the functional. Shared (never mutated after `prepare`);
    /// see [`PreparedFunctionalDistribution::arena`](super::PreparedFunctionalDistribution::arena).
    pub arena: Arc<CausalExprArena>,
    /// Compiled evaluator.
    pub compiled: CompiledEvaluator,
    /// Checked owner used by execution; the legacy public arena/evaluator fields
    /// above are retained for low-level API compatibility only.
    program: FunctionalProgram,
    program_evaluator: ProgramEvaluator,
    /// Empirical CPT provider.
    pub provider: EmpiricalTableProvider,
    /// Assumptions from identification.
    pub assumptions: AssumptionSet,
    /// Free variables of the scalar functional (see the module docs).
    pub free_variables: Arc<[VariableId]>,
    pub(super) bootstrap_columns: EncodedColumns,
    pub(super) bootstrap_factors: Vec<FactorKey>,
    pub(super) bootstrap_signatures: Vec<FactorSignature>,
    /// Input row count for the currently bound empirical law.
    source_rows: usize,
}

impl PreparedFunctionalEffect {
    /// Rebind empirical factors without reconstructing the checked causal program.
    /// # Errors
    /// Changed semantic schema or unavailable complete-case factors.
    pub fn rebind_checked(&self, data: &TabularData) -> Result<Self, EstimationError> {
        if data.schema() != &self.semantic_schema {
            return Err(EstimationError::data_msg(
                "functional effect refresh changed semantic schema",
            ));
        }
        let (provider, columns) = build_empirical_provider(
            data,
            &self.vars_needed,
            &self.bootstrap_factors,
            &self.bootstrap_signatures,
        )?;
        Ok(Self {
            semantic_schema: self.semantic_schema.clone(),
            vars_needed: self.vars_needed.clone(),
            estimand: self.estimand.clone(),
            arena: Arc::clone(&self.arena),
            compiled: self.compiled.clone(),
            program: self.program.clone(),
            program_evaluator: self.program_evaluator.clone(),
            provider,
            assumptions: self.assumptions.clone(),
            free_variables: Arc::clone(&self.free_variables),
            bootstrap_columns: columns,
            bootstrap_factors: self.bootstrap_factors.clone(),
            bootstrap_signatures: self.bootstrap_signatures.clone(),
            source_rows: data.row_count(),
        })
    }
    /// Checked expression owner used for every numerical evaluation.
    #[must_use]
    pub fn program(&self) -> &FunctionalProgram {
        &self.program
    }

    /// Variables whose empirical laws the functional reads (the factors' variables and
    /// conditioning variables and the extra variables the caller declared), ascending.
    #[must_use]
    pub fn variables_read(&self) -> Vec<VariableId> {
        let mut variables: Vec<VariableId> = self.vars_needed.iter().copied().collect();
        variables.sort_unstable();
        variables
    }

    /// The other variables of every factor of the functional that has `variable` in its head,
    /// ascending: the factors' conditioning variables and the rest of a joint head (a law of
    /// `variable` together with them is read through them). `None` when no factor of the
    /// functional has `variable` in its head.
    #[must_use]
    pub fn conditioning_of(&self, variable: VariableId) -> Option<Vec<VariableId>> {
        let mut found = false;
        let mut read: Vec<VariableId> = Vec::new();
        for (head, condition) in &self.bootstrap_factors {
            if head.contains(&variable) {
                found = true;
                read.extend(
                    condition.iter().chain(head.iter()).copied().filter(|&v| v != variable),
                );
            }
        }
        read.sort_unstable();
        read.dedup();
        found.then_some(read)
    }

    /// Export every empirical law needed to independently evaluate this
    /// checked scalar functional, including its free-variable weighting law.
    pub fn factor_snapshot(&self) -> Result<EmpiricalDistributionFactorSnapshot, EstimationError> {
        let mut requirements = self.program.factor_requirements().to_vec();
        if !self.free_variables.is_empty() {
            requirements.push(FactorRequirement {
                variables: Arc::clone(&self.free_variables),
                conditioned_on: Arc::from([]),
                intervention: Arc::from([]),
                domain: DomainRef::Observational,
                population: Arc::from(""),
                regime: None,
            });
        }
        let provider = self.provider.snapshot_factors(&requirements)?;
        Ok(EmpiricalDistributionFactorSnapshot {
            requirements: Arc::from(requirements),
            provider,
            provenance: EmpiricalProviderProvenance {
                provider: "empirical_table",
                source_rows: self.source_rows,
                complete_case_rows: self.bootstrap_columns.n(),
                missing_row_policy: "joint_complete_case",
            },
        })
    }

    /// Value of the scalar functional on `provider`'s row law, with the functional's free
    /// variables resolved as the module docs describe.
    ///
    /// # Errors
    ///
    /// Evaluation failure; a cell error when no value of the free variables is supported.
    pub fn evaluate(&self, provider: &EmpiricalTableProvider) -> Result<f64, EvalError> {
        self.evaluate_on(provider)
    }

    /// [`Self::evaluate`] on any provider of the row law.
    pub(super) fn evaluate_on(
        &self,
        provider: &dyn DistributionProvider,
    ) -> Result<f64, EvalError> {
        FunctionalEvaluator::evaluate_program(
            &self.program_evaluator,
            &self.free_variables,
            provider,
        )
    }

    /// What evaluating this functional on a law reads of it: its compiled program and its free
    /// variables, without the rows, the empirical provider or the factor tables.
    pub(super) fn evaluator(&self) -> FunctionalEvaluator {
        FunctionalEvaluator {
            program_evaluator: self.program_evaluator.clone(),
            free_variables: Arc::clone(&self.free_variables),
        }
    }
}

/// A functional's evaluation on any provider of a row law, apart from the functional's rows.
#[derive(Clone, Debug)]
pub(super) struct FunctionalEvaluator {
    program_evaluator: ProgramEvaluator,
    free_variables: Arc<[VariableId]>,
}

impl FunctionalEvaluator {
    fn evaluate_program(
        program_evaluator: &ProgramEvaluator,
        free_variables: &[VariableId],
        provider: &dyn DistributionProvider,
    ) -> Result<f64, EvalError> {
        let ctx = EvalContext::default();
        average_over_free_variables(provider, free_variables, &Assignment::new(), |env| {
            program_evaluator.evaluate_with(provider, &ctx, env).map(|v| vec![v])
        })
        .map(|values| {
            antecedent_expr::execution_counts::note_static_work(
                antecedent_expr::execution_counts::StaticWork::Integration,
            );
            values[0]
        })
    }

    /// The functional on `provider`.
    pub(super) fn evaluate_on(
        &self,
        provider: &dyn DistributionProvider,
    ) -> Result<f64, EvalError> {
        Self::evaluate_program(&self.program_evaluator, &self.free_variables, provider)
    }
}

/// Add the marginal law of the free variables to the factors built from the data, so its
/// empirical (or reweighted) masses are available as averaging weights.
pub(super) fn push_free_variable_law(factors: &mut Vec<FactorKey>, free: &[VariableId]) {
    if free.is_empty() {
        return;
    }
    let law: (Arc<[VariableId]>, Arc<[VariableId]>) = (Arc::from(free), Arc::from([]));
    if !factors.contains(&law) {
        factors.push(law);
    }
}

/// Discrete plug-in estimator for identified scalar functionals (contrasts).
#[derive(Clone, Debug)]
pub struct FunctionalEffect {
    /// Overlap policy.
    pub overlap: OverlapPolicy,
    /// Bootstrap replicates for the scalar SE (0 = skip).
    pub bootstrap_replicates: u32,
    /// How rows are resampled or reweighted.
    pub row_resampling: RowResampling,
    /// The sampling design the caller declared; a draw the design does not allow is refused.
    pub sampling_design: crate::util::SamplingDeclaration,
}

impl Default for FunctionalEffect {
    fn default() -> Self {
        Self::new()
    }
}

impl FunctionalEffect {
    /// Create with explicit overlap override.
    #[must_use]
    pub fn new() -> Self {
        Self {
            overlap: OverlapPolicy::ExplicitOverride,
            bootstrap_replicates: 0,
            row_resampling: RowResampling::Rows,
            sampling_design: crate::util::SamplingDeclaration::Undeclared,
        }
    }

    /// Set the overlap policy recorded on the estimate artifact.
    #[must_use]
    pub const fn with_overlap(mut self, overlap: OverlapPolicy) -> Self {
        self.overlap = overlap;
        self
    }

    crate::inference::with_bootstrap_replicates!();

    /// Resample (or reweight) rows as `resampling` under the declared `design`.
    #[must_use]
    pub const fn with_row_resampling(
        mut self,
        resampling: RowResampling,
        design: crate::util::SamplingDeclaration,
    ) -> Self {
        self.row_resampling = resampling;
        self.sampling_design = design;
        self
    }

    fn resample(
        &self,
        ctx: &ExecutionContext,
        stream_base: u64,
        n: usize,
        estimate: impl Fn(&[usize]) -> Result<Option<f64>, EstimationError> + Sync,
    ) -> Result<crate::util::BootstrapSeResult, EstimationError> {
        resample_rows(
            (self.bootstrap_replicates, self.row_resampling, self.sampling_design),
            ctx,
            stream_base,
            n,
            estimate,
        )
    }

    /// Prepare CPT plug-in for a path-specific / general-ID contrast functional.
    ///
    /// # Errors
    ///
    /// Incompatible estimand, continuous columns, or compile failure.
    pub fn prepare(
        &self,
        data: &TabularData,
        estimand: &IdentifiedEstimand,
        arena: &CausalExprArena,
        assumptions: AssumptionSet,
        extra_vars: &[VariableId],
    ) -> Result<PreparedFunctionalEffect, EstimationError> {
        require_method(
            estimand,
            &[EstimandMethod::PathSpecificNatural, EstimandMethod::GeneralId],
            "functional.effect requires path_specific.natural or general.id",
        )?;
        let mut factor_specs = collect_observational_factors(arena, estimand.functional);
        let signatures = collect_factor_signatures(arena, estimand.functional);
        // A scalar functional binds nothing from outside: every free variable is a
        // parameter of the identity.
        let free_variables = functional_free_variables(arena, estimand.functional, &[]);
        push_free_variable_law(&mut factor_specs, &free_variables);
        let mut vars_needed = HashSet::new();
        for (vars, cond) in &factor_specs {
            vars_needed.extend(vars.iter().copied());
            vars_needed.extend(cond.iter().copied());
        }
        vars_needed.extend(extra_vars.iter().copied());
        let (provider, columns) =
            build_empirical_provider(data, &vars_needed, &factor_specs, &signatures)?;
        let program = functional_program(data, arena, estimand.functional)?;
        let program_evaluator = program.compile().map_err(eval_err)?;
        let compiled = program.arena().compile(estimand.functional).map_err(eval_err)?;
        Ok(PreparedFunctionalEffect {
            semantic_schema: data.schema().clone(),
            vars_needed,
            estimand: estimand.clone(),
            arena: Arc::new(arena.clone()),
            compiled,
            program,
            program_evaluator,
            provider,
            assumptions,
            free_variables: Arc::from(free_variables),
            bootstrap_columns: columns,
            bootstrap_factors: factor_specs,
            bootstrap_signatures: signatures,
            source_rows: data.row_count(),
        })
    }

    /// Evaluate the scalar functional.
    ///
    /// # Errors
    ///
    /// Evaluation / missing CPT entries.
    pub fn estimate(
        &self,
        prepared: &PreparedFunctionalEffect,
        _workspace: &mut FunctionalDistributionWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<crate::adjustment::EffectEstimate, EstimationError> {
        let ate = prepared.evaluate(&prepared.provider).map_err(eval_err)?;
        // A point-only refit reads the plug-in value alone, which never reads the resample.
        let replicates = if ctx.point_only() { 0 } else { self.bootstrap_replicates };
        let boot =
            if replicates == 0 { None } else { self.bootstrap_levels(&[prepared], ctx)?.pop() };
        Ok(self.finish_estimate(prepared, ate, boot))
    }

    /// [`Self::estimate`] of several functionals of one table whose bootstrap standard errors
    /// all read one shared pass of [`Self::shared_replicate_draws`], so the pieces are not each
    /// bootstrapped and then bootstrapped again together.
    ///
    /// Each piece's standard error is the sample standard deviation (`n - 1`) of its column of
    /// the shared replicates, the estimator its own bootstrap applies, with every requested
    /// replicate counted as evaluated. `None` when the shared pass cannot reproduce what a
    /// piece's own bootstrap reports: fewer than two pieces, no replicates requested, a
    /// point-only or adaptive context, a cancelled pass, or a replicate where some piece had no
    /// finite value (a piece's own bootstrap would drop only its own failures). The caller then
    /// fits each piece on its own.
    ///
    /// Internal to compiled execution; not a supported entry point.
    ///
    /// # Errors
    ///
    /// Evaluation / missing CPT entries of any point estimate, or a resampling the design
    /// refuses.
    #[doc(hidden)]
    pub fn estimate_shared_pieces(
        &self,
        prepared: &[&PreparedFunctionalEffect],
        ctx: &ExecutionContext,
    ) -> Result<Option<SharedPieceFits>, EstimationError> {
        if prepared.len() < 2
            || self.bootstrap_replicates == 0
            || ctx.point_only()
            || ctx.adaptive_bootstrap.enabled
        {
            return Ok(None);
        }
        let points = prepared
            .iter()
            .map(|p| p.evaluate(&p.provider).map_err(eval_err))
            .collect::<Result<Vec<_>, _>>()?;
        let draws = self.shared_replicate_draws(prepared, ctx)?;
        if ctx.cancellation.is_cancelled()
            || draws.len() != self.bootstrap_replicates as usize
            || draws.iter().flatten().any(|v| !v.is_finite())
        {
            return Ok(None);
        }
        let estimates = prepared
            .iter()
            .zip(points)
            .enumerate()
            .map(|(column, (p, ate))| {
                let values: Vec<f64> = draws.iter().map(|row| row[column]).collect();
                let boot = crate::util::finalize_bootstrap_se_ex(
                    &values,
                    self.bootstrap_replicates,
                    false,
                    false,
                );
                self.finish_estimate(p, ate, Some(boot))
            })
            .collect();
        Ok(Some(SharedPieceFits { estimates, draws }))
    }

    /// The bootstrap of each prepared functional of one table, level by level.
    ///
    /// Independent rows (no block resampling, no adaptive stopping) are drawn as the cell
    /// counts of the table, once per replicate for every level, when the levels read the same
    /// table: the same replicate tables the levels' separate bootstraps would draw, built once.
    /// Anything else resamples rows level by level.
    fn bootstrap_levels(
        &self,
        prepared: &[&PreparedFunctionalEffect],
        ctx: &ExecutionContext,
    ) -> Result<Vec<crate::util::BootstrapSeResult>, EstimationError> {
        let n = prepared.first().map_or(0, |p| p.bootstrap_columns.n());
        let independent = self.row_resampling.block_length(n).is_none();
        if independent {
            crate::util::require_row_draw(self.sampling_design)?;
            if !ctx.adaptive_bootstrap.enabled
                && let Some(law) = super::FunctionalCellLaw::new(prepared, None)
            {
                let draw = |rng: &mut antecedent_core::CausalRng, out: &mut Vec<u64>| {
                    law.draw_bootstrap(rng, out);
                };
                let evaluate = |counts: &[u64]| law.evaluate_counts(counts);
                return crate::util::bootstrap_cell_counts(
                    ctx,
                    self.bootstrap_replicates,
                    0xF02D_u64,
                    (law.cells(), law.levels()),
                    &draw,
                    &evaluate,
                );
            }
        }
        prepared
            .iter()
            .map(|p| {
                self.resample(ctx, 0xF02D_u64, p.bootstrap_columns.n(), |idx| {
                    drawn_rows_value(p, idx, independent)
                })
            })
            .collect()
    }

    /// [`Self::estimate`] for several functionals of one table (the levels of a curve),
    /// sharing each replicate's resampled table across them.
    ///
    /// # Errors
    ///
    /// Evaluation / missing CPT entries of any functional's point estimate, or a bootstrap
    /// the design refuses.
    pub fn estimate_levels(
        &self,
        prepared: &[&PreparedFunctionalEffect],
        ctx: &ExecutionContext,
    ) -> Result<Vec<crate::adjustment::EffectEstimate>, EstimationError> {
        let points = prepared
            .iter()
            .map(|p| p.evaluate(&p.provider).map_err(eval_err))
            .collect::<Result<Vec<_>, _>>()?;
        let boots: Vec<Option<crate::util::BootstrapSeResult>> = if self.bootstrap_replicates == 0 {
            vec![None; prepared.len()]
        } else {
            self.bootstrap_levels(prepared, ctx)?.into_iter().map(Some).collect()
        };
        Ok(prepared
            .iter()
            .zip(points)
            .zip(boots)
            .map(|((p, ate), boot)| self.finish_estimate(p, ate, boot))
            .collect())
    }

    fn finish_estimate(
        &self,
        prepared: &PreparedFunctionalEffect,
        ate: f64,
        boot: Option<crate::util::BootstrapSeResult>,
    ) -> crate::adjustment::EffectEstimate {
        let boot_present = boot.is_some();
        let estimate = crate::adjustment::EffectEstimate::new(
            ate,
            // Multinomial delta-method analytic SE is out of scope for the discrete plug-in.
            f64::NAN,
            prepared.assumptions.clone(),
            self.overlap,
        )
        .with_bootstrap(boot);
        // Blocks of one series' consecutive rows: the SE is a row-block bootstrap SE.
        match self.row_resampling {
            RowResampling::SeriesBlocks | RowResampling::WindowBlocks { .. } if boot_present => {
                estimate.with_block_family(crate::temporal_block::CircularBlockFamily::RowBlock)
            }
            _ => estimate,
        }
    }

    /// Replicate values of several prepared functionals on the same resampled rows.
    ///
    /// Row `b` of the result holds, in input order, each functional's refit on replicate
    /// `b`, so the columns are the shared replicates a class-level identified-set interval
    /// reads. A replicate where any functional fails to evaluate is dropped for all of them.
    /// Empty when no replicates are requested or the context is point-only.
    ///
    /// # Errors
    ///
    /// Prepared functionals over different row counts, or a resampling the design refuses.
    pub fn shared_replicate_draws(
        &self,
        prepared: &[&PreparedFunctionalEffect],
        ctx: &ExecutionContext,
    ) -> Result<Vec<Vec<f64>>, EstimationError> {
        let Some(first) = prepared.first() else {
            return Ok(Vec::new());
        };
        if self.bootstrap_replicates == 0 || ctx.point_only() {
            return Ok(Vec::new());
        }
        let n = first.bootstrap_columns.n();
        if prepared.iter().any(|p| p.bootstrap_columns.n() != n) {
            return Err(EstimationError::data_msg(
                "shared replicates need functionals prepared on the same rows",
            ));
        }
        let draws = std::sync::Mutex::new(Vec::<Vec<f64>>::new());
        let store = |row: Vec<f64>| -> Result<(), EstimationError> {
            draws
                .lock()
                .map_err(|_| EstimationError::data_msg("shared replicate store poisoned"))?
                .push(row);
            Ok(())
        };
        // Independent rows with no adaptive stopping are drawn as the cell counts of the one
        // table the functionals share (the union of the columns they read), at a cost in cells;
        // a replicate where any functional has no finite value is dropped for all of them.
        let independent = self.row_resampling.block_length(n).is_none();
        if independent {
            crate::util::require_row_draw(self.sampling_design)?;
            if !ctx.adaptive_bootstrap.enabled
                && let Some(law) = super::FunctionalCellLaw::over_union(prepared, None)
            {
                let draw = |rng: &mut antecedent_core::CausalRng, out: &mut Vec<u64>| {
                    law.draw_bootstrap(rng, out);
                };
                let evaluate = |counts: &[u64]| {
                    let values = law.evaluate_counts(counts)?;
                    if let Some(row) = values.iter().copied().collect::<Option<Vec<f64>>>() {
                        store(row)?;
                    }
                    Ok(values)
                };
                crate::util::bootstrap_cell_counts(
                    ctx,
                    self.bootstrap_replicates,
                    0xF02D_u64,
                    (law.cells(), law.levels()),
                    &draw,
                    &evaluate,
                )?;
                return draws
                    .into_inner()
                    .map_err(|_| EstimationError::data_msg("shared replicate store poisoned"));
            }
        }
        self.resample(ctx, 0xF02D_u64, n, |idx| {
            let mut row = Vec::with_capacity(prepared.len());
            for p in prepared {
                match drawn_rows_value(p, idx, independent)? {
                    Some(v) => row.push(v),
                    None => return Ok(None),
                }
            }
            let head = row[0];
            store(row)?;
            Ok(Some(head))
        })?;
        draws.into_inner().map_err(|_| EstimationError::data_msg("shared replicate store poisoned"))
    }

    /// Bayesian bootstrap of the identified functional. All CPT factors are
    /// derived from a shared Rubin (1981) Dirichlet(1, ..., 1) draw over
    /// empirical rows.
    /// Unobserved joint cells retain zero mass; this is an empirical-support
    /// posterior, not a positive pseudocount prior over unobserved categories.
    ///
    /// # Errors
    ///
    /// Evaluation / missing CPT entries, or a non-finite posterior.
    pub fn estimate_bayesian(
        &self,
        prepared: &PreparedFunctionalEffect,
        n_draws: usize,
        identification: antecedent_core::IdentificationStatus,
        ctx: &ExecutionContext,
    ) -> Result<crate::CausalPosterior, EstimationError> {
        let values = self.bayesian_draws(&[prepared], n_draws, ctx)?.pop().unwrap_or_default();
        functional_posterior(values, prepared.assumptions.clone(), identification)
    }

    /// The Bayesian-bootstrap posteriors of several functionals of the same rows, drawn
    /// together: draw `k` of every posterior is evaluated on the same drawn law of the rows, so
    /// the posteriors are paired draw by draw. `identification` gives each functional's status.
    ///
    /// # Errors
    ///
    /// As [`Self::estimate_bayesian`]; functionals prepared on different complete rows, or a
    /// status count that is not the functional count.
    pub fn estimate_bayesian_paired(
        &self,
        prepared: &[&PreparedFunctionalEffect],
        n_draws: usize,
        identification: &[antecedent_core::IdentificationStatus],
        ctx: &ExecutionContext,
    ) -> Result<Vec<crate::CausalPosterior>, EstimationError> {
        if prepared.len() != identification.len() {
            return Err(EstimationError::data_msg(
                "paired posteriors need one identification status per functional",
            ));
        }
        self.assert_same_rows(prepared)?;
        let values = self.bayesian_draws(prepared, n_draws, ctx)?;
        prepared
            .iter()
            .zip(identification)
            .zip(values)
            .map(|((p, &status), values)| {
                functional_posterior(values, p.assumptions.clone(), status)
            })
            .collect()
    }

    /// `n_draws` Bayesian-bootstrap draws of every functional in `prepared` (all of the same
    /// rows), one value vector per functional.
    ///
    /// Exchangeable rows (no block length) whose functionals all read one complete discrete
    /// cell table draw the law as one `Gamma(c, 1)` mass per cell of `c` rows: the Dirichlet
    /// row weights summed by cell, at a cost in cells. Blocked rows (one weight shared by each
    /// block of a series), and functionals the cells cannot carry, draw one weight per row (per
    /// block) and build each functional's tables over the rows.
    fn bayesian_draws(
        &self,
        prepared: &[&PreparedFunctionalEffect],
        n_draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<Vec<Vec<f64>>, EstimationError> {
        let n = prepared.first().map_or(0, |p| p.bootstrap_columns.n());
        if n == 0 {
            return Err(EstimationError::data_msg(
                "functional Bayesian requires complete discrete rows",
            ));
        }
        let draws = crate::require_bayesian_n_draws(n_draws)?;
        let _admitted = crate::util::admit_array::<f64>(ctx, draws, prepared.len())?;
        let block = self.row_resampling.block_length(n);
        let law =
            if block.is_none() { super::FunctionalCellLaw::new(prepared, None) } else { None };
        let mut values = vec![Vec::with_capacity(draws); prepared.len()];
        let mut rng = ctx.rng.stream_for(StreamDomain::Estimate, 0xF02E_u64);
        let mut mass = Vec::new();
        // The cells holding rows are the same on every draw; their sample is gathered once.
        let present = law.as_ref().map(super::FunctionalCellLaw::present_base);
        for _ in 0..draws {
            if ctx.cancellation.is_cancelled() {
                return Err(EstimationError::unsupported("functional Bayesian cancelled"));
            }
            let drawn: Vec<Result<f64, EvalError>> =
                if let (Some(law), Some(present)) = (&law, &present) {
                    law.draw_bayesian(&mut rng, &mut mass);
                    law.evaluate_mass_present(present, &mass)?
                } else {
                    let weights = bayesian_bootstrap_row_weights(n, block, &mut rng);
                    let mut drawn = Vec::with_capacity(prepared.len());
                    for p in prepared {
                        let (columns, factors, signatures) =
                            (&p.bootstrap_columns, &p.bootstrap_factors, &p.bootstrap_signatures);
                        // The draw's law as dense tables: the same cells as the keyed provider,
                        // built in one pass per factor.
                        drawn.push(
                            match dense_provider_from_columns(
                                columns,
                                n,
                                factors,
                                signatures,
                                Some(&weights),
                            )? {
                                Some(provider) => p.evaluate_on(&provider),
                                None => p.evaluate(&provider_from_columns(
                                    columns,
                                    n,
                                    factors,
                                    signatures,
                                    Some(&weights),
                                )?),
                            },
                        );
                    }
                    drawn
                };
            for (column, value) in values.iter_mut().zip(drawn) {
                let value = value.map_err(eval_err)?;
                if !value.is_finite() {
                    return Err(EstimationError::stats_msg(
                        "functional Bayesian draw was non-finite",
                    ));
                }
                column.push(value);
            }
        }
        Ok(values)
    }

    /// Check that several prepared functionals read the same rows, which is what makes their
    /// Bayesian-bootstrap posteriors and bootstrap replicates paired draw by draw: every
    /// functional consumes the same seeded stream of row weights (or row indices) over the
    /// same `n`, so draw `k` of each is evaluated at the same resampled table.
    ///
    /// # Errors
    ///
    /// Prepared functionals over different complete-row counts.
    pub fn assert_same_rows(
        &self,
        prepared: &[&PreparedFunctionalEffect],
    ) -> Result<(), EstimationError> {
        let Some(first) = prepared.first() else {
            return Ok(());
        };
        let n = first.bootstrap_columns.n();
        if prepared.iter().any(|p| p.bootstrap_columns.n() != n) {
            return Err(EstimationError::data_msg(
                "paired draws need functionals prepared on the same complete rows",
            ));
        }
        Ok(())
    }
}

/// The value of `p` on the resampled rows `columns` (weighted by `weights` where given): the
/// dense tables of their law, or the keyed provider where the dense tables do not apply; `None`
/// where it has no finite value.
fn replicate_value(
    p: &PreparedFunctionalEffect,
    columns: &EncodedColumns,
    rows: usize,
    weights: Option<&[f64]>,
) -> Result<Option<f64>, EstimationError> {
    let value = match dense_provider_from_columns(
        columns,
        rows,
        &p.bootstrap_factors,
        &p.bootstrap_signatures,
        weights,
    )? {
        Some(provider) => p.evaluate_on(&provider),
        None => p.evaluate(&provider_from_columns(
            columns,
            rows,
            &p.bootstrap_factors,
            &p.bootstrap_signatures,
            weights,
        )?),
    };
    Ok(value.ok().filter(|v| v.is_finite()))
}

/// The value of `p` on the rows `idx` of its own table. Independent row draws (`weighted`)
/// are read as multiplicities on the original columns, which keep their cached keys, when
/// every level of every column survives in the draw; any other draw gathers its rows.
fn drawn_rows_value(
    p: &PreparedFunctionalEffect,
    idx: &[usize],
    weighted: bool,
) -> Result<Option<f64>, EstimationError> {
    let n = p.bootstrap_columns.n();
    if weighted && idx.iter().all(|&i| i < n) {
        let mut weights = vec![0.0_f64; n];
        for &i in idx {
            weights[i] += 1.0;
        }
        if p.bootstrap_columns.support_survives(&weights) {
            return replicate_value(p, &p.bootstrap_columns, n, Some(&weights));
        }
    }
    replicate_value(p, &p.bootstrap_columns.gather(idx), idx.len(), None)
}

/// The estimates of several pieces read from one shared bootstrap, with the replicates they read.
///
/// Internal to compiled execution; not a supported entry point.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct SharedPieceFits {
    /// One estimate per piece, in input order.
    pub estimates: Vec<crate::adjustment::EffectEstimate>,
    /// Row `b` holds each piece's value on replicate `b`, as [`FunctionalEffect::shared_replicate_draws`].
    pub draws: Vec<Vec<f64>>,
}
