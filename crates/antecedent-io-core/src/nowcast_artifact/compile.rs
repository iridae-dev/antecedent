//! Compiling a nowcast declaration into the state-space kernel's objects.
//!
//! The compiled form holds the model, the latent loading, the observation design built from the
//! window aggregates, the data with its missing values, and the target functionals. Its identity
//! is a digest of the identities those kernel objects expose, so a nowcast over other
//! parameters, other windows, other data or other targets is another plan.
//!
//! Every declared size is quoted against the execution context before anything proportional to
//! it is allocated, and cancellation is polled between the stages.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest, digest_from_hex};
use antecedent_model::aggregate::{AggregateOperator, EdgePolicy, RowKind, RowSpec, WindowSpec};
use antecedent_model::reconcile::{ErrorCovariance, ErrorSample, ReconcileError, SummingStructure};
use antecedent_model::statespace::{
    LatentLoading, ObservationDesign, Observations, PredictiveScope, StateSpaceModel,
};
use antecedent_stats::result_law::{QuantityCoordinates, Regime};

use super::declaration::{
    ErrorCovarianceDeclaration, NowcastDeclaration, NowcastScope, NowcastTarget, ObservedSeries,
    ReconciliationDeclaration, StateSpaceDeclaration, WindowKind,
};
use super::refusal::{
    NowcastRefusal, cancelled, details, duplicate, from_model, from_reconcile, misaligned,
    parameter, past_clock, reconciled, resource, unknown_series,
};

const TAG_PLAN: &str = "antecedent.nowcast.plan.v1";
const TAG_SCOPE: &str = "antecedent.nowcast.scope.v1";
const TAG_MECHANISM: &str = "antecedent.nowcast.mechanism.v1";
const TAG_COVARIANCE: &str = "antecedent.nowcast.reconciliation.covariance.v1";
/// The wire's spelling of a scope with no intervention.
const NO_INTERVENTION: &str = "none";

/// A reconciliation declaration compiled against the target names.
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct CompiledReconciliation {
    pub(super) structure: SummingStructure,
    pub(super) covariance: ErrorCovariance,
    pub(super) draws: usize,
    pub(super) seed: u64,
}

/// A nowcast compiled for execution.
///
/// Holds the kernel objects built from a [`NowcastDeclaration`] and the identity of the plan
/// they form. Compiling checks every name, window, count and covariance of the declaration;
/// executing runs the filter and the predictive law under an execution context.
#[derive(Clone, Debug)]
pub struct CompiledNowcast {
    pub(super) declaration: NowcastDeclaration,
    pub(super) model: StateSpaceModel,
    pub(super) loading: LatentLoading,
    pub(super) design: ObservationDesign,
    pub(super) observations: Observations,
    pub(super) targets: AggregateOperator,
    pub(super) scope: PredictiveScope,
    pub(super) reconciliation: Option<CompiledReconciliation>,
    pub(super) identity: SemanticDigest,
}

impl CompiledNowcast {
    /// The identity of the plan: the model, the observation design, the latent loading, the
    /// data, the targets, the scope and the reconciliation, each by the identity its kernel
    /// object exposes.
    #[must_use]
    pub const fn identity(&self) -> SemanticDigest {
        self.identity
    }

    /// The declaration the plan was compiled from.
    #[must_use]
    pub const fn declaration(&self) -> &NowcastDeclaration {
        &self.declaration
    }

    /// The names of the target functionals, in declared order.
    #[must_use]
    pub fn target_names(&self) -> &[String] {
        self.targets.names()
    }
}

pub(super) fn poll(ctx: &ExecutionContext) -> Result<(), NowcastRefusal> {
    if ctx.cancellation.is_cancelled() { Err(cancelled()) } else { Ok(()) }
}

/// Refuse a plan whose quoted work or bytes exceed what `ctx` admits. Nothing is held.
pub(super) fn quote(ctx: &ExecutionContext, work: u128, bytes: u128) -> Result<(), NowcastRefusal> {
    poll(ctx)?;
    let work_limit = ctx.composition_work_limit();
    if work > u128::from(work_limit) {
        return Err(resource(format!(
            "the declared work of {work} operations exceeds the composition work limit of \
             {work_limit}"
        )));
    }
    let available = ctx.admission().available().bytes();
    let limit = ctx.memory_limit_bytes().map_or(available, |limit| limit.min(available));
    if bytes > u128::from(limit) {
        return Err(resource(format!(
            "the declared storage of {bytes} bytes exceeds the {limit} bytes the context admits"
        )));
    }
    Ok(())
}

fn row_kind(kind: WindowKind) -> RowKind {
    match kind {
        WindowKind::Sum => RowKind::Flow,
        WindowKind::Mean => RowKind::Mean,
        WindowKind::EndOfWindow => RowKind::Stock,
    }
}

/// Windows of `stride`-spaced starts from `offset` that begin inside a clock of `clock`
/// periods.
fn window_count(clock: usize, stride: usize, offset: usize) -> usize {
    if stride == 0 || offset >= clock { 0 } else { (clock - 1 - offset) / stride + 1 }
}

fn latent_index(declaration: &NowcastDeclaration, name: &str) -> Result<usize, NowcastRefusal> {
    declaration
        .latent
        .iter()
        .position(|series| series.name == name)
        .ok_or_else(|| unknown_series(name.to_owned()))
}

/// The work and bytes the declared sizes imply, quoted before any of them is allocated.
fn quote_declaration(
    declaration: &NowcastDeclaration,
    ctx: &ExecutionContext,
) -> Result<(), NowcastRefusal> {
    let clock = declaration.clock as u128;
    let n_series = declaration.latent.len() as u128;
    let n_states = declaration.model.n_states as u128;
    let mut rows = declaration.targets.len() as u128;
    let mut terms: u128 = 0;
    for series in &declaration.observed {
        let windows = window_count(declaration.clock, series.stride, series.offset) as u128;
        rows = rows.saturating_add(windows);
        terms =
            terms.saturating_add(windows.saturating_mul((series.length as u128).min(clock.max(1))));
    }
    for target in &declaration.targets {
        let count = match target {
            NowcastTarget::Window { length, .. } => (*length as u128).min(clock),
            NowcastTarget::Weighted { terms, .. } => terms.len() as u128,
        };
        terms = terms.saturating_add(count);
    }
    let per_period = n_series
        .saturating_add(declaration.observed.len() as u128)
        .saturating_add(declaration.targets.len() as u128)
        .saturating_add(4);
    let mut work = terms
        .saturating_add(rows)
        .saturating_add(clock.saturating_mul(per_period).saturating_mul(n_states.max(1)));
    let mut bytes = clock
        .saturating_mul(per_period)
        .saturating_mul(64)
        .saturating_add(terms.saturating_mul(32))
        .saturating_add(rows.saturating_mul(128));
    if let Some(reconciliation) = &declaration.reconciliation {
        let m = reconciliation.bottom.len() as u128;
        let n = m.saturating_add(reconciliation.aggregates.len() as u128);
        let targets = declaration.targets.len() as u128;
        let draws = reconciliation.draws as u128;
        let cells = draws.saturating_mul(n.saturating_add(m).saturating_add(targets));
        bytes = bytes.saturating_add(cells.saturating_mul(24));
        work = work
            .saturating_add(draws.saturating_mul(targets.saturating_mul(targets)))
            .saturating_add(
                draws.saturating_mul(n.saturating_mul(m.saturating_add(1)).saturating_mul(2)),
            );
    }
    quote(ctx, work, bytes)
}

/// The work and bytes of the filter, the smoother and the predictive law on the compiled
/// design, quoted before the kernels build their dense working sets.
pub(super) fn quote_run(
    compiled: &CompiledNowcast,
    ctx: &ExecutionContext,
) -> Result<(), NowcastRefusal> {
    compiled
        .design
        .quote_run(&compiled.model, compiled.targets.n_rows(), ctx)
        .map_err(|error| from_model(&error))
}

fn build_model(declaration: &StateSpaceDeclaration) -> Result<StateSpaceModel, NowcastRefusal> {
    let n = declaration.n_states;
    let model = StateSpaceModel::new(
        n,
        declaration.n_shocks,
        declaration.transition.clone(),
        declaration.disturbance_loading.clone(),
        declaration.state_cov.clone(),
        declaration.initial_mean.clone(),
        declaration.initial_cov.clone(),
    )
    .map_err(|error| from_model(&error))?;
    if declaration.state_input.is_empty() {
        return Ok(model);
    }
    if n == 0 || !declaration.state_input.len().is_multiple_of(n) {
        return Err(parameter(format!(
            "state input of {} entries is not a whole number of rows of {n} states",
            declaration.state_input.len()
        )));
    }
    let rows: Vec<Vec<f64>> =
        declaration.state_input.chunks_exact(n).map(<[f64]>::to_vec).collect();
    model.with_state_input(rows).map_err(|error| from_model(&error))
}

fn build_loading(declaration: &NowcastDeclaration) -> Result<LatentLoading, NowcastRefusal> {
    if declaration.latent.is_empty() {
        return Err(parameter("no latent series are declared".to_owned()));
    }
    let n_states = declaration.model.n_states;
    let mut flat: Vec<f64> = Vec::new();
    for (index, series) in declaration.latent.iter().enumerate() {
        if declaration.latent[..index].iter().any(|earlier| earlier.name == series.name) {
            return Err(duplicate(format!("latent series {}", series.name)));
        }
        if series.loading.len() != n_states {
            return Err(parameter(format!(
                "latent series {} has {} loadings for {n_states} states",
                series.name,
                series.loading.len()
            )));
        }
        flat.extend_from_slice(&series.loading);
    }
    LatentLoading::new(declaration.latent.len(), n_states, flat).map_err(|error| from_model(&error))
}

/// The observation operator, the values it sees, and one variance per row.
type ObservedOperator = (AggregateOperator, Vec<Option<f64>>, Vec<f64>);

/// The rows, values and observation variances of every observed series, in declared order.
struct ObservedRows {
    rows: Vec<RowSpec>,
    values: Vec<Option<f64>>,
    variances: Vec<f64>,
}

fn observed_series_rows(
    declaration: &NowcastDeclaration,
    series: &ObservedSeries,
    out: &mut ObservedRows,
) -> Result<(), NowcastRefusal> {
    let clock = declaration.clock;
    let latent = latent_index(declaration, &series.latent)?;
    if !series.variance.is_finite() || series.variance < 0.0 {
        return Err(parameter(format!(
            "observed series {}: the observation variance must be finite and not negative",
            series.name
        )));
    }
    let spec = WindowSpec::new(series.length, series.stride, series.offset)
        .map_err(|error| from_model(&error))?;
    let windows = window_count(clock, series.stride, series.offset);
    if windows == 0 {
        return Err(past_clock(format!(
            "observed series {}: no window starts inside a clock of {clock} periods",
            series.name
        )));
    }
    if series.values.len() != windows {
        return Err(misaligned(format!(
            "observed series {} has {} values for {windows} windows",
            series.name,
            series.values.len()
        )));
    }
    let stride = series.stride as u128;
    let offset = series.offset as u128;
    let length = series.length as u128;
    let last_end = (windows as u128 - 1) * stride + offset + length;
    if last_end > clock as u128 && !series.allow_incomplete_trailing {
        return Err(past_clock(format!(
            "observed series {}: the window ending at period {last_end} runs past the clock of \
             {clock} periods",
            series.name
        )));
    }
    for (k, value) in series.values.iter().enumerate() {
        let end = k as u128 * stride + offset + length;
        if value.is_some() && end > clock as u128 {
            return Err(misaligned(format!(
                "observed series {}: window {k} runs past the clock and cannot hold a value",
                series.name
            )));
        }
    }
    let edge = if series.allow_incomplete_trailing {
        EdgePolicy::AllowIncompleteTrailing
    } else {
        EdgePolicy::RequireComplete
    };
    let operator =
        AggregateOperator::from_windows(&series.name, row_kind(series.kind), spec, clock, edge)
            .map_err(|error| from_model(&error))?;
    let shift = latent
        .checked_mul(clock)
        .ok_or_else(|| parameter("latent series times clock overflows".to_owned()))?;
    for i in 0..operator.n_rows() {
        let terms: Vec<(usize, f64)> =
            operator.row(i).map(|(column, weight)| (shift + column, weight)).collect();
        let mut row = RowSpec::new(operator.names()[i].clone(), operator.kinds()[i], terms);
        if !operator.is_complete(i) {
            row = row.incomplete();
        }
        out.rows.push(row);
        out.variances.push(series.variance);
    }
    out.values.extend(series.values.iter().copied());
    Ok(())
}

fn build_observation_operator(
    declaration: &NowcastDeclaration,
    n_inputs: usize,
) -> Result<ObservedOperator, NowcastRefusal> {
    let mut out = ObservedRows { rows: Vec::new(), values: Vec::new(), variances: Vec::new() };
    for (index, series) in declaration.observed.iter().enumerate() {
        if declaration.observed[..index].iter().any(|earlier| earlier.name == series.name) {
            return Err(duplicate(format!("observed series {}", series.name)));
        }
        observed_series_rows(declaration, series, &mut out)?;
    }
    let operator = if out.rows.is_empty() {
        AggregateOperator::empty(n_inputs)
    } else {
        AggregateOperator::from_rows(n_inputs, out.rows)
    }
    .map_err(|error| from_model(&error))?;
    Ok((operator, out.values, out.variances))
}

fn build_target_operator(
    declaration: &NowcastDeclaration,
    n_inputs: usize,
) -> Result<AggregateOperator, NowcastRefusal> {
    if declaration.targets.is_empty() {
        return Err(parameter("no target functionals are declared".to_owned()));
    }
    let clock = declaration.clock;
    let mut rows: Vec<RowSpec> = Vec::with_capacity(declaration.targets.len());
    for (index, target) in declaration.targets.iter().enumerate() {
        if declaration.targets[..index].iter().any(|earlier| earlier.name() == target.name()) {
            return Err(duplicate(format!("target {}", target.name())));
        }
        match target {
            NowcastTarget::Window { name, latent, kind, start, length } => {
                let s = latent_index(declaration, latent)?;
                let end = (*start as u128) + (*length as u128);
                if *length == 0 || end > clock as u128 {
                    return Err(past_clock(format!(
                        "target {name}: the window of {length} periods from period {start} does \
                         not fit the clock of {clock} periods"
                    )));
                }
                let shift = s * clock;
                let terms: Vec<(usize, f64)> = match kind {
                    WindowKind::Sum => {
                        (*start..*start + *length).map(|p| (shift + p, 1.0)).collect()
                    }
                    WindowKind::Mean => {
                        let weight = 1.0 / *length as f64;
                        (*start..*start + *length).map(|p| (shift + p, weight)).collect()
                    }
                    WindowKind::EndOfWindow => vec![(shift + *start + *length - 1, 1.0)],
                };
                rows.push(RowSpec::new(name.clone(), row_kind(*kind), terms));
            }
            NowcastTarget::Weighted { name, terms } => {
                if terms.is_empty() {
                    return Err(parameter(format!("target {name} has no terms")));
                }
                let mut resolved: Vec<(usize, f64)> = Vec::with_capacity(terms.len());
                for term in terms {
                    let s = latent_index(declaration, &term.latent)?;
                    if term.period >= clock {
                        return Err(past_clock(format!(
                            "target {name}: period {} is outside the clock of {clock} periods",
                            term.period
                        )));
                    }
                    resolved.push((s * clock + term.period, term.weight));
                }
                rows.push(RowSpec::new(name.clone(), RowKind::Weighted, resolved));
            }
        }
    }
    AggregateOperator::from_rows(n_inputs, rows).map_err(|error| from_model(&error))
}

fn label_digest(tag: &str, text: &str) -> SemanticDigest {
    SemanticDigest::from_bytes(CanonicalWriter::new(tag).text(text).finish())
}

fn build_scope(scope: &NowcastScope) -> Result<PredictiveScope, NowcastRefusal> {
    let mut evidence = Vec::with_capacity(scope.evidence.len());
    for hex in &scope.evidence {
        let bytes = digest_from_hex(hex).ok_or_else(|| {
            parameter(format!("evidence identity {hex} is not a 64-character hex digest"))
        })?;
        evidence.push(SemanticDigest::from_bytes(bytes));
    }
    // The declaration names the regime and the intervention separately. The law has one regime
    // coordinate: the named regime when no intervention is declared (the wire spells that as an
    // empty text or `none`), and the regime with the intervention's schedule otherwise.
    let label = label_digest(TAG_SCOPE, &format!("regime:{}", scope.regime));
    let regime = if scope.intervention.trim().is_empty() || scope.intervention == NO_INTERVENTION {
        Regime::observed().labelled(label)
    } else {
        Regime::with_schedule(label_digest(
            TAG_SCOPE,
            &format!("intervention:{}", scope.intervention),
        ))
        .labelled(label)
    };
    // The horizon and the functional are fixed by the call that declares the law.
    let unfixed = SemanticDigest::from_bytes([0; 32]);
    let coordinates = QuantityCoordinates {
        population: label_digest(TAG_SCOPE, &format!("population:{}", scope.population)),
        regime,
        horizon: unfixed,
        functional: unfixed,
        units: label_digest(TAG_SCOPE, &format!("units:{}", scope.units)),
    };
    Ok(PredictiveScope::from_coordinates(
        &coordinates,
        SemanticDigest::from_bytes(CanonicalWriter::new(TAG_MECHANISM).finish()),
        evidence,
    ))
}

pub(super) fn covariance_digest(covariance: &ErrorCovarianceDeclaration) -> [u8; 32] {
    let mut writer = CanonicalWriter::new(TAG_COVARIANCE);
    match covariance {
        ErrorCovarianceDeclaration::Identity => {
            writer.word(0);
        }
        ErrorCovarianceDeclaration::VarianceScaling { variances } => {
            writer.word(1).reals(variances);
        }
        ErrorCovarianceDeclaration::Shrinkage { names, rows, data } => {
            writer.word(2).texts(names).word(*rows as u64).reals(data);
        }
        #[allow(unreachable_patterns, reason = "the enum is non-exhaustive for its readers")]
        _ => {
            writer.word(u64::MAX);
        }
    }
    writer.finish()
}

/// Compile a reconciliation declaration against the names of the base law's coordinates.
#[allow(clippy::too_many_lines, reason = "the reconciliation is checked and compiled in one pass")]
pub(super) fn compile_reconciliation(
    declaration: &ReconciliationDeclaration,
    target_names: &[String],
) -> Result<CompiledReconciliation, NowcastRefusal> {
    if declaration.draws == 0 {
        return Err(parameter("the reconciliation reconciles no draws".to_owned()));
    }
    let incoherent = |message: String| {
        reconciled(
            message,
            details::INCOHERENT_STRUCTURE,
            antecedent_core::reason_code!("invalid_argument"),
            "declare a summing structure of full column rank over the bottom series",
        )
    };
    if declaration.aggregates.is_empty() {
        return Err(incoherent("the structure declares no aggregate row".to_owned()));
    }
    for (index, name) in declaration.bottom.iter().enumerate() {
        if declaration.bottom[..index].contains(name) {
            return Err(duplicate(format!("bottom series {name}")));
        }
    }
    let mut rows: Vec<RowSpec> = Vec::with_capacity(declaration.aggregates.len());
    for row in &declaration.aggregates {
        if row.terms.is_empty() {
            return Err(incoherent(format!("aggregate {} sums no bottom series", row.name)));
        }
        let mut terms: Vec<(usize, f64)> = Vec::with_capacity(row.terms.len());
        for term in &row.terms {
            let column =
                declaration.bottom.iter().position(|bottom| *bottom == term.bottom).ok_or_else(
                    || {
                        reconciled(
                            format!(
                                "aggregate {} sums {}, which is not a bottom series",
                                row.name, term.bottom
                            ),
                            details::RECONCILIATION_UNKNOWN_SERIES,
                            antecedent_core::reason_code!("unknown_variable"),
                            "declare a structure whose every row is a coordinate of the law",
                        )
                    },
                )?;
            terms.push((column, term.weight));
        }
        let kind = if !terms.is_empty()
            && terms.iter().all(|term| term.1.to_bits() == 1.0_f64.to_bits())
        {
            RowKind::Flow
        } else {
            RowKind::Weighted
        };
        rows.push(RowSpec::new(row.name.clone(), kind, terms));
    }
    let aggregates = AggregateOperator::from_rows(declaration.bottom.len(), rows)
        .map_err(|error| from_model(&error))?;
    let structure = SummingStructure::from_aggregates(&aggregates, &declaration.bottom)
        .map_err(|error| from_reconcile(&error))?;
    for name in structure.row_names() {
        if !target_names.contains(name) {
            return Err(reconciled(
                format!("structure row {name} is not a target of the nowcast"),
                details::RECONCILIATION_UNKNOWN_SERIES,
                antecedent_core::reason_code!("unknown_variable"),
                "declare a structure whose every row is a coordinate of the law",
            ));
        }
    }
    for name in target_names {
        if !structure.row_names().contains(name) {
            return Err(reconciled(
                format!("target {name} is not a row of the structure"),
                details::SERIES_MISMATCH,
                antecedent_core::reason_code!("invalid_argument"),
                "reconcile a law whose coordinates are exactly the rows of the structure",
            ));
        }
    }
    let covariance = match &declaration.covariance {
        ErrorCovarianceDeclaration::Identity => ErrorCovariance::Identity,
        ErrorCovarianceDeclaration::VarianceScaling { variances } => {
            if variances.len() != structure.n_rows() {
                return Err(parameter(format!(
                    "{} error variances for a structure of {} rows",
                    variances.len(),
                    structure.n_rows()
                )));
            }
            for (name, &variance) in structure.row_names().iter().zip(variances) {
                if !variance.is_finite() || variance <= 0.0 {
                    return Err(from_reconcile(&ReconcileError::InvalidVariance {
                        series: name.clone(),
                        variance,
                    }));
                }
            }
            ErrorCovariance::VarianceScaling(variances.clone())
        }
        ErrorCovarianceDeclaration::Shrinkage { names, rows, data } => {
            let sample = ErrorSample::new(names.clone(), data.clone(), *rows)
                .map_err(|error| from_reconcile(&error))?;
            ErrorCovariance::Shrinkage(sample)
        }
        #[allow(unreachable_patterns, reason = "the enum is non-exhaustive for its readers")]
        _ => return Err(parameter("an error covariance this reader does not know".to_owned())),
    };
    Ok(CompiledReconciliation {
        structure,
        covariance,
        draws: declaration.draws,
        seed: declaration.seed,
    })
}

fn plan_identity(compiled: &CompiledNowcast) -> SemanticDigest {
    let declaration = &compiled.declaration;
    let mut writer = CanonicalWriter::new(TAG_PLAN);
    writer
        .bytes(compiled.model.identity().as_bytes())
        .bytes(compiled.design.identity().as_bytes())
        .bytes(compiled.loading.identity().as_bytes())
        .bytes(compiled.observations.identity().as_bytes())
        .bytes(compiled.targets.identity().as_bytes());
    let latent_names: Vec<&str> =
        declaration.latent.iter().map(|series| series.name.as_str()).collect();
    writer.texts(&latent_names).word(declaration.clock as u64).presence(declaration.smooth);
    compiled.scope.write_identity(&mut writer);
    match (&compiled.reconciliation, &declaration.reconciliation) {
        (Some(plan), Some(declared)) => {
            writer
                .presence(true)
                .bytes(plan.structure.identity().as_bytes())
                .bytes(&covariance_digest(&declared.covariance))
                .word(plan.draws as u64)
                .word(plan.seed);
        }
        _ => {
            writer.presence(false);
        }
    }
    SemanticDigest::from_bytes(writer.finish())
}

/// Compile a declaration: check every name, window, count and covariance, build the kernel
/// objects and compute the identity of the plan.
///
/// # Errors
/// A typed [`NowcastRefusal`] for an unknown or duplicate name, a window that does not fit the
/// clock under its edge policy, values that do not line up with their windows, a malformed or
/// non-positive-semidefinite parameter, an incoherent reconciliation structure, a declared size
/// the context does not admit, or cancellation.
pub fn compile(
    declaration: &NowcastDeclaration,
    ctx: &ExecutionContext,
) -> Result<CompiledNowcast, NowcastRefusal> {
    poll(ctx)?;
    if declaration.clock == 0 {
        return Err(parameter("the clock has no periods".to_owned()));
    }
    quote_declaration(declaration, ctx)?;
    let model = build_model(&declaration.model)?;
    let loading = build_loading(declaration)?;
    let n_inputs = declaration
        .latent
        .len()
        .checked_mul(declaration.clock)
        .ok_or_else(|| parameter("latent series times the clock overflows".to_owned()))?;
    poll(ctx)?;
    let (observed, values, variances) = build_observation_operator(declaration, n_inputs)?;
    let design = ObservationDesign::from_aggregate_admitted(
        &model,
        &loading,
        &observed,
        &variances,
        None,
        declaration.clock,
        ctx,
    )
    .map_err(|error| from_model(&error))?;
    let observations =
        Observations::from_source_rows(&design, &values).map_err(|error| from_model(&error))?;
    let targets = build_target_operator(declaration, n_inputs)?;
    let scope = build_scope(&declaration.scope)?;
    let reconciliation = declaration
        .reconciliation
        .as_ref()
        .map(|declared| compile_reconciliation(declared, targets.names()))
        .transpose()?;
    let mut compiled = CompiledNowcast {
        declaration: declaration.clone(),
        model,
        loading,
        design,
        observations,
        targets,
        scope,
        reconciliation,
        identity: SemanticDigest::from_bytes([0; 32]),
    };
    quote_run(&compiled, ctx)?;
    compiled.identity = plan_identity(&compiled);
    Ok(compiled)
}

#[cfg(test)]
mod covariance_sequence_review {
    use super::*;
    use crate::nowcast_artifact::StructureRow;

    #[test]
    fn shrinkage_digest_binds_error_names_rows_and_values() {
        let mut cases = Vec::new();
        let targets = vec!["total".to_owned(), "a".to_owned(), "b".to_owned()];
        for swap_names in [false, true] {
            for swap_data in [false, true] {
                for swap_rows in [false, true] {
                    let mut names = targets.clone();
                    let mut data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
                    if swap_names {
                        names.swap(1, 2);
                    }
                    if swap_data {
                        data.swap(1, 2);
                        data.swap(4, 5);
                    }
                    if swap_rows {
                        for col in 0..3 {
                            data.swap(col, 3 + col);
                        }
                    }
                    let key =
                        (names.clone(), data.iter().map(|x: &f64| x.to_bits()).collect::<Vec<_>>());
                    let covariance = ErrorCovarianceDeclaration::Shrinkage { names, rows: 2, data };
                    let plan = ReconciliationDeclaration {
                        bottom: vec!["a".into(), "b".into()],
                        aggregates: vec![StructureRow::sum_of("total", &["a", "b"])],
                        covariance: covariance.clone(),
                        draws: 4,
                        seed: 1,
                    };
                    assert!(compile_reconciliation(&plan, &targets).is_ok());
                    cases.push((key, covariance_digest(&covariance)));
                }
            }
        }
        for (key, digest) in &cases {
            for (other_key, other_digest) in &cases {
                assert_eq!(key == other_key, digest == other_digest, "nowcast_error_sample_axes");
            }
        }
        let bad = ReconciliationDeclaration {
            bottom: vec!["a".into(), "b".into()],
            aggregates: vec![StructureRow::sum_of("total", &["a", "b"])],
            covariance: ErrorCovarianceDeclaration::Shrinkage {
                names: targets.clone(),
                rows: 2,
                data: vec![1.0],
            },
            draws: 4,
            seed: 1,
        };
        assert!(compile_reconciliation(&bad, &targets).is_err());
    }
}
