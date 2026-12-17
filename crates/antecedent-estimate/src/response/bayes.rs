//! Bayesian posterior-draw response estimation.

use std::sync::Arc;

use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
    AssumptionStatus, CausalResponse, CredibleDraws, DerivativeWeighting, Diagnostic,
    DiagnosticKind, DiagnosticSeverity, IdentificationStatus, Intervention, ParametricAssumption,
    ResponseFunctional, ResponseIdentification, ResponseQuery, ResponseUncertainty, ResponseValue,
    StreamDomain, SupportRegion, SupportReport, SupportStatus, VariableId,
};
use antecedent_data::TabularData;
use antecedent_stats::gam::PreparedFixedWeightedGam;
use antecedent_stats::{
    AdditiveDesign, GlmFamily, QuantileRule, equal_tail_interval_sorted, silverman_bandwidth,
};

use crate::EstimationError;
use crate::tiled_prediction::{
    AxisOrder, Encoding, GridPoint, OutcomeDraws, Reduction, StreamSummary, StreamedValue,
    TileRequest, stream_tile_pipelined,
};
use crate::util::range;

use super::{
    ContinuousResponseEstimator, CrossFitFold, bias_corrected_interval_note, bootstrap_weights,
    local_design_refusal, sample::CompleteSample, sample::read_shared_complete_samples,
    simultaneous_posterior_band, static_bayesian_policy, support_report, transform_derivative,
    transform_point_derivative, with_estimation_assumptions,
};

fn non_derivative_functional() -> EstimationError {
    EstimationError::unsupported_coded(
        antecedent_core::reason_code!("route_not_supported"),
        "Bayesian derivative estimation requires a derivative functional",
    )
}

/// One streamed response grid.
///
/// Rows are visited and reduced. The row × draw × grid block is not stored.
/// Rows per pipelined chunk of the response grid.
const RESPONSE_ROWS_PER_CHUNK: u64 = 4096;

struct ResponseGrid<'a> {
    /// Draw-major coefficients: draw `k` occupies `[k * width, (k + 1) * width)`.
    coefficients: &'a [f64],
    /// Joint failure mask. `true` keeps draw `k` and reports it as non-finite.
    failed_draws: &'a [bool],
    /// Row-major features after the encoding columns.
    row_features: &'a [f64],
    /// Rows in `row_features`.
    row_count: u64,
    /// Feature columns after the encoding.
    row_width: u64,
    /// Dose coordinate of each grid point, in published order.
    coordinates: &'a [f64],
    /// Polynomial degree of the invariant dose encoding. Width is `degree + 1`.
    encoding_degree: u64,
    /// Inverse link applied to each row's linear predictor before the row reduction.
    family: GlmFamily,
    /// Average the row means. A single mean-row leaves the streamed value unchanged.
    average_rows: bool,
}

/// Pack coefficient columns into draw-major order.
///
/// A draw is failed when any of its coefficients is non-finite.
fn aligned_coefficient_draws(columns: &[&[f64]]) -> Result<(Vec<f64>, Vec<bool>), EstimationError> {
    if columns.is_empty() {
        return Err(EstimationError::data_msg("Bayesian response has no coefficient columns"));
    }
    let n_draws = columns[0].len();
    if n_draws == 0 || columns.iter().any(|column| column.len() != n_draws) {
        return Err(EstimationError::data_msg(
            "Bayesian response coefficient draws are not aligned",
        ));
    }
    let width = columns.len();
    let cells = n_draws
        .checked_mul(width)
        .ok_or_else(|| EstimationError::data_msg("Bayesian response coefficient grid overflows"))?;
    let mut coefficients = vec![0.0_f64; cells];
    let mut failed = vec![false; n_draws];
    for (column_index, column) in columns.iter().enumerate() {
        for (draw, &coefficient) in column.iter().enumerate() {
            coefficients[draw * width + column_index] = coefficient;
            if !coefficient.is_finite() {
                failed[draw] = true;
            }
        }
    }
    Ok((coefficients, failed))
}

/// Stream the response grid through [`stream_tile_pipelined`]: row chunks are evaluated by
/// leased workers ahead of the reduction, at most one chunk per thread alive, and reduced in row
/// order so the sums match the serial stream bit for bit.
///
/// Each returned column is one grid point and contains every draw. A failed draw stays at its
/// index as NaN. Encodings are formed once per grid point.
fn stream_response_grid(
    request: &ResponseGrid<'_>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<(Vec<Vec<f64>>, StreamSummary), EstimationError> {
    let n_draws = request.failed_draws.len();
    let n_grid = request.coordinates.len();
    let cells = n_grid
        .checked_mul(n_draws)
        .ok_or_else(|| EstimationError::data_msg("Bayesian response draw grid overflows"))?;
    let mut sums = vec![0.0_f64; cells];
    let mut sites = Vec::with_capacity(n_grid);
    for (index, &coordinate) in request.coordinates.iter().enumerate() {
        let id = u64::try_from(index).map_err(|_| {
            EstimationError::data_msg("Bayesian response grid index does not fit u64")
        })?;
        sites.push(GridPoint { id, coordinate, factor: 1.0_f64 });
    }
    let grid_count = u64::try_from(sites.len())
        .map_err(|_| EstimationError::data_msg("Bayesian response grid count does not fit u64"))?;
    let draw_count = u64::try_from(n_draws)
        .map_err(|_| EstimationError::data_msg("Bayesian response draw count does not fit u64"))?;
    let outcomes = [OutcomeDraws { id: 0, coefficients: request.coefficients }];
    let tile = TileRequest {
        row_features: request.row_features,
        row_start: 0,
        row_count: request.row_count,
        row_width: request.row_width,
        outcomes: &outcomes,
        failed_draws: request.failed_draws,
        draw_start: 0,
        draw_count,
        grid: &sites,
        grid_start: 0,
        grid_count,
        encoding: Encoding::Polynomial { degree: request.encoding_degree },
        order: AxisOrder::row_major(),
        reduction: Reduction::Full,
    };
    let family = request.family;
    let mut refused = false;
    let window = usize::try_from(ctx.parallelism.max_threads.get()).unwrap_or(1).max(1);
    let summary = stream_tile_pipelined(&tile, ctx, RESPONSE_ROWS_PER_CHUNK, window, |emitted| {
        let StreamedValue::Full { draw, grid_id, value, .. } = emitted else {
            refused = true;
            return;
        };
        let (Ok(draw_index), Ok(grid_index)) = (usize::try_from(draw), usize::try_from(grid_id))
        else {
            refused = true;
            return;
        };
        if grid_index >= n_grid || draw_index >= n_draws {
            refused = true;
            return;
        }
        sums[grid_index * n_draws + draw_index] += family.mean_from_eta(value);
    })?
    .summary;
    if refused {
        return Err(EstimationError::data_msg(
            "Bayesian response tile emitted an index outside the grid",
        ));
    }
    if request.average_rows {
        let divisor = request.row_count as f64;
        for sum in &mut sums {
            *sum /= divisor;
        }
    }
    let columns = sums.chunks(n_draws).map(<[f64]>::to_vec).collect();
    Ok((columns, summary))
}

fn posterior_coefficient_columns(
    draws: &antecedent_prob::PosteriorDraws,
    ncols: usize,
) -> Result<Vec<&[f64]>, EstimationError> {
    let coefficient_columns: Vec<&[f64]> = (0..ncols)
        .map(|index| {
            let column = draws
                .schema
                .quantities
                .iter()
                .position(|quantity| matches!(quantity,
                    antecedent_prob::PosteriorQuantityKind::Coefficient { index: i, .. } if *i == index))
                .ok_or_else(|| EstimationError::stats_msg("Bayesian response missing coefficient draw"))?;
            draws.column(column).map_err(EstimationError::from)
        })
        .collect::<Result<_, _>>()?;
    Ok(coefficient_columns)
}

struct BayesianSupportRequest<'a> {
    sample: &'a CompleteSample,
    points: &'a [f64],
    bandwidth: f64,
    minimum_local_ess: f64,
    treatment_count: usize,
    per_grid: bool,
    stochastic: bool,
    scalar: bool,
}

/// Lower a report to at most extrapolative where the per-treatment or mean-only assessment
/// cannot certify support: a coordinate already labelled worse (outside the observed range,
/// missing evidence) keeps its label, so the summary stays the worst label and is never
/// raised to extrapolative.
fn weaken_to_extrapolative(support: &mut SupportReport, per_grid: bool, points: usize) {
    fn weaker(status: SupportStatus) -> SupportStatus {
        if status.severity() < SupportStatus::Extrapolative.severity() {
            SupportStatus::Extrapolative
        } else {
            status
        }
    }
    support.status = weaker(support.status);
    support.point_status = per_grid.then(|| {
        let labels: Vec<SupportStatus> = match support.point_status.as_deref() {
            Some(labels) if labels.len() == points => labels.iter().copied().map(weaker).collect(),
            _ => vec![support.status; points],
        };
        labels.into()
    });
}

fn bayesian_response_support(request: &BayesianSupportRequest<'_>) -> SupportReport {
    let sample = request.sample;
    let support_points = request.points;
    let bandwidth = request.bandwidth;
    let n = sample.len();
    let mut ess = Vec::new();
    let mut density = Vec::new();
    for &dose in support_points {
        let kernels: Vec<_> = sample
            .treatments
            .iter()
            .map(|t| (-0.5 * ((t - dose) / bandwidth).powi(2)).exp())
            .collect();
        let sum = kernels.iter().sum::<f64>();
        ess.push(sum * sum / kernels.iter().map(|k| k * k).sum::<f64>().max(f64::MIN_POSITIVE));
        density.push(sum / (n as f64 * bandwidth * (2.0 * std::f64::consts::PI).sqrt()));
    }
    let mut support = support_report(
        support_points,
        &sample.treatments,
        &ess,
        density,
        request.minimum_local_ess,
        0,
    );
    // A shifted-policy query is assessed over its shifted range, not at the
    // response grid, so it has no one-label-per-grid-coordinate evidence.
    let per_grid = request.per_grid;
    if !per_grid {
        support.point_status = None;
    }
    if request.treatment_count > 1 {
        weaken_to_extrapolative(&mut support, per_grid, support_points.len());
        support.query_region = SupportRegion {
            minima: (0..request.treatment_count)
                .map(|i| sample.treatment_column_range(i).0)
                .collect(),
            maxima: (0..request.treatment_count)
                .map(|i| sample.treatment_column_range(i).1)
                .collect(),
        };
        support.warnings.push(Diagnostic::new(
            "response.joint_support_unverified", DiagnosticKind::Support, DiagnosticSeverity::Warning,
            "per-treatment bounds do not certify joint policy support; posterior uncertainty conditions on the declared additive outcome model and empirical covariate distribution",
        ));
    }
    if request.stochastic {
        weaken_to_extrapolative(&mut support, per_grid, support_points.len());
        support.warnings.push(Diagnostic::new(
            "response.stochastic_policy_support_unverified", DiagnosticKind::Support, DiagnosticSeverity::Warning,
            "the Gaussian additive model integrates stochastic policies by their exact means; local support at the mean does not certify support over the policy distribution; intervals describe the policy mean, not a predictive draw",
        ));
    }
    if !per_grid && request.scalar {
        // A shifted-policy query answers one scalar at the shifted mean and is
        // assessed over the shifted range; its single label is that range's
        // (worst-endpoint) summary, never a per-grid-point claim.
        support.point_status = Some(Arc::from([support.status]));
    }
    support
}

fn non_gaussian_row_features(
    sample: &CompleteSample,
    design_matrix: &[f64],
    coefficient_count: usize,
    primary_shift: Option<f64>,
    treatment_count: usize,
    joint_levels: &[(VariableId, Option<f64>, f64)],
) -> Result<(Vec<f64>, u64, u64, u64), EstimationError> {
    let n = sample.len();
    // A primary shift puts the dose on each row. Otherwise the dose is the grid coordinate.
    let encoding_degree = u64::from(primary_shift.is_none());
    let encoding_columns = usize::from(primary_shift.is_none()) + 1;
    if coefficient_count < encoding_columns {
        return Err(EstimationError::data_msg(
            "Bayesian response has fewer coefficient columns than the dose encoding",
        ));
    }
    let row_width_usize = coefficient_count - encoding_columns;
    let feature_cells = n
        .checked_mul(row_width_usize)
        .ok_or_else(|| EstimationError::data_msg("Bayesian response row features overflow"))?;
    let mut row_features = vec![0.0_f64; feature_cells];
    for row in 0..n {
        for local in 0..row_width_usize {
            let column = encoding_columns + local;
            let value = if column == 1 {
                let shift = primary_shift.ok_or_else(|| {
                    EstimationError::data_msg(
                        "Bayesian response put the dose column in the row features",
                    )
                })?;
                sample.treatments[row] + shift
            } else if column >= 2 && column < 1 + treatment_count {
                let (level, shift) = (joint_levels[column - 2].1, joint_levels[column - 2].2);
                level.unwrap_or(sample.treatment_matrix[(column - 1) * n + row] + shift)
            } else {
                design_matrix[column * n + row]
            };
            row_features[row * row_width_usize + local] = value;
        }
    }
    let row_count = u64::try_from(n)
        .map_err(|_| EstimationError::data_msg("Bayesian response row count does not fit u64"))?;
    let row_width = u64::try_from(row_width_usize)
        .map_err(|_| EstimationError::data_msg("Bayesian response row width does not fit u64"))?;
    Ok((row_features, row_count, row_width, encoding_degree))
}

struct BayesianResponseSummary {
    means: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    sds: Vec<f64>,
    retained: Vec<Vec<f64>>,
    n_draws: usize,
}

impl BayesianResponseSummary {
    fn from_columns(
        columns: Vec<Vec<f64>>,
        n_draws: usize,
        confidence_level: f64,
        simultaneous_minimum: Option<usize>,
    ) -> Result<Self, EstimationError> {
        let mut summary = Self {
            means: Vec::new(),
            lower: Vec::new(),
            upper: Vec::new(),
            sds: Vec::new(),
            retained: Vec::with_capacity(columns.len()),
            n_draws,
        };
        for values in columns {
            let (mean, lo, hi, sd) =
                crate::bayesian::summarize_linear_response_draws(values.clone(), confidence_level)?;
            summary.retained.push(values);
            summary.means.push(mean);
            summary.lower.push(lo);
            summary.upper.push(hi);
            summary.sds.push(sd);
        }
        if simultaneous_minimum.is_some_and(|minimum| n_draws < minimum) {
            return Err(EstimationError::unsupported(
                "Bayesian simultaneous band requires at least the requested number of posterior draws",
            ));
        }
        Ok(summary)
    }

    fn into_response(
        self,
        grid: Vec<f64>,
        scalar: bool,
        confidence_level: f64,
        simultaneous: bool,
    ) -> Result<(ResponseValue, ResponseUncertainty), EstimationError> {
        let Self { means, lower, upper, sds, retained, n_draws } = self;
        let draws = Some(CredibleDraws::columns(n_draws, &retained));
        let value = if scalar {
            ResponseValue::Scalar(means[0])
        } else {
            ResponseValue::Surface {
                dimension: 1,
                grid: Arc::from(grid),
                mean: Arc::from(means.clone()),
            }
        };
        let uncertainty = if scalar {
            ResponseUncertainty::Scalar {
                standard_error: sds[0],
                level: confidence_level,
                lower: lower[0],
                upper: upper[0],
                interpretation: antecedent_core::IntervalInterpretation::Credible,
                draws,
            }
        } else if simultaneous {
            simultaneous_posterior_band(&means, &retained, &lower, &upper, &sds, confidence_level)?
        } else {
            ResponseUncertainty::PointwiseBand {
                level: confidence_level,
                lower: Arc::from(lower),
                upper: Arc::from(upper),
                interpretation: antecedent_core::IntervalInterpretation::Credible,
                draws,
            }
        };
        Ok((value, uncertainty))
    }
}

fn prepare_bayesian_response_design(
    sample: &CompleteSample,
    treatments: &[VariableId],
    adjustment_set: &Arc<[VariableId]>,
) -> Result<crate::PreparedBayesianProblem, EstimationError> {
    let n = sample.len();
    let mut covs: Vec<_> = treatments
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, &id)| (id, &sample.treatment_matrix[i * n..(i + 1) * n]))
        .collect();
    covs.extend(
        adjustment_set
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, &sample.adjustment[i * n..(i + 1) * n])),
    );
    let design = antecedent_stats::CompiledDesign::linear_adjustment(
        &sample.treatments,
        &covs,
        &sample.outcome,
        &sample.keep,
    )?;
    let prep = crate::PreparedBayesianProblem {
        target_moments: None,
        design,
        method: Arc::from("response.backdoor"),
        adjustment_set: Arc::clone(adjustment_set),
        active: 1.0,
        control: 0.0,
        overlap: crate::OverlapPolicy::ExplicitOverride,
        coef_names: None,
        unit_ids: None,
        serial_dependence: crate::SerialDependence::Iid,
        preparation: None,
    };
    Ok(prep)
}

struct BayesianResponseAdmission {
    outcome: VariableId,
    treatment: VariableId,
    grid: Vec<f64>,
    scalar: bool,
    support_grid: Option<Vec<f64>>,
    joint_levels: Vec<(VariableId, Option<f64>, f64)>,
    primary_shift: Option<f64>,
    stochastic: bool,
}

fn admit_bayesian_response(
    data: &TabularData,
    functional: &ResponseFunctional,
    adjustment_set: &[VariableId],
) -> Result<BayesianResponseAdmission, EstimationError> {
    let mut support_grid = None;
    let mut joint_levels = Vec::new();
    let mut primary_shift = None;
    let mut stochastic = false;
    let (outcome, treatment, grid, scalar) = match functional {
        ResponseFunctional::MeanCurve { outcome, treatment } => {
            (*outcome, treatment.variable, treatment.grid.values()?, false)
        }
        ResponseFunctional::InterventionResponse { outcome, interventions } => {
            if interventions.iter().any(|iv| matches!(iv, Intervention::Sequence(_))) {
                return Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("route_not_supported"),
                    "static Bayesian response does not accept temporal Sequence",
                ));
            }
            stochastic =
                interventions.iter().any(|iv| matches!(iv, Intervention::Stochastic { .. }));
            let (t, level, shift) = static_bayesian_policy(&interventions[0])?;
            for intervention in &interventions[1..] {
                let (target, level, shift) = static_bayesian_policy(intervention)?;
                joint_levels.push((target, level, shift));
            }
            let sample = CompleteSample::read(data, *outcome, &[t], adjustment_set)?;
            if level.is_none() {
                primary_shift = Some(shift);
                let (lo, hi) = range(&sample.treatments);
                support_grid = Some(vec![lo + shift, hi + shift]);
            }
            let level = level.unwrap_or_else(|| {
                sample.treatments.iter().sum::<f64>() / sample.len() as f64 + shift
            });
            (*outcome, t, vec![level], true)
        }
        _ => {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "Bayesian response supports MeanCurve, InterventionResponse, and derivative functionals",
            ));
        }
    };
    Ok(BayesianResponseAdmission {
        outcome,
        treatment,
        grid,
        scalar,
        support_grid,
        joint_levels,
        primary_shift,
        stochastic,
    })
}

impl ContinuousResponseEstimator {
    /// Whether the posterior [`Self::estimate_bayesian`] fits for `functional` reads a prior.
    ///
    /// A derivative's posterior is a Rubin Bayesian bootstrap of its cross-fitted estimator:
    /// it refuses an explicit coefficient prior and never reads `prior_scale`, so no prior
    /// enters it and fits that differ only in the prior return the same posterior.
    #[must_use]
    pub const fn bayesian_reads_prior(functional: &ResponseFunctional) -> bool {
        !matches!(
            functional,
            ResponseFunctional::AverageDerivative { .. }
                | ResponseFunctional::PointDerivative { .. }
                | ResponseFunctional::DirectionalDerivative { .. }
                | ResponseFunctional::Jacobian { .. }
        )
    }

    /// Bayesian generalized-linear response levels, with posterior
    /// coefficient uncertainty propagated through every intervention coordinate.
    /// This estimator is parametric; it makes no doubly robust claim.
    /// Derivative functionals instead use a Rubin Bayesian bootstrap that refits
    /// their nuisances. They accept the default Laplace/Gaussian settings for
    /// compatibility, but do not fit a Laplace posterior or use that likelihood;
    /// nondefault backend and likelihood selections are refused.
    #[allow(
        clippy::too_many_lines,
        reason = "one estimator over every response functional: validate, read the sample, fit, then summarize each grid point from the same draws"
    )]
    pub fn estimate_bayesian(
        &self,
        data: &TabularData,
        query: &ResponseQuery,
        identification_status: IdentificationStatus,
        mut assumptions: AssumptionSet,
        estimator: &crate::BayesianGComputationAte,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<CausalResponse, EstimationError> {
        if !Self::bayesian_reads_prior(&query.functional) {
            return self.estimate_bayesian_derivative(
                data,
                query,
                identification_status,
                assumptions,
                estimator,
                ctx,
            );
        }
        self.validate(query, identification_status)?;
        if self.options.export_row_diagnostics {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("option_not_applicable"),
                "Bayesian response does not export frequentist row influence diagnostics",
            ));
        }
        let BayesianResponseAdmission {
            outcome,
            treatment,
            mut grid,
            scalar,
            mut support_grid,
            joint_levels,
            primary_shift,
            stochastic,
        } = admit_bayesian_response(data, &query.functional, &self.adjustment_set)?;
        let treatments: Vec<_> = std::iter::once(treatment)
            .chain(joint_levels.iter().map(|(target, _, _)| *target))
            .collect();
        let sample = CompleteSample::read(data, outcome, &treatments, &self.adjustment_set)?;
        let family = estimator.glm_family();
        if stochastic && !matches!(family, antecedent_stats::GlmFamily::GaussianIdentity) {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "non-Gaussian Bayesian response does not integrate stochastic policies by their mean",
            ));
        }
        let n = sample.len();
        if let Some(shift) = primary_shift {
            grid[0] = sample.treatments.iter().sum::<f64>() / n as f64 + shift;
            let (lo, hi) = range(&sample.treatments);
            support_grid = Some(vec![lo + shift, hi + shift]);
        }

        let prep = prepare_bayesian_response_design(&sample, &treatments, &self.adjustment_set)?;
        let posterior = estimator.fit(
            &prep,
            identification_status,
            &mut crate::BayesianGCompWorkspace::default(),
            ctx,
        )?;
        let mut weights: Vec<_> =
            prep.design.matrix.chunks(n).map(|c| c.iter().sum::<f64>() / n as f64).collect();
        for (i, (_, level, shift)) in joint_levels.iter().enumerate() {
            weights[i + 2] = level.unwrap_or(weights[i + 2] + shift);
        }
        let bandwidth = self.options.bandwidth.unwrap_or(silverman_bandwidth(&sample.treatments)?);
        let coefficient_columns =
            posterior_coefficient_columns(&posterior.draws, prep.design.ncols)?;
        let (coefficients, failed_draws) = aligned_coefficient_draws(&coefficient_columns)?;
        let gaussian = matches!(family, GlmFamily::GaussianIdentity);
        // One tile over the whole draw vector. A failed draw stays in its column as NaN.
        let (columns, _summary) = if gaussian {
            if weights.len() < 2 {
                return Err(EstimationError::data_msg(
                    "Bayesian response design is missing the intercept and dose columns",
                ));
            }
            let row_width = u64::try_from(weights.len() - 2).map_err(|_| {
                EstimationError::data_msg("Bayesian response row width does not fit u64")
            })?;
            stream_response_grid(
                &ResponseGrid {
                    coefficients: &coefficients,
                    failed_draws: &failed_draws,
                    row_features: &weights[2..],
                    row_count: 1,
                    row_width,
                    coordinates: &grid,
                    encoding_degree: 1,
                    family,
                    average_rows: false,
                },
                ctx,
            )?
        } else {
            let (row_features, row_count, row_width, encoding_degree) = non_gaussian_row_features(
                &sample,
                &prep.design.matrix,
                coefficient_columns.len(),
                primary_shift,
                treatments.len(),
                &joint_levels,
            )?;
            stream_response_grid(
                &ResponseGrid {
                    coefficients: &coefficients,
                    failed_draws: &failed_draws,
                    row_features: &row_features,
                    row_count,
                    row_width,
                    coordinates: &grid,
                    encoding_degree,
                    family,
                    average_rows: true,
                },
                ctx,
            )?
        };
        let summary = BayesianResponseSummary::from_columns(
            columns,
            posterior.draws.n_draws,
            self.options.confidence_level,
            self.options.simultaneous_replicates.map(|minimum| minimum as usize),
        )?;
        let support = bayesian_response_support(&BayesianSupportRequest {
            sample: &sample,
            points: support_grid.as_deref().unwrap_or(&grid),
            bandwidth,
            minimum_local_ess: self.options.minimum_local_ess,
            treatment_count: treatments.len(),
            per_grid: support_grid.is_none(),
            stochastic,
            scalar,
        });
        assumptions.entries.extend(posterior.assumptions.entries);
        assumptions.push(AssumptionRecord {
            assumption: Assumption::ParametricRestriction(ParametricAssumption {
                id: Arc::from("bayesian.response.linear_additive"), description: Arc::from(format!("{family:?} additive outcome mechanism on its link scale; each posterior draw is evaluated on the outcome scale over the empirical covariate distribution; credible intervals use coherent joint draws over the requested grid, without nuisance-distribution uncertainty")),
            }),
            source: AssumptionSource::AlgorithmDefault { algorithm: Arc::from("response.bayesian") },
            scope: AssumptionScope::Estimation, status: AssumptionStatus::Declared,
        });
        let (value, uncertainty) = summary.into_response(
            grid,
            scalar,
            self.options.confidence_level,
            self.options.simultaneous_replicates.is_some(),
        )?;
        Ok(CausalResponse {
            estimand: query.functional.clone(),
            identification_status,
            estimate: ResponseIdentification::PointIdentified(value),
            uncertainty,
            support,
            assumptions,
            provenance_id: Arc::from("estimate.response.bayesian"),
            horizon_identification: None,
            interaction_structurally_zero: matches!(
                &query.functional,
                ResponseFunctional::InterventionResponse { interventions, .. } if interventions.len() > 1
            ),
        })
    }

    fn estimate_bayesian_derivative(
        &self,
        data: &TabularData,
        query: &ResponseQuery,
        identification_status: IdentificationStatus,
        assumptions: AssumptionSet,
        estimator: &crate::BayesianGComputationAte,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<CausalResponse, EstimationError> {
        if estimator.backend != crate::BayesianBackendKind::Laplace
            || estimator.likelihood != antecedent_prob::BayesLikelihood::GaussianIdentity
        {
            return Err(EstimationError::refused_detail(
                antecedent_core::reason_code!("option_not_applicable"),
                antecedent_core::reason_details::bayesian_derivative::BACKEND_NOT_READ,
                "Bayesian derivatives use a Rubin Bayesian bootstrap, not the selected backend or likelihood; only the default Laplace/Gaussian settings are accepted for compatibility",
            ));
        }
        if estimator.prior.is_some() {
            return Err(EstimationError::refused_detail(
                antecedent_core::reason_code!("option_not_applicable"),
                antecedent_core::reason_details::bayesian_derivative::PRIOR_NOT_READ,
                "coefficient priors require a mapping to the Riesz/local-polynomial/GAM parameterization; a linear response prior cannot be silently ignored",
            ));
        }
        query.validate()?;
        if !matches!(
            identification_status,
            IdentificationStatus::NonparametricallyIdentified
                | IdentificationStatus::IdentifiedUnderParametricRestrictions
        ) {
            return Err(EstimationError::IncompatibleEstimand {
                message: "Bayesian derivatives require point identification",
            });
        }
        self.validate(query, identification_status)?;
        let mut assumptions = with_estimation_assumptions(assumptions, &query.functional);
        let level = self.options.confidence_level;
        let draws_n = crate::require_bayesian_n_draws(estimator.n_draws)?;
        let DerivativePosterior {
            value,
            uncertainty,
            support,
            assumption_id,
            assumption_text,
            provenance,
        } = match &query.functional {
            ResponseFunctional::AverageDerivative { .. } => {
                self.average_derivative_posterior(data, &query.functional, level, draws_n, ctx)?
            }
            ResponseFunctional::PointDerivative { .. }
            | ResponseFunctional::DirectionalDerivative { .. }
            | ResponseFunctional::Jacobian { .. } => {
                self.refit_derivative_posterior(data, &query.functional, level, draws_n, ctx)?
            }
            _ => {
                return Err(EstimationError::unsupported("not a derivative functional"));
            }
        };
        assumptions.push(AssumptionRecord {
            assumption: Assumption::ParametricRestriction(ParametricAssumption {
                id: Arc::from(assumption_id),
                description: Arc::from(assumption_text),
            }),
            source: AssumptionSource::AlgorithmDefault {
                algorithm: Arc::from("response.bayesian.derivative"),
            },
            scope: AssumptionScope::Estimation,
            status: AssumptionStatus::Declared,
        });
        Ok(CausalResponse {
            estimand: query.functional.clone(),
            identification_status,
            estimate: ResponseIdentification::PointIdentified(value),
            uncertainty,
            support,
            assumptions,
            provenance_id: Arc::from(provenance),
            horizon_identification: None,
            interaction_structurally_zero: false,
        })
    }

    /// The Rubin Bayesian-bootstrap posterior of the cross-fitted Riesz average derivative.
    fn average_derivative_posterior(
        &self,
        data: &TabularData,
        functional: &ResponseFunctional,
        level: f64,
        draws_n: usize,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<DerivativePosterior, EstimationError> {
        let ResponseFunctional::AverageDerivative { outcome, treatment, weighting } = functional
        else {
            return Err(non_derivative_functional());
        };
        if !matches!(weighting, DerivativeWeighting::Observed) {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "Bayesian ADE currently supports observed-law weighting only",
            ));
        }
        let sample = CompleteSample::read(data, *outcome, &[*treatment], &self.adjustment_set)?;
        let (_, _, support) = antecedent_core::numerical_admission::with_context(ctx, || {
            self.average_derivative(data, *outcome, *treatment, weighting)
        })?;
        // Folds, their training designs and knots are fixed across draws:
        // expanded once here, refit under each draw's weights.
        let folds = antecedent_core::numerical_admission::with_context(ctx, || {
            self.cross_fit_folds_ade(&sample)
        })?;
        // One RNG stream per draw: draws are independent, so they run across
        // the context's thread budget and return in draw order.
        let values = ctx.map_indexed::<_, EstimationError, _>(draws_n, |draw, ctx| {
            if ctx.cancellation.is_cancelled() {
                return Err(EstimationError::unsupported("Bayesian ADE cancelled"));
            }
            let mut rng =
                ctx.rng.stream_for(StreamDomain::Bayesian, (0xADEB_0001_u64 << 32) | draw as u64);
            let weights = bootstrap_weights(sample.len(), &mut rng);
            self.weighted_cross_fitted_ade(&sample, &folds, &weights)
        })?;
        let (mean, lo, hi, sd) = summarize_scalar_draws(&values, level)?;
        Ok(DerivativePosterior {
            value: ResponseValue::Scalar(mean),
            uncertainty: credible_scalar_uncertainty(sd, level, lo, hi, values),
            support,
            assumption_id: "bayesian.derivative.riesz_weighted_cross_fit",
            assumption_text: "Each Rubin Bayesian-bootstrap draw cross-fits the additive-GAM outcome μ and Gaussian treatment law α under Dirichlet(1,...,1)/Exp(1) row weights: every fold refits both nuisances on its weighted training rows and scores its held-out rows with the Riesz ADE φ = ∂_a μ̂_w + α_w (Y − μ̂_w), and the draw is the weighted mean of the held-out scores. This is not a frozen-score reweight of the first-fit φ_i. Held fixed: fold assignment, spline knots, and penalty. Estimator identity stays response.riesz_ade",
            provenance: "estimate.response.riesz_ade",
        })
    }

    /// The Bayesian-bootstrap posterior of a point derivative, directional derivative or
    /// Jacobian: every draw refits the nuisances (point draws rebuild the cross-fitted Kennedy
    /// pseudo-outcome under the draw's row weights, with the caller's fixed bandwidth, never a
    /// data-selected one; GAM draws refit the coefficients with the same continuous weights).
    fn refit_derivative_posterior(
        &self,
        data: &TabularData,
        functional: &ResponseFunctional,
        level: f64,
        draws_n: usize,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<DerivativePosterior, EstimationError> {
        let (point, mut support, provenance) =
            antecedent_core::numerical_admission::with_context(ctx, || {
                self.derivative_baseline(data, functional)
            })?;
        // The Frequentist withheld / bias-corrected notes describe the
        // analytic interval; the draws below supply their own interval and
        // their own disclosure.
        support.warnings.retain(|warning| {
            !matches!(
                warning.code.as_ref(),
                "response.no_derivative_interval_method"
                    | "response.derivative_interval_bias_corrected"
                    | "response.derivative_interval_delta_method"
                    | "response.derivative_interval_fieller"
                    | "response.derivative_interval_unbounded"
            )
        });
        let point_derivative = matches!(functional, ResponseFunctional::PointDerivative { .. });
        let inputs = antecedent_core::numerical_admission::with_context(ctx, || {
            self.derivative_inputs(data, functional, point_derivative)
        })?;
        let n = inputs.samples[0].len();
        let sample_count = inputs.samples.len();
        let draws = self.derivative_draws(functional, &inputs, draws_n, ctx)?;
        let (value, uncertainty) = if point_derivative {
            summarize_point_derivative_draws(&draws, level, &mut support)?
        } else {
            summarize_gam_derivative_draws(&point, draws, sample_count, n, level, draws_n)?
        };
        Ok(DerivativePosterior {
            value,
            uncertainty,
            support,
            assumption_id: "bayesian.derivative.estimator_bootstrap",
            assumption_text: if point_derivative {
                "Dirichlet(1,...,1)/Exp(1) row-weight posterior of the Kennedy-DR point derivative: every draw refits the cross-fitted additive-GAM outcome and Gaussian treatment nuisances on its weighted training folds, rebuilds the pseudo-outcome, and evaluates the weighted local quadratic (posterior mean = reported value) and its robust bias-corrected coordinate at the same caller-fixed bandwidth (local-cubic slope for a first derivative, local-quartic level and curvature otherwise) (quantiles = credible interval, SD = standard_error). Held fixed: the caller bandwidth, fold assignment, spline knots, and penalty. Not a frozen-pseudo-outcome reweight. Estimator identity stays estimate.response.point_derivative"
            } else {
                "Dirichlet(1,...,1)/Exp(1) row-weight posterior of the additive-GAM plug-in gradient: every draw refits the GAM coefficients under the draw's row weights with fixed knots and penalty; the draw spread is inflated around the posterior mean by sqrt(n/(n − edf)) (the row-weight spread is an HC0 sandwich, which understates a fitted-coefficient functional's variance by the fit's leverage; edf is the penalized fit's effective degrees of freedom), and the pointwise band takes exchangeable-rank (type-6) quantiles of the draws. The band inherits the additive-surface restriction and any penalized-spline smoothing bias at the evaluation point; no nuisance-selection uncertainty"
            },
            provenance,
        })
    }

    /// The Frequentist point value, support report and provenance of a derivative functional:
    /// the baseline the posterior draws replace the uncertainty of.
    fn derivative_baseline(
        &self,
        data: &TabularData,
        functional: &ResponseFunctional,
    ) -> Result<(ResponseValue, SupportReport, &'static str), EstimationError> {
        let (value, _, support, provenance) = match functional {
            ResponseFunctional::PointDerivative { outcome, treatment, at, order, scale } => {
                let (value, uncertainty, support) =
                    self.point_derivative(data, *outcome, *treatment, *at, *order, *scale)?;
                (value, uncertainty, support, "estimate.response.point_derivative")
            }
            ResponseFunctional::DirectionalDerivative { outcomes, treatments, at, direction } => {
                let (value, uncertainty, support) =
                    self.directional_derivative(data, outcomes, treatments, at, direction)?;
                (value, uncertainty, support, "estimate.response.gam_derivative")
            }
            ResponseFunctional::Jacobian { outcomes, treatments, at, scale } => {
                let (value, uncertainty, support) =
                    self.jacobian(data, outcomes, treatments, at, *scale)?;
                (value, uncertainty, support, "estimate.response.gam_derivative")
            }
            ResponseFunctional::MeanCurve { .. }
            | ResponseFunctional::AverageDerivative { .. }
            | ResponseFunctional::InterventionResponse { .. } => {
                return Err(non_derivative_functional());
            }
        };
        Ok((value, support, provenance))
    }

    /// The complete samples, bandwidth, cross-fitting folds and plug-in target designs every
    /// draw refits under its own weights. Fold assignment, knots and bases are fixed across
    /// draws: the point route's cross-fitting folds and the GAM routes' plug-in target designs
    /// are expanded once here.
    fn derivative_inputs(
        &self,
        data: &TabularData,
        functional: &ResponseFunctional,
        point_derivative: bool,
    ) -> Result<DerivativeInputs, EstimationError> {
        let (samples, bandwidth) = match functional {
            ResponseFunctional::PointDerivative { outcome, treatment, .. } => {
                let sample =
                    CompleteSample::read(data, *outcome, &[*treatment], &self.adjustment_set)?;
                let bandwidth =
                    self.options.bandwidth.unwrap_or(silverman_bandwidth(&sample.treatments)?);
                (vec![sample], bandwidth)
            }
            ResponseFunctional::DirectionalDerivative { outcomes, treatments, .. }
            | ResponseFunctional::Jacobian { outcomes, treatments, .. } => (
                read_shared_complete_samples(data, outcomes, treatments, &self.adjustment_set)?,
                0.0,
            ),
            ResponseFunctional::MeanCurve { .. }
            | ResponseFunctional::AverageDerivative { .. }
            | ResponseFunctional::InterventionResponse { .. } => {
                return Err(non_derivative_functional());
            }
        };
        let folds = if point_derivative { self.cross_fit_folds(&samples[0])? } else { vec![] };
        // The vector routes already require identical complete rows across outcomes.
        // Every outcome therefore sees the same predictors, basis and draw weights.
        let target_design =
            if point_derivative { None } else { Some(self.outcome_target_design(&samples[0])?) };
        Ok(DerivativeInputs { samples, bandwidth, folds, target_design })
    }

    /// One Bayesian-bootstrap draw per stream, in draw order. Draws are independent, so they
    /// run across the context's thread budget. Each draw yields its point coordinates
    /// (local-quadratic, bias-corrected) or its GAM vector, plus the GAM fits' effective degrees
    /// of freedom for the HC1-type spread correction (`inflate_draws_by_edf`).
    #[allow(
        clippy::too_many_lines,
        reason = "the bounded estimation procedure keeps its related calculations together"
    )]
    fn derivative_draws(
        &self,
        functional: &ResponseFunctional,
        inputs: &DerivativeInputs,
        draws_n: usize,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Vec<DerivativeDraw>, EstimationError> {
        let DerivativeInputs { samples, bandwidth, folds, target_design } = inputs;
        let bandwidth = *bandwidth;
        let n = samples[0].len();
        ctx.map_indexed::<_, EstimationError, _>(draws_n, |draw, ctx| {
            if ctx.cancellation.is_cancelled() {
                return Err(EstimationError::unsupported("Bayesian derivative cancelled"));
            }
            let mut rng =
                ctx.rng.stream_for(StreamDomain::Bayesian, (0xADEB_0002_u64 << 32) | draw as u64);
            let weights = bootstrap_weights(n, &mut rng);
            let prepared = target_design
                .as_ref()
                .map(|design| PreparedFixedWeightedGam::prepare(design, Some(&weights)))
                .transpose()?
                .flatten();
            let mut out = DerivativeDraw {
                scalar: 0.0,
                corrected: 0.0,
                vector: Vec::new(),
                edf: vec![0.0; samples.len()],
            };
            match functional {
                ResponseFunctional::PointDerivative { at, order, scale, .. } => {
                    let pseudo = self
                        .cross_fitted_pseudo_outcome_weighted(&samples[0], folds, Some(&weights))?
                        .values;
                    let p = antecedent_stats::gaussian_local_quadratic_weighted(
                        &samples[0].treatments,
                        &pseudo,
                        *at,
                        bandwidth,
                        &weights,
                    )
                    .map_err(|err| {
                        local_design_refusal(err, &samples[0].treatments, *at, bandwidth)
                    })?;
                    out.scalar = log_scale_draw(p.value, *scale, || {
                        transform_point_derivative(
                            p.value,
                            p.first_derivative,
                            p.second_derivative,
                            *at,
                            *order,
                            *scale,
                        )
                    })?;
                    let c = antecedent_stats::gaussian_local_quadratic_bias_corrected(
                        &samples[0].treatments,
                        &pseudo,
                        *at,
                        bandwidth,
                        Some(&weights),
                    )
                    .map_err(|err| {
                        local_design_refusal(err, &samples[0].treatments, *at, bandwidth)
                    })?;
                    out.corrected = log_scale_draw(c.value, *scale, || {
                        transform_point_derivative(
                            c.value,
                            c.first_derivative,
                            c.second_derivative,
                            *at,
                            *order,
                            *scale,
                        )
                    })?;
                }
                ResponseFunctional::DirectionalDerivative { at, direction, .. } => {
                    for (s, sample) in samples.iter().enumerate() {
                        let fit = Self::fit_outcome_target_with_prepared(
                            sample,
                            target_design.as_ref().expect("GAM target design"),
                            Some(&weights),
                            prepared.as_ref(),
                        )?;
                        out.edf[s] += fit.edf_approx;
                        let gradient = Self::plugin_gradient_only_at_fit(&fit, at)?;
                        out.vector
                            .push(gradient.iter().zip(direction.iter()).map(|(a, b)| a * b).sum());
                    }
                }
                ResponseFunctional::Jacobian { at, scale, .. } => {
                    for (s, sample) in samples.iter().enumerate() {
                        let fit = Self::fit_outcome_target_with_prepared(
                            sample,
                            target_design.as_ref().expect("GAM target design"),
                            Some(&weights),
                            prepared.as_ref(),
                        )?;
                        out.edf[s] += fit.edf_approx;
                        let (level, gradient) = if matches!(
                            scale,
                            antecedent_core::DerivativeScale::Identity
                                | antecedent_core::DerivativeScale::LogTreatment
                        ) {
                            (0.0, Self::plugin_gradient_only_at_fit(&fit, at)?)
                        } else {
                            Self::plugin_gradient_at_fit(&fit, sample, at, Some(&weights))?
                        };
                        for (j, raw) in gradient.into_iter().enumerate() {
                            out.vector.push(transform_derivative(raw, at[j], level, *scale)?);
                        }
                    }
                }
                ResponseFunctional::MeanCurve { .. }
                | ResponseFunctional::AverageDerivative { .. }
                | ResponseFunctional::InterventionResponse { .. } => {
                    return Err(non_derivative_functional());
                }
            }
            Ok(out)
        })
        .map_err(Into::into)
    }

    /// Linear Gaussian design used by Bayesian response and derivative transfer.
    ///
    /// # Errors
    ///
    /// Incomplete rows or a singular design.
    pub fn prepare_linear_response_problem(
        &self,
        data: &TabularData,
        outcome: VariableId,
        treatments: &[VariableId],
    ) -> Result<crate::PreparedBayesianProblem, EstimationError> {
        let sample = CompleteSample::read(data, outcome, treatments, &self.adjustment_set)?;
        let n = sample.len();
        let mut covs: Vec<_> = treatments
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, &id)| (id, &sample.treatment_matrix[i * n..(i + 1) * n]))
            .collect();
        covs.extend(
            self.adjustment_set
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, &sample.adjustment[i * n..(i + 1) * n])),
        );
        let design = antecedent_stats::CompiledDesign::linear_adjustment(
            &sample.treatments,
            &covs,
            &sample.outcome,
            &sample.keep,
        )?;
        Ok(crate::PreparedBayesianProblem {
            target_moments: None,
            design,
            method: Arc::from("response.linear"),
            adjustment_set: self.adjustment_set.clone(),
            active: 1.0,
            control: 0.0,
            overlap: crate::OverlapPolicy::ExplicitOverride,
            coef_names: None,
            unit_ids: None,
            serial_dependence: crate::SerialDependence::Iid,
            preparation: None,
        })
    }
}

/// Posterior mean, equal-tailed credible interval, and SD of a scalar's draws.
///
/// The interval uses *exchangeable-rank* quantiles (Hyndman–Fan type 6: the
/// `p`-quantile sits at rank `p·(D + 1)` of the `D` sorted draws), not the
/// `1 + p·(D − 1)` interpolation of a sample quantile. The reason is what a
/// credible interval built from finitely many draws claims: when the posterior
/// is calibrated the truth is exchangeable with the draws, and the interval
/// between order statistics `r` and `s` then covers it with probability exactly
/// `(s − r)/(D + 1)`, whatever the posterior's shape. Rank `p·(D + 1)` makes
/// that probability the level. The sample-quantile ranks sit about one order
/// statistic inside on each side, which at `D = 200` and a 90% level is about
/// one coverage point (0.890 expected) and at the interactive tier's `D = 64`
/// almost three (0.873); the exchangeable ranks give 0.900 at either count,
/// at the price of an interval that is wider on average by 1% (`D = 200`) or
/// 4% (`D = 64`) than the large-`D` limit. Ranks below 1 or above `D` clamp to
/// the extreme draws, which is the only case where the rule under-covers, and
/// a caller can widen it with more draws.
pub(super) fn summarize_scalar_draws(
    values: &[f64],
    level: f64,
) -> Result<(f64, f64, f64, f64), EstimationError> {
    if values.len() < 2 || values.iter().any(|v| !v.is_finite()) {
        return Err(EstimationError::stats_msg(
            "derivative posterior needs at least two finite draws",
        ));
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mean = if mean.is_finite() {
        mean
    } else {
        antecedent_kernels::numeric::recover_finite_mean(values.iter().copied(), values.len(), mean)
    };
    let sd = antecedent_stats::sample_std(values);
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (lower, upper) = equal_tail_interval_sorted(&sorted, level, QuantileRule::ExchangeableRank);
    Ok((mean, lower, upper, sd))
}

/// Inflate `draws` around their mean by `sqrt(n / (n − edf))`, the
/// degrees-of-freedom correction of a row-weight posterior spread.
///
/// A Dirichlet(1, …, 1) row-weight (Rubin Bayesian-bootstrap) posterior of a
/// fitted-coefficient functional `c'β̂` has, to first order in the weights,
/// the spread of `Σ_i w_i a_i e_i` with `a = B(B'B + λP)⁻¹c` the functional's
/// influence direction and `e` the full-sample residuals: its variance is the
/// HC0 sandwich `Σ_i a_i² e_i²`. Under homoskedastic errors `E[e_i²] =
/// σ²(1 − h_ii)`, so the sandwich understates the sampling variance
/// `σ² Σ a_i²` by the leverage `h_ii` of the rows that carry the functional;
/// replacing each row's leverage by the average `tr(H)/n = edf/n` gives the
/// HC1 factor `n/(n − edf)`, with `edf` the effective degrees of freedom of
/// the penalized fit (the penalty lowers the hat-matrix trace, so the
/// correction is smaller for a smoother fit). The correction is exact when
/// leverage is flat across the rows the functional loads on and conservative
/// when those rows sit at lower-than-average leverage (interior evaluation
/// points of a spline); it does not repair a mis-centred posterior. Its size
/// is bounded by the coefficient-to-row ratio: with the default six-function
/// bases on three columns (`edf ≈ 14`) and 1000 rows the factor is 1.007, so
/// the band widens by under one percent; the correction matters at small
/// samples or wide bases, not here.
pub(super) fn inflate_draws_by_edf(draws: &mut [f64], n: usize, edf: f64) {
    let n = n as f64;
    if draws.len() < 2 || !(edf.is_finite() && edf >= 0.0 && edf < n) {
        return;
    }
    let factor = (n / (n - edf)).sqrt();
    let mean = draws.iter().sum::<f64>() / draws.len() as f64;
    for v in draws {
        *v = mean + (*v - mean) * factor;
    }
}

/// A posterior summary published as scalar uncertainty: `sd` is the posterior standard
/// deviation and `[lo, hi]` the `level` credible interval, tagged so a consumer cannot
/// read either as a frequentist standard error or confidence interval. `draws` is the
/// vector `[lo, hi]` are the quantiles of, retained for re-summarization.
fn credible_scalar_uncertainty(
    sd: f64,
    level: f64,
    lo: f64,
    hi: f64,
    draws: Vec<f64>,
) -> ResponseUncertainty {
    ResponseUncertainty::Scalar {
        standard_error: sd,
        level,
        lower: lo,
        upper: hi,
        interpretation: antecedent_core::IntervalInterpretation::Credible,
        draws: Some(CredibleDraws::scalar(draws)),
    }
}

/// What a Bayesian derivative route hands back for assembly into a response.
struct DerivativePosterior {
    value: ResponseValue,
    uncertainty: ResponseUncertainty,
    support: SupportReport,
    assumption_id: &'static str,
    assumption_text: &'static str,
    provenance: &'static str,
}

/// The pieces of a derivative posterior that stay fixed across draws and are refit under each
/// draw's row weights.
struct DerivativeInputs {
    samples: Vec<CompleteSample>,
    /// The caller's local-polynomial bandwidth (unused by the GAM routes).
    bandwidth: f64,
    /// Cross-fitting folds of the point route (empty for the GAM routes).
    folds: Vec<CrossFitFold>,
    /// Shared plug-in target design of the GAM routes.
    target_design: Option<AdditiveDesign>,
}

/// A draw's transformed derivative on a log-outcome scale, or NaN when the draw's fitted
/// response is not positive: such a draw lies outside the scale's parameter space (the scale
/// presumes a positive response), so it carries no value of the estimand.
fn log_scale_draw(
    response: f64,
    scale: antecedent_core::DerivativeScale,
    transform: impl FnOnce() -> Result<f64, EstimationError>,
) -> Result<f64, EstimationError> {
    if matches!(
        scale,
        antecedent_core::DerivativeScale::LogOutcome | antecedent_core::DerivativeScale::LogLog
    ) && response <= 0.0
    {
        return Ok(f64::NAN);
    }
    transform()
}

/// Value and credible uncertainty of a point derivative from its draws. The reported value is
/// the posterior mean of the local-quadratic estimator; the interval and SD come from the
/// bias-corrected draws on the same weights, and those are the retained draws.
fn summarize_point_derivative_draws(
    draws: &[DerivativeDraw],
    level: f64,
    support: &mut SupportReport,
) -> Result<(ResponseValue, ResponseUncertainty), EstimationError> {
    // A log-outcome scale is defined only where the fitted response is positive, so the
    // posterior is restricted to that region: draws outside it are dropped and disclosed. When
    // they outweigh either tail of the credible interval, the restriction rather than the data
    // would place an end of the interval, and the scale is refused.
    let defined: Vec<&DerivativeDraw> =
        draws.iter().filter(|d| d.scalar.is_finite() && d.corrected.is_finite()).collect();
    let outside = draws.len() - defined.len();
    if outside > 0 {
        #[allow(clippy::cast_precision_loss, reason = "draw counts are far below 2^52")]
        let share = outside as f64 / draws.len() as f64;
        if share > (1.0 - level) / 2.0 {
            return Err(super::transform::non_positive_response(
                "log-outcome derivative scale requires a positive fitted response: more of the \
                 posterior lies at a non-positive response than either tail of the interval",
            ));
        }
        let mut note = Diagnostic::new(
            "response.derivative_posterior_positive_response",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            "the log-outcome derivative posterior is restricted to a positive fitted response, \
             where the scale is defined: draws whose fitted response was not positive were \
             dropped",
        );
        note.fields = Arc::from(vec![(Arc::from("dropped_share"), Arc::from(share.to_string()))]);
        support.warnings.push(note);
    }
    let scalars: Vec<f64> = defined.iter().map(|d| d.scalar).collect();
    let corrected_scalars: Vec<f64> = defined.iter().map(|d| d.corrected).collect();
    let (mean, _, _, _) = summarize_scalar_draws(&scalars, level)?;
    let (corrected_mean, lo, hi, sd) = summarize_scalar_draws(&corrected_scalars, level)?;
    support.warnings.push(bias_corrected_interval_note(true, mean, corrected_mean));
    Ok((
        ResponseValue::Scalar(mean),
        credible_scalar_uncertainty(sd, level, lo, hi, corrected_scalars),
    ))
}

/// Value and pointwise credible band of a directional derivative or Jacobian from its draws,
/// each coordinate's spread inflated by its sample's effective degrees of freedom.
fn summarize_gam_derivative_draws(
    point: &ResponseValue,
    draws: Vec<DerivativeDraw>,
    sample_count: usize,
    n: usize,
    level: f64,
    draws_n: usize,
) -> Result<(ResponseValue, ResponseUncertainty), EstimationError> {
    let mut edf_sum = vec![0.0; sample_count];
    for draw in &draws {
        for (total, edf) in edf_sum.iter_mut().zip(&draw.edf) {
            *total += edf;
        }
    }
    let vectors: Vec<Vec<f64>> = draws.into_iter().map(|d| d.vector).collect();
    let dim = vectors.first().map_or(0, Vec::len);
    let mut means = vec![0.0; dim];
    let mut lower = vec![0.0; dim];
    let mut upper = vec![0.0; dim];
    // Retained per coordinate *after* the edf inflation: the
    // vector the band's quantiles were taken from.
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(dim);
    for j in 0..dim {
        let mut col: Vec<f64> = vectors.iter().map(|row| row[j]).collect();
        // Columns are outcome-major (Jacobian) or one per outcome
        // (directional); either way the outcome index is j·S/dim.
        let edf = edf_sum[j * sample_count / dim] / draws_n as f64;
        inflate_draws_by_edf(&mut col, n, edf);
        let (mean, lo, hi, _) = summarize_scalar_draws(&col, level)?;
        means[j] = mean;
        lower[j] = lo;
        upper[j] = hi;
        columns.push(col);
    }
    let draws = Some(CredibleDraws::columns(draws_n, &columns));
    let value = match point {
        ResponseValue::Jacobian { outcomes, treatments, .. } => ResponseValue::Jacobian {
            outcomes: *outcomes,
            treatments: *treatments,
            values: Arc::from(means),
        },
        _ => ResponseValue::Vector(Arc::from(means)),
    };
    Ok((
        value,
        ResponseUncertainty::PointwiseBand {
            level,
            lower: Arc::from(lower),
            upper: Arc::from(upper),
            interpretation: antecedent_core::IntervalInterpretation::Credible,
            draws,
        },
    ))
}

/// One Bayesian-bootstrap draw of a derivative functional.
struct DerivativeDraw {
    /// Local-quadratic point coordinate (point derivatives).
    scalar: f64,
    /// Robust bias-corrected point coordinate (point derivatives).
    corrected: f64,
    /// Plug-in gradient coordinates (directional derivative / Jacobian).
    vector: Vec<f64>,
    /// Effective degrees of freedom of each sample's GAM fit.
    edf: Vec<f64>,
}

#[cfg(test)]
mod support_site_tests {
    use super::*;

    fn report(status: SupportStatus, labels: Option<Vec<SupportStatus>>) -> SupportReport {
        SupportReport {
            status,
            query_region: SupportRegion { minima: Arc::from([0.0]), maxima: Arc::from([1.0]) },
            diagnostics: Vec::new(),
            warnings: Vec::new(),
            point_status: labels.map(Into::into),
        }
    }

    #[test]
    fn weaken_to_extrapolative_keeps_the_worst_label() {
        use SupportStatus::{Extrapolative, OutsideEmpiricalSupport, Supported, WeakOverlap};
        // A supported or weakly overlapping grid becomes extrapolative.
        let mut mild = report(WeakOverlap, Some(vec![Supported, WeakOverlap]));
        weaken_to_extrapolative(&mut mild, true, 2);
        assert_eq!(mild.status, Extrapolative);
        assert_eq!(mild.point_status.as_deref(), Some(&[Extrapolative, Extrapolative][..]));
        // A coordinate outside the observed range keeps its label and the summary stays worst.
        let mut outside =
            report(OutsideEmpiricalSupport, Some(vec![Supported, OutsideEmpiricalSupport]));
        weaken_to_extrapolative(&mut outside, true, 2);
        assert_eq!(outside.status, OutsideEmpiricalSupport);
        assert_eq!(
            outside.point_status.as_deref(),
            Some(&[Extrapolative, OutsideEmpiricalSupport][..])
        );
        // Without per-grid evidence no per-point label is published.
        let mut scalar = report(Supported, None);
        weaken_to_extrapolative(&mut scalar, false, 3);
        assert_eq!(scalar.status, Extrapolative);
        assert!(scalar.point_status.is_none());
        // Missing evidence stays missing. Weakening must not raise it to extrapolative.
        let mut missing = report(
            SupportStatus::MissingEvidence,
            Some(vec![SupportStatus::MissingEvidence, Extrapolative]),
        );
        weaken_to_extrapolative(&mut missing, true, 2);
        assert_eq!(missing.status, SupportStatus::MissingEvidence);
        assert_eq!(
            missing.point_status.as_deref(),
            Some(&[SupportStatus::MissingEvidence, Extrapolative][..])
        );
    }

    #[test]
    fn weakening_preserves_each_status_and_handles_missing_grid_labels() {
        use SupportStatus::{
            Extrapolative, MissingEvidence, OutsideEmpiricalSupport, Supported, WeakOverlap,
        };
        let statuses =
            [Supported, WeakOverlap, Extrapolative, OutsideEmpiricalSupport, MissingEvidence];
        let expected = |status| match status {
            Supported | WeakOverlap | Extrapolative => Extrapolative,
            OutsideEmpiricalSupport => OutsideEmpiricalSupport,
            MissingEvidence => MissingEvidence,
        };
        for summary in statuses {
            for first in statuses {
                for second in statuses {
                    for per_grid in [false, true] {
                        for label_mode in 0..3 {
                            let labels = match label_mode {
                                0 => None,
                                1 => Some(vec![first]),
                                _ => Some(vec![first, second]),
                            };
                            let mut value = report(summary, labels);
                            weaken_to_extrapolative(&mut value, per_grid, 2);
                            assert_eq!(
                                value.status,
                                expected(summary),
                                "support weakening: summary {summary:?}"
                            );
                            let wanted = if !per_grid {
                                None
                            } else if label_mode == 2 {
                                Some(vec![expected(first), expected(second)])
                            } else {
                                Some(vec![expected(summary); 2])
                            };
                            assert_eq!(
                                value.point_status.as_deref(),
                                wanted.as_deref(),
                                "support weakening: grid {summary:?} {first:?} {second:?} {per_grid} {label_mode}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn site_bayesian_support_is_weakened_never_raised() {
        use SupportStatus::{Extrapolative, OutsideEmpiricalSupport, Supported, WeakOverlap};
        let sample = super::CompleteSample {
            keep: vec![0, 1, 2, 3],
            outcome: vec![0.0; 4],
            treatments: vec![0.0, 1.0, 2.0, 3.0],
            treatment_matrix: vec![0.0, 1.0, 2.0, 3.0],
            adjustment: vec![],
            treatment_cols: 1,
            adjustment_cols: 0,
            raw_cols: 1,
        };
        let ask =
            |points: &[f64], minimum_local_ess: f64, treatment_count: usize, stochastic: bool| {
                bayesian_response_support(&super::BayesianSupportRequest {
                    sample: &sample,
                    points,
                    bandwidth: 1.0,
                    minimum_local_ess,
                    treatment_count,
                    per_grid: true,
                    stochastic,
                    scalar: false,
                })
            };
        let inside = ask(&[1.5], 0.5, 1, false);
        assert_eq!(inside.status, Supported);
        assert_eq!(inside.point_status.as_deref(), Some(&[Supported][..]));
        assert_eq!(ask(&[0.0], 0.5, 1, false).status, Supported);
        assert_eq!(ask(&[3.0], 0.5, 1, false).status, Supported);
        assert_eq!(ask(&[-2.0], 0.5, 1, false).status, OutsideEmpiricalSupport);
        assert_eq!(ask(&[1.5], 1.0e9, 1, false).status, WeakOverlap);
        assert_eq!(ask(&[], 0.5, 1, false).status, SupportStatus::MissingEvidence);
        let missing_dose = ask(&[f64::NAN], 0.5, 1, false);
        assert_eq!(missing_dose.status, SupportStatus::MissingEvidence);
        assert_ne!(missing_dose.status, Supported);
        let joint = super::CompleteSample {
            keep: vec![0, 1],
            outcome: vec![0.0, 0.0],
            treatments: vec![0.0, 1.0],
            treatment_matrix: vec![0.0, 1.0, 2.0, 3.0],
            adjustment: vec![],
            treatment_cols: 2,
            adjustment_cols: 0,
            raw_cols: 2,
        };
        let several = bayesian_response_support(&super::BayesianSupportRequest {
            sample: &joint,
            points: &[0.5],
            bandwidth: 1.0,
            minimum_local_ess: 0.5,
            treatment_count: 2,
            per_grid: true,
            stochastic: false,
            scalar: false,
        });
        assert_eq!(several.status, Extrapolative);
        assert_ne!(several.status, Supported);
        let several_outside = bayesian_response_support(&super::BayesianSupportRequest {
            sample: &joint,
            points: &[-2.0],
            bandwidth: 1.0,
            minimum_local_ess: 0.5,
            treatment_count: 2,
            per_grid: true,
            stochastic: true,
            scalar: false,
        });
        assert_eq!(several_outside.status, OutsideEmpiricalSupport);
        assert_eq!(ask(&[1.5], 0.5, 1, true).status, Extrapolative);
        let wide = super::CompleteSample {
            keep: vec![0, 1, 2, 3],
            outcome: vec![0.0; 4],
            treatments: vec![0.0, 2.0, 4.0, 6.0],
            treatment_matrix: vec![0.0, 2.0, 4.0, 6.0],
            adjustment: vec![],
            treatment_cols: 1,
            adjustment_cols: 0,
            raw_cols: 1,
        };
        let scaled = bayesian_response_support(&super::BayesianSupportRequest {
            sample: &wide,
            points: &[3.0],
            bandwidth: 2.0,
            minimum_local_ess: 0.5,
            treatment_count: 1,
            per_grid: true,
            stochastic: false,
            scalar: false,
        });
        assert_eq!(scaled.status, inside.status);
    }
}

#[cfg(test)]
mod tests {
    use super::{GlmFamily, ResponseGrid, stream_response_grid};

    #[test]
    fn coefficient_columns_follow_indices_and_refuse_missing() {
        use antecedent_prob::{PosteriorDraws, PosteriorQuantityKind, PosteriorSchema};
        let schema = PosteriorSchema {
            quantities: vec![
                PosteriorQuantityKind::Coefficient { index: 1, name: None },
                PosteriorQuantityKind::Coefficient { index: 0, name: None },
            ]
            .into(),
        };
        let draws = PosteriorDraws::from_column_major(schema, 2, vec![3.0, 4.0, 1.0, 2.0]).unwrap();
        let columns = super::posterior_coefficient_columns(&draws, 2).unwrap();
        assert_eq!(
            columns[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![1.0_f64.to_bits(), 2.0_f64.to_bits()]
        );
        assert_eq!(
            columns[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![3.0_f64.to_bits(), 4.0_f64.to_bits()]
        );
        assert!(super::posterior_coefficient_columns(&draws, 3).is_err());
    }

    #[test]
    fn shifted_joint_stochastic_support_keeps_scalar_label() {
        let sample = super::CompleteSample {
            keep: vec![0, 1],
            outcome: vec![0.0, 0.0],
            treatments: vec![0.0, 1.0],
            treatment_matrix: vec![0.0, 1.0, 2.0, 3.0],
            adjustment: vec![],
            treatment_cols: 2,
            adjustment_cols: 0,
            raw_cols: 2,
        };
        let report = super::bayesian_response_support(&super::BayesianSupportRequest {
            sample: &sample,
            points: &[-1.0, 2.0],
            bandwidth: 1.0,
            minimum_local_ess: 1.0,
            treatment_count: 2,
            per_grid: false,
            stochastic: true,
            scalar: true,
        });
        // The shifted point lies outside the observed treatment range, so its support is
        // OutsideEmpiricalSupport; the scalar summary keeps that label rather than raising it
        // to Extrapolative.
        assert_eq!(report.status, super::SupportStatus::OutsideEmpiricalSupport);
        assert_eq!(
            report.point_status.as_deref(),
            Some(&[super::SupportStatus::OutsideEmpiricalSupport][..])
        );
        assert_eq!(report.query_region.minima.len(), 2);
        assert_eq!(report.query_region.maxima.len(), 2);
        assert!(report.warnings.len() >= 2);
    }

    fn one_treatment(treatments: Vec<f64>) -> super::CompleteSample {
        let n = treatments.len();
        super::CompleteSample {
            keep: (0..n).collect(),
            outcome: vec![0.0; n],
            treatment_matrix: treatments.clone(),
            treatments,
            adjustment: vec![],
            treatment_cols: 1,
            adjustment_cols: 0,
            raw_cols: 1,
        }
    }

    fn support<'a>(
        sample: &'a super::CompleteSample,
        points: &'a [f64],
        minimum_local_ess: f64,
        treatment_count: usize,
        per_grid: bool,
        stochastic: bool,
        scalar: bool,
    ) -> super::SupportReport {
        super::bayesian_response_support(&super::BayesianSupportRequest {
            sample,
            points,
            bandwidth: 1.0,
            minimum_local_ess,
            treatment_count,
            per_grid,
            stochastic,
            scalar,
        })
    }

    #[test]
    fn bayesian_response_support_establishes_reduces_and_does_not_raise() {
        use super::SupportStatus::{
            Extrapolative, MissingEvidence, OutsideEmpiricalSupport, Supported, WeakOverlap,
        };
        let sample = one_treatment(vec![0.0, 1.0, 2.0, 3.0]);
        let inside = support(&sample, &[1.5], 0.5, 1, true, false, false);
        assert_eq!(inside.status, Supported);
        assert_eq!(inside.point_status.as_deref(), Some(&[Supported][..]));
        let outside = support(&sample, &[-2.0], 0.5, 1, true, false, false);
        assert_eq!(outside.status, OutsideEmpiricalSupport);
        let weak = support(&sample, &[1.5], 1.0e9, 1, true, false, false);
        assert_eq!(weak.status, WeakOverlap);
        // Doubling the treatments, the query, and the bandwidth leaves the standardized
        // kernel, so the label is unchanged. Crossing the effective-sample threshold changes it.
        let wide = one_treatment(vec![0.0, 2.0, 4.0, 6.0]);
        let scaled = super::bayesian_response_support(&super::BayesianSupportRequest {
            sample: &wide,
            points: &[3.0],
            bandwidth: 2.0,
            minimum_local_ess: 0.5,
            treatment_count: 1,
            per_grid: true,
            stochastic: false,
            scalar: false,
        });
        assert_eq!(scaled.status, inside.status);
        let joint = super::CompleteSample {
            keep: vec![0, 1],
            outcome: vec![0.0, 0.0],
            treatments: vec![0.0, 1.0],
            treatment_matrix: vec![0.0, 1.0, 2.0, 3.0],
            adjustment: vec![],
            treatment_cols: 2,
            adjustment_cols: 0,
            raw_cols: 2,
        };
        let several = support(&joint, &[0.5], 0.5, 2, true, false, false);
        assert_eq!(several.status, Extrapolative);
        assert_ne!(several.status, Supported);
        let several_outside = support(&joint, &[-2.0], 0.5, 2, true, false, false);
        assert_eq!(several_outside.status, OutsideEmpiricalSupport);
        let stochastic = support(&sample, &[1.5], 0.5, 1, true, true, false);
        assert_eq!(stochastic.status, Extrapolative);
        let scalar = support(&sample, &[-2.0], 0.5, 1, false, false, true);
        assert_eq!(scalar.status, OutsideEmpiricalSupport);
        assert_eq!(scalar.point_status.as_deref(), Some(&[OutsideEmpiricalSupport][..]));
        let empty = support(&sample, &[], 0.5, 1, true, false, false);
        assert_eq!(empty.status, MissingEvidence);
        // The observed range is closed. An endpoint stays supported; a non-finite
        // coordinate is missing evidence and is the summary when it is the worst label.
        let lower_end = support(&sample, &[0.0], 0.5, 1, true, false, false);
        let upper_end = support(&sample, &[3.0], 0.5, 1, true, false, false);
        assert_eq!(lower_end.status, Supported);
        assert_eq!(upper_end.status, Supported);
        let missing = support(&sample, &[f64::NAN], 0.5, 1, true, false, false);
        assert_eq!(missing.status, MissingEvidence);
        let mixed = support(&sample, &[1.5, f64::NAN], 0.5, 1, true, false, false);
        assert_eq!(mixed.status, MissingEvidence);
        assert_ne!(mixed.status, Supported);
        // Joint and stochastic weakening do not raise an outside or missing label.
        let joint_missing = support(&joint, &[f64::NAN], 0.5, 2, true, true, false);
        assert_eq!(joint_missing.status, MissingEvidence);
    }

    #[test]
    fn non_gaussian_features_encode_shifted_and_fixed_grid_doses() {
        let sample = super::CompleteSample {
            keep: vec![0, 1],
            outcome: vec![0.0, 0.0],
            treatments: vec![1.0, 2.0],
            treatment_matrix: vec![1.0, 2.0],
            adjustment: vec![5.0, 6.0],
            treatment_cols: 1,
            adjustment_cols: 1,
            raw_cols: 2,
        };
        let matrix = [1.0, 1.0, 1.0, 2.0, 5.0, 6.0];
        let (shifted, count, width, degree) =
            super::non_gaussian_row_features(&sample, &matrix, 3, Some(2.0), 1, &[]).unwrap();
        assert_eq!((count, width, degree), (2, 2, 0));
        assert_eq!(
            shifted.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [3.0_f64, 5.0, 4.0, 6.0].map(f64::to_bits)
        );
        let (fixed, count, width, degree) =
            super::non_gaussian_row_features(&sample, &matrix, 3, None, 1, &[]).unwrap();
        assert_eq!((count, width, degree), (2, 1, 1));
        assert_eq!(
            fixed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [5.0_f64, 6.0].map(f64::to_bits)
        );
        assert!(super::non_gaussian_row_features(&sample, &matrix, 1, None, 1, &[]).is_err());
    }

    #[test]
    fn response_summary_publishes_scalar_and_pointwise_draws_and_enforces_minimum() {
        let columns = vec![vec![1.0, 2.0, 3.0], vec![2.0, 3.0, 4.0]];
        assert!(
            super::BayesianResponseSummary::from_columns(columns.clone(), 3, 0.95, Some(4))
                .is_err()
        );
        let summary =
            super::BayesianResponseSummary::from_columns(columns.clone(), 3, 0.95, None).unwrap();
        let (value, uncertainty) =
            summary.into_response(vec![0.0, 1.0], false, 0.95, false).unwrap();
        assert!(matches!(value, super::ResponseValue::Surface { dimension: 1, .. }));
        assert!(matches!(
            uncertainty,
            super::ResponseUncertainty::PointwiseBand { draws: Some(_), .. }
        ));
        let summary =
            super::BayesianResponseSummary::from_columns(vec![columns[0].clone()], 3, 0.95, None)
                .unwrap();
        let (value, uncertainty) = summary.into_response(vec![0.0], true, 0.95, false).unwrap();
        assert!(matches!(value, super::ResponseValue::Scalar(_)));
        assert!(matches!(uncertainty, super::ResponseUncertainty::Scalar { draws: Some(_), .. }));
    }

    #[test]
    fn bayesian_design_keeps_joint_treatments_before_adjusters() {
        let sample = super::CompleteSample {
            keep: vec![0, 1, 2, 3, 4],
            outcome: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            treatments: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            treatment_matrix: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            adjustment: vec![10.0, 11.0, 12.0, 13.0, 14.0],
            treatment_cols: 2,
            adjustment_cols: 1,
            raw_cols: 3,
        };
        let treatments = [super::VariableId::from_raw(0), super::VariableId::from_raw(1)];
        let adjustment: std::sync::Arc<[super::VariableId]> =
            vec![super::VariableId::from_raw(2)].into();
        let prep =
            super::prepare_bayesian_response_design(&sample, &treatments, &adjustment).unwrap();
        assert_eq!(prep.design.ncols, 4);
        assert_eq!(prep.design.matrix[10].to_bits(), 5.0_f64.to_bits());
        assert_eq!(prep.design.matrix[15].to_bits(), 10.0_f64.to_bits());
        assert_eq!(prep.adjustment_set.as_ref(), adjustment.as_ref());
    }

    #[test]
    fn bayesian_admission_keeps_mean_curve_grid_and_rejects_derivative() {
        use antecedent_core::{
            ContinuousDomain, DerivativeWeighting, GridSpec, ResponseFunctional, VariableId,
        };
        let data =
            antecedent_data::TabularData::from_f64_columns([("a", &[0.0, 1.0][..])]).unwrap();
        let outcome = VariableId::from_raw(1);
        let treatment = VariableId::from_raw(0);
        let functional = ResponseFunctional::MeanCurve {
            outcome,
            treatment: ContinuousDomain::new(treatment, GridSpec::Values(vec![0.0, 1.0].into())),
        };
        let admitted = super::admit_bayesian_response(&data, &functional, &[]).unwrap();
        assert_eq!((admitted.outcome, admitted.treatment), (outcome, treatment));
        assert_eq!(
            admitted.grid.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [0.0_f64, 1.0].map(f64::to_bits)
        );
        assert!(!admitted.scalar && !admitted.stochastic && admitted.support_grid.is_none());
        let derivative = ResponseFunctional::AverageDerivative {
            outcome,
            treatment,
            weighting: DerivativeWeighting::Observed,
        };
        assert!(super::admit_bayesian_response(&data, &derivative, &[]).is_err());
    }

    fn bits(value: f64) -> u64 {
        value.to_bits()
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "a table-driven case list or fixture-heavy check")]
    fn stream_response_grid_keeps_failed_draws_and_matches_the_row_draw_evaluation() {
        // A failed draw stays through the tile and its slot is NaN.
        {
            // Two rows, covariate 0.5 and 1.5. eta = 1 + 2 * dose + 4 * z on the complete draw.
            let coefficients = [1.0_f64, 2.0, 4.0, 5.0, 6.0, 7.0];
            let failed = [false, true];
            let features = [0.5_f64, 1.5];
            let doses = [0.0_f64, 1.0];
            let (columns, summary) = stream_response_grid(
                &ResponseGrid {
                    coefficients: &coefficients,
                    failed_draws: &failed,
                    row_features: &features,
                    row_count: 2,
                    row_width: 1,
                    coordinates: &doses,
                    encoding_degree: 1,
                    family: GlmFamily::GaussianIdentity,
                    average_rows: true,
                },
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            let stored: usize = columns.iter().map(Vec::len).sum();
            assert_eq!(summary.invariant_evaluations, 2);
            assert_eq!(summary.emitted, 2 * 2 * 2);
            assert_eq!(stored, 2 * 2);
            assert!(summary.emitted > u64::try_from(stored).unwrap_or(summary.emitted));
            assert_eq!(columns.len(), 2);
            assert_eq!(bits(columns[0][0]), bits(5.0));
            assert_eq!(bits(columns[1][0]), bits(7.0));
            assert_eq!(columns[0].len(), 2);
            assert!(columns[0][1].is_nan());
            assert!(columns[1][1].is_nan());
        }
        // A failed aligned slot refuses the scalar summary even with two finite draws.
        {
            // The same coefficient draws and two dose worlds used by the joint
            // projection test: world 0 is [1, NaN, 3], world 1 [3, NaN, 7].
            let (columns, _) = stream_response_grid(
                &ResponseGrid {
                    coefficients: &[1.0, 2.0, 0.0, 0.0, 3.0, 4.0],
                    failed_draws: &[false, true, false],
                    row_features: &[],
                    row_count: 1,
                    row_width: 0,
                    coordinates: &[0.0, 1.0],
                    encoding_degree: 1,
                    family: GlmFamily::GaussianIdentity,
                    average_rows: false,
                },
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            assert_eq!(columns.len(), 2);
            for (column, expected) in columns.iter().zip([[1.0, 3.0], [3.0, 7.0]]) {
                assert_eq!(column.len(), 3);
                assert_eq!(bits(column[0]), bits(expected[0]));
                assert!(column[1].is_nan());
                assert_eq!(bits(column[2]), bits(expected[1]));
                assert!(
                    crate::bayesian::summarize_linear_response_draws(column.clone(), 0.95).is_err()
                );
                let (mean, _, _, sd) =
                    crate::bayesian::summarize_linear_response_draws(expected.to_vec(), 0.95)
                        .unwrap();
                assert!((mean - f64::midpoint(expected[0], expected[1])).abs() < 1e-12);
                assert!((sd - (expected[1] - expected[0]) / 2.0_f64.sqrt()).abs() < 1e-12);
            }
        }
        // A complete grid, a link and degree-0 rows match the row-draw evaluation.
        {
            let coefficients = [1.0_f64, 2.0, 4.0, 5.0, 6.0, 7.0];
            let failed = [false, false];
            let features = [0.25_f64];
            let doses = [0.0_f64, 3.0];
            let (columns, summary) = stream_response_grid(
                &ResponseGrid {
                    coefficients: &coefficients,
                    failed_draws: &failed,
                    row_features: &features,
                    row_count: 1,
                    row_width: 1,
                    coordinates: &doses,
                    encoding_degree: 1,
                    family: GlmFamily::GaussianIdentity,
                    average_rows: false,
                },
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            assert_eq!(summary.invariant_evaluations, 2);
            assert_eq!(summary.emitted, 4);
            assert_eq!(bits(columns[0][0]), bits(2.0));
            assert_eq!(bits(columns[0][1]), bits(6.75));
            assert_eq!(bits(columns[1][0]), bits(8.0));
            assert_eq!(bits(columns[1][1]), bits(24.75));

            let link = GlmFamily::BinomialLogit;
            let (linked, _) = stream_response_grid(
                &ResponseGrid {
                    coefficients: &[1.0_f64, 2.0, 4.0],
                    failed_draws: &[false],
                    row_features: &[0.5_f64, 1.5],
                    row_count: 2,
                    row_width: 1,
                    coordinates: &[0.0_f64],
                    encoding_degree: 1,
                    family: link,
                    average_rows: true,
                },
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            let per_row = f64::midpoint(link.mean_from_eta(3.0_f64), link.mean_from_eta(7.0_f64));
            assert_eq!(bits(linked[0][0]), bits(per_row));
            assert_ne!(bits(per_row), bits(link.mean_from_eta(5.0_f64)));

            // Degree 0: the dose column is a row feature (shifted treatment), and a failed draw stays.
            let (shifted, shift_summary) = stream_response_grid(
                &ResponseGrid {
                    coefficients: &[1.0_f64, 2.0, 9.0, 0.0],
                    failed_draws: &[false, true],
                    row_features: &[10.0_f64, 30.0],
                    row_count: 2,
                    row_width: 1,
                    coordinates: &[0.0_f64],
                    encoding_degree: 0,
                    family: GlmFamily::GaussianIdentity,
                    average_rows: true,
                },
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            assert_eq!(shift_summary.invariant_evaluations, 1);
            assert_eq!(shift_summary.emitted, 4);
            assert_eq!(shifted[0].len(), 2);
            assert_eq!(bits(shifted[0][0]), bits(41.0));
            assert!(shifted[0][1].is_nan());
        }
    }
}
