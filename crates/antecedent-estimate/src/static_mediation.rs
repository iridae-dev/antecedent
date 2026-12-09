//! Static additive-linear natural mediation on an identified DAG.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg_attr(
    test,
    allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]
use crate::{
    EffectEstimate, EstimationError, HydrateMapping, HydrateSource, HydrateTarget, OverlapPolicy,
    TemporalMediationEstimate, hydrate_prior,
};
use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
    AssumptionStatus, ExecutionContext, MediationContrast, MediationQuery, ParametricAssumption,
    TargetPopulation, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_prob::{PosteriorQuantityKind, PriorSet};
use antecedent_stats::{FaerBackend, LeastSquaresWorkspace};
use std::sync::Arc;

/// Fit parent regressions and propagate the active–control contrast along all
/// paths (total) or paths avoiding the mediators (natural direct). Their
/// difference is the natural indirect effect under additive linear mechanisms.
/// `extra` are exogenous nuisance covariates used by the native RCC refuter.
///
/// The path-specific identifier certifies the *pure* natural indirect effect
/// `E[Y(a₀, M(a₁))] − E[Y(a₀)]` (treatment at the active level only on edges
/// that start a mediated path). `total − direct` is by definition the *total*
/// natural indirect effect `E[Y(a₁)] − E[Y(a₁, M(a₀))]`. The two agree only
/// without treatment–mediator interaction, which the additive linear
/// mechanisms impose; indirect contrasts record that reliance as the
/// `mediation.no_interaction` assumption.
///
/// # Errors
/// Invalid query/data, unsupported population, singular regression, cancellation.
#[allow(
    clippy::cast_possible_truncation,
    reason = "dense node ids and row indices are u32 by construction, so every index below the graph's node count fits"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one estimation: the row selection, the point fit, the shared bootstrap and the effect assembly"
)]
pub fn estimate_static_mediation(
    data: &TabularData,
    graph: &Dag,
    query: &MediationQuery,
    mut assumptions: AssumptionSet,
    replicates: u32,
    extra: &[VariableId],
    ctx: &ExecutionContext,
) -> Result<TemporalMediationEstimate, EstimationError> {
    query.validate()?;
    if query.target_population != TargetPopulation::AllObserved {
        return Err(EstimationError::refused(
            antecedent_core::reason_code!("population_not_estimable"),
            "static mediation requires AllObserved",
        ));
    }
    let MediationRows { delta, order, columns, extras, rows } =
        MediationRows::new(data, graph, query, extra)?;
    let mut ls_ws = LeastSquaresWorkspace::default();
    let fit = |rows: &[usize],
               ls_ws: &mut LeastSquaresWorkspace|
     -> Result<(f64, f64), EstimationError> {
        propagate(graph, query, delta, &order, |i| {
            if ctx.cancellation.is_cancelled() {
                return Err(EstimationError::unsupported("static mediation cancelled"));
            }
            let parents = graph.parents(DenseNodeId::from_raw(i as u32));
            let p = 1 + parents.len() + extras.len();
            if rows.len() <= p {
                return Err(EstimationError::unsupported("insufficient complete mediation rows"));
            }
            let mut matrix = vec![1.0; rows.len()];
            for parent in parents {
                matrix.extend(rows.iter().map(|&r| columns[parent.as_usize()][r]));
            }
            for column in &extras {
                matrix.extend(rows.iter().map(|&r| column[r]));
            }
            let y: Vec<_> = rows.iter().map(|&r| columns[i][r]).collect();
            let fitted = crate::util::ls_fit(FaerBackend, &matrix, rows.len(), p, &y, ls_ws)?;
            if fitted.rank() < p {
                return Err(EstimationError::unsupported("singular static mediation regression"));
            }
            Ok(fitted.coefficients()[1..=parents.len()].to_vec())
        })
    };
    let contrast = |(total, direct): (f64, f64)| match query.contrast {
        MediationContrast::Total => total,
        MediationContrast::Direct | MediationContrast::NaturalDirect => direct,
        MediationContrast::Mediated | MediationContrast::NaturalIndirect => total - direct,
    };
    let (total, direct) = fit(&rows, &mut ls_ws)?;
    // Shared tolerant bootstrap: a singular or under-determined replicate is a
    // soft failure (counted, the loop continues), cancellation aborts, and more
    // than half failed withholds the SE. Replicate accounting is the real count.
    // Each worker holds one resampled copy of the rows.
    let _gather = crate::util::admit_gather_scratch(
        ctx,
        1,
        std::mem::size_of_val(rows.as_slice()).div_ceil(size_of::<f64>()),
        replicates,
    )?;
    let boot = crate::util::bootstrap_se_with_scratch(
        replicates,
        ctx,
        0x1300_1000,
        rows.len(),
        || (Vec::with_capacity(rows.len()), LeastSquaresWorkspace::default()),
        |(sample, ws), idx| {
            sample.clear();
            sample.extend(idx.iter().map(|&i| rows[i]));
            match fit(sample, ws) {
                Ok(fitted) => Ok(Some(contrast(fitted))),
                Err(_) if ctx.cancellation.is_cancelled() => {
                    Err(EstimationError::unsupported("static mediation cancelled"))
                }
                Err(_) => Ok(None),
            }
        },
    )?;
    assumptions.push(AssumptionRecord {
        assumption:Assumption::ParametricRestriction(ParametricAssumption {
            id:Arc::from("mediation.additive_linear"),
            description:Arc::from("Natural effects use linear additive DAG mechanisms with independent disturbances, no treatment-mediator interactions, and the identified path restriction. Direct/mediated aliases denote natural direct/indirect effects in this model."),
        }), source:AssumptionSource::AlgorithmDefault{algorithm:Arc::from("estimate.mediation.linear")},
        scope:AssumptionScope::Estimation,status:AssumptionStatus::Declared,
    });
    if matches!(query.contrast, MediationContrast::Mediated | MediationContrast::NaturalIndirect) {
        assumptions.push(AssumptionRecord {
            assumption: Assumption::ParametricRestriction(ParametricAssumption {
                id: Arc::from("mediation.no_interaction"),
                description: Arc::from(
                    "The identified functional is the pure natural indirect effect E[Y(a0, M(a1))] - E[Y(a0)]; the estimate is total - direct, the total natural indirect effect E[Y(a1)] - E[Y(a1, M(a0))]. They coincide only without treatment-mediator interaction, which the additive linear mechanisms impose; under interaction the estimate is not the certified quantity.",
                ),
            }),
            source: AssumptionSource::AlgorithmDefault {
                algorithm: Arc::from("estimate.mediation.linear"),
            },
            scope: AssumptionScope::Estimation,
            status: AssumptionStatus::Declared,
        });
    }
    let effect = EffectEstimate::new(
        contrast((total, direct)),
        f64::NAN,
        assumptions,
        OverlapPolicy::ExplicitOverride,
    )
    .with_bootstrap((replicates > 0).then_some(boot));
    Ok(TemporalMediationEstimate {
        effect,
        total: Some(total),
        direct: Some(direct),
        mediated: Some(total - direct),
    })
}

/// The restriction under which `total − direct` is the pure natural indirect effect.
///
/// Identification scope: the path-specific identifier certifies `E[Y(a0, M(a1))] − E[Y(a0)]`,
/// and this estimator computes a different functional of the observed law, `total − direct`
/// (the total natural indirect effect `E[Y(a1)] − E[Y(a1, M(a0))]`), that coincides with it
/// only under this restriction.
#[must_use]
pub fn linear_no_interaction_restriction() -> antecedent_core::AssumptionRecord {
    AssumptionRecord {
        assumption: Assumption::ParametricRestriction(ParametricAssumption {
            id: Arc::from("mediation.linear_no_interaction"),
            description: Arc::from(
                "The natural direct and total effects are computed as products of additive linear parent-regression coefficients along direct and full paths, and the indirect estimate is their difference total - direct, the total natural indirect effect E[Y(a1)] - E[Y(a1, M(a0))], not by evaluating the pure natural indirect effect functional E[Y(a0, M(a1))] - E[Y(a0)] the identifier certifies. They coincide only if the structural mechanisms are additive and linear with no treatment-mediator interaction.",
            ),
        }),
        source: AssumptionSource::AlgorithmDefault {
            algorithm: Arc::from("estimate.mediation.linear"),
        },
        scope: AssumptionScope::Identification,
        status: AssumptionStatus::Declared,
    }
}

/// Mapped prior summaries hydrated independently onto each linear mechanism.
#[derive(Clone, Copy, Debug)]
pub struct MediationPriorBridge<'a> {
    /// Declared hydrate mapping.
    pub mapping: &'a HydrateMapping,
    /// Source posterior quantity kinds (artifact column schema).
    pub quantities: &'a [PosteriorQuantityKind],
    /// Source posterior means, aligned to [`Self::quantities`].
    pub mean: &'a [f64],
    /// Source posterior SDs, aligned to [`Self::quantities`].
    pub sd: &'a [f64],
    /// Source treatment contrast `active − control` recorded on the artifact.
    pub source_contrast: Option<f64>,
}

impl<'a> MediationPriorBridge<'a> {
    /// The source posterior as hydration consumes it (no coefficient covariance: each
    /// mechanism is hydrated from summaries).
    fn source(&self) -> HydrateSource<'a> {
        HydrateSource::summaries(self.quantities, self.mean, self.sd)
            .with_source_contrast(self.source_contrast)
    }
}

/// A static mediation problem: the data, its DAG, the mediation query and any exogenous
/// nuisance covariates the mechanism regressions condition on.
#[derive(Clone, Copy, Debug)]
pub struct StaticMediationProblem<'a> {
    /// Observed table.
    pub data: &'a TabularData,
    /// Identified DAG whose mechanisms are fitted.
    pub graph: &'a Dag,
    /// Mediation query (treatment, mediators, outcome, contrast).
    pub query: &'a MediationQuery,
    /// Exogenous nuisance covariates added to every mechanism regression.
    pub extra: &'a [VariableId],
}

/// Which mechanisms a mapped [`MediationPriorBridge`] may hydrate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BridgeScope {
    /// Every mechanism whose coefficients the mapping binds.
    AllMechanisms,
    /// The outcome mechanism only.
    OutcomeMechanism,
}

/// Bayesian linear natural effects: independent Gaussian mechanism posteriors,
/// then the same additive-linear natural-effect product as [`estimate_static_mediation`].
///
/// A shared coefficient [`PriorSet`] cannot be assigned to both mechanisms.
/// A [`MediationPriorBridge`] hydrates the mapped artifact onto each node that
/// can bind; unbound nodes keep that node's isotropic
/// [`crate::BayesianGComputationAte::prior_scale`].
///
/// # Errors
///
/// Same as [`estimate_static_mediation`], HMC composition, a shared prior, a
/// mapping that binds no mechanism, or a non-finite posterior.
#[allow(
    clippy::cast_possible_truncation,
    reason = "dense node ids and row indices are u32 by construction, so every index below the graph's node count fits"
)]
pub fn estimate_static_mediation_bayesian(
    problem: &StaticMediationProblem<'_>,
    assumptions: AssumptionSet,
    estimator: &crate::BayesianGComputationAte,
    identification: antecedent_core::IdentificationStatus,
    bridge: Option<MediationPriorBridge<'_>>,
    ctx: &ExecutionContext,
) -> Result<(TemporalMediationEstimate, crate::CausalPosterior), EstimationError> {
    estimate_static_mediation_bayesian_impl(
        problem,
        assumptions,
        estimator,
        identification,
        bridge,
        BridgeScope::AllMechanisms,
        ctx,
    )
}

/// Bayesian static mediation with any mapped coefficient prior restricted to
/// the outcome mechanism. Checked high-level mediation routes use this entry
/// point because only the outcome treatment slope defines the natural-direct
/// functional used by the supported transfer contract.
///
/// # Errors
///
/// As [`estimate_static_mediation_bayesian`].
pub fn estimate_static_mediation_bayesian_outcome_prior(
    problem: &StaticMediationProblem<'_>,
    assumptions: AssumptionSet,
    estimator: &crate::BayesianGComputationAte,
    identification: antecedent_core::IdentificationStatus,
    bridge: Option<MediationPriorBridge<'_>>,
    ctx: &ExecutionContext,
) -> Result<(TemporalMediationEstimate, crate::CausalPosterior), EstimationError> {
    estimate_static_mediation_bayesian_impl(
        problem,
        assumptions,
        estimator,
        identification,
        bridge,
        BridgeScope::OutcomeMechanism,
        ctx,
    )
}

fn mediation_mechanism_design(
    node: usize,
    parents: &[DenseNodeId],
    columns: &[Vec<f64>],
    extras: &[Vec<f64>],
    rows: &[usize],
    extra: &[VariableId],
) -> Result<antecedent_stats::CompiledDesign, EstimationError> {
    let i = node;
    let first = parents[0].as_usize();
    let treatment: Vec<f64> = rows.iter().map(|&r| columns[first][r]).collect();
    let mut covs: Vec<(VariableId, Vec<f64>)> = parents
        .iter()
        .skip(1)
        .map(|parent| {
            let id = VariableId::from_raw(parent.raw());
            let col: Vec<f64> = rows.iter().map(|&r| columns[parent.as_usize()][r]).collect();
            (id, col)
        })
        .collect();
    for (k, column) in extras.iter().enumerate() {
        covs.push((extra[k], rows.iter().map(|&r| column[r]).collect()));
    }
    let cov_refs: Vec<(VariableId, &[f64])> =
        covs.iter().map(|(id, col)| (*id, col.as_slice())).collect();
    let y: Vec<f64> = rows.iter().map(|&r| columns[i][r]).collect();
    let design =
        antecedent_stats::CompiledDesign::linear_adjustment(&treatment, &cov_refs, &y, &[])?;
    Ok(design)
}

fn validate_mediation_prior_bindings(
    bridge: Option<MediationPriorBridge<'_>>,
    bound_targets: &std::collections::HashSet<String>,
    hydrated: &[Arc<str>],
) -> Result<(), EstimationError> {
    if let Some(MediationPriorBridge { mapping: HydrateMapping::NamedParameters { pairs }, .. }) =
        bridge
        && let Some((_, target)) = pairs.iter().find(|(_, target)| !bound_targets.contains(target))
    {
        return Err(EstimationError::refused_detail(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::static_mediation_prior::TARGET_UNBOUND,
            format!("mapped prior target `{target}` did not bind any mediation mechanism"),
        ));
    }
    if bridge.is_some() && hydrated.is_empty() {
        return Err(EstimationError::unsupported(
            "mapped prior did not bind any mediation mechanism",
        ));
    }
    Ok(())
}

fn mediation_product_assumption(
    bridge: Option<MediationPriorBridge<'_>>,
    hydrated: &[Arc<str>],
) -> AssumptionRecord {
    AssumptionRecord {
        assumption: Assumption::ParametricRestriction(ParametricAssumption {
            id: Arc::from("mediation.gaussian_product"),
            description: Arc::from(if hydrated.is_empty() {
                "Independent Gaussian linear mechanism posteriors composed into natural effects; no treatment-mediator interaction; empirical complete rows fixed".to_string()
            } else if !matches!(
                bridge,
                Some(MediationPriorBridge { mapping: HydrateMapping::EffectFunctional { .. }, .. })
            ) {
                format!(
                    "Independent Gaussian linear mechanism posteriors composed into natural effects; declared coefficient mapping hydrated onto mechanisms [{}]; unbound coefficients and mechanisms keep isotropic prior_scale",
                    hydrated.iter().map(std::convert::AsRef::as_ref).collect::<Vec<_>>().join(", "),
                )
            } else {
                let implied = match bridge {
                    Some(MediationPriorBridge {
                        mapping: HydrateMapping::EffectFunctional { source_quantity },
                        quantities,
                        mean,
                        ..
                    }) => quantities.iter().zip(mean.iter()).find_map(|(q, m)| match q {
                        PosteriorQuantityKind::Effect { name }
                            if name.as_ref() == source_quantity.as_str() =>
                        {
                            Some(*m)
                        }
                        _ => None,
                    }),
                    _ => None,
                };
                format!(
                    "Independent Gaussian linear mechanism posteriors composed into natural effects; mapped ATE/Δ prior hydrated onto outcome-mechanism [{}]{}; unbound mechanisms keep isotropic prior_scale",
                    hydrated.iter().map(std::convert::AsRef::as_ref).collect::<Vec<_>>().join(", "),
                    implied.map(|m| format!("; implied NDE/ATE mean {m}")).unwrap_or_default(),
                )
            }),
        }),
        source: AssumptionSource::AlgorithmDefault {
            algorithm: Arc::from("estimate.mediation.linear.bayesian"),
        },
        scope: AssumptionScope::Estimation,
        status: AssumptionStatus::Declared,
    }
}

fn compose_mediation_draws(
    graph: &Dag,
    query: &MediationQuery,
    delta: f64,
    order: &[DenseNodeId],
    mechanisms: &[Option<Vec<Vec<f64>>>],
    draws_n: usize,
    ctx: &ExecutionContext,
) -> Result<antecedent_prob::PosteriorDraws, EstimationError> {
    let mut effect = Vec::with_capacity(draws_n);
    let mut totals = Vec::with_capacity(draws_n);
    let mut directs = Vec::with_capacity(draws_n);
    let mut mediated = Vec::with_capacity(draws_n);
    for draw in 0..draws_n {
        if ctx.cancellation.is_cancelled() {
            return Err(EstimationError::unsupported("static mediation cancelled"));
        }
        let (total, direct) = propagate(graph, query, delta, order, |i| {
            mechanisms[i]
                .iter()
                .flatten()
                .map(|coefs| {
                    coefs.get(draw).copied().ok_or_else(|| {
                        EstimationError::stats_msg("mediation mechanism draw is short")
                    })
                })
                .collect()
        })?;
        totals.push(total);
        directs.push(direct);
        mediated.push(total - direct);
        effect.push(match query.contrast {
            MediationContrast::Total => total,
            MediationContrast::Direct | MediationContrast::NaturalDirect => direct,
            MediationContrast::Mediated | MediationContrast::NaturalIndirect => total - direct,
        });
    }
    if effect.iter().any(|v| !v.is_finite()) {
        return Err(EstimationError::stats_msg("mediation mechanism product was non-finite"));
    }
    let n_keep = effect.len();
    let values: Vec<f64> =
        effect.iter().chain(&totals).chain(&directs).chain(&mediated).copied().collect();
    let schema = antecedent_prob::PosteriorSchema {
        quantities: Arc::from([
            antecedent_prob::PosteriorQuantityKind::Effect { name: Arc::from("mediation") },
            antecedent_prob::PosteriorQuantityKind::Scalar { name: Arc::from("total") },
            antecedent_prob::PosteriorQuantityKind::Scalar { name: Arc::from("direct") },
            antecedent_prob::PosteriorQuantityKind::Scalar { name: Arc::from("mediated") },
        ]),
    };
    let draws = antecedent_prob::PosteriorDraws::from_column_major(
        schema,
        n_keep,
        Arc::<[f64]>::from(values),
    )?;
    Ok(draws)
}

#[allow(
    clippy::too_many_lines,
    reason = "hydrate every mechanism prior, then draw and assemble the effect, total, direct and mediated posteriors from the same mechanism fits"
)]
fn estimate_static_mediation_bayesian_impl(
    problem: &StaticMediationProblem<'_>,
    assumptions: AssumptionSet,
    estimator: &crate::BayesianGComputationAte,
    identification: antecedent_core::IdentificationStatus,
    bridge: Option<MediationPriorBridge<'_>>,
    scope: BridgeScope,
    ctx: &ExecutionContext,
) -> Result<(TemporalMediationEstimate, crate::CausalPosterior), EstimationError> {
    let StaticMediationProblem { data, graph, query, extra } = *problem;
    let outcome_prior_only = scope == BridgeScope::OutcomeMechanism;
    crate::bayesian_mediation::require_gaussian_mediation(estimator)?;
    let draws_n = crate::require_bayesian_n_draws(estimator.n_draws)?;
    if estimator.prior.is_some() {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            "Bayesian mediation currently supports isotropic mechanism priors; a shared coefficient prior cannot be assigned to both mechanisms",
        ));
    }
    if bridge.is_some() && !outcome_prior_only {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            "mapped Bayesian mediation priors require outcome-mechanism scope; use the outcome-prior entry point so shared coefficient names cannot hydrate multiple mechanisms",
        ));
    }
    let point = estimate_static_mediation(data, graph, query, assumptions, 0, extra, ctx)?;
    query.validate()?;
    let MediationRows { delta, order, columns, extras, rows } =
        MediationRows::new(data, graph, query, extra)?;
    let n = rows.len();
    let mut mechanisms = vec![None; graph.node_count()];
    let mut ws = crate::BayesianGCompWorkspace::default();
    // Clone, then override: a context rebuilt field by field would drop the
    // fields it does not name.
    let mut mechanism_ctx = ctx.clone();
    mechanism_ctx.admission = ctx.admission();
    mechanism_ctx.adaptive_draws = antecedent_core::AdaptiveDrawBudget::disabled();
    let mut hydrated = Vec::new();
    let mut mechanism_assumptions = AssumptionSet::new();
    let mut bound_targets = std::collections::HashSet::new();
    for &node in &order {
        if ctx.cancellation.is_cancelled() {
            return Err(EstimationError::unsupported("static mediation cancelled"));
        }
        let i = node.as_usize();
        let raw_node = u32::try_from(i)
            .map_err(|_| EstimationError::unsupported("mediation graph node id exceeds u32"))?;
        if i == query.treatment.as_usize() {
            continue;
        }
        let parents = graph.parents(DenseNodeId::from_raw(raw_node));
        if parents.is_empty() {
            continue;
        }
        if n <= 1 + parents.len() + extras.len() {
            return Err(EstimationError::unsupported("insufficient complete mediation rows"));
        }
        let design = mediation_mechanism_design(i, parents, &columns, &extras, &rows, extra)?;
        let schema = data.schema();
        let name_of = |id: VariableId| -> Arc<str> {
            schema
                .get(id)
                .ok()
                .map_or_else(|| Arc::from(format!("var_{}", id.raw())), |v| Arc::clone(&v.name))
        };
        let mut coef_names = vec![Arc::from("intercept")];
        for parent in parents {
            coef_names
                .push(Arc::from(format!("coef_{}", name_of(VariableId::from_raw(parent.raw())))));
        }
        for &id in extra {
            coef_names.push(Arc::from(format!("coef_{}", name_of(id))));
        }
        let treatment_col =
            parents.iter().position(|p| p.raw() == query.treatment.raw()).map(|j| j + 1);
        let prep = crate::PreparedBayesianProblem {
            target_moments: None,
            design,
            method: Arc::from("mediation.linear"),
            adjustment_set: Arc::from([]),
            active: 1.0,
            control: 0.0,
            overlap: OverlapPolicy::ExplicitOverride,
            coef_names: Some(Arc::from(coef_names.clone())),
            unit_ids: None,
            serial_dependence: crate::SerialDependence::Iid,
            preparation: None,
        };
        let mut node_est = estimator.clone();
        node_est.seed = estimator.seed.wrapping_add(i as u64 + 1);
        node_est.n_draws = draws_n;
        // Independent mechanisms must all supply every composed draw.

        // An outcome-scoped bridge hydrates only the outcome prior; every mechanism is still fit.
        let is_outcome = i == query.outcome.as_usize();
        if let Some(bridge) = bridge.filter(|_| !outcome_prior_only || is_outcome)
            && let Some(prior) = hydrate_mechanism_prior(
                bridge,
                &coef_names,
                treatment_col,
                estimator.prior_scale,
                is_outcome,
            )?
        {
            node_est.prior = Some(prior);
            hydrated.push(name_of(VariableId::from_raw(raw_node)));
            bound_targets.extend(coef_names.iter().map(std::string::ToString::to_string));
        }
        let posterior = node_est.fit(
            &prep,
            antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions,
            &mut ws,
            &mechanism_ctx,
        )?;
        // Retain the actual coefficient and residual priors, scoped to the
        // mechanism whose likelihood consumed them (as in temporal composition).
        mechanism_assumptions.entries.extend(posterior.assumptions.entries.iter().cloned().map(
            |mut record| {
                record.scope = AssumptionScope::Variables {
                    variables: Arc::from([VariableId::from_raw(raw_node)]),
                };
                record
            },
        ));
        let mut parent_draws = Vec::with_capacity(parents.len());
        for j in 0..parents.len() {
            parent_draws.push(coefficient_draws(&posterior, j + 1)?);
        }
        mechanisms[i] = Some(parent_draws);
    }
    validate_mediation_prior_bindings(bridge, &bound_targets, &hydrated)?;
    let draws = compose_mediation_draws(graph, query, delta, &order, &mechanisms, draws_n, ctx)?;
    let summaries = draws.summarize();
    let mut posterior_assumptions = point.effect.provenance.assumptions.clone();
    posterior_assumptions.entries.extend(mechanism_assumptions.entries);
    posterior_assumptions.push(mediation_product_assumption(bridge, &hydrated));
    let posterior = crate::CausalPosterior {
        subsampled_out_mass: 0.0,
        unevaluable_mass: 0.0,
        draws,
        summaries,
        identification,
        prior_sensitivity: None,
        conflict_summary: None,
        diagnostics: antecedent_prob::InferenceDiagnostics::analytic("mediation.linear.bayesian"),
        assumptions: posterior_assumptions,
        unidentified_mass: match identification {
            antecedent_core::IdentificationStatus::NotIdentified => 1.0,
            _ => 0.0,
        },
        early_stopped: false,
        treatment_contrast: Some(delta),
        preparation: None,
    };
    let eq = posterior
        .effect_column()
        .ok_or_else(|| EstimationError::stats_msg("mediation posterior missing effect column"))?;
    let mut effect = point.effect.clone();
    effect.ate = posterior.summaries.mean[eq];
    effect.uncertainty.analytic.se = posterior.summaries.sd[eq];
    effect.provenance.assumptions = posterior.assumptions.clone();
    Ok((
        TemporalMediationEstimate {
            effect,
            total: Some(posterior.summaries.mean[1]),
            direct: Some(posterior.summaries.mean[2]),
            mediated: Some(posterior.summaries.mean[3]),
        },
        posterior,
    ))
}

fn hydrate_mechanism_prior(
    bridge: MediationPriorBridge<'_>,
    coef_names: &[Arc<str>],
    treatment_col: Option<usize>,
    prior_scale: f64,
    outcome_mechanism: bool,
) -> Result<Option<PriorSet>, EstimationError> {
    let mut baseline = PriorSet::new();
    baseline.push(antecedent_prob::PriorSpec::GaussianCoefficients(
        antecedent_prob::GaussianCoefficientPrior::isotropic(coef_names.len(), prior_scale),
    ));
    let source = bridge.source();
    let target = HydrateTarget { baseline: &baseline, coef_names, treatment_col };
    match bridge.mapping {
        HydrateMapping::EffectFunctional { .. }
            if !outcome_mechanism || treatment_col.is_none() =>
        {
            return Ok(None);
        }
        HydrateMapping::NamedParameters { pairs } => {
            let names: std::collections::HashSet<&str> =
                coef_names.iter().map(std::convert::AsRef::as_ref).collect();
            let local_pairs: Vec<_> = pairs
                .iter()
                .filter(|(_, target)| names.contains(target.as_str()))
                .cloned()
                .collect();
            if local_pairs.is_empty() {
                return Ok(None);
            }
            return hydrate_prior(
                &HydrateMapping::NamedParameters { pairs: local_pairs },
                &source,
                &target,
            )
            .map(Some);
        }
        HydrateMapping::IdenticalCoefficientSubspace | HydrateMapping::EffectFunctional { .. } => {}
    }
    match hydrate_prior(bridge.mapping, &source, &target) {
        Ok(prior) => Ok(Some(prior)),
        // A banked posterior of another shape does not bind this mechanism; every
        // other failure is a real error.
        Err(EstimationError::PriorDimensionMismatch { .. })
            if matches!(bridge.mapping, HydrateMapping::IdenticalCoefficientSubspace) =>
        {
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

fn coefficient_draws(
    posterior: &crate::CausalPosterior,
    index: usize,
) -> Result<Vec<f64>, EstimationError> {
    let col = posterior
        .draws
        .schema
        .quantities
        .iter()
        .position(|q| {
            matches!(
                q,
                antecedent_prob::PosteriorQuantityKind::Coefficient { index: i, .. } if *i == index
            )
        })
        .ok_or_else(|| EstimationError::stats_msg("mediation posterior missing coefficient"))?;
    Ok(posterior.draws.column(col)?.to_vec())
}

/// Complete-case rows and column values both mediation estimators regress on.
struct MediationRows {
    /// Treatment contrast `active − control`.
    delta: f64,
    /// Topological order of the mediation DAG.
    order: Vec<DenseNodeId>,
    /// One value column per graph node.
    columns: Vec<Vec<f64>>,
    /// Extra adjustment columns entering every mechanism.
    extras: Vec<Vec<f64>>,
    /// Rows valid, unmasked, and finite in every node and extra column.
    rows: Vec<usize>,
}

impl MediationRows {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "dense node ids and row indices are u32 by construction, so every index below the graph's node count fits"
    )]
    fn new(
        data: &TabularData,
        graph: &Dag,
        query: &MediationQuery,
        extra: &[VariableId],
    ) -> Result<Self, EstimationError> {
        let active = crate::adjustment::intervention_f64(&query.active)?;
        let control = crate::adjustment::intervention_f64(&query.control)?;
        let delta = active - control;
        let order = graph
            .topological_order()
            .ok_or_else(|| EstimationError::unsupported("mediation requires a DAG"))?;
        let columns: Vec<_> = (0..graph.node_count())
            .map(|i| data.float64_values(VariableId::from_raw(i as u32)))
            .collect::<Result<_, _>>()?;
        let extras: Vec<_> =
            extra.iter().map(|&id| data.float64_values(id)).collect::<Result<_, _>>()?;
        let validities: Vec<_> = (0..graph.node_count())
            .map(|i| {
                data.column(VariableId::from_raw(i as u32))
                    .map(antecedent_data::ColumnView::validity)
            })
            .collect::<Result<_, _>>()?;
        let rows: Vec<_> = (0..data.row_count())
            .filter(|&r| {
                data.storage().analysis_mask().is_none_or(|mask| mask.is_valid(r))
                    && validities.iter().all(|mask| mask.is_valid(r))
                    && columns.iter().chain(&extras).all(|c| c[r].is_finite())
            })
            .collect();
        // A treatment that took only two values is a binary indicator: a contrast to a third
        // level is a regime the data never visited, and the linear mechanisms would extrapolate
        // it silently. A treatment with more values is a dose on which the linear mechanisms
        // define the effect per unit of treatment.
        let treatment = &columns[query.treatment.raw() as usize];
        let mut observed: Vec<f64> = Vec::with_capacity(3);
        for &r in &rows {
            if !observed.contains(&treatment[r]) {
                observed.push(treatment[r]);
                if observed.len() > 2 {
                    break;
                }
            }
        }
        let unvisited = [control, active].into_iter().find(|level| !observed.contains(level));
        if let (2, Some(level)) = (observed.len(), unvisited) {
            observed.sort_by(f64::total_cmp);
            return Err(EstimationError::refused(
                antecedent_core::reason_code!("arm_not_populated"),
                format!(
                    "the treatment contrast level {level} is not one of the two levels the \
                     binary treatment took ({} and {}), so the mediation mechanisms would \
                     extrapolate a regime the data never visited. Next attempt: contrast the \
                     two observed levels, or collect data that visits the requested level",
                    observed[0], observed[1]
                ),
            ));
        }
        Ok(Self { delta, order, columns, extras, rows })
    }
}

/// Total and mediator-blocked direct effects of the treatment contrast on the outcome.
///
/// Walks `order`; a node's total effect is `Σ_p β_p · total[p]` over its parents, and its
/// direct effect the same sum over `direct` unless the node is a mediator (whose
/// direct-path effect is blocked at zero). `betas(i)` returns node `i`'s parent
/// coefficients, in parent order, for a node with parents. Frequentist and Bayesian
/// mediation share this recursion so both describe the same estimand.
#[allow(
    clippy::cast_possible_truncation,
    reason = "dense node ids and row indices are u32 by construction, so every index below the graph's node count fits"
)]
fn propagate(
    graph: &Dag,
    query: &MediationQuery,
    delta: f64,
    order: &[DenseNodeId],
    mut betas: impl FnMut(usize) -> Result<Vec<f64>, EstimationError>,
) -> Result<(f64, f64), EstimationError> {
    let mut total = vec![0.0; graph.node_count()];
    let mut direct = total.clone();
    total[query.treatment.as_usize()] = delta;
    direct[query.treatment.as_usize()] = delta;
    for &node in order {
        let i = node.as_usize();
        if i == query.treatment.as_usize() {
            continue;
        }
        let parents = graph.parents(node);
        if parents.is_empty() {
            continue;
        }
        let beta = betas(i)?;
        total[i] = parents.iter().zip(&beta).map(|(p, b)| b * total[p.as_usize()]).sum();
        if !query.mediators.contains(&VariableId::from_raw(i as u32)) {
            direct[i] = parents.iter().zip(&beta).map(|(p, b)| b * direct[p.as_usize()]).sum();
        }
    }
    Ok((total[query.outcome.as_usize()], direct[query.outcome.as_usize()]))
}

#[cfg(test)]
mod tests {
    use antecedent_core::StreamDomain;

    use super::*;
    use antecedent_core::{Intervention, Value};

    #[test]
    fn mediation_draw_composition_keeps_joint_draw_alignment() {
        let graph = graph(false);
        let query = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            MediationContrast::Mediated,
        );
        let order = [0, 1, 2, 3].map(DenseNodeId::from_raw);
        let mechanisms = vec![
            None,
            Some(vec![vec![2.0, 3.0]]),
            Some(vec![vec![4.0, 5.0], vec![3.0, 2.0]]),
            None,
        ];
        let draws = compose_mediation_draws(
            &graph,
            &query,
            1.0,
            &order,
            &mechanisms,
            2,
            &ExecutionContext::for_tests(0),
        )
        .unwrap();
        let bits =
            |index| draws.column(index).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(0), [6.0_f64, 6.0].map(f64::to_bits));
        assert_eq!(bits(1), [10.0_f64, 11.0].map(f64::to_bits));
        assert_eq!(bits(2), [4.0_f64, 5.0].map(f64::to_bits));
        assert_eq!(bits(3), [6.0_f64, 6.0].map(f64::to_bits));
    }

    #[test]
    fn mechanism_design_keeps_parent_extra_and_selected_row_order() {
        let columns = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![6.0, 7.0, 8.0, 9.0, 10.0],
            vec![11.0, 12.0, 13.0, 14.0, 15.0],
        ];
        let extras = vec![vec![16.0, 17.0, 18.0, 19.0, 20.0]];
        let parents = [0, 1].map(DenseNodeId::from_raw);
        let design = mediation_mechanism_design(
            2,
            &parents,
            &columns,
            &extras,
            &[1, 3, 4],
            &[VariableId::from_raw(3)],
        )
        .unwrap();
        assert_eq!(design.ncols, 4);
        assert_eq!(design.matrix[3].to_bits(), 2.0_f64.to_bits());
        assert_eq!(design.matrix[6].to_bits(), 7.0_f64.to_bits());
        assert_eq!(design.matrix[9].to_bits(), 17.0_f64.to_bits());
        assert_eq!(design.matrix[11].to_bits(), 20.0_f64.to_bits());
    }

    #[test]
    fn mediation_prior_bindings_require_each_target_and_a_hydrated_mechanism() {
        let mapping =
            HydrateMapping::NamedParameters { pairs: vec![("source".into(), "target".into())] };
        let bridge = MediationPriorBridge {
            mapping: &mapping,
            quantities: &[],
            mean: &[],
            sd: &[],
            source_contrast: None,
        };
        let mut targets = std::collections::HashSet::new();
        assert!(
            validate_mediation_prior_bindings(Some(bridge), &targets, &[Arc::from("outcome")])
                .is_err()
        );
        targets.insert("target".to_owned());
        assert!(validate_mediation_prior_bindings(Some(bridge), &targets, &[]).is_err());
        assert!(
            validate_mediation_prior_bindings(Some(bridge), &targets, &[Arc::from("outcome")])
                .is_ok()
        );
        assert!(validate_mediation_prior_bindings(None, &targets, &[]).is_ok());
    }

    #[test]
    fn mediation_product_assumption_reports_hydration_scope() {
        let parametric = |record: &AssumptionRecord| match &record.assumption {
            Assumption::ParametricRestriction(value) => value.clone(),
            _ => panic!("expected a parametric restriction"),
        };
        let unhydrated = mediation_product_assumption(None, &[]);
        let mapping = HydrateMapping::EffectFunctional { source_quantity: "ate".into() };
        let quantities = [PosteriorQuantityKind::Effect { name: Arc::from("ate") }];
        let bridge = |mean: &'static [f64]| MediationPriorBridge {
            mapping: &mapping,
            quantities: &quantities,
            mean,
            sd: &[0.2],
            source_contrast: None,
        };
        let outcome = mediation_product_assumption(Some(bridge(&[2.5])), &[Arc::from("outcome")]);
        let other_scope =
            mediation_product_assumption(Some(bridge(&[2.5])), &[Arc::from("mediator")]);
        let other_mean =
            mediation_product_assumption(Some(bridge(&[3.5])), &[Arc::from("outcome")]);
        // Every record is the same declared estimation-scope assumption of the same algorithm.
        for record in [&unhydrated, &outcome, &other_scope, &other_mean] {
            assert_eq!(parametric(record).id.as_ref(), "mediation.gaussian_product");
            assert_eq!(record.scope, AssumptionScope::Estimation);
            assert_eq!(record.status, AssumptionStatus::Declared);
            assert!(matches!(&record.source, AssumptionSource::AlgorithmDefault { .. }));
        }
        // The description it reports changes with the hydrated mechanisms and the implied mean.
        let described = |record: &AssumptionRecord| parametric(record).description;
        assert_ne!(described(&unhydrated), described(&outcome));
        assert_ne!(described(&outcome), described(&other_scope));
        assert_ne!(described(&outcome), described(&other_mean));
    }

    fn coefficient_summary(n: usize) -> (Vec<PosteriorQuantityKind>, Vec<f64>, Vec<f64>) {
        let mut kinds: Vec<_> =
            (0..n).map(|index| PosteriorQuantityKind::Coefficient { index, name: None }).collect();
        kinds.push(PosteriorQuantityKind::ResidualVariance);
        (kinds, vec![0.5; n + 1], vec![0.1; n + 1])
    }

    #[test]
    fn equal_width_shared_coefficient_name_requires_outcome_scoped_prior_entry_point() {
        // Both mechanisms have two parent slopes and an intercept. `coef_t` is
        // therefore present in both raw designs, despite representing different
        // likelihood mechanisms.
        let mut t = Vec::new();
        let mut m = Vec::new();
        let mut y = Vec::new();
        let mut z = Vec::new();
        for i in 0..600 {
            let i = f64::from(u32::try_from(i).unwrap());
            let treatment = (i * 0.43).sin();
            let covariate = (i * 0.79).cos();
            let mediator = 0.7 * treatment + 0.25 * covariate + 0.03 * (i * 0.17).sin();
            let outcome =
                1.8 * treatment + 0.6 * mediator + 0.2 * covariate + 0.03 * (i * 0.31).cos();
            t.push(treatment);
            m.push(mediator);
            y.push(outcome);
            z.push(covariate);
        }
        let data = TabularData::from_f64_columns([
            ("t", &t[..]),
            ("m", &m[..]),
            ("y", &y[..]),
            ("z", &z[..]),
        ])
        .unwrap();
        let mut graph = Dag::with_variables(4);
        for (from, to) in [(0, 1), (0, 2), (1, 2), (3, 1)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let query = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            MediationContrast::NaturalDirect,
        );
        let mapping = HydrateMapping::NamedParameters {
            pairs: vec![("source_treatment_slope".into(), "coef_t".into())],
        };
        let quantities = [
            PosteriorQuantityKind::Scalar { name: Arc::from("source_treatment_slope") },
            PosteriorQuantityKind::ResidualVariance,
        ];
        let bridge = MediationPriorBridge {
            mapping: &mapping,
            quantities: &quantities,
            mean: &[1.8, 1.0],
            sd: &[0.05, 0.1],
            source_contrast: None,
        };
        let estimator = crate::BayesianGComputationAte { n_draws: 512, ..Default::default() };
        let ctx = ExecutionContext::for_tests(1941);
        let refused = estimate_static_mediation_bayesian(
            &StaticMediationProblem { data: &data, graph: &graph, query: &query, extra: &[] },
            AssumptionSet::new(),
            &estimator,
            antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions,
            Some(bridge),
            &ctx,
        )
        .unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("mapped Bayesian mediation priors require outcome-mechanism scope"),
            "{refused}"
        );

        let (estimate, posterior) = estimate_static_mediation_bayesian_outcome_prior(
            &StaticMediationProblem { data: &data, graph: &graph, query: &query, extra: &[] },
            AssumptionSet::new(),
            &estimator,
            antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions,
            Some(bridge),
            &ctx,
        )
        .unwrap();
        assert!(
            (estimate.effect.ate - 1.8).abs() < 0.08,
            "direct slope estimate {}",
            estimate.effect.ate
        );
        let has_mediator_prior = posterior.assumptions.entries.iter().any(|record| {
            matches!(&record.assumption, Assumption::PriorRestriction(prior)
                if prior.id.as_ref() == "external_named_prior")
                && matches!(&record.scope, AssumptionScope::Variables { variables }
                    if variables.as_ref() == [VariableId::from_raw(1)])
        });
        let has_outcome_prior = posterior.assumptions.entries.iter().any(|record| {
            matches!(&record.assumption, Assumption::PriorRestriction(prior)
                if prior.id.as_ref() == "external_named_prior")
                && matches!(&record.scope, AssumptionScope::Variables { variables }
                    if variables.as_ref() == [VariableId::from_raw(2)])
        });
        assert!(
            !has_mediator_prior,
            "shared raw coef_t name must not hydrate the mediator mechanism"
        );
        assert!(
            has_outcome_prior,
            "the declared direct-slope prior must reach the outcome mechanism"
        );
    }

    #[test]
    fn prior_of_another_shape_leaves_the_mechanism_unbound_but_other_errors_surface() {
        let names: Vec<Arc<str>> = vec![Arc::from("intercept"), Arc::from("coef_t")];
        let mapping = HydrateMapping::IdenticalCoefficientSubspace;
        // Three banked coefficients cannot describe a two-coefficient mechanism.
        let (quantities, mean, sd) = coefficient_summary(3);
        let bridge = MediationPriorBridge {
            mapping: &mapping,
            quantities: &quantities,
            mean: &mean,
            sd: &sd,
            source_contrast: None,
        };
        assert!(hydrate_mechanism_prior(bridge, &names, Some(1), 1.0, true).unwrap().is_none());
        // The matching shape binds.
        let (quantities, mean, sd) = coefficient_summary(2);
        let bridge = MediationPriorBridge {
            mapping: &mapping,
            quantities: &quantities,
            mean: &mean,
            sd: &sd,
            source_contrast: None,
        };
        assert!(hydrate_mechanism_prior(bridge, &names, Some(1), 1.0, true).unwrap().is_some());
        // A malformed artifact is an error, not an unbound mechanism.
        let short_sd = [0.1];
        let bridge = MediationPriorBridge {
            mapping: &mapping,
            quantities: &quantities,
            mean: &mean,
            sd: &short_sd,
            source_contrast: None,
        };
        assert!(hydrate_mechanism_prior(bridge, &names, Some(1), 1.0, true).is_err());
        // The mismatch is a typed variant carrying both counts.
        let (quantities, ..) = coefficient_summary(3);
        let err = crate::bayesian::hydrate_prior_from_quantity_summaries(
            &quantities,
            &[0.5; 4],
            &[0.1; 4],
            Some(2),
        )
        .unwrap_err();
        assert_eq!(err, EstimationError::PriorDimensionMismatch { posterior: 3, design: 2 });
    }

    /// `w`, `t` independent; `m = 0.6 t + 0.5 w + e`, `y = 0.4 t + 0.5 m + 0.7 w + e`.
    /// `w` confounds the mediator-outcome relation but not `t -> y`.
    fn confounded_mediator(n: usize) -> TabularData {
        let mut rng =
            ExecutionContext::for_tests(5).rng.stream_for(StreamDomain::Estimate, 0x0057_A71C);
        let mut draw = || rng.next_f64() - 0.5;
        let (mut t, mut m, mut y, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            w[i] = draw();
            t[i] = draw();
            m[i] = 0.6 * t[i] + 0.5 * w[i] + 0.3 * draw();
            y[i] = 0.4 * t[i] + 0.5 * m[i] + 0.7 * w[i] + 0.3 * draw();
        }
        TabularData::from_f64_columns([("t", &t[..]), ("m", &m[..]), ("y", &y[..]), ("w", &w[..])])
            .unwrap()
    }

    fn graph(with_confounder: bool) -> Dag {
        let mut dag = Dag::with_variables(4);
        let [t, m, y, w] = [0, 1, 2, 3].map(DenseNodeId::from_raw);
        dag.insert_directed(t, m).unwrap();
        dag.insert_directed(t, y).unwrap();
        dag.insert_directed(m, y).unwrap();
        if with_confounder {
            dag.insert_directed(w, m).unwrap();
            dag.insert_directed(w, y).unwrap();
        }
        dag
    }

    /// The static path regresses every node on its full graph parent set, so a
    /// mediator-outcome confounder that is a graph parent of `m` and `y` is
    /// adjusted in both inference modes (the temporal-path omission does not
    /// exist here). Dropping the `w` edges from the graph
    /// reproduces the omitted-confounder bias, so the check is sensitive.
    #[test]
    fn mediator_outcome_confounder_is_adjusted_in_both_modes() {
        let data = confounded_mediator(20_000);
        let ctx = ExecutionContext::for_tests(3);
        let truths = [0.4 + 0.6 * 0.5, 0.4, 0.6 * 0.5];
        let mut q = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            MediationContrast::NaturalIndirect,
        );
        q.control = Intervention::set(q.treatment, Value::f64(0.0));
        q.active = Intervention::set(q.treatment, Value::f64(1.0));
        let freq =
            estimate_static_mediation(&data, &graph(true), &q, AssumptionSet::new(), 0, &[], &ctx)
                .unwrap();
        let bayes = estimate_static_mediation_bayesian(
            &StaticMediationProblem { data: &data, graph: &graph(true), query: &q, extra: &[] },
            AssumptionSet::new(),
            &crate::BayesianGComputationAte::conjugate(),
            antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions,
            None,
            &ctx,
        )
        .unwrap()
        .0;
        for (label, est) in [("frequentist", &freq), ("bayesian", &bayes)] {
            for (name, got, want) in [
                ("total", est.total.unwrap(), truths[0]),
                ("direct", est.direct.unwrap(), truths[1]),
                ("mediated", est.mediated.unwrap(), truths[2]),
            ] {
                assert!((got - want).abs() < 0.02, "{label} {name}: {got} vs {want}");
            }
        }
        let omitted =
            estimate_static_mediation(&data, &graph(false), &q, AssumptionSet::new(), 0, &[], &ctx)
                .unwrap();
        assert!(
            (omitted.mediated.unwrap() - truths[2]).abs() > 0.1,
            "omitting w must bias the mediated effect, got {}",
            omitted.mediated.unwrap()
        );
    }

    /// The indirect estimate is `total − direct` (the total natural indirect
    /// effect) while the certificate names the pure one; the indirect contrast
    /// records the no-interaction assumption that equates them, in both modes.
    #[test]
    fn indirect_contrast_records_no_interaction_assumption() {
        let data = confounded_mediator(2_000);
        let ctx = ExecutionContext::for_tests(3);
        let declares = |set: &AssumptionSet| {
            set.entries.iter().any(|r| {
                matches!(&r.assumption, Assumption::ParametricRestriction(p)
                    if p.id.as_ref() == "mediation.no_interaction")
            })
        };
        for (contrast, expected) in [
            (MediationContrast::NaturalIndirect, true),
            (MediationContrast::Mediated, true),
            (MediationContrast::NaturalDirect, false),
            (MediationContrast::Total, false),
        ] {
            let q = MediationQuery::binary(
                VariableId::from_raw(0),
                VariableId::from_raw(2),
                [VariableId::from_raw(1)],
                contrast,
            );
            let freq = estimate_static_mediation(
                &data,
                &graph(true),
                &q,
                AssumptionSet::new(),
                0,
                &[],
                &ctx,
            )
            .unwrap();
            assert_eq!(declares(&freq.effect.provenance.assumptions), expected, "{contrast:?}");
        }
        let q = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            MediationContrast::NaturalIndirect,
        );
        let (bayes, posterior) = estimate_static_mediation_bayesian(
            &StaticMediationProblem { data: &data, graph: &graph(true), query: &q, extra: &[] },
            AssumptionSet::new(),
            &crate::BayesianGComputationAte::conjugate(),
            antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions,
            None,
            &ctx,
        )
        .unwrap();
        assert!(declares(&bayes.effect.provenance.assumptions) && declares(&posterior.assumptions));
    }

    /// A rare binary mediator makes some pairs resamples singular (the mediator
    /// is constant); those replicates are counted as failures and the rest still
    /// publish an SE, instead of the first singular replicate aborting the run.
    #[test]
    fn singular_bootstrap_replicates_are_counted_not_fatal() {
        let n = 14u32;
        let t: Vec<f64> = (0..n).map(|i| f64::from(i) / 7.0 - 1.0).collect();
        let m: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i == 3 || i == 10))).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let r = i as usize;
                0.5 * t[r] + 2.0 * m[r] + 0.1 * (f64::from(i) * 1.7).sin()
            })
            .collect();
        let data = TabularData::from_f64_columns([
            ("t", t.as_slice()),
            ("m", m.as_slice()),
            ("y", y.as_slice()),
        ])
        .unwrap();
        let mut graph = Dag::with_variables(3);
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        let query = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            Arc::from([VariableId::from_raw(1)]),
            MediationContrast::NaturalDirect,
        );
        let ctx = ExecutionContext::for_tests(5);
        let out =
            estimate_static_mediation(&data, &graph, &query, AssumptionSet::new(), 60, &[], &ctx)
                .unwrap();
        let ok = out.effect.uncertainty.bootstrap.replicates_ok.unwrap();
        let failed = out.effect.uncertainty.bootstrap.replicates_failed.unwrap();
        assert_eq!(ok + failed, 60);
        assert!(failed > 0, "a constant-mediator resample must be counted as failed");
        assert!(out.effect.se_bootstrap().is_some_and(f64::is_finite));
    }
}

#[cfg(test)]
#[path = "static_mediation_oracle_tests.rs"]
mod oracle_tests;
