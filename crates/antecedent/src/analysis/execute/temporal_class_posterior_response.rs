//! TemporalCpdag/Pag graph-posterior response: class envelope per atom, then policy.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::response_path::{
    mix_response_values, mix_support_reports, response_envelope_from_weighted,
    response_identified_value, response_primary_pair, response_scalar_summary,
};
use super::temporal_path::bare_class_atom;
use super::temporal_posterior_response::dbn_posterior_response_supported;
use super::{
    AcceptedGraph, Arc, AverageEffectQuery, CausalError, CausalQuery, CausalResponse, Diagnostic,
    DiagnosticKind, DiagnosticSeverity, EffectEstimate, EnvelopeRefutation, EnvelopeRefuteAtom,
    EstimationWorkspace, EstimatorId, ExecutionContext, GraphIdentFlag, GraphPosterior,
    GraphPosteriorScope, IdentificationResult, IdentificationStatus, IdentifiedEstimand,
    IdentifierId, Instant, Intervention, OverlapPolicy, PhysicalExecutionPlan,
    PosteriorMassSummary, RefuteSuite, ResponseFunctional, ResponseIdentification, ResponseQuery,
    ResponseUncertainty, ResponseValue, StructuralAggregationPolicy, Study, StudyResult, TableView,
    TabularData, TemporalAtomDesign, TemporalEffectQuery, TemporalRefutation, TimeSeriesData,
    VariableId, identification_status_ok_for_case, provenance_ids,
    push_graph_posterior_structural_aggregation_diagnostic, resolve_posterior_status,
    resolve_structural_aggregation, scalar_identified_set, select_estimand,
};
use crate::result::{StructuralResponseAtom, StructuralResponseMixture, StructuralWeightBasis};

impl super::Study {
    /// Mix TemporalCpdag/Pag posterior atoms through the existing class response envelope.
    #[allow(
        clippy::too_many_lines,
        reason = "the posterior response combines identified atoms and their uncertainty in one execution"
    )]
    pub(super) fn execute_temporal_class_graph_posterior_response(
        &self,
        data: &TimeSeriesData,
        gp: &GraphPosterior,
        query: &ResponseQuery,
        physical: &PhysicalExecutionPlan,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        super::series_weights::refuse_unread_series_weights(
            data,
            "the class graph-posterior response",
        )?;
        let started = Instant::now();
        dbn_posterior_response_supported(query)?;
        query.require_supported_temporal_observation()?;
        let class_tag = temporal_class_posterior_tag(gp.atom_kind())?;
        let (treatment, outcome) = response_primary_pair(&query.functional)?;
        let vars = data.schema().variables().iter().map(|variable| variable.id).collect::<Vec<_>>();
        let budget = self.temporal_validation_budget.clone().unwrap_or_else(|| {
            antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits())
        });
        let inputs = ClassPosteriorInputs { data, gp, query, vars: &vars, ctx, budget: &budget };
        let mapped = self.run_temporal_class_posterior_atoms(&inputs, physical)?;
        let ClassPosteriorFold {
            weighted,
            atoms,
            contributing,
            failed_mass,
            unidentified_mass,
            any_partial,
            primary,
            retained_witnesses,
        } = fold_temporal_class_posterior_atoms(
            mapped,
            self.retain_response_witnesses
                || !matches!(self.settings.refute, RefuteSuite::None)
                || !self.declared.custom_validators.is_empty(),
            &mut budget.clone(),
            ctx,
        )?;
        let (identification, estimand) = primary.ok_or_else(|| CausalError::Compile {
            message: "temporal class graph-posterior response has no evaluable identified atom"
                .into(),
        })?;
        let masses = ClassPosteriorMasses::of(&weighted, gp, (unidentified_mass, failed_mass))?;
        let mixed = Self::mix_temporal_class_posterior_atoms(
            &inputs,
            (&weighted, &atoms, &contributing),
            identification,
            (any_partial, masses),
        )?;
        let ClassPosteriorMix {
            response,
            identification,
            aggregation_policy,
            structural_set,
            conditional,
        } = mixed;
        let (scalar, standard_error) = response_scalar_summary(&response);
        let estimate = EffectEstimate::new(
            scalar,
            standard_error,
            response.assumptions.clone(),
            OverlapPolicy::ExplicitOverride,
        );
        let mut diagnostics =
            class_posterior_diagnostics(class_tag, aggregation_policy, masses, weighted.len() > 1);
        let refutations = self.refute_temporal_class_posterior_response(
            &inputs,
            &weighted,
            aggregation_policy,
            &mut diagnostics,
        )?;
        if !scalar.is_finite() {
            diagnostics.push(Diagnostic::new(
                "estimate.response.no_scalar_summary",
                DiagnosticKind::Scientific,
                DiagnosticSeverity::Info,
                "this response is function-valued or not point identified; the scalar effect \
                 summary is not applicable and the result is carried by the response payload",
            ));
        }
        let mut mixture = class_posterior_mixture(
            atoms,
            masses,
            (structural_set, conditional),
            (unidentified_mass + failed_mass) == 0.0,
        );
        mixture.aggregation_policy = Some(aggregation_policy);
        let algo =
            physical.logical.record.discovery_algorithm.as_deref().unwrap_or("graph_posterior");
        // Same identified-execute tail as the class response. The posterior
        // keeps its provenance strings, refutations, and the study bootstrap
        // count (the class band's `Some(count)` write). No envelope certificate.
        let mut result = self.finish_class_response_tail(super::temporal_path::ClassResponseTail {
            physical,
            identification,
            estimand,
            estimate,
            identifier_id: IdentifierId::GeneralizedAdjustment,
            endpoints: (treatment, outcome),
            envelope: None,
            response,
            structural: mixture,
            diagnostics,
            identify_cached: self.class_posterior_cache_retained(gp),
            bootstrap_replicates: Some(self.settings.bootstrap_replicates),
            started,
            ctx,
            refutations,
            identify_provenance: Some(provenance_ids("discover.graph_posterior", algo)),
            estimate_provenance: Some(provenance_ids(
                "estimate.temporal_class_graph_posterior_response",
                aggregation_policy.as_str(),
            )),
        });
        result.temporal_posterior_witnesses = retained_witnesses;
        Ok(result)
    }

    /// Whether the prepared handle retains an identification for this posterior.
    fn class_posterior_cache_retained(&self, gp: &GraphPosterior) -> bool {
        self.temporal_class_posterior_cache()
            .is_some_and(|cache| cache.graphs.n_samples == gp.n_graphs())
    }

    /// Evaluates each posterior atom through the temporal class response on
    /// the context's workers. An atom the retained envelope marked
    /// unidentified, or whose graph cannot be rebuilt, keeps its mass without
    /// a result; a refusal (`Unsupported`) aborts the response.
    fn run_temporal_class_posterior_atoms(
        &self,
        inputs: &ClassPosteriorInputs<'_>,
        physical: &PhysicalExecutionPlan,
    ) -> Result<Vec<ClassPosteriorAtomRun>, CausalError> {
        let ClassPosteriorInputs { data, gp, query, vars, ctx, budget } = *inputs;
        let _lag_masks = gp.lag_masks().ok_or_else(|| CausalError::Compile {
            message: "temporal class posterior missing per-atom lag masks".into(),
        })?;
        let _max_lag = gp.max_lag().ok_or_else(|| CausalError::Compile {
            message: "temporal class posterior missing max_lag".into(),
        })?;
        // A prepared handle retains one completion envelope per atom for the
        // first requested horizon, keyed by atom position. Atoms the retained
        // envelope marked unidentified keep their mass without re-enumeration,
        // and evaluable atoms reuse their retained proof for that horizon.
        let retained = self
            .temporal_class_posterior_cache()
            .filter(|cache| cache.graphs.n_samples == gp.n_graphs());
        let first_horizon = query.temporal.as_ref().and_then(|spec| spec.horizons.first().copied());
        ctx.map_indexed(gp.n_graphs(), |i, inner| {
            let mut budget = budget.clone();
            let key = u64::try_from(i).map_err(|_| CausalError::Compile {
                message: "temporal class graph-posterior response: too many atoms".into(),
            })?;
            let weight = gp.weights()[i];
            if retained.is_some_and(|cache| {
                cache.graphs.identified.get(i) == Some(&GraphIdentFlag::Unidentified)
            }) {
                return Ok((key, weight, None));
            }
            let retained_atom = retained
                .and_then(|cache| cache.class_atoms.iter().find(|atom| atom.key == key))
                .zip(first_horizon)
                .map(|(atom, horizon)| {
                    Arc::new(crate::analysis::prepared::CachedTemporalClassIdentification {
                        envelope: atom.envelope.clone(),
                        by_horizon: vec![(horizon, atom.envelope.clone())],
                    })
                });
            let Some((graph, _graph_lease)) =
                reconstruct_temporal_class_atom(gp, i, vars, &mut budget, inner)?
            else {
                return Ok((key, weight, None));
            };
            let mut atom_study = self.clone();
            atom_study.graph_posterior = None;
            atom_study.graph = Arc::new(graph);
            atom_study.retain_response_witnesses = self.retain_response_witnesses
                || !matches!(self.settings.refute, RefuteSuite::None)
                || !self.declared.custom_validators.is_empty();
            atom_study.settings.refute = RefuteSuite::None;
            atom_study.declared.custom_validators.clear();
            atom_study.identification =
                retained_atom.map(crate::analysis::IdentificationCache::TemporalClass);
            match atom_study.execute_temporal_class_response_within(
                data,
                query,
                physical,
                &mut budget,
                inner,
            ) {
                Ok(result) => Ok((key, weight, Some(Ok(result)))),
                Err(
                    err @ (CausalError::Unsupported { .. }
                    | CausalError::Resource { .. }
                    | CausalError::Cancelled { .. }),
                ) => Err(err),
                Err(_) => Ok((key, weight, Some(Err(())))),
            }
        })
        .map_err(Into::into)
    }

    /// Mixes the evaluated atoms into the posterior response: the aggregation
    /// policy, the conditional mix and identified set, the resolved status and
    /// the pooled uncertainty.
    fn mix_temporal_class_posterior_atoms(
        inputs: &ClassPosteriorInputs<'_>,
        (weighted, atoms, contributing): ClassPosteriorAtoms<'_>,
        mut identification: IdentificationResult,
        (any_partial, shares): (bool, ClassPosteriorMasses),
    ) -> Result<ClassPosteriorMix, CausalError> {
        let query = inputs.query;
        let refs: Vec<&IdentifiedEstimand> = contributing.iter().collect();
        let aggregation_policy = if refs.is_empty() && any_partial {
            StructuralAggregationPolicy::IdentifiedSetEnvelope
        } else {
            resolve_structural_aggregation(&refs, any_partial)
        };
        let conditional_values = atoms
            .iter()
            .filter_map(|atom| atom.value.clone().map(|value| (atom.weight, value)))
            .collect::<Vec<_>>();
        let PolicyResponseMix { status, estimate, conditional, structural_set, .. } =
            mix_responses_under_policy(
                weighted,
                &conditional_values,
                aggregation_policy,
                (
                    identification.status,
                    PosteriorMassSummary {
                        unidentified: shares.unidentified,
                        failed: shares.failed,
                        ..PosteriorMassSummary::default()
                    },
                ),
            )?;
        identification.status = status;
        let first = &weighted[0].2;
        let uncertainty =
            if weighted.len() == 1 { first.uncertainty.clone() } else { ResponseUncertainty::None };
        let mut assumptions = first.assumptions.clone();
        for (_, _, response) in weighted.iter().skip(1) {
            assumptions.extend_unique(&response.assumptions.entries);
        }
        let response = antecedent_core::CausalResponse {
            estimand: query.functional.clone(),
            identification_status: identification.status,
            estimate,
            uncertainty,
            support: mix_support_reports(
                &weighted.iter().map(|(_, _, response)| &response.support).collect::<Vec<_>>(),
            ),
            assumptions,
            provenance_id: Arc::from("estimate.response.temporal_class_graph_posterior"),
            horizon_identification: first.horizon_identification.as_ref().map(|horizons| {
                horizons
                    .iter()
                    .map(|horizon| antecedent_core::HorizonIdentification {
                        status: identification.status,
                        ..horizon.clone()
                    })
                    .collect()
            }),
            interaction_structurally_zero: first.interaction_structurally_zero,
        };
        identification.status = response.identification_status;
        Ok(ClassPosteriorMix {
            response,
            identification,
            aggregation_policy,
            structural_set,
            conditional,
        })
    }

    /// Runs the Pulse-witness refutation suite for an `InterventionResponse`
    /// when the study refutes, otherwise notes that scalar refuters are skipped.
    fn refute_temporal_class_posterior_response(
        &self,
        inputs: &ClassPosteriorInputs<'_>,
        weighted: &[(u64, f64, CausalResponse)],
        aggregation_policy: StructuralAggregationPolicy,
        diagnostics: &mut Vec<Diagnostic>,
    ) -> Result<Vec<antecedent_validate::RefutationReport>, CausalError> {
        let ClassPosteriorInputs { data, gp, query, vars, ctx, budget } = *inputs;
        if matches!(self.settings.refute, RefuteSuite::None)
            && !self.declared.custom_validators.is_empty()
            && matches!(query.functional, ResponseFunctional::InterventionResponse { .. })
        {
            diagnostics.push(Diagnostic::new(
                "refute.temporal_response.custom_unavailable", DiagnosticKind::Scientific,
                DiagnosticSeverity::Info,
                "scalar custom validators do not check temporal response levels; no custom report was produced",
            ));
            return Ok(Vec::new());
        }
        let is_intervention =
            matches!(query.functional, ResponseFunctional::InterventionResponse { .. });
        let (refutations, refute_diags) = if is_intervention
            && (!matches!(self.settings.refute, RefuteSuite::None)
                || !self.declared.custom_validators.is_empty())
        {
            refute_temporal_class_graph_posterior_intervention(
                self,
                data,
                query,
                GraphPosteriorScope { posterior: gp, vars },
                weighted,
                aggregation_policy,
                budget,
                ctx,
            )?
        } else {
            if !matches!(self.settings.refute, RefuteSuite::None) {
                diagnostics.push(Diagnostic::new(
                    "refute.temporal_response.skipped",
                    DiagnosticKind::Scientific,
                    DiagnosticSeverity::Info,
                    "scalar ATE refuters are not applicable to a function-valued temporal response",
                ));
            }
            (Vec::new(), Vec::new())
        };
        diagnostics.extend(refute_diags);
        Ok(refutations)
    }
}

/// Identified, unidentified and unevaluable shares of the posterior mass.
#[derive(Clone, Copy)]
struct ClassPosteriorMasses {
    identified: f64,
    unidentified: f64,
    failed: f64,
}

impl ClassPosteriorMasses {
    /// The shares of the total posterior weight the evaluated atoms, the
    /// unidentified atoms and the failed estimations hold.
    fn of(
        weighted: &[(u64, f64, CausalResponse)],
        gp: &GraphPosterior,
        (unidentified_mass, failed_mass): (f64, f64),
    ) -> Result<Self, CausalError> {
        let identified_mass = weighted.iter().map(|(_, weight, _)| *weight).sum::<f64>();
        let total_mass = gp.weights().iter().sum::<f64>();
        let shares = crate::result::StructuralMasses::shares(
            identified_mass,
            unidentified_mass,
            failed_mass,
            0.0,
            total_mass,
        )?;
        Ok(Self {
            identified: shares.identified,
            unidentified: shares.unidentified,
            failed: shares.unevaluable,
        })
    }
}

/// The posterior-probability mixture of the class atoms.
fn class_posterior_mixture(
    atoms: Vec<StructuralResponseAtom>,
    masses: ClassPosteriorMasses,
    (structural_set, conditional): (
        Option<antecedent_core::ResponseEnvelope>,
        Option<ResponseValue>,
    ),
    full_mass_scope: bool,
) -> StructuralResponseMixture {
    StructuralResponseMixture {
        weight_basis: StructuralWeightBasis::PosteriorProbability,
        atoms,
        identified_mass: masses.identified,
        unidentified_mass: masses.unidentified,
        unevaluable_mass: masses.failed,
        subsampled_out_mass: 0.0,
        identified_set: structural_set,
        identified_set_interval: None,
        conditional_on_identified: conditional,
        full_mass_scope,
        truncated_atoms: 0,
        aggregation_policy: None,
    }
}

/// The tag a class graph-posterior response names its atoms by, or the
/// refusal when the atoms are not CPDAG or PAG completions.
fn temporal_class_posterior_tag(
    kind: antecedent_discovery::GraphPosteriorAtomKind,
) -> Result<&'static str, CausalError> {
    match kind {
        antecedent_discovery::GraphPosteriorAtomKind::Cpdag => Ok("temporal_cpdag"),
        antecedent_discovery::GraphPosteriorAtomKind::Pag => Ok("temporal_pag"),
        _ => Err(CausalError::Compile {
            message: "temporal class graph-posterior response requires Cpdag or Pag \
                      atom_kind"
                .into(),
        }),
    }
}

/// The diagnostics of a class graph-posterior response before refutation:
/// the evaluation note, the structural aggregation and the withheld band.
fn class_posterior_diagnostics(
    class_tag: &str,
    aggregation_policy: StructuralAggregationPolicy,
    masses: ClassPosteriorMasses,
    multi_atom: bool,
) -> Vec<Diagnostic> {
    let mut diagnostics = vec![Diagnostic::new(
        "estimate.response.temporal_class_graph_posterior",
        DiagnosticKind::Scientific,
        DiagnosticSeverity::Info,
        format!(
            "each {class_tag} posterior atom was evaluated with the existing temporal class \
             response envelope; outer weights are frozen posterior probabilities"
        ),
    )];
    push_graph_posterior_structural_aggregation_diagnostic(
        &mut diagnostics,
        aggregation_policy,
        masses.identified,
        masses.unidentified,
        masses.failed,
        0.0,
    );
    if multi_atom {
        diagnostics.push(Diagnostic::new(
            "estimate.response.graph_posterior.no_uncertainty_method",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            "multi-atom temporal class-posterior response withholds an aggregate band: \
             atom surfaces are mixed by frozen graph weight",
        ));
    }
    diagnostics
}

/// The evaluated responses, structural atoms and contributing estimands the
/// class posterior mix reads.
type ClassPosteriorAtoms<'a> =
    (&'a [(u64, f64, CausalResponse)], &'a [StructuralResponseAtom], &'a [IdentifiedEstimand]);

/// The series, posterior, query and context of a class graph-posterior response.
#[derive(Clone, Copy)]
struct ClassPosteriorInputs<'a> {
    data: &'a TimeSeriesData,
    gp: &'a GraphPosterior,
    query: &'a ResponseQuery,
    vars: &'a [VariableId],
    ctx: &'a ExecutionContext,
    budget: &'a antecedent_core::TemporalBudget,
}

/// One posterior atom's class response run: its key and frozen weight, and
/// the result, absent when it kept its mass without re-estimation, or failed.
type ClassPosteriorAtomRun = (u64, f64, Option<Result<StudyResult, ()>>);

/// The class posterior atoms folded into structural atoms and the evaluated
/// responses, with the unidentified and unevaluable mass.
struct ClassPosteriorFold {
    weighted: Vec<(u64, f64, CausalResponse)>,
    atoms: Vec<StructuralResponseAtom>,
    contributing: Vec<IdentifiedEstimand>,
    failed_mass: f64,
    unidentified_mass: f64,
    any_partial: bool,
    primary: Option<(IdentificationResult, IdentifiedEstimand)>,
    retained_witnesses: Option<Arc<crate::result::TemporalPosteriorWitnessSet>>,
}

/// The mixed class posterior response with the products the structural
/// mixture and diagnostics are built from.
struct ClassPosteriorMix {
    response: CausalResponse,
    identification: IdentificationResult,
    aggregation_policy: StructuralAggregationPolicy,
    structural_set: Option<antecedent_core::ResponseEnvelope>,
    conditional: Option<ResponseValue>,
}

/// Folds each atom's class response into a structural atom, classifying it as
/// unidentified, unevaluable or contributing.
#[allow(
    clippy::too_many_lines,
    reason = "folding atoms retains their responses, masses and admitted witnesses together"
)]
fn fold_temporal_class_posterior_atoms(
    mapped: Vec<ClassPosteriorAtomRun>,
    capture: bool,
    budget: &mut antecedent_core::TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<ClassPosteriorFold, CausalError> {
    let lease = if capture {
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "posterior response witnesses" });
        }
        let count = u64::try_from(mapped.len()).map_err(|_| CausalError::Resource {
            message: "posterior witness count overflow".into(),
        })?;
        budget
            .charge_work(count)
            .map_err(|error| CausalError::Resource { message: error.to_string() })?;
        let bytes = count.checked_mul(512).and_then(|n| n.checked_add(4096)).ok_or_else(|| {
            CausalError::Resource { message: "posterior witness bytes overflow".into() }
        })?;
        if bytes > budget.limits().max_bytes {
            return Err(CausalError::Resource { message: "posterior witness byte limit".into() });
        }
        Some(ctx.acquire_admission(0, bytes).map_err(|error| match error {
            antecedent_core::execution::AdmissionError::Cancelled => {
                CausalError::Cancelled { stage: "posterior response witnesses" }
            }
            other => CausalError::Resource { message: other.to_string() },
        })?)
    } else {
        None
    };
    let mut members = Vec::new();
    if capture {
        members
            .try_reserve_exact(mapped.len())
            .map_err(|error| CausalError::Resource { message: error.to_string() })?;
    }
    let mut fold = ClassPosteriorFold {
        weighted: Vec::new(),
        atoms: Vec::new(),
        contributing: Vec::new(),
        failed_mass: 0.0,
        unidentified_mass: 0.0,
        any_partial: false,
        primary: None,
        retained_witnesses: None,
    };
    for (key, weight, outcome) in mapped {
        match outcome {
            None | Some(Err(())) => {
                fold.unidentified_mass += weight;
                fold.atoms.push(bare_class_atom(key, weight, IdentificationStatus::NotIdentified));
            }
            Some(Ok(mut result)) => {
                let Some(response) = std::mem::take(&mut result.payload).into_response() else {
                    fold.failed_mass += weight;
                    fold.atoms.push(bare_class_atom(key, weight, result.identification.status));
                    continue;
                };
                let Some(value) =
                    response_identified_value(&response).map(collapse_singleton_envelope)
                else {
                    fold.failed_mass += weight;
                    fold.atoms.push(StructuralResponseAtom {
                        response: Some(response),
                        ..bare_class_atom(key, weight, result.identification.status)
                    });
                    continue;
                };
                if capture
                    && let (Some(witnesses), Some(structural)) = (
                        result.temporal_response_witnesses.take(),
                        result.structural_response.take(),
                    )
                {
                    members.push(crate::result::TemporalPosteriorWitnessMember {
                        outer_atom: key,
                        outer_weight: weight,
                        witnesses,
                        structural,
                        _resources: std::mem::take(&mut result.retained_resources),
                    });
                }
                fold.any_partial |= matches!(value, ResponseValue::Envelope(_))
                    || matches!(
                        result.identification.status,
                        IdentificationStatus::PartiallyIdentified
                    ) && !matches!(
                        value,
                        ResponseValue::Scalar(_) | ResponseValue::Surface { .. }
                    );
                if fold.primary.is_none() {
                    fold.primary = Some((result.identification.clone(), result.estimand.clone()));
                }
                let status = result.identification.status;
                fold.contributing.push(result.view.estimand);
                fold.atoms.push(StructuralResponseAtom {
                    response: Some(response.clone()),
                    value: Some(value),
                    ..bare_class_atom(key, weight, status)
                });
                fold.weighted.push((key, weight, response));
            }
        }
    }
    if let Some(lease) = lease {
        fold.retained_witnesses =
            Some(Arc::new(crate::result::TemporalPosteriorWitnessSet { members, _lease: lease }));
    }
    Ok(fold)
}

/// A frozen-weight combination of atom responses as the aggregation policy allows it.
pub(super) struct PolicyResponseMix {
    /// Posterior status after the mass and policy ladder; never promoted.
    pub(super) status: IdentificationStatus,
    pub(super) estimate: ResponseIdentification,
    /// The weighted mean, present only under `SameEstimandWeightedMean` and only
    /// when deferred and bounded mass do not forbid that denominator.
    pub(super) conditional: Option<ResponseValue>,
    /// Denominator of `conditional` when it is published. `NaN` when no quotient is published.
    #[allow(dead_code)]
    pub(super) mass_used: f64,
    /// Range of the atoms' identified values, whatever the policy.
    pub(super) structural_set: Option<antecedent_core::ResponseEnvelope>,
}

/// Combine atom responses under their [`StructuralAggregationPolicy`].
///
/// A scalar or curve mean is formed only when every contributing estimand agrees and is
/// point identified. Disagreeing estimands publish per-atom values (`GraphDependent`);
/// a shared partially identified estimand publishes the identified set. `values` are the
/// atoms' identified values with their weights; `weighted` are the atoms' responses.
pub(super) fn mix_responses_under_policy(
    weighted: &[(u64, f64, CausalResponse)],
    values: &[(f64, ResponseValue)],
    policy: StructuralAggregationPolicy,
    (base_status, mass): (IdentificationStatus, PosteriorMassSummary),
) -> Result<PolicyResponseMix, CausalError> {
    let refs = values.iter().map(|(weight, value)| (*weight, value)).collect::<Vec<_>>();
    let blocks = super::posterior_mass::blocks_renormalization(0.0, usize::from(mass.truncated));
    let mixable = matches!(policy, StructuralAggregationPolicy::SameEstimandWeightedMean)
        && !blocks
        && !refs.is_empty()
        && refs.iter().all(|(_, value)| !matches!(value, ResponseValue::Envelope(_)));
    let conditional = if mixable { Some(mix_response_values(&refs)?) } else { None };
    let denominator: f64 = refs.iter().map(|(weight, _)| *weight).sum();
    let mass_used = super::posterior_mass::reported_mass_used(mixable, denominator, f64::NAN);
    let structural_set =
        union_identified_values(&refs.iter().map(|(_, value)| *value).collect::<Vec<_>>())
            .or_else(|| response_envelope_from_weighted(weighted));
    let status = resolve_posterior_status(base_status, policy, mass);
    let estimate = class_posterior_estimate(
        weighted,
        policy,
        (status == IdentificationStatus::GraphDependent, status),
        (structural_set.as_ref(), conditional.as_ref()),
    )?;
    Ok(PolicyResponseMix { status, estimate, conditional, mass_used, structural_set })
}

/// The status-ladder estimate of the mixed class response: per-atom values
/// when graph dependent, the identified set when set-identified, the mixed
/// value when point identified.
fn class_posterior_estimate(
    weighted: &[(u64, f64, CausalResponse)],
    aggregation_policy: StructuralAggregationPolicy,
    (graph_dependent, status): (bool, IdentificationStatus),
    (structural_set, mixed_value): (
        Option<&antecedent_core::ResponseEnvelope>,
        Option<&ResponseValue>,
    ),
) -> Result<ResponseIdentification, CausalError> {
    let per_atom_values = || {
        weighted
            .iter()
            .filter_map(|(key, _, response)| {
                determinate_response_value(response).map(|value| (*key, value))
            })
            .collect()
    };
    Ok(if graph_dependent {
        ResponseIdentification::GraphDependent(per_atom_values())
    } else if matches!(aggregation_policy, StructuralAggregationPolicy::IdentifiedSetEnvelope)
        || status == IdentificationStatus::PartiallyIdentified
    {
        // A set-identified atom whose set is one point keeps its status and its
        // set: the status ladder never promotes it to point identification.
        ResponseIdentification::PartiallyIdentified(ResponseValue::Envelope(
            structural_set.cloned().ok_or_else(|| CausalError::Compile {
                message: "temporal class graph-posterior identified set missing envelope".into(),
            })?,
        ))
    } else if let Some(value) = mixed_value {
        ResponseIdentification::PointIdentified(value.clone())
    } else {
        ResponseIdentification::GraphDependent(per_atom_values())
    })
}

fn collapse_singleton_envelope(value: ResponseValue) -> ResponseValue {
    let ResponseValue::Envelope(envelope) = &value else {
        return value;
    };
    if envelope.lower.len() != envelope.upper.len()
        || envelope
            .lower
            .iter()
            .zip(envelope.upper.iter())
            .any(|(lo, hi)| lo.to_bits() != hi.to_bits())
    {
        return value;
    }
    ResponseValue::Surface {
        grid: Arc::clone(&envelope.grid),
        dimension: envelope.dimension,
        mean: Arc::clone(&envelope.lower),
    }
}

fn determinate_response_value(response: &CausalResponse) -> Option<ResponseValue> {
    match collapse_singleton_envelope(response_identified_value(response)?) {
        value @ (ResponseValue::Scalar(_)
        | ResponseValue::Surface { .. }
        | ResponseValue::Vector(_)
        | ResponseValue::Jacobian { .. }) => Some(value),
        ResponseValue::Envelope(_) => None,
    }
}

fn union_identified_values(values: &[&ResponseValue]) -> Option<antecedent_core::ResponseEnvelope> {
    let mut envelope: Option<antecedent_core::ResponseEnvelope> = None;
    for value in values {
        let next = match value {
            ResponseValue::Envelope(item) => item.clone(),
            ResponseValue::Surface { grid, dimension, mean } => antecedent_core::ResponseEnvelope {
                grid: Arc::clone(grid),
                dimension: *dimension,
                lower: Arc::clone(mean),
                upper: Arc::clone(mean),
            },
            ResponseValue::Scalar(item) => scalar_identified_set(*item, *item),
            _ => return None,
        };
        envelope = Some(match envelope {
            None => next,
            Some(mut acc) => {
                if acc.grid.as_ref() != next.grid.as_ref()
                    || acc.dimension != next.dimension
                    || acc.lower.len() != next.lower.len()
                {
                    return None;
                }
                let lower = acc
                    .lower
                    .iter()
                    .zip(next.lower.iter())
                    .map(|(a, b)| a.min(*b))
                    .collect::<Vec<_>>();
                let upper = acc
                    .upper
                    .iter()
                    .zip(next.upper.iter())
                    .map(|(a, b)| a.max(*b))
                    .collect::<Vec<_>>();
                acc.lower = Arc::from(lower);
                acc.upper = Arc::from(upper);
                acc
            }
        });
    }
    envelope
}

/// The class envelope of a posterior atom's reconstructed graph for the Pulse
/// witness, or `None` when the atom cannot be rebuilt or identified.
fn identify_posterior_atom_pulse(
    study: &Study,
    (gp, vars): (&GraphPosterior, &[VariableId]),
    i: usize,
    pulse: &TemporalEffectQuery,
    budget: &mut antecedent_core::TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<Option<Arc<crate::analysis::prepared::CachedTemporalClassIdentification>>, CausalError>
{
    let Some((graph, _graph_lease)) = reconstruct_temporal_class_atom(gp, i, vars, budget, ctx)?
    else {
        return Ok(None);
    };
    let mut atom_study = study.clone();
    atom_study.graph_posterior = None;
    atom_study.graph = Arc::new(graph);
    atom_study.query = CausalQuery::TemporalEffect(pulse.clone());
    atom_study.clear_identification();
    match atom_study.identify_temporal_class_within(
        IdentifierId::GeneralizedAdjustment,
        pulse,
        budget,
        ctx,
    ) {
        Ok(bundle) => Ok(Some(bundle)),
        Err(error @ (CausalError::Cancelled { .. } | CausalError::Resource { .. })) => Err(error),
        Err(_) => Ok(None),
    }
}

fn reconstruct_temporal_class_atom(
    gp: &GraphPosterior,
    index: usize,
    variables: &[VariableId],
    budget: &mut antecedent_core::TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<Option<(AcceptedGraph, antecedent_core::execution::AdmissionLease)>, CausalError> {
    use crate::analysis::identification_cache::{
        AdmittedTemporalClassAtom, admitted_temporal_class_atom,
    };
    Ok(admitted_temporal_class_atom(gp, index, variables, budget, ctx)?.map(|atom| match atom {
        AdmittedTemporalClassAtom::Cpdag(graph, lease) => (AcceptedGraph::from(graph), lease),
        AdmittedTemporalClassAtom::Pag(graph, lease) => (AcceptedGraph::from(graph), lease),
    }))
}

fn response_pulse_witness(query: &ResponseQuery) -> Result<TemporalEffectQuery, CausalError> {
    let temporal = query.temporal.as_ref().ok_or_else(|| CausalError::Compile {
        message:
            "temporal class graph-posterior InterventionResponse requires TemporalResponseSpec"
                .into(),
    })?;
    let (treatment, outcome) = response_primary_pair(&query.functional)?;
    let horizon = *temporal.horizons.first().ok_or_else(|| CausalError::Compile {
        message:
            "temporal class graph-posterior InterventionResponse requires at least one horizon"
                .into(),
    })?;
    let active = match &query.functional {
        ResponseFunctional::InterventionResponse { interventions, .. } => {
            interventions.first().cloned().ok_or_else(|| CausalError::Compile {
                message: "InterventionResponse has no intervention coordinate".into(),
            })?
        }
        _ => Intervention::set(treatment, antecedent_core::Value::f64(1.0)),
    };
    Ok(TemporalEffectQuery {
        active,
        ..super::temporal_path::unit_contrast_query(
            temporal,
            (treatment, outcome),
            horizon,
            query.target_population.clone(),
        )
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "the refuter keeps the posterior, temporal data and shared execution budget together"
)]
fn refute_temporal_class_graph_posterior_intervention(
    study: &Study,
    data: &TimeSeriesData,
    query: &ResponseQuery,
    scope: GraphPosteriorScope<'_>,
    weighted: &[(u64, f64, CausalResponse)],
    policy: StructuralAggregationPolicy,
    budget: &antecedent_core::TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<(Vec<antecedent_validate::RefutationReport>, Vec<Diagnostic>), CausalError> {
    let GraphPosteriorScope { posterior: gp, vars } = scope;
    if matches!(policy, StructuralAggregationPolicy::GraphDependentAtoms) {
        return Ok((
            Vec::new(),
            vec![Diagnostic::new(
                "refute.envelope.temporal_class_graph_posterior",
                DiagnosticKind::Scientific,
                DiagnosticSeverity::Info,
                "outer scalar mix skipped because StructuralAggregationPolicy is \
                 graph_dependent_atoms — per-atom class envelopes are retained",
            )],
        ));
    }
    let pulse = response_pulse_witness(query)?;
    let _lag_masks = gp.lag_masks().ok_or_else(|| CausalError::Compile {
        message: "temporal class posterior missing per-atom lag masks".into(),
    })?;
    let _max_lag = gp.max_lag().ok_or_else(|| CausalError::Compile {
        message: "temporal class posterior missing max_lag".into(),
    })?;
    let mut budget = budget.clone();
    let mut refute_atoms = Vec::new();
    for (key, weight, _) in weighted {
        let i = usize::try_from(*key).map_err(|_| CausalError::Compile {
            message: "temporal class graph-posterior IR refuter: atom key overflow".into(),
        })?;
        let Some(bundle) =
            identify_posterior_atom_pulse(study, (gp, vars), i, &pulse, &mut budget, ctx)?
        else {
            continue;
        };
        for (case_index, (case, indexer)) in
            bundle.envelope.envelope.cases.iter().zip(bundle.envelope.indexers.iter()).enumerate()
        {
            if !identification_status_ok_for_case(case.result.status)
                || case.result.estimands.is_empty()
            {
                continue;
            }
            let Ok(estimand) = select_estimand(&case.result, EstimatorId::TemporalLinearAdjustment)
            else {
                continue;
            };
            let Ok(design) = TemporalAtomDesign::linear(
                data,
                &estimand,
                &pulse,
                indexer,
                study.declared.split.as_ref(),
                ctx,
            ) else {
                continue;
            };
            refute_atoms.push(EnvelopeRefuteAtom {
                key: (*key << 32) | u64::try_from(case_index).unwrap_or(u64::MAX),
                weight: *weight * case.weight.0,
                estimand,
                indexer: Some(indexer.clone()),
                original: design.effect_estimate(case.result.required_assumptions.clone()),
            });
        }
    }
    if refute_atoms.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let tabular = TabularData::new(data.storage().clone());
    let ate = AverageEffectQuery::binary_ate(pulse.treatment, pulse.outcome);
    let (reports, mut notes) = EnvelopeRefutation {
        data: &tabular,
        query: &ate,
        suite: study.settings.refute,
        estimator: EstimatorId::TemporalLinearAdjustment.as_str(),
        custom: &study.declared.custom_validators,
        temporal: Some(TemporalRefutation {
            query: &pulse,
            split: study.declared.split.as_ref(),
            time_index: data.time_index(),
            gaps: false,
        }),
    }
    .run(&refute_atoms, &mut EstimationWorkspace::default(), ctx)?;
    notes.insert(
        0,
        Diagnostic::new(
            "refute.envelope.temporal_class_graph_posterior",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Info,
            "InterventionResponse cheap/full run the TemporalDag Pulse-native suite on each \
             contributing class-posterior atom against that atom's own Pulse witness and mix \
             by frozen graph weight; the mixed check passes only if every atom passes",
        ),
    );
    Ok((reports, notes))
}

#[cfg(test)]
mod response_shape_tests {
    use super::*;

    #[test]
    fn singleton_class_envelopes_mix_as_surfaces_not_scalar_effects() {
        let envelope = antecedent_core::ResponseEnvelope {
            grid: Arc::from([1.0]),
            dimension: 1,
            lower: Arc::from([12.0]),
            upper: Arc::from([12.0]),
        };
        let first = collapse_singleton_envelope(ResponseValue::Envelope(envelope.clone()));
        let second = collapse_singleton_envelope(ResponseValue::Envelope(envelope));
        let mixed = mix_response_values(&[(0.25, &first), (0.75, &second)]).unwrap();
        match mixed {
            ResponseValue::Surface { dimension, mean, .. } => {
                assert_eq!(dimension, 1);
                assert_eq!(mean.as_ref(), &[12.0]);
            }
            other => panic!("singleton response level must retain its surface shape: {other:?}"),
        }
    }

    fn atom_response(value: ResponseValue) -> CausalResponse {
        use antecedent_core::{SupportRegion, SupportReport, SupportStatus};
        CausalResponse {
            estimand: ResponseFunctional::InterventionResponse {
                outcome: VariableId::from_raw(1),
                interventions: Arc::from([]),
            },
            identification_status: IdentificationStatus::NonparametricallyIdentified,
            estimate: ResponseIdentification::PointIdentified(value),
            uncertainty: ResponseUncertainty::None,
            support: SupportReport {
                status: SupportStatus::Supported,
                query_region: SupportRegion { minima: Arc::from([0.0]), maxima: Arc::from([1.0]) },
                diagnostics: Vec::new(),
                warnings: Vec::new(),
                point_status: None,
            },
            assumptions: antecedent_core::AssumptionSet::default(),
            provenance_id: Arc::from("test"),
            horizon_identification: None,
            interaction_structurally_zero: false,
        }
    }

    type TwoAtoms = (Vec<(u64, f64, CausalResponse)>, Vec<(f64, ResponseValue)>);

    fn two_atoms() -> TwoAtoms {
        let weighted = vec![
            (1, 0.5, atom_response(ResponseValue::Scalar(2.0))),
            (2, 0.5, atom_response(ResponseValue::Scalar(4.0))),
        ];
        let values = vec![(0.5, ResponseValue::Scalar(2.0)), (0.5, ResponseValue::Scalar(4.0))];
        (weighted, values)
    }

    #[test]
    fn the_aggregation_policy_decides_the_status_and_publication_of_two_atoms() {
        // agreeing estimands publish the weighted mean
        {
            let (weighted, values) = two_atoms();
            let mix = mix_responses_under_policy(
                &weighted,
                &values,
                StructuralAggregationPolicy::SameEstimandWeightedMean,
                (
                    IdentificationStatus::NonparametricallyIdentified,
                    PosteriorMassSummary::default(),
                ),
            )
            .unwrap();
            assert_eq!(mix.status, IdentificationStatus::NonparametricallyIdentified);
            assert_eq!(mix.conditional, Some(ResponseValue::Scalar(3.0)));
            assert_eq!(
                mix.estimate,
                ResponseIdentification::PointIdentified(ResponseValue::Scalar(3.0))
            );
        }

        // disagreeing estimands withhold the mean and publish per-atom values
        {
            let (weighted, values) = two_atoms();
            let mix = mix_responses_under_policy(
                &weighted,
                &values,
                StructuralAggregationPolicy::GraphDependentAtoms,
                (
                    IdentificationStatus::NonparametricallyIdentified,
                    PosteriorMassSummary::default(),
                ),
            )
            .unwrap();
            assert_eq!(mix.status, IdentificationStatus::GraphDependent);
            assert!(mix.conditional.is_none());
            let ResponseIdentification::GraphDependent(per_atom) = &mix.estimate else {
                panic!("a disagreeing mixture must publish per-atom values");
            };
            assert_eq!(per_atom.len(), 2);
            let set = mix.structural_set.expect("the atoms' range is still reported");
            assert_eq!((set.lower[0], set.upper[0]), (2.0, 4.0));
        }

        // a shared set-identified estimand is demoted and published as a set
        {
            let (weighted, values) = two_atoms();
            let mix = mix_responses_under_policy(
                &weighted,
                &values,
                StructuralAggregationPolicy::IdentifiedSetEnvelope,
                (
                    IdentificationStatus::NonparametricallyIdentified,
                    PosteriorMassSummary::default(),
                ),
            )
            .unwrap();
            assert_eq!(mix.status, IdentificationStatus::PartiallyIdentified);
            assert!(mix.conditional.is_none());
            assert!(matches!(
                mix.estimate,
                ResponseIdentification::PartiallyIdentified(ResponseValue::Envelope(_))
            ));
        }
    }
}
