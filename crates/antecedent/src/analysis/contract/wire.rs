//! Wire sections of the contract body and its identification slots.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(
    clippy::wildcard_imports,
    reason = "the contract module is split by concern and these files share its imports and private items"
)]
use super::*;

pub(super) fn executed_scalar(result: &StudyResult) -> Option<f64> {
    if result.response().is_some() {
        return None;
    }
    let scalar = result.effect();
    scalar.is_finite().then_some(scalar)
}

/// The window namespace of a mediation under a temporal ADMG or PAG.
pub(crate) fn window_namespace(
    study: &Study,
    budget: &mut antecedent_core::TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<Option<AdmittedWindowNamespace>, CausalError> {
    let (DataInput::Temporal(series) | DataInput::Event(series)) = &study.data else {
        return Ok(None);
    };
    let count = u32::try_from(series.schema().len())
        .map_err(|_| CausalError::Resource { message: "series schema overflow".into() })?;
    let nodes = if let Some(nodes) =
        crate::analysis::execute::dbn_route_window_namespace(study, budget, ctx)?
    {
        Some(nodes)
    } else if let Some(nodes) =
        crate::analysis::execute::temporal_admg_posterior_window_namespace(study, budget, ctx)?
    {
        Some(nodes)
    } else {
        match crate::analysis::execute::mediation_window_namespace(
            study.graph.graph_ref(),
            &study.query,
            count,
            budget,
            ctx,
        ) {
            Ok(nodes) => nodes,
            Err(e @ (CausalError::Cancelled { .. } | CausalError::Resource { .. })) => {
                return Err(e);
            }
            Err(_) => None,
        }
    };
    Ok(nodes.map(|nodes| AdmittedWindowNamespace {
        entries: nodes
            .nodes
            .into_iter()
            .map(|(variable, offset)| HorizonAdjustmentNodeWire { variable, offset })
            .collect(),
        _lease: nodes.lease,
    }))
}

pub(super) fn body_frame(
    query: Arc<CausalQueryWire>,
    temporal: Option<&CachedTemporalIdentification>,
    cached: Option<&IdentificationResult>,
    registry: Option<&antecedent_core::PopulationRegistry>,
) -> Result<BodyFrame, CausalError> {
    Ok(BodyFrame {
        query,
        identification: cached
            .map(|result| identification_to_wire_with_registry(result, registry))
            .transpose()
            .map_err(|err| io_err(&err))?,
        identification_status: cached.map(|result| result.status),
        temporal_identification: temporal_identification_wires(temporal, registry)?,
        window_variables: None,
        registry: registry.cloned(),
    })
}

/// Executed body: the program's frame plus everything the result reports.
#[allow(clippy::too_many_lines, reason = "the body projects one complete result wire")]
pub(super) fn body_for(
    frame: &BodyFrame,
    result: &StudyResult,
) -> Result<AnalysisResultWire, CausalError> {
    crate::analysis::target_validation::validate_runtime_refutation_proof(result)?;
    let identification = match &frame.identification {
        Some(identification) => Cow::Borrowed(identification),
        None => Cow::Owned(
            identification_to_wire_with_registry(&result.identification, frame.registry.as_ref())
                .map_err(|err| io_err(&err))?,
        ),
    };
    let temporal_identification = frame.temporal_identification.clone();
    // Select the namespace using the original certificate before binding
    // the executed target. Its population can differ after retargeting.
    let identification_variables = temporal_identification
        .iter()
        .find(|entry| entry.identification.query == identification.query)
        .or_else(|| temporal_identification.first())
        .map(|entry| entry.variables.clone())
        .or_else(|| frame.window_variables.as_ref().map(|namespace| namespace.entries.to_vec()));
    let query = frame.query.as_ref().clone();
    let identification = match identification {
        Cow::Owned(wire) => IdentificationResultWire { query, ..wire },
        // Do not clone a row-sized original query just to overwrite it.
        Cow::Borrowed(wire) => IdentificationResultWire {
            query,
            status: wire.status.clone(),
            estimands: wire.estimands.clone(),
            arena: wire.arena.clone(),
            derivation: wire.derivation.clone(),
            required_assumptions: wire.required_assumptions.clone(),
            diagnostics: wire.diagnostics.clone(),
            candidates_examined: wire.candidates_examined,
            sets_returned: wire.sets_returned,
            hedge: wire.hedge.clone(),
        },
    };
    let effect = result.estimate.as_effect();
    let published = effect.map(crate::PublishedScalarUncertainty::select);
    let executed_estimate = effect.and_then(|_| executed_scalar(result));
    let support = result.support_status();
    let mut wire = AnalysisResultWire {
        native_execution: result
            .performance
            .native_execution
            .as_ref()
            .and_then(antecedent_io::native_execution_wire::NativeExecutionWire::from_facts),
        query: frame.query.as_ref().clone(),
        identification,
        identification_variables,
        temporal_identification,
        estimate: executed_estimate,
        policy_value: None,
        continuous_dose_response: None,
        panel_did: None,
        synthetic_control: None,
        synthetic_did: None,
        local_polynomial_ratio: None,
        randomized_effect: None,
        survival: None,
        posterior_row: None,
        longitudinal_regime: None,
        sequential_contrast: None,
        history_match: None,
        quasi_rollout: None,
        temporal_design: None,
        iv_bounds: None,
        association: None,
        interference_inference: None,
        interventional_distribution: None,
        // A standard error describes the published scalar; none rides without it.
        standard_error: executed_estimate.and(published.as_ref().and_then(|p| p.standard_error)),
        interval_lower: published.as_ref().and_then(|p| p.lower),
        interval_upper: published.as_ref().and_then(|p| p.upper),
        joint_covariance: effect.and_then(|estimate| estimate.joint.covariance.as_ref()).map(
            |covariance| antecedent_io::JointCovarianceWire {
                dim: covariance.dim,
                values: covariance.values.to_vec(),
            },
        ),
        simultaneous_interval: effect.and_then(|estimate| estimate.family.simultaneous_interval),
        adjusted_p_values: effect.and_then(|estimate| estimate.family.adjusted_p_values),
        family_contrast: effect.and_then(|estimate| estimate.family.contrast),
        family_contrast_interval: effect.and_then(|estimate| estimate.family.contrast_interval),
        assumptions: antecedent_io::assumptions_to_wire(
            effect
                .map_or(&result.identification.required_assumptions, |e| &e.provenance.assumptions),
        ),
        diagnostics: result.diagnostics.iter().map(antecedent_io::diagnostic_to_wire).collect(),
        refutations: result.refutations.iter().map(antecedent_io::refutation_to_wire).collect(),
        response: None,
        posterior_artifact: None,
        mediation_grid: None,
        structural_response: None,
        unit_effects: None,
        counterfactual_contrasts: None,
        cate: effect.and_then(|v| v.heterogeneity.cate.clone()),
        fitted_effect: effect.and_then(|v| v.heterogeneity.fitted_effect.clone()),
        cate_se: effect.and_then(|v| v.heterogeneity.cate_se.clone()),
        cate_leaf_dispersion: effect.and_then(|v| v.heterogeneity.cate_leaf_dispersion.clone()),
        outcome_oof_r2: effect.and_then(|v| v.crossfit.outcome_oof_r2),
        treatment_oof_logloss: effect.and_then(|v| v.crossfit.treatment_oof_logloss),
        crossfit_folds: effect.and_then(|v| v.crossfit.folds),
        crossfit_seed: effect.and_then(|v| v.crossfit.seed),
        learner_provenance: effect
            .into_iter()
            .flat_map(|v| v.crossfit.learner_provenance.iter())
            .map(|p| (p.spec.clone(), p.implementation.clone(), p.version.clone()))
            .collect(),
    };
    fill_family_section(&mut wire, result, support);
    result.fill_analysis_result_payloads(&mut wire, "execution-posterior")?;
    Ok(wire)
}

/// Whether the result family reports a calibrated scalar effect interval.
///
/// Exhaustive over [`ResultPayload`]: a new family must state its policy here.
pub(super) fn reports_calibrated_effect_interval(payload: &ResultPayload) -> bool {
    match payload {
        ResultPayload::RandomizedEffect(_)
        | ResultPayload::SyntheticControl(_)
        | ResultPayload::SyntheticDid(_)
        | ResultPayload::LocalPolynomialRatio(_)
        | ResultPayload::PolicyValue(_)
        | ResultPayload::ContinuousDoseResponse(_)
        | ResultPayload::Survival(_)
        | ResultPayload::PosteriorRow(_)
        | ResultPayload::LongitudinalRegime(_)
        | ResultPayload::SequentialContrast(_)
        | ResultPayload::HistoryMatch(_)
        | ResultPayload::QuasiRollout(_)
        | ResultPayload::TemporalDesign(_)
        | ResultPayload::IvBounds(_)
        | ResultPayload::Association(_) => false,
        ResultPayload::Scalar
        | ResultPayload::Response(_)
        | ResultPayload::Distribution(_)
        | ResultPayload::Mediation { .. }
        | ResultPayload::Counterfactual(_)
        | ResultPayload::CounterfactualContrasts(_)
        | ResultPayload::Anomaly(_)
        | ResultPayload::ChangeAttribution(_)
        | ResultPayload::MechanismChange(_)
        | ResultPayload::UnitChange(_)
        | ResultPayload::Transport(_)
        | ResultPayload::Interference { .. }
        | ResultPayload::PanelDid(_)
        | ResultPayload::Discovery(_)
        | ResultPayload::Attribution(_)
        | ResultPayload::Simulation(_) => true,
    }
}

/// Write the family-specific section of the body for the result's one payload.
///
/// Exhaustive over [`ResultPayload`]: a new family must choose its section (or
/// state that it has none) here.
pub(super) fn fill_family_section(
    wire: &mut AnalysisResultWire,
    result: &StudyResult,
    support: Option<CellStatus>,
) {
    match &result.payload {
        ResultPayload::PolicyValue(v) => wire.policy_value = Some(v.to_wire(support)),
        ResultPayload::ContinuousDoseResponse(v) => {
            wire.continuous_dose_response = Some(v.to_wire(support));
        }
        ResultPayload::PanelDid(v) => wire.panel_did = Some(v.to_wire(support)),
        ResultPayload::SyntheticControl(v) => wire.synthetic_control = Some(v.into()),
        ResultPayload::SyntheticDid(v) => wire.synthetic_did = Some(v.into()),
        ResultPayload::LocalPolynomialRatio(v) => {
            wire.local_polynomial_ratio = Some(v.to_wire(support));
        }
        ResultPayload::RandomizedEffect(v) => wire.randomized_effect = Some(v.to_wire(support)),
        ResultPayload::Survival(v) => wire.survival = Some(v.to_wire(support)),
        ResultPayload::PosteriorRow(v) => wire.posterior_row = Some(v.clone()),
        ResultPayload::LongitudinalRegime(v) => wire.longitudinal_regime = Some(v.into()),
        ResultPayload::SequentialContrast(v) => {
            wire.sequential_contrast = Some(result_wire::sequential_contrast_wire(v));
        }
        ResultPayload::HistoryMatch(v) => {
            wire.history_match = Some(result_wire::history_match_wire(v));
        }
        ResultPayload::QuasiRollout(v) => wire.quasi_rollout = Some(v.as_ref().into()),
        ResultPayload::TemporalDesign(v) => wire.temporal_design = Some(v.as_ref().into()),
        ResultPayload::IvBounds(v) => {
            wire.iv_bounds = Some(result_wire::iv_bounds_wire(v));
        }
        ResultPayload::Association(v) => {
            wire.association = Some(result_wire::association_wire(v));
        }
        ResultPayload::Interference { inference, .. } => {
            wire.interference_inference = inference.as_ref().map(Into::into);
        }
        ResultPayload::Distribution(v) => {
            wire.interventional_distribution = Some(distribution_wire(v));
        }
        // Families whose answer is carried by the response, posterior, mediation grid or
        // unit-effects payloads filled afterwards, or by no body section at all.
        ResultPayload::Scalar
        | ResultPayload::Response(_)
        | ResultPayload::Mediation { .. }
        | ResultPayload::Counterfactual(_)
        | ResultPayload::CounterfactualContrasts(_)
        | ResultPayload::Anomaly(_)
        | ResultPayload::ChangeAttribution(_)
        | ResultPayload::MechanismChange(_)
        | ResultPayload::UnitChange(_)
        | ResultPayload::Transport(_)
        | ResultPayload::Discovery(_)
        | ResultPayload::Attribution(_)
        | ResultPayload::Simulation(_) => {}
    }
}

pub(super) fn temporal_identification_wires(
    temporal: Option<&CachedTemporalIdentification>,
    registry: Option<&antecedent_core::PopulationRegistry>,
) -> Result<Vec<TemporalIdentificationWire>, CausalError> {
    let Some(temporal) = temporal else {
        return Ok(Vec::new());
    };
    temporal
        .by_horizon
        .iter()
        .map(|entry| {
            let variables = (0..entry.indexer.dense_len())
                .map(|dense| -> Result<HorizonAdjustmentNodeWire, CausalError> {
                    let key = entry.indexer.key_of(u32::try_from(dense).map_err(|_| {
                        CausalError::Compile { message: "temporal dense id exceeds u32".into() }
                    })?)?;
                    Ok(HorizonAdjustmentNodeWire {
                        variable: key.variable.raw(),
                        offset: key.offset,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(TemporalIdentificationWire {
                horizon: entry.horizon,
                variables,
                identification: identification_to_wire_with_registry(
                    &entry.identification,
                    registry,
                )
                .map_err(|err| io_err(&err))?,
            })
        })
        .collect()
}

pub(in crate::analysis) fn reasoning_section(view: &ReasoningView) -> ReasoningSectionWire {
    ReasoningSectionWire {
        identification: slot_section_from_availability(&view.identification, |slot| {
            IdentificationSlotWire {
                status: slot.status.as_str().into(),
                identified_mass: slot.identified_mass,
                unidentified_mass: slot.unidentified_mass,
                unevaluable_mass: slot.unevaluable_mass,
                incomplete_search_mass: slot.incomplete_search_mass,
                full_mass_scope: slot.full_mass_scope,
                search_capped: slot.search_capped,
                weight_basis: slot.weight_basis.as_ref().map(std::string::ToString::to_string),
            }
        }),
        support: slot_section_from_availability(&view.support, |slot| SupportSlotWire {
            matrix_status: slot.matrix_status.to_string(),
            matrix_coordinate: slot
                .matrix_coordinate
                .as_ref()
                .map(std::string::ToString::to_string),
            empirical: slot.empirical.label(std::string::ToString::to_string),
        }),
        uncertainty: slot_section_from_availability(&view.uncertainty, |slot| {
            UncertaintySlotWire {
                components: slot
                    .components
                    .iter()
                    .map(|component| UncertaintyComponentWire {
                        source: component.source.as_str().into(),
                        target: component.target.to_string(),
                        omitted: component.omitted,
                    })
                    .collect(),
            }
        }),
        assumptions: slot_section_from_availability(&view.assumptions, |slot| AssumptionSlotWire {
            obligations: slot
                .obligations
                .iter()
                .map(|obligation| ObligationSectionWire {
                    id: obligation.id.to_string(),
                    scope: antecedent_contract::obligation::obligation_scope_text(obligation.scope),
                    coordinate: antecedent_contract::obligation::obligation_scope_coordinate(
                        obligation.scope,
                    )
                    .map(|coordinate| {
                        antecedent_io_core::contract_wire::CoordinateWire::of(&coordinate)
                    }),
                    kind: obligation.kind.as_str().into(),
                    status: obligation.status.as_str().into(),
                })
                .collect(),
        }),
    }
}

pub(super) fn slot_section_from_availability<T, U>(
    slot: &SlotAvailability<T>,
    map: impl FnOnce(&T) -> U,
) -> SlotSectionWire<U> {
    match slot {
        SlotAvailability::Available(value) => {
            SlotSectionWire { value: Some(map(value)), unavailable: None }
        }
        SlotAvailability::Unavailable { reason } => {
            SlotSectionWire { value: None, unavailable: Some(reason.to_string()) }
        }
        _ => SlotSectionWire { value: None, unavailable: Some("unknown".into()) },
    }
}

/// A declared, unresolved preview obligation. The kind is kept; the status is not supported.
#[must_use]
pub fn preview_obligation(
    id: &'static str,
    kind: ObligationKind,
    check: &'static str,
    message: &'static str,
) -> ObligationRecord {
    ObligationRecord::new(
        id,
        ObligationScope::Program,
        AssumptionSource::UserDeclared,
        kind,
        AssumptionStatus::Declared,
        message,
    )
    .with_required_check(check)
}

pub(super) fn identification_slot_from_result(
    result: &StudyResult,
) -> Result<IdentificationSlot, CausalError> {
    if let Some(mixture) = &result.structural_response {
        antecedent_io::validate_mixture_masses(
            mixture.identified_mass,
            mixture.unidentified_mass,
            mixture.unevaluable_mass,
            mixture.subsampled_out_mass,
        )
        .map_err(|err| io_err(&err))?;
        return Ok(IdentificationSlot::new(
            result.identification.status,
            mixture.identified_mass,
            mixture.unidentified_mass,
            mixture.unevaluable_mass,
            mixture.subsampled_out_mass,
            mixture.full_mass_scope,
            Some(Arc::from(mixture.weight_basis.as_str())),
            mixture.truncated_atoms > 0,
        ));
    }
    if let Some((masses, basis)) = projected_mixture_masses(result)? {
        let ProjectedMasses { unidentified, unevaluable, incomplete } = masses;
        let identified = (1.0 - unidentified - unevaluable - incomplete).max(0.0);
        antecedent_io::validate_mixture_masses(identified, unidentified, unevaluable, incomplete)
            .map_err(|err| io_err(&err))?;
        return Ok(IdentificationSlot::new(
            result.identification.status,
            identified,
            unidentified,
            unevaluable,
            incomplete,
            incomplete == 0.0,
            Some(Arc::from(basis)),
            incomplete > 0.0,
        ));
    }
    Ok(IdentificationSlot::identified_singleton(result.identification.status))
}

pub(super) fn identification_slot_from_prepared(
    study: &Study,
    result: &IdentificationResult,
    search_capped: bool,
) -> IdentificationSlot {
    if let Some(cache) = study.temporal_class_cache() {
        return slot_from_envelope(
            result.status,
            &cache.envelope.envelope,
            "completion_enumeration",
            search_capped,
        );
    }
    if let Some(cache) = study.cpdag_cache() {
        return slot_from_envelope(
            cache.identification.status,
            &cache.envelope,
            "completion_enumeration",
            search_capped,
        );
    }
    if let Some(cache) = study.pag_cache() {
        return slot_from_envelope(
            cache.identification.status,
            &cache.envelope,
            "completion_enumeration",
            search_capped,
        );
    }
    if let Some(cache) = study.graph_posterior_cache() {
        return slot_from_graph_samples(result.status, &cache.graphs, search_capped);
    }
    if let Some(cache) = study.dbn_posterior_cache() {
        return slot_from_graph_samples(result.status, &cache.graphs, search_capped);
    }
    let mut slot = IdentificationSlot::identified_singleton(result.status);
    slot.search_capped = search_capped;
    if search_capped {
        slot.full_mass_scope = false;
    }
    slot
}

/// Project an enumerated class envelope onto the identification slot.
///
/// Weight whose search was capped before it could decide is incomplete search,
/// not proof of non-identification. Zero examined mass is the same
/// kind of ignorance: it is never reported as fully unidentified.
pub(super) fn slot_from_envelope<G>(
    status: IdentificationStatus,
    envelope: &IdentificationEnvelope<G>,
    basis: &'static str,
    search_capped: bool,
) -> IdentificationSlot {
    let identified = envelope.identified_weight.0;
    let unidentified = envelope.unidentified_weight.0;
    // Negative or non-finite mass is not a proportion. It must not become a
    // full-scope identified fraction by division.
    let masses_are_proportions = identified.is_finite()
        && unidentified.is_finite()
        && identified >= 0.0
        && unidentified >= 0.0;
    let truncated = if masses_are_proportions {
        envelope.truncated_weight().clamp(0.0, unidentified)
    } else {
        0.0
    };
    let total = identified + unidentified;
    let (identified_mass, unidentified_mass, incomplete_mass) =
        if masses_are_proportions && total > 0.0 {
            (identified / total, (unidentified - truncated) / total, truncated / total)
        } else {
            (0.0, 0.0, 1.0)
        };
    let capped = search_capped || envelope.truncated_completions > 0;
    IdentificationSlot::new(
        status,
        identified_mass,
        unidentified_mass,
        0.0,
        incomplete_mass,
        masses_are_proportions && total > 0.0 && !capped,
        Some(Arc::from(basis)),
        capped,
    )
}

pub(super) fn slot_from_graph_samples(
    status: IdentificationStatus,
    graphs: &antecedent_prob::WeightedGraphSamples,
    search_capped: bool,
) -> IdentificationSlot {
    // Public sample fields may have been changed after construction. A malformed
    // ensemble supplies no examined mass and must not hide missing cases.
    let normalized = graphs.normalized();
    let shared = normalized.as_ref().ok().and_then(|samples| {
        // Normalized weights add up to one only within rounding, so each mass is a share of
        // their own total, clamped to a probability.
        crate::result::StructuralMasses::shares(
            samples.identified_mass(),
            samples.unidentified_mass(),
            0.0,
            0.0,
            samples.total_weight(),
        )
        .ok()
    });
    let (identified_mass, unidentified_mass, incomplete_mass) =
        shared.map_or((0.0, 0.0, 1.0), |masses| (masses.identified, masses.unidentified, 0.0));
    IdentificationSlot::new(
        status,
        identified_mass,
        unidentified_mass,
        0.0,
        incomplete_mass,
        normalized.is_ok() && !search_capped,
        Some(Arc::from("posterior_probability")),
        search_capped,
    )
}

fn projected_mixture_masses(
    result: &StudyResult,
) -> Result<Option<(ProjectedMasses, &'static str)>, CausalError> {
    let basis = match result.structure_source {
        StructureSource::GraphPosterior => "posterior_probability",
        _ => "completion_enumeration",
    };
    let mixed = matches!(
        result.identification.status,
        IdentificationStatus::GraphDependent | IdentificationStatus::PartiallyIdentified
    );
    if let Some(posterior) = &result.posterior {
        let masses = ProjectedMasses {
            unidentified: posterior.unidentified_mass,
            unevaluable: posterior.unevaluable_mass,
            incomplete: posterior.subsampled_out_mass,
        };
        // Invalid masses must reach validation even for a nominal singleton.
        if mixed || masses != ProjectedMasses::default() {
            return Ok(Some((masses, basis)));
        }
    }
    if mixed {
        return Ok(diagnostic_masses(&result.diagnostics)?.map(|masses| (masses, basis)));
    }
    Ok(None)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct ProjectedMasses {
    pub(super) unidentified: f64,
    unevaluable: f64,
    incomplete: f64,
}

/// Only structured fields carry mass. A two-weight envelope uses relative
/// weights. A diagnostic declaring other mass categories reports shares.
pub(super) fn diagnostic_masses(
    diagnostics: &[antecedent_core::Diagnostic],
) -> Result<Option<ProjectedMasses>, CausalError> {
    let mut selected = None;
    for diagnostic in diagnostics {
        // Artifact-local and non-scientific diagnostics cannot describe the
        // complete result. Route check bits alone are not envelope weights.
        if diagnostic.kind != antecedent_core::DiagnosticKind::Scientific
            || diagnostic.artifact_id.is_some()
        {
            continue;
        }
        let identified = mass_field(diagnostic, "identified_mass")?;
        let Some(unidentified) = mass_field(diagnostic, "unidentified_mass")? else {
            if identified.is_some() {
                return Err(invalid_mass("identified weight requires an unidentified weight"));
            }
            continue;
        };
        let decimal = mass_field(diagnostic, "unevaluable_mass")?;
        let bits = unique_field(diagnostic, "unevaluable_mass_bits")?;
        let unevaluable = match (decimal, bits) {
            (Some(_), Some(_)) => return Err(invalid_mass("duplicate unevaluable mass")),
            (value, None) => value,
            (None, Some(_)) => Some(
                diagnostic
                    .unevaluable_mass()
                    .and_then(antecedent_core::diagnostic::RouteMass::get)
                    .ok_or_else(|| invalid_mass("invalid or unreported unevaluable mass"))?,
            ),
        };
        let incomplete = unique_field(diagnostic, "subsampled_out_mass_bits")?
            .map(|bits| {
                bits.parse::<u64>()
                    .map(f64::from_bits)
                    .map_err(|_| invalid_mass("invalid subsampled mass bits"))
            })
            .transpose()?;
        let mut masses = ProjectedMasses {
            unidentified,
            unevaluable: unevaluable.unwrap_or_default(),
            incomplete: incomplete.unwrap_or_default(),
        };
        if let Some(identified) = identified {
            if unevaluable.is_some() || incomplete.is_some() {
                antecedent_io::validate_mixture_masses(
                    identified,
                    unidentified,
                    masses.unevaluable,
                    masses.incomplete,
                )
                .map_err(|err| io_err(&err))?;
            } else {
                let total = identified + unidentified;
                if !total.is_finite() || total <= 0.0 {
                    return Err(invalid_mass("weight total must be positive and finite"));
                }
                masses.unidentified = unidentified / total;
            }
        }
        if selected.replace(masses).is_some_and(|earlier| earlier != masses) {
            return Err(invalid_mass("conflicting envelope weights"));
        }
    }
    Ok(selected)
}

fn invalid_mass(reason: &str) -> CausalError {
    io_err(&antecedent_io::IoError::Convert(format!("diagnostic mass: {reason}")))
}

fn unique_field<'a>(
    diagnostic: &'a antecedent_core::Diagnostic,
    field: &str,
) -> Result<Option<&'a str>, CausalError> {
    let mut values = diagnostic.fields.iter().filter(|(key, _)| key.as_ref() == field);
    let value = values.next().map(|(_, raw)| raw.as_ref());
    if values.next().is_some() {
        return Err(invalid_mass("duplicate weight"));
    }
    Ok(value)
}

fn mass_field(
    diagnostic: &antecedent_core::Diagnostic,
    field: &str,
) -> Result<Option<f64>, CausalError> {
    let Some(raw) = unique_field(diagnostic, field)? else {
        return Ok(None);
    };
    if let Ok(value) = raw.parse::<f64>()
        && value.is_finite()
        && value >= 0.0
    {
        return Ok(Some(value));
    }
    Err(invalid_mass("weight must be finite and nonnegative"))
}

pub(super) fn identification_status_wire(
    status: antecedent_core::IdentificationStatus,
) -> antecedent_io::IdentificationStatusWire {
    match status {
        antecedent_core::IdentificationStatus::NonparametricallyIdentified => {
            antecedent_io::IdentificationStatusWire::NonparametricallyIdentified
        }
        antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions => {
            antecedent_io::IdentificationStatusWire::IdentifiedUnderParametricRestrictions
        }
        antecedent_core::IdentificationStatus::IdentifiedUnderPriorRestrictions => {
            antecedent_io::IdentificationStatusWire::IdentifiedUnderPriorRestrictions
        }
        antecedent_core::IdentificationStatus::PartiallyIdentified => {
            antecedent_io::IdentificationStatusWire::PartiallyIdentified
        }
        antecedent_core::IdentificationStatus::GraphDependent => {
            antecedent_io::IdentificationStatusWire::GraphDependent
        }
        antecedent_core::IdentificationStatus::NotIdentified => {
            antecedent_io::IdentificationStatusWire::NotIdentified
        }
    }
}

pub(super) fn mediation_grid_wire(
    grid: &crate::estimate::TemporalMediationGrid,
) -> antecedent_io::TemporalMediationGridWire {
    let interval = |summary: antecedent_estimate::MediationPosteriorSummary| {
        antecedent_io::MediationPosteriorSummaryWire {
            mean: summary.mean,
            standard_deviation: summary.standard_deviation,
            q025: summary.q025,
            q975: summary.q975,
        }
    };
    antecedent_io::TemporalMediationGridWire {
        slices: grid
            .slices
            .iter()
            .map(|slice| {
                let uncertainty = match &slice.uncertainty {
                    antecedent_estimate::TemporalMediationUncertainty::FrequentistPointwise {
                        standard_error,
                    }
                    | antecedent_estimate::TemporalMediationUncertainty::FrequentistBlockBootstrap {
                        requested: standard_error,
                        ..
                    } => antecedent_io::TemporalMediationUncertaintyWire::FrequentistPointwise {
                        standard_error: *standard_error,
                    },
                    antecedent_estimate::TemporalMediationUncertainty::BayesianPointwise {
                        requested,
                        total,
                        direct,
                        mediated,
                        n_draws,
                        backend,
                    } => antecedent_io::TemporalMediationUncertaintyWire::BayesianPointwise {
                        requested: interval(*requested),
                        total: interval(*total),
                        direct: interval(*direct),
                        mediated: interval(*mediated),
                        n_draws: u64::try_from(*n_draws).unwrap_or(u64::MAX),
                        backend: backend.to_string(),
                    },
                    _ => antecedent_io::TemporalMediationUncertaintyWire::Unavailable,
                };
                antecedent_io::TemporalMediationSliceWire {
                    horizon: slice.horizon,
                    identification_status: identification_status_wire(slice.identification_status),
                    method: slice.method.to_string(),
                    adjustment: slice
                        .adjustment
                        .iter()
                        .map(|key| antecedent_io::HorizonAdjustmentNodeWire {
                            variable: key.variable.raw(),
                            offset: key.offset,
                        })
                        .collect(),
                    effect: if slice.estimate.effect.ate.is_nan()
                        && matches!(
                            slice.identification_status,
                            antecedent_core::IdentificationStatus::GraphDependent
                                | antecedent_core::IdentificationStatus::PartiallyIdentified
                                | antecedent_core::IdentificationStatus::NotIdentified
                        ) {
                        None
                    } else {
                        Some(slice.estimate.effect.ate)
                    },
                    total: slice.estimate.total,
                    direct: slice.estimate.direct,
                    mediated: slice.estimate.mediated,
                    uncertainty,
                    identified_set: slice
                        .identified_set
                        .map(|identified| [identified.lower, identified.upper]),
                    diagnostics: slice
                        .diagnostics
                        .iter()
                        .map(antecedent_io::diagnostic_to_wire)
                        .collect(),
                }
            })
            .collect(),
        joint_posterior: grid.joint_posterior,
    }
}

pub(super) fn structural_response_wire(
    mixture: &crate::result::StructuralResponseMixture,
) -> Result<antecedent_io::StructuralResponseMixtureWire, CausalError> {
    let weight_basis = antecedent_io::StructuralWeightBasisWire::from(mixture.weight_basis);
    // Core completion weights may be counts, or be normalized separately at
    // each horizon. The portable container requires unit total while retaining
    // the weight basis and every relative weight; no weights are inferred.
    let total: f64 = mixture.atoms.iter().map(|atom| atom.weight).sum();
    if !mixture.atoms.is_empty() && (!total.is_finite() || total <= 0.0) {
        return Err(CausalError::Compile {
            message: "cannot export structural atoms with invalid total weight".into(),
        });
    }
    Ok(antecedent_io::StructuralResponseMixtureWire {
        weight_basis,
        atoms: mixture
            .atoms
            .iter()
            .map(|atom| {
                Ok(antecedent_io::StructuralResponseAtomWire {
                    graph_key: atom.graph_key,
                    weight: atom.weight / total,
                    identification_status: identification_status_wire(atom.status),
                    value: atom.value.as_ref().map(antecedent_io::response_value_to_wire),
                    posterior_artifact: atom
                        .posterior
                        .as_ref()
                        .map(|posterior| {
                            antecedent_io::encode_causal_posterior_bytes(
                                posterior,
                                "structural_atom",
                            )
                        })
                        .transpose()
                        .map_err(|err| io_err(&err))?,
                    response: atom
                        .response
                        .as_ref()
                        .map(antecedent_io::causal_response_to_wire)
                        .transpose()
                        .map_err(|err| io_err(&err))?,
                })
            })
            .collect::<Result<Vec<_>, CausalError>>()?,
        identified_mass: mixture.identified_mass,
        unidentified_mass: mixture.unidentified_mass,
        unevaluable_mass: mixture.unevaluable_mass,
        subsampled_out_mass: mixture.subsampled_out_mass,
        identified_set: mixture.identified_set.as_ref().map(|envelope| {
            antecedent_io::ResponseEnvelopeWire {
                grid: envelope.grid.to_vec(),
                dimension: u64::try_from(envelope.dimension).unwrap_or(u64::MAX),
                lower: envelope.lower.to_vec(),
                upper: envelope.upper.to_vec(),
            }
        }),
        identified_set_interval: mixture
            .identified_set_interval
            .as_ref()
            .map(antecedent_io::identified_set_interval_to_wire)
            .transpose()
            .map_err(|err| io_err(&err))?,
        conditional_on_identified: mixture
            .conditional_on_identified
            .as_ref()
            .map(antecedent_io::response_value_to_wire),
        full_mass_scope: mixture.full_mass_scope,
        truncated_atoms: u64::try_from(mixture.truncated_atoms).unwrap_or(u64::MAX),
    })
}

#[cfg(test)]
mod identification_result_projection_tests {
    use super::*;
    use crate::analysis::builder::RefuteSuite;
    use crate::result::{StructuralResponseMixture, StructuralWeightBasis};
    use antecedent_core::{
        AverageEffectQuery, CausalSchemaBuilder, Diagnostic, DiagnosticKind, DiagnosticSeverity,
        ExecutionContext, IdentificationStatus, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::TabularData;
    use antecedent_graph::Dag;

    fn assert_mass_error(error: CausalError, expected: &str) {
        match error {
            CausalError::Rejected(failure) => match failure.cause() {
                crate::error::CompileCause::Serialization(antecedent_io::IoError::Convert(
                    message,
                )) => {
                    assert_eq!(message, expected, "projection_typed_mass_error");
                }
                other => panic!("projection_wrong_cause: {other:?}"),
            },
            other => panic!("projection_wrong_error: {other:?}"),
        }
    }

    #[test]
    fn diagnostic_projection_refuses_conflicts_independent_of_order() {
        let diagnostic = |kind, value| {
            Diagnostic::new("mass", kind, DiagnosticSeverity::Info, "fixture")
                .with_fields([("unidentified_mass", value)])
        };
        let first = diagnostic(DiagnosticKind::Scientific, "0.25");
        let second = diagnostic(DiagnosticKind::Scientific, "0.5");
        let mut local = second.clone();
        local.artifact_id = Some("component".into());
        for reverse in [false, true] {
            let mut candidates = [first.clone(), second.clone()];
            if reverse {
                candidates.reverse();
            }
            let refusal = diagnostic_masses(&candidates).err();
            assert!(refusal.is_some(), "diagnostic conflict: reverse={reverse}");
            assert_mass_error(refusal.unwrap(), "diagnostic mass: conflicting envelope weights");
            let mut consistent = [
                first.clone(),
                first.clone(),
                local.clone(),
                diagnostic(DiagnosticKind::Execution, "0.5"),
            ];
            if reverse {
                consistent.reverse();
            }
            assert_eq!(
                diagnostic_masses(&consistent).unwrap().unwrap().unidentified.to_bits(),
                0.25_f64.to_bits()
            );
        }
    }

    #[test]
    fn result_projection_preserves_structural_and_diagnostic_mass() {
        let mut result = result_fixture();
        check_structural_and_diagnostic_projection(&mut result);
        check_invalid_and_extended_masses(result);
    }

    fn result_fixture() -> StudyResult {
        let t: Vec<f64> = (0..256).map(|i| f64::from(i % 2)).collect();
        let y: Vec<f64> = (0..256)
            .map(|i| 2.0 * t[i] + f64::from(u32::try_from(i % 17).unwrap()) / 10.0)
            .collect();
        let mut builder = CausalSchemaBuilder::new();
        for (name, role) in [("t", RoleHint::TreatmentCandidate), ("y", RoleHint::OutcomeCandidate)]
        {
            builder
                .add_variable(
                    name,
                    ValueType::Continuous,
                    SmallRoleSet::from_hint(role),
                    None,
                    None,
                    MeasurementSpec::default(),
                )
                .unwrap();
        }
        let data = TabularData::try_from_schema_f64(
            builder.build().unwrap(),
            [("t", t.as_slice()), ("y", y.as_slice())],
        )
        .unwrap();
        let graph = Dag::from_named_edges(data.schema(), &[("t", "y")]).unwrap();
        let query = AverageEffectQuery::binary_ate(
            data.schema().id_of("t").unwrap(),
            data.schema().id_of("y").unwrap(),
        );
        let ctx = ExecutionContext::for_tests(3);
        let prepared = Study::tabular(data.clone())
            .graph(graph)
            .query(query)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap();
        prepared.estimate(&data, &ctx).unwrap()
    }

    fn check_structural_and_diagnostic_projection(result: &mut StudyResult) {
        for status in
            [IdentificationStatus::GraphDependent, IdentificationStatus::PartiallyIdentified]
        {
            result.identification.status = status;
            for (identified, unidentified) in [(1.0, 0.0), (0.75, 0.25), (0.0, 1.0)] {
                result.diagnostics = vec![
                    Diagnostic::new(
                        "mass",
                        DiagnosticKind::Scientific,
                        DiagnosticSeverity::Info,
                        "fixture",
                    )
                    .with_fields([
                        ("identified_mass", identified.to_string()),
                        ("unidentified_mass", unidentified.to_string()),
                    ]),
                ];
                result.structural_response = None;
                let slot = identification_slot_from_result(result).unwrap();
                assert_eq!(
                    (
                        slot.status,
                        slot.identified_mass,
                        slot.unidentified_mass,
                        slot.unevaluable_mass,
                        slot.incomplete_search_mass
                    ),
                    (status, identified, unidentified, 0.0, 0.0),
                    "result diagnostic mass: {status:?}"
                );
                assert_eq!(slot.weight_basis.as_deref(), Some("completion_enumeration"));
                assert!(slot.full_mass_scope);
                assert!(!slot.search_capped);
                for truncated in [0, 1] {
                    result.structural_response = Some(StructuralResponseMixture {
                        weight_basis: StructuralWeightBasis::PosteriorProbability,
                        atoms: vec![],
                        identified_mass: 0.5,
                        unidentified_mass: 0.25,
                        unevaluable_mass: 0.125,
                        subsampled_out_mass: 0.125,
                        identified_set: None,
                        identified_set_interval: None,
                        conditional_on_identified: None,
                        full_mass_scope: false,
                        truncated_atoms: truncated,
                        aggregation_policy: None,
                    });
                    let slot = identification_slot_from_result(result).unwrap();
                    assert_eq!(
                        (
                            slot.status,
                            slot.identified_mass,
                            slot.unidentified_mass,
                            slot.unevaluable_mass,
                            slot.incomplete_search_mass
                        ),
                        (status, 0.5, 0.25, 0.125, 0.125),
                        "structural_precedes_diagnostic {status:?} {unidentified}"
                    );
                    assert_eq!(slot.weight_basis.as_deref(), Some("posterior_probability"));
                    assert!(!slot.full_mass_scope);
                    assert_eq!(slot.search_capped, truncated > 0);
                }
            }
        }
    }

    #[test]
    fn result_projection_refuses_malformed_diagnostic_weights() {
        let mut result = result_fixture();
        result.identification.status = IdentificationStatus::PartiallyIdentified;
        result.structural_response = None;
        for (fields, message) in [
            (vec![("identified_mass", "0.5")], "identified weight requires an unidentified weight"),
            (vec![("unidentified_mass", "-0.1")], "weight must be finite and nonnegative"),
            (vec![("unidentified_mass", "unknown")], "weight must be finite and nonnegative"),
            (vec![("unidentified_mass", "0.5"), ("unidentified_mass", "0.25")], "duplicate weight"),
            (vec![("unidentified_mass", "0.5"), ("unidentified_mass", "0.5")], "duplicate weight"),
            (vec![("unidentified_mass", "0.25"), ("unidentified_mass", "0.5")], "duplicate weight"),
            (
                vec![("identified_mass", "NaN"), ("unidentified_mass", "0.2")],
                "weight must be finite and nonnegative",
            ),
            (
                vec![("identified_mass", "inf"), ("unidentified_mass", "1")],
                "weight must be finite and nonnegative",
            ),
            (
                vec![("identified_mass", "-1"), ("unidentified_mass", "0.1")],
                "weight must be finite and nonnegative",
            ),
            (
                vec![("identified_mass", "1e308"), ("unidentified_mass", "1e308")],
                "weight total must be positive and finite",
            ),
            (
                vec![("identified_mass", "0"), ("unidentified_mass", "0")],
                "weight total must be positive and finite",
            ),
        ] {
            result.diagnostics = vec![
                Diagnostic::new(
                    "mass",
                    DiagnosticKind::Scientific,
                    DiagnosticSeverity::Info,
                    "fixture",
                )
                .with_fields(fields.clone()),
            ];
            let refusal = identification_slot_from_result(&result).err();
            assert!(refusal.is_some(), "diagnostic mass refusal: {fields:?}");
            assert_mass_error(refusal.unwrap(), &format!("diagnostic mass: {message}"));
        }
    }

    fn check_invalid_and_extended_masses(mut result: StudyResult) {
        for (masses, message) in [
            ([f64::NAN, 0.0, 0.0, 0.0], "mixture masses must be finite and inside [0, 1]"),
            ([-0.1, 0.5, 0.5, 0.1], "mixture masses must be finite and inside [0, 1]"),
            ([0.2, 0.2, 0.2, 0.2], "mixture masses must sum to 1 (got 0.8)"),
            ([1.1, 0.0, 0.0, 0.0], "mixture masses must be finite and inside [0, 1]"),
        ] {
            let mixture = result.structural_response.as_mut().unwrap();
            mixture.identified_mass = masses[0];
            mixture.unidentified_mass = masses[1];
            mixture.unevaluable_mass = masses[2];
            mixture.subsampled_out_mass = masses[3];
            let Err(refusal) = identification_slot_from_result(&result) else {
                panic!("structural_invalid_mass {masses:?}")
            };
            assert_mass_error(refusal, message);
        }
        result.structural_response = None;
        for fields in [
            vec![
                ("unidentified_mass", "0.25".to_string()),
                ("unevaluable_mass_bits", 0.125_f64.to_bits().to_string()),
                ("subsampled_out_mass_bits", 0.125_f64.to_bits().to_string()),
            ],
            vec![
                ("identified_mass", "0.5".to_string()),
                ("unidentified_mass", "0.25".to_string()),
                ("unevaluable_mass", "0.125".to_string()),
                ("subsampled_out_mass_bits", 0.125_f64.to_bits().to_string()),
            ],
        ] {
            result.diagnostics = vec![
                Diagnostic::new(
                    "mass",
                    DiagnosticKind::Scientific,
                    DiagnosticSeverity::Info,
                    "fixture",
                )
                .with_fields(fields),
            ];
            let slot = identification_slot_from_result(&result).unwrap();
            assert_eq!(
                (
                    slot.identified_mass,
                    slot.unidentified_mass,
                    slot.unevaluable_mass,
                    slot.incomplete_search_mass
                ),
                (0.5, 0.25, 0.125, 0.125),
                "diagnostic mass conservation: missing category"
            );
        }
        check_posterior_projection(result);
    }

    fn projection_posterior() -> antecedent_estimate::CausalPosterior {
        let schema = antecedent_prob::PosteriorSchema {
            quantities: std::sync::Arc::from([antecedent_prob::PosteriorQuantityKind::Effect {
                name: std::sync::Arc::from("ate"),
            }]),
        };
        let draws =
            antecedent_prob::PosteriorDraws::from_column_major(schema, 2, vec![1.0, 3.0]).unwrap();
        antecedent_estimate::CausalPosterior {
            summaries: draws.summarize(),
            draws,
            identification: IdentificationStatus::GraphDependent,
            prior_sensitivity: None,
            conflict_summary: None,
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("test.projection"),
            assumptions: antecedent_core::AssumptionSet::new(),
            unidentified_mass: 0.0,
            unevaluable_mass: 0.0,
            subsampled_out_mass: 0.0,
            early_stopped: false,
            treatment_contrast: None,
            preparation: None,
        }
    }

    fn check_posterior_projection(mut result: StudyResult) {
        let posterior = projection_posterior();
        result.structural_response = None;
        result.diagnostics.clear();
        result.posterior = None;
        result.structure_source = crate::support::StructureSource::GraphPosterior;
        result.identification.status = IdentificationStatus::GraphDependent;
        let singleton = identification_slot_from_result(&result).unwrap();
        assert_eq!(
            singleton.identified_mass.to_bits(),
            0.0_f64.to_bits(),
            "empty_diagnostic_singleton"
        );
        result.posterior = Some(posterior.clone());
        let zero = identification_slot_from_result(&result).unwrap();
        assert_eq!(
            zero.identified_mass.to_bits(),
            1.0_f64.to_bits(),
            "zero_posterior_singleton_mass"
        );
        assert_eq!(zero.weight_basis.as_deref(), Some("posterior_probability"));
        let mut partial = posterior.clone();
        partial.unevaluable_mass = 0.75;
        result.posterior = Some(partial);
        result.structural_response = Some(StructuralResponseMixture {
            weight_basis: StructuralWeightBasis::CompletionEnumeration,
            atoms: vec![],
            identified_mass: 0.5,
            unidentified_mass: 0.25,
            unevaluable_mass: 0.125,
            subsampled_out_mass: 0.125,
            identified_set: None,
            identified_set_interval: None,
            conditional_on_identified: None,
            full_mass_scope: false,
            truncated_atoms: 1,
            aggregation_policy: None,
        });
        let structural = identification_slot_from_result(&result).unwrap();
        assert_eq!(
            structural.unevaluable_mass.to_bits(),
            0.125_f64.to_bits(),
            "structural_precedes_posterior"
        );
        assert_eq!(structural.weight_basis.as_deref(), Some("completion_enumeration"));
        result.structural_response = None;
        for status in [
            IdentificationStatus::GraphDependent,
            IdentificationStatus::NonparametricallyIdentified,
        ] {
            result.identification.status = status;
            for (unidentified, unevaluable, incomplete, identified) in
                [(0.25, 0.125, 0.125, 0.5), (0.0, 0.25, 0.0, 0.75)]
            {
                let mut source = posterior.clone();
                source.unidentified_mass = unidentified;
                source.unevaluable_mass = unevaluable;
                source.subsampled_out_mass = incomplete;
                result.posterior = Some(source);
                let slot = identification_slot_from_result(&result).unwrap();
                assert_eq!(
                    (
                        slot.identified_mass,
                        slot.unidentified_mass,
                        slot.unevaluable_mass,
                        slot.incomplete_search_mass
                    ),
                    (identified, unidentified, unevaluable, incomplete),
                    "posterior_mass_projection {status:?}"
                );
                assert_eq!(slot.status, status);
                assert_eq!(slot.weight_basis.as_deref(), Some("posterior_probability"));
                assert_eq!(slot.full_mass_scope, incomplete == 0.0);
                assert_eq!(slot.search_capped, incomplete > 0.0);
            }
            for (unidentified, unevaluable, incomplete) in
                [(-0.1, 0.0, 0.0), (0.0, f64::NAN, 0.0), (0.5, 0.4, 0.3)]
            {
                let mut source = posterior.clone();
                source.unidentified_mass = unidentified;
                source.unevaluable_mass = unevaluable;
                source.subsampled_out_mass = incomplete;
                result.posterior = Some(source);
                assert!(
                    identification_slot_from_result(&result).is_err(),
                    "posterior_invalid_mass {status:?} {unidentified} {unevaluable} {incomplete}"
                );
            }
        }
    }
}

#[cfg(test)]
mod obligation_scope_tests {
    use super::reasoning_section;
    use antecedent_contract::obligation::{ObligationCoordinate, obligation_scope_from_parts};
    use antecedent_contract::{
        AssumptionSlot, ObligationKind, ObligationRecord, ObligationScope, ReasoningView,
        SlotAvailability,
    };
    use antecedent_core::{AssumptionSource, AssumptionStatus, SemanticDigest};
    use antecedent_io::ObligationSectionWire;

    fn view(records: Vec<ObligationRecord>) -> ReasoningView {
        ReasoningView::new(
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::Available(AssumptionSlot::new(records)),
        )
    }

    fn record(id: &str, scope: ObligationScope) -> ObligationRecord {
        ObligationRecord::new(
            id,
            scope,
            AssumptionSource::UserDeclared,
            ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            "premise",
        )
    }

    fn sections(view: &ReasoningView) -> Vec<ObligationSectionWire> {
        reasoning_section(view).assumptions.value.expect("available slot").obligations
    }

    #[test]
    fn a_bound_scope_keeps_its_coordinate_on_the_section_and_decodes_back() {
        let coordinate = ObligationCoordinate::derived(SemanticDigest::from_bytes([6; 32]));
        let bound = ObligationScope::Bound { coordinate };
        let written = sections(&view(vec![
            record("bound_premise", bound),
            record("program_premise", ObligationScope::Program),
        ]));
        assert_eq!(written[0].scope, "bound");
        let stored = written[0].coordinate.as_ref().expect("a bound scope stores its coordinate");
        assert_eq!(stored.digest, coordinate.to_hex());
        assert_eq!(
            obligation_scope_from_parts(&written[0].scope, stored.to_coordinate()),
            Some(bound)
        );
        // A scope without a coordinate keeps the name and bytes it always had.
        assert_eq!(written[1].scope, "program");
        assert!(written[1].coordinate.is_none());
        assert!(
            !String::from_utf8(serde_json::to_vec(&written[1]).unwrap())
                .unwrap()
                .contains("coordinate")
        );

        let bytes = serde_json::to_vec(&written).unwrap();
        let read: Vec<ObligationSectionWire> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(read, written);
        assert_eq!(serde_json::to_vec(&read).unwrap(), bytes);
    }
}

#[cfg(test)]
mod calibration_gate_tests {
    use super::{preview_obligation, reports_calibrated_effect_interval};
    use crate::result::ResultPayload;

    /// The gate only chooses whether a basis is computed: a scalar effect reports one, and a
    /// family that reports no calibrated scalar interval gets the slot of no basis, which is
    /// never calibrated, so a closed gate can only lower the calibration standing.
    #[test]
    fn site_a_closed_calibration_gate_never_calibrates() {
        assert!(reports_calibrated_effect_interval(&ResultPayload::Scalar));
        assert!(reports_calibrated_effect_interval(&ResultPayload::Anomaly(Vec::new())));
        assert!(reports_calibrated_effect_interval(&ResultPayload::MechanismChange(Vec::new())));
        let history = ResultPayload::HistoryMatch(crate::result::HistoryMatchEstimate {
            contrast: 0.0,
            standard_error: Some(0.1),
            weight_total: 1.0,
            matched_queries: std::sync::Arc::from([]),
            matched_donors: std::sync::Arc::from([]),
            differences: std::sync::Arc::from([]),
            pair_weights: std::sync::Arc::from([]),
            query_variances: std::sync::Arc::from([]),
            donor_variances: std::sync::Arc::from([]),
            unmatched_treated: std::sync::Arc::from([]),
            periods_matched: 0,
            pair_periods: std::sync::Arc::from([]),
            serial_standard_error: Some(0.1),
            interval_lower: Some(-0.2),
            interval_upper: Some(0.2),
            serial_bandwidth: 0,
            caliper: None,
            uncertainty: std::sync::Arc::from("none"),
        });
        assert!(!reports_calibrated_effect_interval(&history));
        let declared = preview_obligation(
            "transform.population_or_query",
            antecedent_contract::ObligationKind::CheckNotRun,
            "reidentify",
            "new target requires identification",
        );
        assert!(declared.is_unresolved());
        assert_eq!(declared.status, antecedent_core::AssumptionStatus::Declared);
        assert_eq!(declared.kind, antecedent_contract::ObligationKind::CheckNotRun);
        let failed = preview_obligation(
            "transform.failed",
            antecedent_contract::ObligationKind::FailedCheck,
            "check",
            "the check failed",
        );
        assert_eq!(failed.kind, antecedent_contract::ObligationKind::FailedCheck);
        assert_ne!(failed.status, antecedent_core::AssumptionStatus::Supported);
        let closed = antecedent_io::calibration::calibration_slots(&[]);
        assert_eq!(closed.status, antecedent_io::CalibrationStatus::NotMeasured);
        assert_eq!(closed.record_id, None);
    }
}

#[cfg(test)]
mod graph_sample_slot_tests {
    use super::slot_from_graph_samples;
    use antecedent_core::IdentificationStatus;
    use antecedent_prob::{GraphIdentFlag, WeightedGraphSamples};

    /// Normalized weights can add up to one plus a rounding error; a mass is still a
    /// probability and the slot stays valid.
    #[test]
    fn an_all_identified_ensemble_reports_a_unit_mass() {
        let weights = vec![
            0.438_961_630_044_563_1,
            0.508_426_488_249_981_8,
            0.778_442_615_000_145_8,
            0.520_938_417_613_145_2,
            0.393_255_094_964_226_06,
        ];
        let keys = (0..weights.len() as u64).collect::<Vec<_>>();
        let flags = vec![GraphIdentFlag::Identified; weights.len()];
        let graphs = WeightedGraphSamples::new(weights, flags, keys).unwrap();
        let slot = slot_from_graph_samples(IdentificationStatus::GraphDependent, &graphs, false);
        assert!(slot.identified_mass <= 1.0 && slot.identified_mass > 1.0 - 1e-12);
        assert_eq!(slot.unidentified_mass.to_bits(), 0.0_f64.to_bits());
        antecedent_io::validate_mixture_masses(
            slot.identified_mass,
            slot.unidentified_mass,
            slot.unevaluable_mass,
            slot.incomplete_search_mass,
        )
        .unwrap();
    }
}
