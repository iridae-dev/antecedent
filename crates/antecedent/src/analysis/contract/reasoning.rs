//! Reasoning slots of a contract and of an executed result.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(
    clippy::wildcard_imports,
    reason = "the contract module is split by concern and these files share its imports and private items"
)]
use super::*;

/// Uncertainty component of a response interval by what its level means: a credible
/// interval is posterior parameter uncertainty, a confidence interval is sampling
/// uncertainty.
pub(super) fn response_interval_component(
    interpretation: IntervalInterpretation,
    credible: &'static str,
    confidence: &'static str,
) -> (UncertaintySource, &'static str) {
    match interpretation {
        IntervalInterpretation::Credible => (UncertaintySource::Parameter, credible),
        IntervalInterpretation::Confidence => (UncertaintySource::Sampling, confidence),
    }
}

pub(super) fn reasoning_view(
    study: &Study,
    prepared: Option<&PreparedStudy>,
    cached: Option<&IdentificationResult>,
    search_capped: bool,
) -> ReasoningView {
    let support = SupportSlot::new(
        study.support_status().map_or("off_axis", CellStatus::as_str),
        matrix_coordinate(study).map(Arc::from),
        SlotAvailability::unavailable("not_evaluated"),
    );
    let mut obligations = obligations_from_set(cached.map(|result| &result.required_assumptions));
    obligations.extend(observation_obligations(&study.query));
    let assumptions = AssumptionSlot::new(obligations);
    if cached.is_none()
        && prepared.and_then(|prepared| prepared.plan().lowered()).is_some_and(|program| {
            matches!(
                program.identification_layer(),
                crate::planner::lowered::IdentificationLayer::PerExecution { .. }
            )
        })
    {
        let mut view = ReasoningView::structural(support, assumptions);
        view.identification = SlotAvailability::unavailable(IDENTIFIED_PER_EXECUTION);
        return view;
    }
    if matches!(study.query, CausalQuery::Association(_)) {
        // A description of the observed law claims no identification; the slot says so with
        // the stable reason the independent consumer reads.
        return ReasoningView::new(
            SlotAvailability::unavailable(IDENTIFICATION_NOT_CLAIMED),
            SlotAvailability::Available(support),
            SlotAvailability::unavailable("execution_specific"),
            SlotAvailability::Available(assumptions),
        );
    }
    let (Some(_), Some(result)) = (prepared, cached) else {
        return ReasoningView::structural(support, assumptions);
    };
    let slot = identification_slot_from_prepared(study, result, search_capped);
    ReasoningView::new(
        SlotAvailability::Available(slot),
        SlotAvailability::Available(support),
        SlotAvailability::unavailable("execution_specific"),
        SlotAvailability::Available(assumptions),
    )
}

/// Identification-slot reason on a prepared program that re-identifies on
/// every execution instead of caching an identification product.
pub const IDENTIFIED_PER_EXECUTION: &str = "identified_per_execution";

pub(crate) fn matrix_coordinate(study: &Study) -> Option<String> {
    matrix_cell(study).map(crate::support::cell_coordinate)
}

pub(crate) fn matrix_cell(study: &Study) -> Option<crate::support::SupportCell> {
    // A lag-0 AverageEffect on a temporal graph runs as its pulse; its cell is the AverageEffect.
    let requested = study.lag_zero_average_effect.clone().map(CausalQuery::AverageEffect);
    crate::support::support_cell_named_for_data(
        requested.as_ref().unwrap_or(&study.query),
        if study.graph_posterior.is_some() {
            study.graph.class().as_str()
        } else {
            crate::support::matrix_graph_class(
                &study.graph,
                &study.query,
                study.declared.tiered.as_ref(),
            )
        },
        study.structure_source,
        &study.settings.inference,
        study.settings.refute,
        matches!(study.data, DataInput::Temporal(_) | DataInput::Event(_)),
    )
}

/// Maps the matrix cell status to its semantic applicability and the blockers it carries.
pub(super) fn matrix_applicability(
    status: Option<CellStatus>,
    cell: Option<crate::support::SupportCell>,
) -> (SemanticApplicability, Vec<antecedent_contract::BlockedOperation>) {
    match status {
        Some(CellStatus::Supported) => (SemanticApplicability::Supported, Vec::new()),
        Some(CellStatus::NotSupported) => {
            let reason =
                cell.map_or(crate::support::UNSUPPORTED_CELL, crate::support::refused_message);
            (
                SemanticApplicability::Unsupported,
                vec![antecedent_contract::BlockedOperation::refused(reason)],
            )
        }
        Some(CellStatus::NotApplicable { reason }) => (
            SemanticApplicability::Impossible,
            vec![antecedent_contract::BlockedOperation::not_applicable(reason)],
        ),
        None => (
            SemanticApplicability::Unknown,
            vec![antecedent_contract::BlockedOperation::off_axis()],
        ),
    }
}

/// The operation report for one contract. Export follows the cell status and does not raise a refused cell.
pub fn operation_report(contract: &CausalContract, operation: OperationKind) -> OperationReport {
    let coordinate =
        contract.reasoning.support.as_ref().and_then(|slot| slot.matrix_coordinate.clone());
    let cell = coordinate.as_deref().and_then(crate::support::support_cell_from_coordinate);
    let unmet: Vec<ObligationRecord> = contract
        .reasoning
        .assumptions
        .as_ref()
        .map(|slot| slot.obligations.iter().filter(|o| o.is_unresolved()).cloned().collect())
        .unwrap_or_default();
    let (applicability, mut blockers) = matrix_applicability(contract.support_status, cell);
    let neighbors = match contract.support_status {
        Some(CellStatus::NotSupported | CellStatus::NotApplicable { .. }) => {
            cell.map(crate::support::supported_neighbors).unwrap_or_default()
        }
        _ => Vec::new(),
    };

    let permitted = match operation {
        OperationKind::Retarget => {
            crate::support::retarget_permitted(contract.support_status, cell)
        }
        _ => applicability == SemanticApplicability::Supported,
    };
    if operation == OperationKind::Retarget && permitted {
        blockers.clear();
    } else if !operation.uses_matrix_row() && !permitted {
        let reason = match operation {
            OperationKind::RankDesigns => crate::error::RANK_DESIGNS_REQUIRES_SUPPORT,
            OperationKind::Retarget => crate::error::RETARGET_REQUIRES_SUPPORT,
            OperationKind::Export => crate::error::EXPORT_REQUIRES_SUPPORT,
            _ => crate::error::OPERATION_REQUIRES_SUPPORT,
        };
        blockers = vec![antecedent_contract::BlockedOperation::operation_unsupported(reason)];
    } else if operation == OperationKind::RankDesigns
        && contract.identities.identification_product.is_none()
    {
        blockers.push(antecedent_contract::BlockedOperation::binding("identification_product"));
    }

    let readiness = if !blockers.is_empty() {
        if blockers.iter().any(|blocker| blocker.id.as_ref().starts_with("binding.")) {
            Some(OperationReadiness::BindingMissing)
        } else if applicability == SemanticApplicability::Unknown {
            Some(OperationReadiness::UnknownSupport)
        } else {
            None
        }
    } else if unmet.iter().any(|o| o.kind == ObligationKind::FailedCheck) {
        Some(OperationReadiness::EmpiricalSupportFailed)
    } else if unmet.iter().any(|o| o.kind == ObligationKind::CheckNotRun) {
        Some(OperationReadiness::EmpiricalCheckPending)
    } else {
        Some(OperationReadiness::Executable)
    };

    let mut next_actions: Vec<NextAction> =
        if applicability == SemanticApplicability::Supported && blockers.is_empty() {
            Vec::new()
        } else if neighbors.is_empty() {
            vec![NextAction::new(
                "no_supported_neighbor",
                "no justified supported neighbor; do not relabel the graph class",
            )]
        } else {
            vec![NextAction::new(
                "consider_supported_neighbor",
                "choose an explicit supported neighbor; never an automatic fallback",
            )]
        };
    // Evidence-gathering actions follow the existing ones; a contract without a
    // not-identified product holds none.
    next_actions.extend(contract.evidence_actions.iter().cloned());

    let (preserved, invalidated) =
        if applicability == SemanticApplicability::Supported && blockers.is_empty() {
            (
                vec![
                    SemanticLayer::Target,
                    SemanticLayer::Identification,
                    SemanticLayer::Program,
                    SemanticLayer::Support,
                ],
                Vec::new(),
            )
        } else {
            (
                vec![SemanticLayer::Target],
                vec![SemanticLayer::Support, SemanticLayer::Identification, SemanticLayer::Results],
            )
        };

    OperationReport::new(
        operation,
        applicability,
        readiness,
        coordinate,
        blockers,
        unmet,
        preserved,
        invalidated,
        next_actions,
        neighbors,
    )
}

pub(super) fn observation_obligations(
    query: &antecedent_core::CausalQuery,
) -> Vec<ObligationRecord> {
    observation_tags(query)
        .into_iter()
        .enumerate()
        .map(|(index, tag)| {
            ObligationRecord::new(
                format!("observation.{index}"),
                ObligationScope::Program,
                AssumptionSource::UserDeclared,
                ObligationKind::UserAssertion,
                AssumptionStatus::Declared,
                tag,
            )
        })
        .collect()
}

pub(super) fn obligations_from_set(set: Option<&AssumptionSet>) -> Vec<ObligationRecord> {
    let Some(set) = set else {
        return Vec::new();
    };
    set.entries
        .iter()
        .enumerate()
        .map(|(index, record)| {
            let kind = match record.status {
                AssumptionStatus::Declared => ObligationKind::CheckNotRun,
                AssumptionStatus::Supported => ObligationKind::EmpiricalDiagnostic,
                AssumptionStatus::Contradicted => ObligationKind::FailedCheck,
                AssumptionStatus::Untestable => ObligationKind::Uncheckable,
            };
            let kind = match (&record.source, kind) {
                (AssumptionSource::UserDeclared, ObligationKind::CheckNotRun) => {
                    ObligationKind::UserAssertion
                }
                (AssumptionSource::AlgorithmDefault { .. }, ObligationKind::CheckNotRun) => {
                    ObligationKind::GraphicalImplication
                }
                _ => kind,
            };
            ObligationRecord::new(
                format!("assumption.{index}"),
                ObligationScope::Program,
                record.source.clone(),
                kind,
                record.status,
                assumption_label(&record.assumption),
            )
            .with_assumption(record.assumption.clone())
        })
        .collect()
}

/// Stable label of an assumption, as contracts and plan views write it.
pub(crate) fn assumption_label(assumption: &Assumption) -> String {
    match assumption {
        Assumption::CausalMarkov => "causal_markov".into(),
        Assumption::Faithfulness => "faithfulness".into(),
        Assumption::CausalSufficiency => "causal_sufficiency".into(),
        Assumption::Consistency => "consistency".into(),
        Assumption::Positivity => "positivity".into(),
        Assumption::NoInterference => "no_interference".into(),
        Assumption::Stationarity => "stationarity".into(),
        Assumption::PiecewiseStationarity => "piecewise_stationarity".into(),
        Assumption::NoSelectionBias => "no_selection_bias".into(),
        Assumption::ExclusionRestriction { .. } => "exclusion_restriction".into(),
        Assumption::Monotonicity => "monotonicity".into(),
        Assumption::ParametricRestriction(restriction) => {
            format!("parametric:{}", restriction.id)
        }
        Assumption::PriorRestriction(restriction) => format!("prior:{}", restriction.id),
        Assumption::Custom { id, .. } => format!("custom:{id}"),
    }
}

/// Adds the response's own interval or posterior artifact as an uncertainty component, whatever the inference mode.
pub(super) fn push_response_uncertainty(
    result: &StudyResult,
    components: &mut Vec<UncertaintyComponent>,
) {
    // A function-valued posterior can carry its band directly on the response,
    // without a scalar posterior or SE on StudyResult. Its portable reasoning
    // must not call that published parameter uncertainty "omitted". This runs for
    // every inference kind: the interval's own tag decides the uncertainty source
    // below, so a Frequentist response confidence band is exactly as available
    // here as a Bayesian credible band — there is nothing left for an
    // `inference == "bayesian"` gate to guard.
    {
        if let Some(response) = result.response() {
            // The interval's own tag decides the source: a credible interval is posterior
            // parameter uncertainty; a confidence interval (a Wald interval on influence
            // scores, say) is sampling uncertainty even when the fit was Bayesian.
            let target = match &response.uncertainty {
                ResponseUncertainty::None => None,
                ResponseUncertainty::Scalar { interpretation, .. } => {
                    Some(response_interval_component(
                        *interpretation,
                        "posterior_interval",
                        "response_confidence_interval",
                    ))
                }
                ResponseUncertainty::PointwiseBand { interpretation, .. } => {
                    Some(response_interval_component(
                        *interpretation,
                        "posterior_pointwise_band",
                        "response_pointwise_confidence_band",
                    ))
                }
                ResponseUncertainty::SimultaneousBand { interpretation, .. } => {
                    Some(response_interval_component(
                        *interpretation,
                        "posterior_simultaneous_band",
                        "response_simultaneous_confidence_band",
                    ))
                }
                ResponseUncertainty::IdentifiedEnvelopeBand { interpretation, .. } => {
                    Some(response_interval_component(
                        *interpretation,
                        "posterior_envelope_band",
                        "response_envelope_confidence_band",
                    ))
                }
                ResponseUncertainty::Posterior { .. } => {
                    Some((UncertaintySource::Parameter, "posterior_artifact"))
                }
            };
            if let Some((source, target)) = target {
                components.push(UncertaintyComponent::new(source, target, false));
            }
        }
    }
}

pub(super) fn result_reasoning(
    result: &StudyResult,
    prepared: &ReasoningView,
    body: &AnalysisResultWire,
) -> Result<ReasoningView, CausalError> {
    if let Some(association) = result.association() {
        return Ok(association_reasoning(association, prepared));
    }
    let identification = identification_slot_from_result(result)?;
    let mut components = Vec::new();
    if let Some(effect) = result.estimate.as_effect() {
        let published = crate::PublishedScalarUncertainty::select(effect);
        match published.method {
            antecedent_core::IntervalMethod::AnalyticSe => components
                .push(UncertaintyComponent::new(UncertaintySource::Sampling, "analytic_se", false)),
            antecedent_core::IntervalMethod::BootstrapSe => components.push(
                UncertaintyComponent::new(UncertaintySource::Sampling, "bootstrap_se", false),
            ),
            antecedent_core::IntervalMethod::AndersonRubin => components.push(
                UncertaintyComponent::new(UncertaintySource::Sampling, "anderson_rubin", false),
            ),
            _ => {}
        }
    }
    if result.posterior.is_some() {
        components.push(UncertaintyComponent::new(
            UncertaintySource::Parameter,
            "posterior",
            false,
        ));
    }
    if let Some(policy) = &body.policy_value {
        components.push(UncertaintyComponent::new(
            UncertaintySource::Sampling,
            format!("policy_value_{}", policy.uncertainty),
            false,
        ));
    }
    if let Some(dose) = &body.continuous_dose_response {
        components.push(UncertaintyComponent::new(
            UncertaintySource::Sampling,
            format!("continuous_dose_{}", dose.uncertainty),
            false,
        ));
    }
    push_response_uncertainty(result, &mut components);
    if result.structural_response.is_some()
        || identification.weight_basis.is_some()
        || matches!(
            identification.status,
            IdentificationStatus::GraphDependent | IdentificationStatus::PartiallyIdentified
        )
    {
        components.push(UncertaintyComponent::new(
            UncertaintySource::Structural,
            "structural_mixture",
            false,
        ));
    }
    let uncertainty = if components.is_empty() {
        SlotAvailability::unavailable("omitted")
    } else {
        SlotAvailability::Available(UncertaintySlot::new(components))
    };
    let mut support = prepared.support.clone();
    if let SlotAvailability::Available(slot) = &mut support {
        // Only overlap / positivity checks and a binding overlap policy speak to support:
        // a failed check is `failed:<refuter>`, a binding policy `limited:overlap`.
        slot.empirical = antecedent_io::support_empirical(&body.refutations, &body.diagnostics)
            .map_or_else(
                || SlotAvailability::unavailable("not_evaluated"),
                |label| SlotAvailability::Available(Arc::from(label)),
            );
    }
    Ok(ReasoningView::new(
        SlotAvailability::Available(identification),
        support,
        uncertainty,
        prepared.assumptions.clone(),
    ))
}

/// The reasoning of an executed association: identification not claimed, the uncertainty the
/// description reports, and the premises of a description.
#[must_use]
pub fn association_reasoning(
    association: &crate::analysis::association::AssociationPayload,
    prepared: &ReasoningView,
) -> ReasoningView {
    let mut components = Vec::new();
    if association.estimate.resampling.is_some() {
        components.push(UncertaintyComponent::new(
            UncertaintySource::Sampling,
            "association_resampling_standard_error",
            false,
        ));
    } else if association.estimate.terms.iter().any(|term| term.standard_error.is_some()) {
        components.push(UncertaintyComponent::new(
            UncertaintySource::Sampling,
            "association_analytic_standard_error",
            false,
        ));
    }
    if association.estimate.posterior.is_some() {
        components.push(UncertaintyComponent::new(
            UncertaintySource::Parameter,
            "association_posterior",
            false,
        ));
    }
    let uncertainty = if components.is_empty() {
        SlotAvailability::unavailable("omitted")
    } else {
        SlotAvailability::Available(UncertaintySlot::new(components))
    };
    // No overlap or positivity check speaks to a description: the empirical support is
    // not evaluated.
    let mut support = prepared.support.clone();
    if let SlotAvailability::Available(slot) = &mut support {
        slot.empirical = SlotAvailability::unavailable("not_evaluated");
    }
    ReasoningView::new(
        SlotAvailability::unavailable(IDENTIFICATION_NOT_CLAIMED),
        support,
        uncertainty,
        prepared.assumptions.clone(),
    )
}

#[cfg(test)]
mod association_standing_tests {
    use super::association_reasoning;
    use crate::analysis::association::AssociationPayload;
    use antecedent_contract::{
        IDENTIFICATION_NOT_CLAIMED, IdentificationSlot, ReasoningView, SlotAvailability,
        SupportSlot,
    };
    use antecedent_core::IdentificationStatus;
    use antecedent_estimate::{
        AssociationAnalysis, AssociationEstimate, AssociationSelection, AssociationTerm, Modality,
        OutcomeKind,
    };

    fn payload(standard_error: Option<f64>) -> AssociationPayload {
        AssociationPayload {
            estimate: AssociationEstimate {
                selection: AssociationSelection {
                    rule: "test",
                    requested: "auto",
                    outcome_kind: OutcomeKind::Continuous,
                    outcome_source: "declared",
                    modality: Modality::CrossSection,
                    analysis: AssociationAnalysis::LinearRegression,
                    reason: "fixture",
                    folds: None,
                },
                terms: vec![AssociationTerm {
                    label: "slope".into(),
                    scale: "outcome",
                    estimate: 1.0,
                    standard_error,
                    standard_error_method: standard_error.map(|_| "analytic"),
                    spread: None,
                    posterior: None,
                    conjugate: None,
                    rows: 10,
                }],
                rows: 10,
                rows_dropped: 0,
                resampling: None,
                posterior: None,
                prediction: None,
                assumptions: vec!["describes the observed law"],
            },
            scores: None,
            refused_after: None,
        }
    }

    fn prepared_identified() -> ReasoningView {
        ReasoningView::new(
            SlotAvailability::Available(IdentificationSlot::identified_singleton(
                IdentificationStatus::NonparametricallyIdentified,
            )),
            SlotAvailability::Available(SupportSlot::new(
                "supported",
                None,
                SlotAvailability::Available(std::sync::Arc::from("supported")),
            )),
            SlotAvailability::unavailable("omitted"),
            SlotAvailability::unavailable("none"),
        )
    }

    #[test]
    fn association_reasoning_does_not_keep_identification_or_empirical_support() {
        let prepared = prepared_identified();
        assert!(prepared.identification.is_available());
        let plain = association_reasoning(&payload(None), &prepared);
        assert!(!plain.identification.is_available(), "an association kept identification");
        if let SlotAvailability::Unavailable { reason } = &plain.identification {
            assert_eq!(&**reason, IDENTIFICATION_NOT_CLAIMED);
        }
        if let SlotAvailability::Available(slot) = &plain.support {
            assert!(!slot.empirical.is_available());
        }
        assert!(!plain.uncertainty.is_available());
        let with_error = association_reasoning(&payload(Some(0.2)), &prepared);
        assert!(with_error.uncertainty.is_available());
        assert!(!with_error.identification.is_available());
    }
}

#[cfg(test)]
mod obligation_tests {
    use super::obligations_from_set;
    use antecedent_contract::ObligationKind;
    use antecedent_core::{
        Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
        AssumptionStatus,
    };
    use std::sync::Arc;

    /// Every assumption becomes one obligation that keeps its status; a declared or
    /// contradicted assumption is never a resolved obligation, and only an empirical
    /// diagnostic that supported it reads as supported.
    #[test]
    fn site_assumptions_become_obligations_that_keep_their_status() {
        assert!(obligations_from_set(None).is_empty());
        let sources = [
            AssumptionSource::UserDeclared,
            AssumptionSource::AlgorithmDefault { algorithm: Arc::from("pc") },
            AssumptionSource::Artifact,
        ];
        let statuses = [
            AssumptionStatus::Declared,
            AssumptionStatus::Supported,
            AssumptionStatus::Contradicted,
            AssumptionStatus::Untestable,
        ];
        let mut set = AssumptionSet::new();
        let mut expected = Vec::new();
        for source in &sources {
            for status in statuses {
                set.push(AssumptionRecord {
                    assumption: Assumption::Positivity,
                    source: source.clone(),
                    scope: AssumptionScope::Global,
                    status,
                });
                expected.push(status);
            }
        }
        let obligations = obligations_from_set(Some(&set));
        assert_eq!(obligations.len(), expected.len());
        for (obligation, status) in obligations.iter().zip(expected) {
            assert_eq!(obligation.status, status);
            if matches!(status, AssumptionStatus::Declared | AssumptionStatus::Contradicted) {
                assert!(obligation.is_unresolved(), "{status:?} resolved");
            }
            if status == AssumptionStatus::Contradicted {
                assert_eq!(obligation.kind, ObligationKind::FailedCheck);
            }
            if status == AssumptionStatus::Untestable {
                assert_eq!(obligation.kind, ObligationKind::Uncheckable);
            }
            if obligation.kind == ObligationKind::EmpiricalDiagnostic {
                assert_eq!(status, AssumptionStatus::Supported);
            }
        }
    }
}
