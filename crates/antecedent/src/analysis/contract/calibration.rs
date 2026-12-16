//! Calibration key assembly and the claim envelope calibration view.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(
    clippy::wildcard_imports,
    reason = "the contract module is split by concern and these files share its imports and private items"
)]
use super::*;

/// Match the historical cluster constructions by their actual published reference.
/// The unweighted normal key's `iid` spelling is a legacy key convention; its `cluster`
/// SE kind still denotes clustered uncertainty. It does not assert independent errors.
pub(super) fn cluster_reference_key(
    result: &StudyResult,
    binding: &IntervalBinding,
    contract: &CausalContract,
) -> (&'static str, String, &'static str) {
    let ordinary = (binding.method.as_str(), contract.functional.to_string(), binding.dependence);
    if binding.method != IntervalMethod::AnalyticSe
        || binding.se_kind != Some(antecedent_estimate::AnalyticSeKind::Cluster)
        || result.logical_plan.data_classification
            != antecedent_contract::DataClassification::Tabular
    {
        return ordinary;
    }
    let student = result.estimate.as_effect().is_some_and(|estimate| {
        estimate.uncertainty.analytic.reference_df.is_some_and(|df| df.is_finite() && df > 0.0)
    });
    match (contract.functional.strip_suffix("+weights=sampling"), student) {
        (Some(functional), true) => (
            "student_analytic",
            format!("{functional}+reference=cluster_df+weights=sampling"),
            "cluster",
        ),
        (Some(_), false) | (None, true) => (ordinary.0, ordinary.1, "cluster"),
        (None, false) => ordinary,
    }
}

// These versioned constructions are produced and matched only by their sealed
// composite operation. Never classify them as historical Frequentist contracts.
fn requires_composite_producer(label: &str) -> bool {
    label.to_ascii_lowercase().starts_with("graphimputationcomposite")
}

pub(super) fn four_period_dr_design(
    result: &StudyResult,
    contract: &CausalContract,
) -> Option<&'static str> {
    let antecedent_io::CausalQueryWire::LongitudinalRegime(query) = contract.body.query.as_ref()
    else {
        return None;
    };
    result.longitudinal_regime()?.value_interval_95?;
    query.four_period_dr_calibration_design()
}

pub(super) fn fitted_q_design(
    result: &StudyResult,
    contract: &CausalContract,
) -> Option<&'static str> {
    let antecedent_io::CausalQueryWire::LongitudinalRegime(query) = contract.body.query.as_ref()
    else {
        return None;
    };
    result.longitudinal_regime()?.fitted_q_bootstrap_replicates_ok?;
    query.fitted_q_calibration_design()
}

pub(super) fn longitudinal_schedule_design(
    result: &StudyResult,
    contract: &CausalContract,
) -> Option<(&'static str, Option<&'static str>, u32, u64)> {
    let antecedent_io::CausalQueryWire::LongitudinalRegime(query) = contract.body.query.as_ref()
    else {
        return None;
    };
    let evaluated = result.longitudinal_regime()?.schedule_family.as_ref()?.evaluation_subjects;
    let draws = query.schedule_family?.draws;
    let (primary, secondary) = query.schedule_calibration_coordinates()?;
    Some((primary, secondary, draws, evaluated as u64))
}

impl StudyResult {
    /// Calibration match bases of every interval this execution reported
    /// ([`StudyResult::reported_interval_bindings`]), primary first: the keys
    /// [`StudyResult::claim`] matches against the coverage records, and the
    /// keys a coverage test records.
    ///
    /// # Errors
    ///
    /// Structural mass totals that do not conserve.
    pub fn calibration_bases(
        &self,
        contract: &CausalContract,
    ) -> Result<Vec<antecedent_io::calibration::CalibrationBasisWire>, CausalError> {
        let identification = identification_slot_from_result(self)?;
        Ok(self.calibration_bases_with(contract, Some(&identification)))
    }

    fn calibration_validation_axis(
        &self,
        contract: &CausalContract,
        coordinate: Option<crate::support::SupportCell>,
        synthetic_average: bool,
    ) -> &'static str {
        // The fields shared by every reported interval are built once; the
        // per-binding fields start empty (no allocation) and are filled below.
        // The contract support cell is the coordinate admitted for this program.
        // Prepared contracts require the complete execution identity. Cheap inspection
        // intentionally has no program identity, so require a stamped program plus every
        // identity it does carry, including the inference binding (which commits validation)
        // and the engine-stamped base data snapshot. The full execution snapshot continues
        // to bind any replay evidence. A caller-edited suite cannot select a different mode.
        let executed_from = |executed: &crate::ExecutedContract| {
            executed.identities == contract.identities
                || (contract.identities.program.is_none()
                    && executed.identities.program.is_some()
                    && executed.identities.target == contract.identities.target
                    && executed.identities.identification == contract.identities.identification
                    && executed.identities.inference_binding
                        == contract.identities.inference_binding
                    && executed.identities.observation == contract.identities.observation
                    && executed.inspection_data_snapshot == contract.identities.data_snapshot)
        };
        match (self.executed_contract, coordinate) {
            (Some(executed), Some(cell))
                if executed_from(&executed)
                    && crate::support::validation_axis(executed.refute) == cell.validation =>
            {
                cell.validation.as_str()
            }
            (Some(executed), None)
                if executed_from(&executed)
                    && executed.refute == crate::RefuteSuite::None
                    && contract.graph_class == GraphClass::RandomizedTrial
                    && contract.structure_source == StructureSource::RandomizedTrial
                    && matches!(contract.body.query.as_ref(), antecedent_io::CausalQueryWire::Survival(query)
                        if query.delayed_entry.is_some() || query.stratified_censoring.is_some())
                    && self.survival().is_some_and(|curve| curve.difference_band.is_some()
                        || (curve.target_cause.is_some() && curve.difference_at_tau_interval.is_some()))
                    => "not_applicable",
            (Some(executed), None)
                if executed_from(&executed)
                    && executed.refute == crate::RefuteSuite::None
                    && contract.graph_class == GraphClass::RandomizedTrial
                    && contract.structure_source == StructureSource::RandomizedTrial
                    && self.posterior.is_some()
                    && self.logical_plan.estimator.as_deref() == Some("bayesian.synthetic_control")
                    && synthetic_average => "not_applicable",
            (Some(executed), None)
                if executed_from(&executed)
                    && executed.refute == crate::RefuteSuite::None
                    && contract.graph_class == GraphClass::RandomizedTrial
                    && contract.structure_source == StructureSource::RandomizedTrial
                    && matches!((&self.payload, contract.body.query.as_ref()),
                        (ResultPayload::SequentialContrast(_), antecedent_io::CausalQueryWire::SequentialContrast(q))
                            if q.matches_wide_overlap_study()) => "not_applicable",
            (Some(executed), None)
                if executed_from(&executed)
                    && executed.refute == crate::RefuteSuite::None
                    && contract.graph_class == GraphClass::RandomizedTrial
                    && contract.structure_source == StructureSource::RandomizedTrial
                    && four_period_dr_design(self, contract).is_some() => "not_applicable",
            (Some(executed), None)
                if executed_from(&executed)
                    && executed.refute == crate::RefuteSuite::None
                    && contract.graph_class == GraphClass::RandomizedTrial
                    && contract.structure_source == StructureSource::RandomizedTrial
                    && fitted_q_design(self, contract).is_some() => "not_applicable",
            (Some(executed), None)
                if executed_from(&executed)
                    && executed.refute == crate::RefuteSuite::None
                    && contract.graph_class == GraphClass::RandomizedTrial
                    && contract.structure_source == StructureSource::RandomizedTrial
                    && longitudinal_schedule_design(self, contract).is_some() => "not_applicable",
            // The local-ratio designs (fuzzy discontinuity, regression kink and their temporal
            // forms) run on a graphless fixed-cutoff design with no validation suite. Their
            // support is carried per fit, off the matrix axis, so there is no coordinate.
            (Some(executed), None)
                if executed_from(&executed)
                    && executed.refute == crate::RefuteSuite::None
                    && contract.graph_class == GraphClass::RandomizedTrial
                    && matches!(
                        contract.body.query.as_ref(),
                        antecedent_io::CausalQueryWire::LocalPolynomialRatio(_)
                    ) => "not_applicable",
            // These checked graphless routes refuse a validation suite at
            // preparation. Only an exact execution stamp and the supported,
            // result-bound route coordinate establish that fact; a detached or
            // merely inspected result remains unknown.
            (Some(executed), None)
                if executed_from(&executed)
                    && executed.refute == crate::RefuteSuite::None
                    && contract.graph_class == GraphClass::RandomizedTrial
                    && contract.structure_source == StructureSource::RandomizedTrial
                    && contract.reasoning.support.as_ref().is_some_and(|slot| {
                        slot.matrix_status.as_ref() == "supported"
                            && slot.matrix_coordinate.as_deref().is_some_and(|coordinate| {
                                match (&self.payload, contract.body.query.as_ref()) {
                                    (ResultPayload::PanelDid(_), antecedent_io::CausalQueryWire::PanelDid(_)) =>
                                        coordinate.starts_with("graphless:difference_in_differences/"),
                                    // The frequentist randomized ITT refuses a validation suite at
                                    // preparation (checked_randomized), like the two routes above.
                                    (ResultPayload::RandomizedEffect(_), antecedent_io::CausalQueryWire::RandomizedEffect(_)) =>
                                        coordinate.starts_with("graphless:randomized_effect/"),
                                    (ResultPayload::PosteriorRow(row), antecedent_io::CausalQueryWire::RandomizedEffect(_)) =>
                                        row.randomized_ipow.is_some()
                                            && coordinate.starts_with("graphless:randomized_effect/")
                                            && coordinate.ends_with("/gaussian_ipow_modular_posterior/conditional_pseudo_posterior_pointwise_95_quantiles"),
                                    _ => false,
                                }
                            })
                    }) => "not_applicable",
            _ => "",
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "basis registration enumerates each supported scientific route"
    )]
    pub(super) fn calibration_bases_with(
        &self,
        contract: &CausalContract,
        identification: Option<&IdentificationSlot>,
    ) -> Vec<antecedent_io::calibration::CalibrationBasisWire> {
        use antecedent_io::calibration::{
            CalibrationBasisWire, CalibrationInference, CalibrationKeyWire, CalibrationScopeWire,
            CalibrationStructure,
        };
        // Refuse before even consulting the support coordinate: neither an
        // unknown-label fallback nor a forged coordinate may normalize this
        // producer-specific construction to a legacy inference family.
        if requires_composite_producer(&contract.inference) {
            return Vec::new();
        }
        let coordinate = contract
            .reasoning
            .support
            .as_ref()
            .and_then(|slot| slot.matrix_coordinate.as_deref())
            .and_then(crate::support::support_cell_from_coordinate);
        let (query, graph_class, structure, inference) = match coordinate {
            Some(cell) => (
                cell.query.to_string(),
                cell.graph_class.to_string(),
                CalibrationStructure::from_axis(cell.structure.as_str()),
                cell.inference.to_string(),
            ),
            None => (
                contract.query_kind.to_string(),
                contract.graph_class.as_str().to_string(),
                if contract.structure_source == StructureSource::GraphPosterior {
                    CalibrationStructure::GraphPosterior
                } else {
                    CalibrationStructure::Fixed
                },
                CalibrationInference::from_label(&contract.inference).as_str().to_string(),
            ),
        };
        // The snapshot's modality, not one re-derived from the compiled plan's
        // data classification: a temporal plan is compiled as `Temporal` for
        // event data too, so re-deriving stamped `series` on an event
        // execution whose snapshot said `event`, and the claim then failed to
        // verify against its own body.
        let modality = contract.modality.as_ref();
        let (label, unidentified_mass) = identification_label(identification);
        let label = antecedent_io::calibration::identification_key(
            label,
            self.identification.derivation.steps.iter().map(|step| step.rule.as_ref()),
        );
        let bayesian = contract.inference.eq_ignore_ascii_case("bayesian");
        let synthetic_average = match contract.body.query.as_ref() {
            antecedent_io::CausalQueryWire::SyntheticControl(q)
                if bayesian
                    && self.logical_plan.estimator.as_deref()
                        == Some("bayesian.synthetic_control") =>
            {
                q.average_calibration_design()
            }
            _ => None,
        };
        let validation =
            self.calibration_validation_axis(contract, coordinate, synthetic_average.is_some());
        let (query, structure) = if validation == "not_applicable" {
            let query = match &self.payload {
                _ if synthetic_average.is_some() => "SyntheticControl",
                _ if matches!(
                    contract.body.query.as_ref(),
                    antecedent_io::CausalQueryWire::LocalPolynomialRatio(_)
                ) =>
                {
                    "LocalPolynomialRatio"
                }
                ResultPayload::LongitudinalRegime(_) => "LongitudinalRegime",
                ResultPayload::SequentialContrast(_) => "SequentialContrast",
                ResultPayload::PanelDid(_) => "PanelDid",
                ResultPayload::Survival(_) => "Survival",
                ResultPayload::RandomizedEffect(_) | ResultPayload::PosteriorRow(_) => {
                    "RandomizedEffect"
                }
                _ => unreachable!("graphless validation was established only for these routes"),
            };
            (query.to_owned(), "design".to_owned())
        } else {
            (query, structure.as_str().to_string())
        };
        let shared = CalibrationKeyWire {
            validation: validation.to_owned(),
            query,
            graph_class,
            structure,
            modality: modality.to_string(),
            inference,
            estimator: self.logical_plan.estimator.as_deref().unwrap_or("").to_string(),
            interval_method: String::new(),
            se_kind: String::new(),
            dependence: String::new(),
            posterior: contract.posterior.to_string(),
            functional: String::new(),
            level: 0.0,
            identification: label.clone(),
        };
        let row_count = analysis_row_count(self, contract);
        if let Some((primary, secondary, draws, evaluated)) =
            longitudinal_schedule_design(self, contract).filter(|_| validation == "not_applicable")
        {
            let basis = |functional: &str, method: IntervalMethod, se_kind: &str, replicates_ok| {
                CalibrationBasisWire {
                    key: CalibrationKeyWire {
                        interval_method: method.as_str().to_owned(),
                        se_kind: se_kind.to_owned(),
                        dependence: "iid".to_owned(),
                        functional: functional.to_owned(),
                        level: crate::result::REPORTED_SE_INTERVAL_LEVEL,
                        ..shared.clone()
                    },
                    scope: CalibrationScopeWire {
                        row_count: evaluated,
                        replicates_ok,
                        posterior_draws: None,
                        unidentified_mass,
                    },
                }
            };
            return match secondary {
                None => vec![basis(primary, IntervalMethod::SimultaneousBand, "", Some(draws))],
                Some(optima) => vec![
                    basis(primary, IntervalMethod::AnalyticSe, "subject_score", None),
                    basis(optima, IntervalMethod::SimultaneousBand, "", Some(draws)),
                ],
            };
        }
        if let Some(rollout) = self.quasi_rollout().filter(|_| {
            !bayesian
                && validation == "not_applicable"
                && matches!(
                    contract.body.query.as_ref(),
                    antecedent_io::CausalQueryWire::LocalPolynomialRatio(_)
                )
        }) {
            // The frequentist local-ratio interval rides on the rollout's overall effect: a
            // delta-method normal interval for an iid design, a moving-block bootstrap
            // Student interval for a temporal one.
            let (method, dependence) = if rollout.design.starts_with("temporal_") {
                (IntervalMethod::BootstrapSe, "moving_block")
            } else {
                (IntervalMethod::AnalyticSe, "iid")
            };
            return vec![CalibrationBasisWire {
                key: CalibrationKeyWire {
                    interval_method: method.as_str().to_owned(),
                    dependence: dependence.to_owned(),
                    level: crate::result::REPORTED_SE_INTERVAL_LEVEL,
                    ..shared
                },
                scope: CalibrationScopeWire {
                    row_count,
                    replicates_ok: (rollout.replicates_requested > 0)
                        .then_some(rollout.replicates_ok),
                    posterior_draws: None,
                    unidentified_mass,
                },
            }];
        }
        if let Some(design) =
            fitted_q_design(self, contract).filter(|_| validation == "not_applicable")
        {
            return vec![CalibrationBasisWire {
                key: CalibrationKeyWire {
                    interval_method: IntervalMethod::PercentileBootstrap.as_str().to_owned(),
                    dependence: "iid".to_owned(),
                    functional: design.to_owned(),
                    level: crate::result::REPORTED_SE_INTERVAL_LEVEL,
                    ..shared
                },
                scope: CalibrationScopeWire {
                    row_count,
                    replicates_ok: self
                        .longitudinal_regime()
                        .and_then(|fit| fit.fitted_q_bootstrap_replicates_ok)
                        .and_then(|completed| u32::try_from(completed).ok()),
                    posterior_draws: None,
                    unidentified_mass,
                },
            }];
        }
        let delayed_survival = match (contract.body.query.as_ref(), self.survival()) {
            (antecedent_io::CausalQueryWire::Survival(query), Some(curve))
                if shared.query == "Survival" =>
            {
                Some((query, curve))
            }
            _ => None,
        };
        if let Some(design) =
            four_period_dr_design(self, contract).filter(|_| validation == "not_applicable")
        {
            return vec![CalibrationBasisWire {
                key: CalibrationKeyWire {
                    interval_method: IntervalMethod::AnalyticSe.as_str().to_owned(),
                    se_kind: "subject_score".to_owned(),
                    dependence: "iid".to_owned(),
                    functional: design.to_owned(),
                    level: crate::result::REPORTED_SE_INTERVAL_LEVEL,
                    ..shared
                },
                scope: CalibrationScopeWire {
                    row_count,
                    replicates_ok: None,
                    posterior_draws: None,
                    unidentified_mass,
                },
            }];
        }
        if matches!(contract.body.query.as_ref(), antecedent_io::CausalQueryWire::LongitudinalRegime(query)
            if (query.periods == 4 && query.method == "sequential_dr")
                || matches!(query.method.as_str(), "fitted_g_formula" | "compare_schedules" | "learn_schedule"))
        {
            // Publication and empirical calibration have distinct scopes. An otherwise
            // admissible interval outside these measured constructions has no fallback key.
            return Vec::new();
        }
        self.reported_interval_bindings(bayesian)
            .into_iter()
            .map(|binding| {
                let (interval_method, functional, dependence) =
                    cluster_reference_key(self, &binding, contract);
                let delayed_functional = delayed_survival.and_then(|(query, curve)| {
                    let counts = Some(curve.assignment_counts);
                    match binding.method {
                        IntervalMethod::SimultaneousBand => curve.difference_band.as_ref().and_then(|band|
                            antecedent_io::graphless_support::survival_band_calibration_functional(
                                query,
                                counts,
                                curve.bootstrap_replicates_requested,
                                band.replicates_ok,
                                &band.times,
                            ),
                        ),
                        IntervalMethod::PercentileBootstrap =>
                            antecedent_io::graphless_support::incidence_calibration_functional(
                                query,
                                curve.minimum_event_risk_set,
                                curve.minimum_horizon_risk_set,
                                curve.bootstrap_replicates_requested,
                                curve.bootstrap_replicates_ok,
                                counts,
                            ),
                        _ => None,
                    }
                });
                let (functional, row_count) = if let Some(delayed) = delayed_functional {
                    (delayed, row_count)
                } else if shared.query == "SyntheticControl"
                    && binding.method == IntervalMethod::PosteriorQuantile
                {
                    synthetic_average.clone().unwrap_or((functional, row_count))
                } else {
                    (functional, row_count)
                };
                CalibrationBasisWire {
                    key: CalibrationKeyWire {
                        interval_method: interval_method.to_string(),
                        se_kind: if shared.query == "SequentialContrast"
                            && binding.method == IntervalMethod::AnalyticSe
                        {
                            "crossfit_score"
                        } else {
                            binding.se_kind.map_or("", |kind| kind.as_str())
                        }
                        .to_string(),
                        dependence: dependence.to_string(),
                        functional,
                        level: if binding.level.is_finite() { binding.level } else { 0.0 },
                        ..shared.clone()
                    },
                    scope: CalibrationScopeWire {
                        row_count,
                        replicates_ok: binding.replicates_ok,
                        posterior_draws: binding.posterior_draws.or_else(|| {
                            (binding.method == IntervalMethod::PosteriorQuantile)
                                .then_some(contract.posterior_draws)
                                .flatten()
                        }),
                        unidentified_mass,
                    },
                }
            })
            .collect()
    }
}

/// `point` when every structural mass is identified under an identified
/// status; `partial` otherwise. Returns the non-identified mass beside it.
pub(super) fn identification_label(slot: Option<&IdentificationSlot>) -> (&'static str, f64) {
    let Some(slot) = slot else {
        return ("partial", 1.0);
    };
    let unidentified = slot.unidentified_mass + slot.unevaluable_mass + slot.incomplete_search_mass;
    let identified_status = matches!(
        slot.status,
        IdentificationStatus::NonparametricallyIdentified
            | IdentificationStatus::IdentifiedUnderParametricRestrictions
            | IdentificationStatus::IdentifiedUnderPriorRestrictions
    );
    if identified_status && unidentified <= 1e-12 {
        ("point", unidentified)
    } else {
        ("partial", unidentified)
    }
}

/// Functional label of `query` for the calibration key: what the support
/// axis query name leaves open and a coverage measurement depends on.
#[allow(clippy::too_many_lines, reason = "a table-driven case list or fixture-heavy check")]
pub(super) fn functional_label(query: &CausalQuery) -> String {
    fn population(population: &TargetPopulation) -> &'static str {
        match population {
            TargetPopulation::AllObserved => "all_observed",
            TargetPopulation::Treated => "treated",
            TargetPopulation::Untreated => "untreated",
            TargetPopulation::Environment(_) => "environment",
            TargetPopulation::Predicate(_) => "predicate",
            TargetPopulation::CustomDistribution(_) => "custom_distribution",
            TargetPopulation::RowWeights { .. } => "row_weights",
            TargetPopulation::LocalAtCutoff { .. } => "local_at_cutoff",
            _ => "other_population",
        }
    }
    fn outcome(functional: &antecedent_core::OutcomeFunctional) -> String {
        match functional {
            antecedent_core::OutcomeFunctional::Mean => "mean".into(),
            antecedent_core::OutcomeFunctional::Exceedance(_) => "exceedance".into(),
            antecedent_core::OutcomeFunctional::ExceedanceGrid(_) => "exceedance_grid".into(),
            antecedent_core::OutcomeFunctional::Quantile(tau) => {
                format!("quantile:{}", tau.to_f64())
            }
            _ => "other_functional".into(),
        }
    }
    fn policy(policy: &antecedent_core::TemporalPolicy) -> String {
        match policy {
            antecedent_core::TemporalPolicy::Pulse { .. } => "pulse".into(),
            antecedent_core::TemporalPolicy::Sustained { from, until } => {
                format!("sustained:{}", i64::from(*until) - i64::from(*from) + 1)
            }
            antecedent_core::TemporalPolicy::Dynamic { active_at, .. } => {
                format!("dynamic:{}", active_at.len())
            }
            _ => "other_policy".into(),
        }
    }
    match query {
        CausalQuery::AverageEffect(q) => {
            format!("{}.{}", population(&q.target_population), outcome(&q.outcome_functional))
        }
        CausalQuery::ConditionalEffect(q) => format!(
            "{}.{}",
            population(&q.inner.target_population),
            outcome(&q.inner.outcome_functional)
        ),
        CausalQuery::Mediation(q) => {
            let contrast = match q.contrast {
                antecedent_core::MediationContrast::Total => "total",
                antecedent_core::MediationContrast::Direct => "direct",
                antecedent_core::MediationContrast::Mediated => "mediated",
                antecedent_core::MediationContrast::NaturalDirect => "natural_direct",
                antecedent_core::MediationContrast::NaturalIndirect => "natural_indirect",
            };
            format!("{contrast}.{}", population(&q.target_population))
        }
        CausalQuery::NestedCounterfactual(_) => "natural_direct_shared_exogenous".into(),
        CausalQuery::Counterfactual(q)
            if q.outcomes.len() == 1
                && q.interventions.len() == 1
                && q.joint_control.is_empty() =>
        {
            "counterfactual.mean_ite".into()
        }
        CausalQuery::TemporalEffect(q) => format!(
            "{}.h{}.{}",
            policy(&q.policy),
            q.horizon_steps,
            population(&q.target_population)
        ),
        CausalQuery::Response(q) => {
            let observation = match q.observation {
                antecedent_core::ObservationSpec::Complete => "complete",
                _ => "observation_adjusted",
            };
            let temporal = q.temporal.as_ref().map_or_else(String::new, |spec| {
                let horizons: Vec<String> = spec.horizons.iter().map(u32::to_string).collect();
                format!(".{}.h{}", policy(&spec.policy), horizons.join(","))
            });
            format!(
                "{}.{}.{observation}{temporal}",
                population(&q.target_population),
                outcome(&q.outcome_functional)
            )
        }
        CausalQuery::Distribution(q) => population(&q.target_population).into(),
        CausalQuery::PathSpecific(q) => population(&q.target_population).into(),
        CausalQuery::AnomalyAttribution(q)
            if q.targets.len() == 1
                && q.unit_rows.is_none()
                && matches!(q.reference, antecedent_core::AnomalyReference::Fixed { .. }) =>
        {
            "mean_anomaly_score.fixed_reference".into()
        }
        CausalQuery::ChangeAttribution(q)
            if q.components == antecedent_core::AttributionComponents::Mechanisms =>
        {
            "change_attribution.mechanism_total".into()
        }
        CausalQuery::Transport(q)
            if q.catalog.is_none()
                && q.weighted_target.is_none()
                && q.source_experiments.len() == 1
                && matches!(
                    q.response.functional,
                    antecedent_core::ResponseFunctional::MeanCurve { .. }
                ) =>
        {
            "transport.target_mean_contrast".into()
        }
        CausalQuery::Discover(q) => {
            format!("discover.{}.{}.{}", q.method.id(), q.output().as_str(), q.inference().as_str())
        }
        CausalQuery::Attribute(q) => format!("attribute.{}", q.target.as_str()),
        CausalQuery::Simulate(q) => format!("simulate.{}", q.target.as_str()),
        CausalQuery::TemporalDesign(q) => format!("temporal_design.{}", q.design_name()),
        CausalQuery::IvBounds(_) => "iv_bounds.binary_instrument".into(),
        CausalQuery::Association(q) => format!("association.{}", q.functional.as_str()),
        CausalQuery::Interference(q) => interference_design_label(q),
        _ => String::new(),
    }
}

/// Calibration label of an interference design.
///
/// The design-based Horvitz–Thompson / Hájek route (`interference.ht_hajek`) runs Bernoulli and
/// complete randomization under every built-in exposure mapping, and its coverage records were
/// measured under Bernoulli assignment with `NeighborCount` exposure. Every other assignment and
/// mapping pair of that route is its own construction, labelled
/// `interference.<assignment>.<mapping>`, so it binds only to records measured under that pair
/// and reports coverage not measured until one is earned. Bernoulli with `NeighborCount` keeps the
/// empty label its records carry (its key and program identity are unchanged); the cluster,
/// saturation and observational designs run their own estimators and keep the empty label too.
fn interference_design_label(query: &antecedent_core::InterferenceQuery) -> String {
    use antecedent_core::{AssignmentDesign, ExposureMapping};
    let assignment = match &query.assignment {
        AssignmentDesign::Bernoulli { .. } => "bernoulli",
        AssignmentDesign::CompleteRandomization { .. } => "complete_randomization",
        _ => return String::new(),
    };
    let mapping = match &query.exposure {
        ExposureMapping::NeighborCount if assignment == "bernoulli" => return String::new(),
        ExposureMapping::OwnTreatment => "own_treatment",
        ExposureMapping::NeighborCount => "neighbor_count",
        ExposureMapping::NeighborFraction => "neighbor_fraction",
        ExposureMapping::WeightedNeighborExposure => "weighted_neighbor_exposure",
        ExposureMapping::Custom(_) => "custom",
    };
    format!("interference.{assignment}.{mapping}")
}

/// Calibration label of a non-default propensity overlap policy.
///
/// A propensity-score estimator (weighting, matching, stratification,
/// distance matching, AIPW) clips propensities into `[0.01, 0.99]` and trims
/// nothing by default, and every coverage record for those estimators was
/// measured there. Any other clip or trim is a different construction (a trim
/// also changes the population the interval covers), so it is appended to the
/// functional label and binds only to records measured under it. `None` at the
/// default policy and for estimators that fit no propensity model.
pub(super) fn overlap_label(study: &Study, resolved_estimator: Option<&str>) -> Option<String> {
    let configured = study
        .declared
        .estimator_spec
        .as_deref()
        .and_then(crate::estimator_spec::EstimatorSpec::propensity_overlap);
    let policy = if let Some(policy) = configured {
        policy
    } else {
        let estimator = study.declared.estimator.map(|id| id.as_str()).or(resolved_estimator)?;
        if !matches!(
            estimator,
            "propensity.weighting"
                | "propensity.matching"
                | "propensity.stratification"
                | "distance.matching"
                | "aipw"
        ) {
            return None;
        }
        study.declared.overlap_policy?
    };
    let policy = policy.canonical();
    if policy == antecedent_estimate::default_propensity_overlap().canonical() {
        return None;
    }
    Some(match policy.bounds() {
        None => "overlap=explicit_override".into(),
        Some((clip, trim)) => {
            let bound = |value: Option<f64>| value.map_or_else(|| "none".into(), |v| v.to_string());
            format!("overlap=clip:{},trim:{}", bound(clip), bound(trim))
        }
    })
}

/// Posterior construction label: backend, likelihood and prior.
pub(super) fn posterior_label(inference: &InferenceMode, rank_interval: bool) -> String {
    let InferenceMode::Bayesian(cfg) = inference else {
        return String::new();
    };
    let backend = match cfg.backend {
        antecedent_estimate::BayesianBackendKind::ConjugateGaussian => "conjugate_gaussian",
        antecedent_estimate::BayesianBackendKind::Laplace => "laplace",
        antecedent_estimate::BayesianBackendKind::Hmc => "hmc",
    };
    let likelihood = match cfg.likelihood {
        antecedent_prob::BayesLikelihood::GaussianIdentity => "gaussian_identity",
        antecedent_prob::BayesLikelihood::BernoulliLogit => "bernoulli_logit",
        antecedent_prob::BayesLikelihood::BernoulliProbit => "bernoulli_probit",
        antecedent_prob::BayesLikelihood::PoissonLog => "poisson_log",
    };
    let prior =
        if cfg.prior.is_some() || cfg.prior_artifact.is_some() || cfg.external_compose.is_some() {
            "prior=supplied".to_string()
        } else {
            format!("prior_scale={}", cfg.prior_scale)
        };
    // Below the measured draw count the g-computation's effect interval is the exchangeable-rank
    // interval of its draws, not the type-7 interval its 1,000-draw records measured: another
    // construction, keyed apart. The default count and above keep the original label.
    let interval = if rank_interval
        && matches!(cfg.backend, antecedent_estimate::BayesianBackendKind::Laplace)
        && cfg.n_draws < antecedent_estimate::LAPLACE_RANK_INTERVAL_BELOW_DRAWS
    {
        ".rank_quantile_interval"
    } else {
        ""
    };
    format!("{backend}.{likelihood}.{prior}{interval}")
}

/// Project a computed slot onto the claim envelope's view.
pub(super) fn calibration_view(slot: &CalibrationSlotWire) -> CalibrationView {
    CalibrationView {
        interval_counts: slot.interval_counts.map(|c| antecedent_contract::claim::IntervalCounts {
            attempted: c.attempted,
            returned: c.returned,
            covered: c.covered,
        }),
        status: Arc::from(slot.status.as_str()),
        record_id: slot.record_id.as_deref().map(Arc::from),
        reason: slot.reason.as_deref().map(Arc::from),
        scope_n: slot.scope_n,
        scope_dependence: slot.scope_dependence.as_deref().map(Arc::from),
        calibration_sha: slot.calibration_sha.as_deref().map(Arc::from),
        scope_n_max: slot.scope_n_max,
        nominal: slot.nominal,
        observed: slot.observed,
        basis: slot.basis.as_ref().map(|basis| {
            let key = &basis.key;
            antecedent_core::CalibrationBasis::new(
                [
                    Arc::from(key.query.as_str()),
                    Arc::from(key.graph_class.as_str()),
                    Arc::from(key.structure.as_str()),
                    Arc::from(key.modality.as_str()),
                    Arc::from(key.inference.as_str()),
                    Arc::from(key.estimator.as_str()),
                    Arc::from(key.interval_method.as_str()),
                    Arc::from(key.se_kind.as_str()),
                    Arc::from(key.dependence.as_str()),
                    Arc::from(key.posterior.as_str()),
                    Arc::from(key.functional.as_str()),
                ],
                key.level,
                Arc::from(key.identification.as_str()),
                basis.scope.row_count,
                basis.scope.replicates_ok,
                basis.scope.posterior_draws,
                basis.scope.unidentified_mass,
            )
            .with_validation(Arc::<str>::from(key.validation.as_str()))
        }),
        secondary: slot.secondary.iter().map(calibration_view).collect(),
    }
}

/// The inverse of [`calibration_view`]: the claim section stores the slot the
/// claim computed, basis included, so the consumer re-derives it.
pub(super) fn calibration_wire(view: &CalibrationView) -> CalibrationSlotWire {
    CalibrationSlotWire {
        interval_counts: view.interval_counts.map(|c| {
            antecedent_io::coverage_records_data::IntervalCounts {
                attempted: c.attempted,
                returned: c.returned,
                covered: c.covered,
            }
        }),
        status: view.status.as_ref().into(),
        record_id: view.record_id.as_ref().map(ToString::to_string),
        reason: view.reason.as_ref().map(ToString::to_string),
        scope_n: view.scope_n,
        scope_dependence: view.scope_dependence.as_ref().map(ToString::to_string),
        calibration_sha: view.calibration_sha.as_ref().map(ToString::to_string),
        scope_n_max: view.scope_n_max,
        nominal: view.nominal,
        observed: view.observed,
        basis: view.basis.as_ref().map(antecedent_io::calibration::CalibrationBasisWire::from),
        secondary: view.secondary.iter().map(calibration_wire).collect(),
    }
}

pub(super) fn overlap_policy_tag(policy: antecedent_estimate::OverlapPolicy) -> String {
    match policy.bounds() {
        None => "explicit_override".into(),
        Some((clip, trim)) => {
            format!(
                "require_diagnostics:clip={}:trim={}",
                clip.map_or_else(|| "none".into(), ordered_float_bits),
                trim.map_or_else(|| "none".into(), ordered_float_bits),
            )
        }
    }
}

pub(super) fn ordered_float_bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

#[cfg(test)]
mod graph_imputation_inference_guard_tests {
    use super::requires_composite_producer;

    #[test]
    fn versioned_or_mutated_composite_labels_cannot_fall_back_to_frequentist() {
        assert!(requires_composite_producer("GraphImputationCompositeV1"));
        assert!(requires_composite_producer("graphimputationcompositev0"));
        assert!(requires_composite_producer("GRAPHIMPUTATIONCOMPOSITEV1.extra"));
        assert!(!requires_composite_producer("Frequentist"));
        assert!(!requires_composite_producer("Bayesian"));
        assert!(!requires_composite_producer(""));
        assert!(!requires_composite_producer("graphimputation"));
        assert!(!requires_composite_producer("xgraphimputationcomposite"));
        assert!(!requires_composite_producer(" graphimputationcomposite"));
        assert!(requires_composite_producer("GraphImputationComposite"));
    }
}

#[cfg(test)]
mod identification_key_tests {
    use super::identification_label;
    use antecedent_contract::IdentificationSlot;
    use antecedent_core::IdentificationStatus;

    fn slot(status: IdentificationStatus, unidentified: f64) -> IdentificationSlot {
        IdentificationSlot::new(
            status,
            1.0 - unidentified,
            unidentified,
            0.0,
            0.0,
            true,
            None,
            false,
        )
    }

    /// The key is the match key coverage records were measured under, not a standing: a slot
    /// is `point` only with every structural mass identified under an identifying status, and
    /// a slot reads as calibrated only from a record measured under the same key (the
    /// attesting-record rule). Prior restrictions keep the `point` key their records carry.
    #[test]
    fn site_identification_key_is_point_only_with_all_mass_identified() {
        assert_eq!(identification_label(None), ("partial", 1.0));
        for status in IdentificationStatus::ALL {
            let (key, rest) = identification_label(Some(&slot(status, 0.0)));
            let identifying = matches!(
                status,
                IdentificationStatus::NonparametricallyIdentified
                    | IdentificationStatus::IdentifiedUnderParametricRestrictions
                    | IdentificationStatus::IdentifiedUnderPriorRestrictions
            );
            assert_eq!(key, if identifying { "point" } else { "partial" }, "{status:?}");
            assert_eq!(rest.to_bits(), 0.0_f64.to_bits());
            let (key, rest) = identification_label(Some(&slot(status, 0.25)));
            assert_eq!(key, "partial", "{status:?} with unidentified mass");
            assert_eq!(rest.to_bits(), 0.25_f64.to_bits());
        }
    }
}
