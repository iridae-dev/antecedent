//! Checked-target and execution inspection on `PreparedAnalysis`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};
use serde_json::Value;

use super::{
    ClickControls, FrameInput, PyPreparedAnalysis, contract_to_map, insert_reuse_identities,
    map_ate, require_prepared_names, response_from_study,
};
use crate::response_api::ResponseAnalysisResult;
use crate::{AteAnalysisResult, py_err, py_execution_context_ext};

#[pymethods]
impl PyPreparedAnalysis {
    /// The weighted target population declared at prepare, with its overlap diagnostics.
    fn weighted_target_report<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .weighted_target_report()
            .map(|report| crate::weighted_target_api::report_to_dict(py, report))
            .transpose()
    }

    /// Independent execution header sharing immutable native prepared storage.
    fn fork(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            names: self.names.clone(),
            last: None,
            last_study: None,
            last_seed: self.last_seed,
            last_threads: self.last_threads,
            series: self.series,
        }
    }

    /// Requote the same native snapshot under explicit execution controls, without fitting.
    #[pyo3(signature = (*, seed=1, threads=None))]
    fn reconfigure_execution(
        &self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
    ) -> PyResult<Self> {
        let inner = Arc::clone(&self.inner);
        let names = self.names.clone();
        let series = self.series;
        crate::detach_catch(py, move || {
            let resolved_threads = crate::resolve_user_threads(threads);
            let ctx = py_execution_context_ext(
                seed,
                resolved_threads,
                None,
                None,
                Some(crate::PY_DEFAULT_CACHE_MAX_BYTES),
            );
            let prepared = inner.reconfigure_execution(&ctx).map_err(py_err)?;
            Ok(super::finished_prepared_under(prepared, names, series, seed, resolved_threads))
        })
    }

    /// Branch onto a new owned snapshot; never execute the resulting study.
    #[pyo3(signature = (columns, *, frame=None, seed=1, threads=None))]
    fn bind_snapshot(
        &self,
        py: Python<'_>,
        columns: Vec<Bound<'_, PyAny>>,
        frame: Option<&Bound<'_, PyDict>>,
        seed: u64,
        threads: Option<u32>,
    ) -> PyResult<Self> {
        let data = FrameInput::ingest(py, &self.names, columns, frame)?;
        let inner = Arc::clone(&self.inner);
        let names = self.names.clone();
        let series = self.series;
        crate::detach_catch(py, move || {
            let resolved_threads = crate::resolve_user_threads(threads);
            let ctx = py_execution_context_ext(
                seed,
                resolved_threads,
                None,
                None,
                Some(crate::PY_DEFAULT_CACHE_MAX_BYTES),
            );
            let rebound = match data {
                FrameInput::Series(data) if !series => inner.rebind_data(data, &ctx),
                input => match input.materialize()? {
                    super::FrameData::Series(data) => inner.rebind_series(data, &ctx),
                    super::FrameData::Panel(data) => inner.rebind_panel(data, &ctx),
                    super::FrameData::MultiEnv(data) => inner.rebind_multi_env(data, &ctx),
                    super::FrameData::Events(data, interval, _retention) => inner.rebind_series(
                        data.align_to_grid_in(interval, &ctx).map_err(py_err)?,
                        &ctx,
                    ),
                },
            }
            .map_err(py_err)?;
            Ok(super::finished_prepared_under(rebound, names, series, seed, resolved_threads))
        })
    }

    /// Cached identification product; never identifies or fits again.
    fn identification_json(&self) -> PyResult<String> {
        let mut details = self.inner.identification_details().map_err(crate::py_err)?;
        details["names"] = serde_json::json!(self.names);
        serde_json::to_string(&details).map_err(|error| crate::value_err(error.to_string()))
    }

    /// One view over every layer of the prepared program as JSON: the lowered
    /// program, the identification preparation installed, the physical plan and
    /// the sealed operation retained, with that operation's inspection record
    /// under `operation_detail`. Never identifies, fits or scans.
    fn plan_view_json(&self, py: Python<'_>) -> PyResult<String> {
        crate::detach_catch(py, || {
            let view = self.inner.plan_view().map_err(py_err)?;
            let mut json = view.to_json();
            json["names"] = serde_json::json!(self.names);
            json["operation_detail"] = self.operation_detail();
            serde_json::to_string(&json).map_err(|error| crate::value_err(error.to_string()))
        })
    }

    /// Readable report of this handle as Markdown or HTML: the executed claim when an
    /// estimate has run, otherwise the prepared contract, with the plan view of the program.
    /// The Rust renderer reads the records only; it identifies, fits and scans nothing.
    #[pyo3(signature = (format="markdown"))]
    fn report(&self, py: Python<'_>, format: &str) -> PyResult<String> {
        let format = antecedent::report::ReportFormat::from_name(format).ok_or_else(|| {
            crate::value_err(format!(
                "unknown report format {format:?}; use \"markdown\" or \"html\""
            ))
        })?;
        let ctx = py_execution_context_ext(
            self.last_seed,
            self.last_threads,
            None,
            None,
            Some(crate::PY_DEFAULT_CACHE_MAX_BYTES),
        );
        // The report reads the handle the last execution ran on, so a retarget or a
        // second-click refute is reported under the contract it executed under.
        let inner = if self.last.is_some() {
            self.last_study.as_ref().unwrap_or(&self.inner)
        } else {
            &self.inner
        };
        crate::detach_catch(py, || inner.report(self.last.as_deref(), &ctx, format).map_err(py_err))
    }

    /// Whether the last execution carries the contract it ran under. A functional-validation
    /// result does not: the handle's contract names a run with no validation, which does not
    /// describe it.
    fn has_execution_contract(&self) -> bool {
        self.last.as_ref().is_some_and(|result| result.executed_contract().is_some())
    }

    /// Whether retained response checks describe completions rather than the whole result.
    fn response_checks_are_scoped(&self) -> bool {
        self.last.as_ref().is_some_and(|result| result.response_checks_are_scoped())
    }

    /// Capture native contract and evidence at the explicit execution boundary.
    /// Posterior draw payloads and response values are not serialized into this record.
    #[pyo3(signature = (*, outcome_units=None, population="target", transform="identity", slots_only=false))]
    fn execution_record_json(
        &self,
        py: Python<'_>,
        outcome_units: Option<&str>,
        population: &str,
        transform: &str,
        slots_only: bool,
    ) -> PyResult<String> {
        let record =
            self.record_value(py, outcome_units, population, transform, slots_only, None)?;
        serde_json::to_string(&record).map_err(|error| crate::value_err(error.to_string()))
    }

    /// Hand off the same record as ordinary Python containers, without a text round trip.
    #[pyo3(signature = (*, outcome_units=None, population="target", transform="identity", slots_only=false))]
    fn execution_record<'py>(
        &self,
        py: Python<'py>,
        outcome_units: Option<&str>,
        population: &str,
        transform: &str,
        slots_only: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut columns = QueryColumns::default();
        let record = self.record_value(
            py,
            outcome_units,
            population,
            transform,
            slots_only,
            Some(&mut columns),
        )?;
        let result = RecordValue(&record).into_pyobject(py)?;
        columns.attach(&result)?;
        Ok(result)
    }

    /// Private live projection. Only the transport of dense scalar columns
    /// differs from execution_record(slots_only=True).
    fn _execution_slots<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut columns = QueryColumns { packed: true, ..Default::default() };
        let record = self.record_value(py, None, "target", "identity", true, Some(&mut columns))?;
        let result = RecordValue(&record).into_pyobject(py)?;
        columns.attach(&result)?;
        Ok(result)
    }

    /// Inspection of the frozen execution, using the executed reasoning slots.
    #[pyo3(signature = (*, outcome_units=None, population="target", transform="identity"))]
    pub(crate) fn execution_contract(
        &self,
        py: Python<'_>,
        outcome_units: Option<&str>,
        population: &str,
        transform: &str,
    ) -> PyResult<std::collections::HashMap<String, String>> {
        let result = self
            .last
            .as_ref()
            .ok_or_else(|| crate::value_err("estimate before inspecting an execution"))?;
        let inner = self.last_study.as_ref().unwrap_or(&self.inner);
        let ctx = py_execution_context_ext(
            self.last_seed,
            self.last_threads,
            None,
            None,
            Some(crate::PY_DEFAULT_CACHE_MAX_BYTES),
        );
        // The contract the execution ran under, with the identities the export
        // carries: a retarget moves the target population and its weighting
        // identity, and a second-click refute moves the validation suite.
        let labels =
            outcome_units.map(|outcome_units| antecedent::contract::ResponseCoordinateLabels {
                outcome_units,
                population_id: population,
                transform_id: transform,
            });
        let (mut contract, claim) = crate::detach_catch(py, || {
            inner
                .execution_contract_with_quantity_labels(result, &ctx, labels.as_ref())
                .map_err(py_err)
        })?;
        contract.reasoning = claim.reasoning;
        let mut report =
            contract_to_map(&contract, inner.schema(), inner.query(), inner.population_registry());
        insert_reuse_identities(
            &mut report,
            inner.score_reuse_identity().map_err(py_err)?,
            inner.adjusted_fit_reuse_identity().map_err(py_err)?,
            result.row_weights().as_ref().map(|binding| binding.target_weights),
        );
        report.insert("claim_id".into(), claim.claim_id.to_hex());
        report.insert("calibration_status".into(), claim.calibration.status.to_string());
        if let Some(record_id) = &claim.calibration.record_id {
            report.insert("calibration_record_id".into(), record_id.to_string());
        }
        if let Some(reason) = &claim.calibration.reason {
            report.insert("calibration_reason".into(), reason.to_string());
        }
        if let Some(scope_n) = claim.calibration.scope_n {
            report.insert("calibration_scope_n".into(), scope_n.to_string());
        }
        if let Some(dep) = &claim.calibration.scope_dependence {
            report.insert("calibration_scope_dependence".into(), dep.to_string());
        }
        if let Some(sha) = &claim.calibration.calibration_sha {
            report.insert("calibration_sha".into(), sha.to_string());
        }
        if let Some(level) = claim.calibration.nominal {
            report.insert("calibration_level".into(), level.to_string());
        }
        if let Some(observed) = claim.calibration.observed {
            report.insert("calibration_observed_coverage".into(), observed.to_string());
        }
        if let Some(basis) = &claim.calibration.basis
            && basis.query.as_ref() == "SyntheticControl"
            && basis.functional.starts_with("synthetic_control/")
        {
            report.insert("calibration_panel_functional".into(), basis.functional.to_string());
            report.insert("calibration_pre_treatment_periods".into(), basis.row_count.to_string());
            report.insert("calibration_level".into(), basis.level.to_string());
        }
        if let Some(counts) = claim.calibration.interval_counts {
            report.insert("calibration_attempted_panels".into(), counts.attempted.to_string());
            report.insert("calibration_returned_intervals".into(), counts.returned.to_string());
            report.insert("calibration_covered_intervals".into(), counts.covered.to_string());
        }
        Ok(report)
    }

    /// Tier overlap and E-value diagnostics read off the last executed tiered result.
    ///
    /// Reads only what the executed result carries; nothing is refit. A refusal is the facade's
    /// own registered code and `tier_diagnostics.*` detail.
    #[pyo3(signature = (*, cancel=None))]
    fn tier_diagnostics_json(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        use antecedent::analysis::{TierDesign, tier_diagnostics};
        use antecedent::estimate::Availability;

        let result = self
            .last
            .as_ref()
            .ok_or_else(|| crate::value_err("estimate before reading tier diagnostics"))?;
        let ctx = py_execution_context_ext(
            self.last_seed,
            self.last_threads,
            cancel.map(|c| c.inner),
            None,
            Some(crate::PY_DEFAULT_CACHE_MAX_BYTES),
        );
        let name_of = |id: antecedent::prelude::VariableId| {
            self.names.get(id.as_usize()).cloned().unwrap_or_else(|| id.to_string())
        };
        let unavailable = |u: &antecedent::estimate::Unavailable| {
            serde_json::json!({
                "available": false, "code": u.code, "detail": u.detail, "reason": u.reason,
            })
        };
        let report = py.detach(|| tier_diagnostics(result, &ctx)).map_err(|error| {
            crate::refusal(error.code, format!("{}: {}", error.detail, error.message))
        })?;
        let design = match &report.design {
            TierDesign::CoDeterminedClosure { adjustment, rows, propensity_scored } => {
                serde_json::json!({
                    "kind": "co_determined_closure",
                    "adjustment": adjustment.iter().copied().map(&name_of).collect::<Vec<_>>(),
                    "rows": rows,
                    "propensity_scored": propensity_scored,
                })
            }
            TierDesign::UnknownScenarios { scenarios } => serde_json::json!({
                "kind": "unknown_scenarios",
                "scenarios": scenarios.iter().map(|s| serde_json::json!({
                    "method": s.method.as_ref(),
                    "adjustment": s.adjustment.iter().copied().map(&name_of).collect::<Vec<_>>(),
                    "effect": s.effect,
                })).collect::<Vec<_>>(),
            }),
        };
        let overlap = match &report.overlap {
            Availability::Available(o) => serde_json::json!({
                "available": true,
                "propensity_min": o.propensity_min,
                "propensity_max": o.propensity_max,
                "ess": o.ess,
                "extreme_weight_count": o.extreme_weight_count,
                "excluded_fraction": o.excluded_fraction,
                "target_population_support": o.target_population_support,
                "excluded_regions": o.excluded_regions.iter()
                    .map(|r| [r.low, r.high]).collect::<Vec<_>>(),
                "clip": o.clip,
                "trim": o.trim,
                "retained_fraction": o.retained_fraction,
                "clip_sensitivity": o.clip_sensitivity.as_ref().map(|c| serde_json::json!({
                    "thresholds": c.thresholds.as_ref(),
                    "ess": c.ess.as_ref(),
                    "treated_ess": c.treated_ess.as_ref(),
                    "control_ess": c.control_ess.as_ref(),
                    "extreme_weight_counts": c.extreme_weight_counts.as_ref(),
                })),
            }),
            Availability::Unavailable(u) => unavailable(u),
        };
        let point = match &report.evalue.point {
            Availability::Available(p) => serde_json::json!({
                "available": true, "value": p.value, "method": p.method.as_ref(),
            }),
            Availability::Unavailable(u) => unavailable(u),
        };
        let payload = serde_json::json!({
            "design": design,
            "overlap": overlap,
            "evalue": { "point": point, "interval": unavailable(&report.evalue.interval) },
        });
        serde_json::to_string(&payload).map_err(|error| crate::value_err(error.to_string()))
    }

    /// Frozen reference to the last execution, sharing immutable Rust resources.
    fn snapshot(&self) -> PyResult<Self> {
        let last = self
            .last
            .clone()
            .ok_or_else(|| crate::value_err("estimate before taking a result snapshot"))?;
        Ok(Self {
            inner: self.last_study.clone().unwrap_or_else(|| Arc::clone(&self.inner)),
            names: self.names.clone(),
            last: Some(last),
            last_study: self.last_study.clone(),
            last_seed: self.last_seed,
            last_threads: self.last_threads,
            series: self.series,
        })
    }

    /// Execute the retained data without crossing cell buffers through Python again.
    ///
    /// `cancel` / `on_progress` apply to this click; `on_stage` streams its
    /// stages where the route has them and is refused where it does not.
    #[pyo3(signature = (*, seed=1, threads=None, cancel=None, on_progress=None, on_stage=None))]
    fn estimate_bound(
        &mut self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
        on_progress: Option<Bound<'_, PyAny>>,
        on_stage: Option<Bound<'_, PyAny>>,
    ) -> PyResult<AteAnalysisResult> {
        let controls = ClickControls::parse(cancel, on_progress.as_ref(), on_stage.as_ref())?;
        self.click_bound(py, seed, threads, controls, map_ate)
    }

    #[pyo3(signature = (*, seed=1, threads=None, cancel=None, on_progress=None, on_stage=None))]
    fn estimate_response_bound(
        &mut self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
        on_progress: Option<Bound<'_, PyAny>>,
        on_stage: Option<Bound<'_, PyAny>>,
    ) -> PyResult<ResponseAnalysisResult> {
        let controls = ClickControls::parse(cancel, on_progress.as_ref(), on_stage.as_ref())?;
        self.click_bound(py, seed, threads, controls, response_from_study)
    }

    /// Execute on a panel, multi-environment, or event frame of the prepared schema.
    ///
    /// Returns the ATE-shaped result, or the response result when `response=True`.
    #[pyo3(signature = (
        names, columns, frame, *, response=false, seed=1, threads=None,
        cancel=None, on_progress=None, on_stage=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn estimate_frame(
        &mut self,
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        frame: Bound<'_, PyDict>,
        response: bool,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
        on_progress: Option<Bound<'_, PyAny>>,
        on_stage: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        require_prepared_names(&self.names, &names, "estimate")?;
        let controls = ClickControls::parse(cancel, on_progress.as_ref(), on_stage.as_ref())?;
        let data = FrameInput::ingest(py, &names, columns, Some(&frame))?;
        if response {
            let out = self.click(py, data, seed, threads, controls, response_from_study)?;
            Ok(Py::new(py, out)?.into_any())
        } else {
            let out = self.click(py, data, seed, threads, controls, map_ate)?;
            Ok(Py::new(py, out)?.into_any())
        }
    }

    /// Whether estimates of this handle stream progressive stages (`on_stage`).
    fn streams_stages(&self) -> bool {
        self.inner.streams_stages()
    }

    /// Re-bind caller custom validators by their attested names.
    ///
    /// The validators are in-process callbacks: a loaded claim carries their
    /// attested results, never the callables, so a rebound study must present
    /// exactly the names its claims attest.
    fn rebind_validators(&mut self, validators: Bound<'_, PyAny>) -> PyResult<()> {
        let parsed = crate::callbacks::parse_validators(Some(&validators))?;
        let mut study = (*self.inner).clone();
        study.rebind_custom_validators(parsed.clone()).map_err(py_err)?;
        // The study the last execution ran on carries its own frozen callbacks; a
        // second-click refutation and a snapshot read it, so it is rebound with the
        // same callables. Both are replaced only once both rebinds succeed.
        let last_study = match &self.last_study {
            Some(last) => {
                let mut rebound = (**last).clone();
                rebound.rebind_custom_validators(parsed).map_err(py_err)?;
                Some(Arc::new(rebound))
            }
            None => None,
        };
        self.inner = Arc::new(study);
        if last_study.is_some() {
            self.last_study = last_study;
        }
        Ok(())
    }

    /// Attested custom-validator names frozen at prepare, in order.
    fn validator_names(&self) -> Vec<String> {
        self.inner.custom_validator_names().iter().map(|name| (*name).to_string()).collect()
    }
}

impl PyPreparedAnalysis {
    // One projection for the live bridge and the compatibility JSON method.
    fn record_value<'py>(
        &self,
        py: Python<'py>,
        outcome_units: Option<&str>,
        population: &str,
        transform: &str,
        slots_only: bool,
        columns: Option<&mut QueryColumns<'py>>,
    ) -> PyResult<Value> {
        let result = self
            .last
            .as_ref()
            .ok_or_else(|| crate::value_err("estimate before capturing an execution record"))?;
        let inner = self.last_study.as_ref().unwrap_or(&self.inner);
        let ctx = py_execution_context_ext(
            self.last_seed,
            self.last_threads,
            None,
            None,
            Some(crate::PY_DEFAULT_CACHE_MAX_BYTES),
        );
        let labels =
            outcome_units.map(|outcome_units| antecedent::contract::ResponseCoordinateLabels {
                outcome_units,
                population_id: population,
                transform_id: transform,
            });
        let (mut section, body) = crate::detach_catch(py, || {
            inner
                .execution_record_with_quantity_labels(result, &ctx, labels.as_ref())
                .map_err(py_err)
        })?;
        if let Some(columns) = columns {
            columns.extract(py, &mut section.target.query)?;
        }
        let response = body.response.as_ref().map(|response| {
            serde_json::json!({
                "uncertainty": response.uncertainty,
                "support": response.support,
            })
        });
        let structural = body.structural_response.as_ref().map(|response| {
            serde_json::json!({
                "identified_set_interval": response.identified_set_interval,
            })
        });
        let mut record = serde_json::json!({
            "contract": section,
            "evidence": {
                "lowered_program_id": result.lowered_program_identity().map(|id| id.to_hex()),
                "identification": null,
                "identification_variables": body.identification_variables,
                "assumptions": body.assumptions,
                "refutations": body.refutations,
                "diagnostics": body.diagnostics,
                "standard_error": body.standard_error,
                "unit_effects": body.unit_effects,
                "response": response,
                "structural_response": structural,
            },
        });
        // Live reasoning reads exactly these three identification fields in
        // portable_evidence. The full query already lives in contract.target.
        // Leave the complete record and artifact export paths unchanged.
        let id = &body.identification;
        record["evidence"]["identification"] = if slots_only {
            serde_json::json!({
                "estimands": id.estimands,
                "required_assumptions": id.required_assumptions,
                "derivation": id.derivation,
            })
        } else {
            serde_json::to_value(id).map_err(|error| crate::value_err(error.to_string()))?
        };
        Ok(record)
    }
}

/// Transfer row-aligned columns from the owned, already sealed presentation
/// copy. Serde retains control of field names, optional fields and key order.
/// The canonical record, artifact writer and retained study never use this path.
#[derive(Default)]
struct QueryColumns<'py> {
    variant: &'static str,
    packed: bool,
    fields: Vec<(&'static str, Bound<'py, PyAny>)>,
}

impl<'py> QueryColumns<'py> {
    fn extract(
        &mut self,
        py: Python<'py>,
        query: &mut antecedent::io::CausalQueryWire,
    ) -> PyResult<()> {
        use antecedent::io::CausalQueryWire;
        // Keep one element so skip_serializing_if = "Vec::is_empty" still
        // selects exactly the original keys. Only the final lists escape.
        macro_rules! transfer {
            ($q:ident, $($field:ident),+ $(,)?) => {$(
                if $q.$field.len() >= 64 {
                    let values = PyList::new(py, $q.$field.iter())?;
                    $q.$field.truncate(1);
                    self.fields.push((stringify!($field), values.into_any()));
                }
            )+};
        }
        // Move each owned numeric buffer into NumPy. Keep one element for
        // serde's field-presence check, just as on the public list path.
        macro_rules! numeric {
            ($q:ident, $($field:ident),+ $(,)?) => {
                if self.packed {
                    $(
                        if $q.$field.len() >= 64 {
                            let first = $q.$field[0];
                            let values = std::mem::replace(&mut $q.$field, vec![first]);
                            let array = numpy::PyArray1::from_vec(py, values);
                            self.fields.push((stringify!($field), array.into_any()));
                        }
                    )+
                } else {
                    transfer!($q, $($field),+);
                }
            };
        }
        match query {
            CausalQueryWire::PanelDid(q) => {
                self.variant = "panel_did";
                transfer!(q, subjects, clusters, treated, post, periods, cohorts);
            }
            CausalQueryWire::LongitudinalRegime(q) => {
                self.variant = "longitudinal_regime";
                numeric!(q, treatment_history, regime_actions, observation_history);
                transfer!(q, outcome_observed, subject_ids, fold_ids, prediction_fold_ids);
                // Non-finite JSON numbers become null. Keep the ordinary wire
                // conversion for any declaration containing such a value.
                if q.treatment_probabilities
                    .iter()
                    .chain(&q.censoring_probabilities)
                    .chain(&q.q_predictions)
                    .chain(&q.period_outcome_predictions)
                    .chain(&q.stabilizing_numerator_probabilities)
                    .all(|x| x.is_finite())
                {
                    numeric!(
                        q,
                        treatment_probabilities,
                        censoring_probabilities,
                        q_predictions,
                        period_outcome_predictions,
                        stabilizing_numerator_probabilities
                    );
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn attach(self, record: &Bound<'py, PyAny>) -> PyResult<()> {
        if self.fields.is_empty() {
            return Ok(());
        }
        let query = record
            .get_item("contract")?
            .get_item("target")?
            .get_item("query")?
            .get_item(self.variant)?;
        for (key, values) in self.fields {
            // Refuse a stale mapping if a future wire revision renames a field.
            query.get_item(key)?;
            query.set_item(key, values)?;
        }
        Ok(())
    }
}

/// Preserve wire key order and scalar kinds. In particular, identities may
/// contain unsigned 64-bit words and floats may carry a negative zero.
/// PyList::new uses the exact iterator length to allocate each array once.
struct RecordValue<'a>(&'a Value);

impl<'py> IntoPyObject<'py> for RecordValue<'_> {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self.0 {
            Value::Null => Ok(py.None().into_bound(py)),
            Value::Bool(value) => (*value).into_bound_py_any(py),
            Value::Number(number) => {
                if let Some(value) = number.as_u64() {
                    value.into_bound_py_any(py)
                } else if let Some(value) = number.as_i64() {
                    value.into_bound_py_any(py)
                } else {
                    number
                        .as_f64()
                        .ok_or_else(|| crate::value_err("invalid record number"))?
                        .into_bound_py_any(py)
                }
            }
            Value::String(value) => value.as_str().into_bound_py_any(py),
            Value::Array(values) => Ok(PyList::new(py, values.iter().map(RecordValue))?.into_any()),
            Value::Object(fields) => {
                let dict = PyDict::new(py);
                for (key, value) in fields {
                    dict.set_item(key.as_str(), RecordValue(value))?;
                }
                Ok(dict.into_any())
            }
        }
    }
}
