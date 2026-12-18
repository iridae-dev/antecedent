//! Python bindings for the temporal extensions of the finite two-step sequence:
//! the uncertain initial state and the new-period refresh (both point
//! only and supported), and measured dependent intervals.
//!
//! Python builds the declarations; every identity, check and refusal rule is Rust's.
//! A refusal comes back as structured JSON for the Python layer to raise as its own
//! exception type.
use crate::bridge::RefusalJson;
use antecedent::estimate::temporal_dependent_interval::{
    DependentIntervalConfig, IntervalMethod, SequenceHistory, UnitHistories,
};
use antecedent::estimate::temporal_initial_state::{
    InitialStateLaw, InitialStatePopulation, InitialStateSpec,
};
use antecedent::estimate::temporal_refresh::ObservationPeriod;
use antecedent::io::IoError;
use antecedent::io::temporal_initial_state_artifact::{
    TemporalInitialStateConsumeLimits, TemporalPremisesWire,
};
use antecedent::io::temporal_refresh_artifact::{ReceiptWire, WindowIdentityWire};
use antecedent::reason::reason_code;
use antecedent::{IntervalEstimand, TemporalInitialState, TemporalWindow};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::BTreeSet;

mod compiled;
const INITIAL_STATE_PREFIX: &[u8] = b"ANTECEDENT-TEMPORAL-INITIAL-STATE\x01";
const REFRESH_PREFIX: &[u8] = b"ANTECEDENT-TEMPORAL-REFRESH\x01";

/// `(time_id, s0, a1, l2, a2, y)`.
type HistoryTuple = (u64, u32, u32, u32, u32, f64);
/// `(unit_id, histories)`.
type UnitTuple = (u64, Vec<HistoryTuple>);
/// `(population, snapshot_id, [(state, mass)])`.
type LawTuple = (String, String, Vec<(u32, f64)>);
/// `(state_variable, time_order, source_regime, target_regime, graph_id, proof_id)`.
type PremisesTuple = (String, Vec<String>, String, String, String, String);
/// `(horizon, lag_alignment, intervention_history, selection_targets, start, end, graph, proof)`.
type WindowTuple =
    (usize, Vec<(String, u8)>, Vec<String>, Vec<String>, i64, i64, Option<String>, Option<String>);
/// A payload or a structured refusal.
type Outcome<T> = PyResult<(Option<T>, Option<String>)>;

fn refusal_json(code: &str, message: &str) -> String {
    RefusalJson::from_coded_message(code, "temporal_extension", message).json()
}

/// A producer outcome: a refusal is structured, any other failure is invalid input.
fn produce<T>(result: Result<T, IoError>) -> Outcome<T> {
    match result {
        Ok(value) => Ok((Some(value), None)),
        Err(IoError::Refused { code, message }) => Ok((None, Some(refusal_json(code, &message)))),
        Err(other) => Err(crate::value_err(other.to_string())),
    }
}

/// A consumer outcome: a refusal is structured, any other failure means the bytes
/// do not describe what they claim.
fn consume<T>(result: Result<T, IoError>) -> Outcome<T> {
    match result {
        Ok(value) => Ok((Some(value), None)),
        Err(IoError::Refused { code, message }) => Ok((None, Some(refusal_json(code, &message)))),
        Err(other) => Err(crate::serialization_err(other.to_string())),
    }
}

fn units_of(units: Option<Vec<UnitTuple>>) -> Option<Vec<UnitHistories>> {
    units.map(|units| {
        units
            .into_iter()
            .map(|(unit_id, histories)| UnitHistories {
                unit_id,
                histories: histories
                    .into_iter()
                    .map(|(time_id, s0, a1, l2, a2, y)| {
                        SequenceHistory::two_step(time_id, s0, a1, l2, a2, y)
                    })
                    .collect(),
            })
            .collect()
    })
}

fn panel_of(
    snapshot_id: &str,
    units: Option<Vec<UnitTuple>>,
) -> Result<antecedent::estimate::temporal_dependent_interval::TemporalUnitPanel, IoError> {
    Ok(antecedent::estimate::temporal_dependent_interval::TemporalUnitPanel::new(
        snapshot_id,
        units_of(units),
    )?)
}

fn spec_of(law: Option<LawTuple>, point: Option<u32>) -> Result<InitialStateSpec, IoError> {
    match (law, point) {
        (Some((population, snapshot, states)), None) => {
            let population = match population.as_str() {
                "target" => InitialStatePopulation::Target,
                "source" => InitialStatePopulation::Source,
                _ => {
                    return Err(IoError::Refused {
                        code: reason_code!("invalid_argument"),
                        message: format!(
                            "initial_state.invalid_law: population must be target or source, \
                             not {population}"
                        ),
                    });
                }
            };
            Ok(InitialStateSpec::Law(InitialStateLaw::new(population, snapshot, states)?))
        }
        (None, Some(s0)) => Ok(InitialStateSpec::Point(s0)),
        _ => Err(IoError::Refused {
            code: reason_code!("invalid_argument"),
            message: "initial_state.invalid_law: supply exactly one of a law or a point state"
                .into(),
        }),
    }
}

fn premises_of(premises: PremisesTuple) -> TemporalPremisesWire {
    let (initial_state_variable, time_order, source_regime, target_regime, graph_id, proof_id) =
        premises;
    TemporalPremisesWire {
        initial_state_variable,
        time_order,
        source_regime,
        target_regime,
        graph_id,
        proof_id,
    }
}

fn window_of(window: WindowTuple) -> TemporalWindow {
    let (horizon, lag_alignment, intervention_history, targets, start, end, graph_id, proof_id) =
        window;
    TemporalWindow {
        horizon,
        lag_alignment,
        intervention_history,
        selection_targets: targets.into_iter().collect::<BTreeSet<_>>(),
        period: ObservationPeriod { start, end },
        graph_id,
        proof_id,
    }
}

fn to_value(value: &impl serde::Serialize) -> serde_json::Value {
    serde_json::to_value(value).unwrap_or(serde_json::Value::Null)
}

fn invalidation_target_label(target: &antecedent::state::InvalidationTarget) -> String {
    use antecedent::state::InvalidationTarget as T;
    match target {
        T::TemporalProduct(product) => format!("temporal_product:{}", product.label()),
        T::AllResults => "all_results".to_owned(),
        other => format!("{other:?}"),
    }
}

fn state_payload(state: &TemporalInitialState) -> String {
    let marginalized = state.marginalized();
    let refresh = state.receipt().map(|receipt| {
        serde_json::json!({
            "receipt": to_value(&ReceiptWire::from_receipt(receipt)),
            "previous_value": state.previous_value(),
            "interval_invalidated": state.interval_invalidated(),
            "invalidations": state.refresh_invalidations().map(|log| {
                log.entries.iter().map(|entry| serde_json::json!({
                    "at_version": entry.at_version.raw(),
                    "target": invalidation_target_label(&entry.target),
                    "reason": &*entry.reason,
                })).collect::<Vec<_>>()
            }),
        })
    });
    serde_json::json!({
        "label": marginalized.label(),
        "value": marginalized.value,
        "sequence": state.sequence(),
        "contributions": marginalized.contributions.iter().map(|c| serde_json::json!({
            "state": c.s0,
            "mass": c.mass,
            "response": c.response,
        })).collect::<Vec<_>>(),
        "state_snapshot_id": marginalized.state_snapshot_id,
        "state_law_digest": format!("{:016x}", marginalized.state_law_digest),
        "panel_snapshot_id": marginalized.panel_snapshot_id,
        "inference_claim": marginalized.inference_claim,
        "fixed": state.fixed().map(|fixed| serde_json::json!({
            "label": fixed.label(),
            "state": fixed.s0,
            "value": fixed.value,
            "panel_snapshot_id": fixed.panel_snapshot_id,
        })),
        "premises": to_value(state.premises()),
        "window": state.identity().map(|id| to_value(&WindowIdentityWire::from_identity(id))),
        "refresh": refresh,
    })
    .to_string()
}

fn frame(prefix: &[u8], raw: &[u8]) -> Vec<u8> {
    let mut framed = prefix.to_vec();
    framed.extend_from_slice(raw);
    framed
}

fn unframe<'a>(prefix: &[u8], bytes: &'a [u8], what: &str) -> PyResult<std::borrow::Cow<'a, [u8]>> {
    crate::transport_common::frame_payload(prefix, bytes, None, || {
        crate::serialization_err(format!("invalid {what} artifact format"))
    })
}

/// The study container holding one framed artifact, as the producer returns it. A temporal
/// extension artifact states no identity of its own beyond its replayed content.
fn export_container(prefix: &[u8], raw: &[u8]) -> PyResult<Vec<u8>> {
    crate::transport_common::export_framed(prefix, &serde_json::Value::Null, &frame(prefix, raw))
}

/// A prepared target-marginal initial-state result and the window it is valid for.
#[pyclass(skip_from_py_object)]
struct NativeTemporalInitialState {
    inner: TemporalInitialState,
}

#[pymethods]
impl NativeTemporalInitialState {
    /// The result as JSON.
    fn payload(&self) -> String {
        state_payload(&self.inner)
    }

    /// The initial-state artifact, framed.
    fn export(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let raw = self.inner.export().map_err(|e| crate::serialization_err(e.to_string()))?;
        Ok(PyBytes::new(py, &export_container(INITIAL_STATE_PREFIX, &raw)?).unbind())
    }

    /// The artifact of the refresh that produced this result, framed.
    fn export_refresh(&self, py: Python<'_>) -> Outcome<Py<PyBytes>> {
        let (bytes, refusal) = produce(self.inner.export_refresh())?;
        let container = bytes
            .map(|raw| export_container(REFRESH_PREFIX, &raw))
            .transpose()?
            .map(|container| PyBytes::new(py, &container).unbind());
        Ok((container, refusal))
    }

    /// Refresh onto a replacement panel of a new period.
    fn refresh(
        &self,
        snapshot_id: &str,
        units: Option<Vec<UnitTuple>>,
        window: WindowTuple,
        interval_existed: bool,
    ) -> Outcome<Self> {
        let result = panel_of(snapshot_id, units)
            .and_then(|panel| self.inner.refresh(panel, &window_of(window), interval_existed));
        produce(result.map(|inner| Self { inner }))
    }
}

/// Evaluate the target-marginal sum on a panel of repeated units.
#[pyfunction]
#[pyo3(signature = (snapshot_id, units, sequence, law, point, fixed_state, premises, window))]
#[allow(clippy::too_many_arguments)]
fn temporal_initial_state_prepare(
    snapshot_id: &str,
    units: Option<Vec<UnitTuple>>,
    sequence: (u32, u32),
    law: Option<LawTuple>,
    point: Option<u32>,
    fixed_state: Option<u32>,
    premises: PremisesTuple,
    window: Option<WindowTuple>,
) -> Outcome<NativeTemporalInitialState> {
    let result = panel_of(snapshot_id, units).and_then(|panel| {
        let spec = spec_of(law, point)?;
        let window = window.map(window_of);
        TemporalInitialState::prepare_in(
            premises_of(premises),
            [sequence.0, sequence.1],
            spec,
            fixed_state,
            panel,
            window.as_ref(),
            &crate::execution_api::context(0),
        )
    });
    produce(result.map(|inner| NativeTemporalInitialState { inner }))
}

/// Independently replay a framed initial-state artifact.
#[pyfunction]
#[pyo3(signature = (artifact, *, max_summary_rows=None, max_units=None))]
fn consume_temporal_initial_state_artifact(
    artifact: &[u8],
    max_summary_rows: Option<crate::bridge::Limit<usize>>,
    max_units: Option<crate::bridge::Limit<usize>>,
) -> Outcome<String> {
    let raw = unframe(INITIAL_STATE_PREFIX, artifact, "temporal initial-state")?;
    let limits = consume_limits(max_summary_rows, max_units);
    // The caller's execution policy bounds the artifact's bytes; a count left unset is bounded
    // by it alone.
    let ctx = crate::transport_common::execution_context(0, None, None);
    let result = antecedent::execution::run_admitted(&ctx, || {
        antecedent::consume_temporal_initial_state_artifact(&raw, &limits)
    });
    consume(result.map(|(wire, replay)| {
        serde_json::json!({
            "marginalized": to_value(&wire.marginalized),
            "fixed": to_value(&wire.fixed),
            "replayed_value": replay.value,
            "replayed_fixed": replay.fixed.map(|(state, value)| serde_json::json!({
                "state": state,
                "value": value,
            })),
            "law": to_value(&wire.law),
            "panel_snapshot_id": wire.panel.snapshot_id,
            "premises": to_value(&wire.premises),
            "sequence": wire.sequence,
            "inference_claim": wire.marginalized.inference_claim,
        })
        .to_string()
    }))
}

/// The counts a caller bounds; one left unset is bounded only by the execution policy.
fn consume_limits(
    max_summary_rows: Option<crate::bridge::Limit<usize>>,
    max_units: Option<crate::bridge::Limit<usize>>,
) -> TemporalInitialStateConsumeLimits {
    let mut limits = TemporalInitialStateConsumeLimits::default();
    if let Some(rows) = max_summary_rows {
        limits.max_summary_rows = rows.get();
    }
    if let Some(units) = max_units {
        limits.max_units = units.get();
    }
    limits
}

/// Independently re-decide and replay a framed refresh artifact.
#[pyfunction]
#[pyo3(signature = (artifact, *, max_summary_rows=None, max_units=None))]
fn consume_temporal_refresh_artifact(
    artifact: &[u8],
    max_summary_rows: Option<crate::bridge::Limit<usize>>,
    max_units: Option<crate::bridge::Limit<usize>>,
) -> Outcome<String> {
    let raw = unframe(REFRESH_PREFIX, artifact, "temporal refresh")?;
    let limits = consume_limits(max_summary_rows, max_units);
    let ctx = crate::transport_common::execution_context(0, None, None);
    let result = antecedent::execution::run_admitted(&ctx, || {
        antecedent::consume_temporal_refresh_artifact(&raw, &limits)
    });
    consume(result.map(|(wire, replay)| {
        serde_json::json!({
            "decision": wire.decision,
            "invalidation": wire.invalidation,
            "old_value": replay.old_value,
            "new_value": replay.new_value,
            "interval_invalidated": wire.interval_invalidated,
            "interval_present": wire.refreshed.as_ref().map(|r| r.interval_present),
            "label": wire.refreshed.as_ref().map(|r| r.label.clone()),
            "receipt": to_value(&wire.receipt),
            "old_window": to_value(&wire.old_window),
            "new_window": to_value(&wire.new_window),
            "law": to_value(&wire.law),
            "sequence": wire.sequence,
            "premises": to_value(&wire.premises),
            "inference_claim": "point_only",
        })
        .to_string()
    }))
}

/// Validate the dependent-interval arguments through the Rust core: `None` when they are
/// valid, otherwise the structured refusal.
#[pyfunction]
#[pyo3(signature = (snapshot_id, units, sequence, estimand, fixed_state, law, point, replicates, seed, level, method, min_units, max_failed_fraction))]
#[allow(clippy::too_many_arguments)]
fn temporal_dependent_interval_scope(
    snapshot_id: &str,
    units: Option<Vec<UnitTuple>>,
    sequence: (u32, u32),
    estimand: &str,
    fixed_state: Option<u32>,
    law: Option<LawTuple>,
    point: Option<u32>,
    replicates: usize,
    seed: u64,
    level: f64,
    method: &str,
    min_units: usize,
    max_failed_fraction: f64,
) -> PyResult<Option<String>> {
    crate::bridge::check_work("replicates", replicates as u64, 8)?;
    let method = match method {
        "studentized" => IntervalMethod::Studentized,
        other => {
            return Err(crate::with_reason_code(
                crate::value_err(format!(
                    "direct interval method must be studentized, not {other}"
                )),
                reason_code!("invalid_argument"),
            ));
        }
    };
    let config =
        DependentIntervalConfig { replicates, seed, level, method, min_units, max_failed_fraction };
    let estimand = match (estimand, fixed_state) {
        ("observed_initial_state", None) => Ok(IntervalEstimand::Observed),
        ("fixed_initial_state", Some(s0)) => Ok(IntervalEstimand::FixedState(s0)),
        ("marginalized_initial_state", None) => {
            spec_of(law, point).map(IntervalEstimand::Marginalized)
        }
        _ => Err(IoError::Refused {
            code: reason_code!("invalid_argument"),
            message: "temporal_interval.invalid_estimand: name observed, fixed (with a state) or \
                      marginalized (with a law)"
                .into(),
        }),
    };
    let sequence = [sequence.0, sequence.1];
    let outcome = estimand.and_then(|estimand| {
        antecedent::analysis::validate_temporal_dependent_interval(
            snapshot_id,
            units_of(units),
            sequence,
            estimand,
            &config,
        )
    });
    match outcome {
        Ok(()) => Ok(None),
        Err(IoError::Refused { code, message }) => Ok(Some(refusal_json(code, &message))),
        Err(other) => Err(crate::value_err(other.to_string())),
    }
}

/// Internal acceptance carrier; never labels a `not_measured` candidate supported.
#[pyclass]
#[doc(hidden)]
struct NativeTemporalIntervalCandidate {
    wire: antecedent::io::temporal_interval_artifact::TemporalIntervalArtifactWire,
}

#[pymethods]
impl NativeTemporalIntervalCandidate {
    fn payload(&self) -> PyResult<String> {
        serde_json::to_string(&self.wire).map_err(|e| crate::value_err(e.to_string()))
    }
    fn export<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.wire
            .export()
            .map(|b| PyBytes::new(py, &b))
            .map_err(|e| crate::serialization_err(e.to_string()))
    }
}

/// Actual public-route preparation, available only in internal acceptance builds.
#[doc(hidden)]
#[pyfunction]
#[pyo3(signature = (snapshot_id, units, sequence, estimand, fixed_state, law, point, replicates, seed, level, method, min_units, max_failed_fraction))]
#[allow(clippy::too_many_arguments)]
fn temporal_dependent_interval_candidate(
    py: Python<'_>,
    snapshot_id: &str,
    units: Option<Vec<UnitTuple>>,
    sequence: (u32, u32),
    estimand: &str,
    fixed_state: Option<u32>,
    law: Option<LawTuple>,
    point: Option<u32>,
    replicates: usize,
    seed: u64,
    level: f64,
    method: &str,
    min_units: usize,
    max_failed_fraction: f64,
) -> Outcome<NativeTemporalIntervalCandidate> {
    crate::bridge::check_work("replicates", replicates as u64, 8)?;
    // Preserve the released entry's complete argument validation and refusals.
    let refusal = temporal_dependent_interval_scope(
        snapshot_id,
        units.clone(),
        sequence,
        estimand,
        fixed_state,
        law.clone(),
        point,
        replicates,
        seed,
        level,
        method,
        min_units,
        max_failed_fraction,
    )?;
    if let Some(refusal) = refusal {
        return Ok((None, Some(refusal)));
    }
    let method = match method {
        "studentized" => IntervalMethod::Studentized,
        _ => return Err(crate::value_err("invalid interval method")),
    };
    let estimand = match (estimand, fixed_state) {
        ("observed_initial_state", None) => IntervalEstimand::Observed,
        ("fixed_initial_state", Some(s0)) => IntervalEstimand::FixedState(s0),
        ("marginalized_initial_state", None) => IntervalEstimand::Marginalized(
            spec_of(law, point).map_err(|e| crate::value_err(e.to_string()))?,
        ),
        _ => return Err(crate::value_err("invalid interval estimand")),
    };
    let config =
        DependentIntervalConfig { replicates, seed, level, method, min_units, max_failed_fraction };
    let ctx = crate::py_execution_context(seed, 1);
    let snapshot_id = snapshot_id.to_owned();
    crate::detach_catch(py, move || {
        produce(
            antecedent::temporal_dependent_interval_candidate(
                &snapshot_id,
                units_of(units),
                [sequence.0, sequence.1],
                estimand,
                &config,
                &ctx,
            )
            .map(|wire| NativeTemporalIntervalCandidate { wire }),
        )
    })
}

/// Measured standard route: original whole-unit source and current scalar evidence.
#[pyfunction]
#[pyo3(signature = (snapshot_id, units, sequence, estimand, fixed_state, law, point, replicates, seed, level, method, min_units, max_failed_fraction, *, memory_limit_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn temporal_dependent_interval_measured(
    py: Python<'_>,
    snapshot_id: &str,
    units: Option<Vec<UnitTuple>>,
    sequence: (u32, u32),
    estimand: &str,
    fixed_state: Option<u32>,
    law: Option<LawTuple>,
    point: Option<u32>,
    replicates: usize,
    seed: u64,
    level: f64,
    method: &str,
    min_units: usize,
    max_failed_fraction: f64,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> Outcome<crate::measured_inference_api::NativeMeasuredInference> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    crate::bridge::check_work("replicates", replicates as u64, 8)?;
    let numerical_bytes = units
        .as_ref()
        .map_or(0, |u| u.iter().fold(0_usize, |total, (_, h)| total.saturating_add(h.len())))
        .saturating_mul(128);
    crate::measured_inference_api::before_work(
        0,
        numerical_bytes,
        memory_limit_bytes,
        cancel.as_ref(),
    )?;
    // Preserve complete original-domain validation before scoped inference.
    let refusal = temporal_dependent_interval_scope(
        snapshot_id,
        units.clone(),
        sequence,
        estimand,
        fixed_state,
        law.clone(),
        point,
        replicates,
        seed,
        level,
        method,
        min_units,
        max_failed_fraction,
    )?;
    if let Some(refusal) = refusal {
        return Ok((None, Some(refusal)));
    }
    let method = match method {
        "studentized" => IntervalMethod::Studentized,
        _ => return Err(crate::value_err("invalid interval method")),
    };
    let estimand = match (estimand, fixed_state) {
        ("observed_initial_state", None) => IntervalEstimand::Observed,
        ("fixed_initial_state", Some(s0)) => IntervalEstimand::FixedState(s0),
        ("marginalized_initial_state", None) => IntervalEstimand::Marginalized(
            spec_of(law, point).map_err(|e| crate::value_err(e.to_string()))?,
        ),
        _ => return Err(crate::value_err("invalid interval estimand")),
    };
    let config =
        DependentIntervalConfig { replicates, seed, level, method, min_units, max_failed_fraction };
    let ctx = crate::measured_inference_api::context(seed, memory_limit_bytes, cancel);
    let snapshot_id = snapshot_id.to_owned();
    crate::detach_catch(py, move || {
        let request =
            antecedent::analysis::compiled_temporal_interval::TemporalDependentIntervalRequest::new(
                &snapshot_id,
                units_of(units),
                [sequence.0, sequence.1],
                estimand,
                config,
            );
        let program = antecedent::Study::compile_temporal_dependent_interval(request)
            .map_err(|cause| crate::value_err(cause.to_string()))?;
        let measured = match program.execute(&ctx) {
            Ok(run) => run.measured,
            Err(cause) => return produce(Err(cause)),
        };
        crate::measured_inference_api::check_cancelled(&ctx)?;
        Ok((Some(crate::measured_inference_api::NativeMeasuredInference::from_io(measured)?), None))
    })
}

/// Fresh internal consumer reruns the original whole-unit estimator/resampling.
#[doc(hidden)]
#[pyfunction]
fn consume_temporal_interval_candidate(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: &str,
) -> Outcome<NativeTemporalIntervalCandidate> {
    use antecedent::io::temporal_interval_artifact::{
        TemporalIntervalArtifactWire, TemporalIntervalConsumeLimits,
    };
    let artifact = artifact.to_vec();
    let expected_identity = expected_identity.to_owned();
    crate::detach_catch(py, move || {
        let outcome = (|| {
            let wire = TemporalIntervalArtifactWire::decode(&artifact)?;
            if wire.seal != expected_identity {
                return Err(IoError::Refused {
                code: reason_code!("invalid_argument"),
                message: "temporal_interval_artifact.expected_identity_mismatch: retained identity differs".into(),
            });
            }
            let config = wire.config.to_config()?;
            let ctx = crate::py_execution_context(config.seed, 1);
            let (wire, _) = TemporalIntervalArtifactWire::consume(
                &artifact,
                &TemporalIntervalConsumeLimits::default(),
                &ctx,
            )?;
            Ok(NativeTemporalIntervalCandidate { wire })
        })();
        consume(outcome)
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(temporal_dependent_interval_measured, module)?)?;
    module
        .add_function(wrap_pyfunction!(compiled::temporal_dependent_interval_compiled, module)?)?;
    {
        module.add_class::<NativeTemporalIntervalCandidate>()?;
        module.add_function(wrap_pyfunction!(temporal_dependent_interval_candidate, module)?)?;
        module.add_function(wrap_pyfunction!(consume_temporal_interval_candidate, module)?)?;
    }
    module.add_class::<NativeTemporalInitialState>()?;
    module.add_function(wrap_pyfunction!(temporal_initial_state_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(consume_temporal_initial_state_artifact, module)?)?;
    module.add_function(wrap_pyfunction!(consume_temporal_refresh_artifact, module)?)?;
    module.add_function(wrap_pyfunction!(temporal_dependent_interval_scope, module)?)?;
    crate::period_refresh_api::register(module)?;
    Ok(())
}
