//! Conformal intervals for a predictive law.
//!
//! Python declares the laws of the calibration and test cases (as predictors), the ledger
//! identity and realised outcome of every calibration observation, what the law was fitted on,
//! the method with its parameters and the miscoverage level. The held-out rule, the declared
//! operation rule, the interval arithmetic, the premise, the standing, the offered assessment's
//! scope check, the artifact and every refusal are Rust's; a refusal comes back as structured
//! JSON for the Python layer to raise as a typed exception.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::conformal_interval::{
    AssessmentOffer, ConformalIntervalAssumption, ConformalIntervalRefusal, ConformalIntervalSpec,
    ConformalMethod, DeclaredLaw, IntervalAnnotations, IntervalShape, IntervalStanding,
    PreparedConformalInterval, consume_conformal_interval_artifact, declare_conformal_assumption,
    declared_laws_of_predictor,
};
use antecedent::analysis::predictive_assessment::PredictorLaws;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{Map, Value as Json, json};

use crate::evidence_ledger_api::{EvidenceLedgerHandle, source_id};
use crate::measurement_model_api::{
    index, list, member, object, opt_text, parse, present, real, reals, text,
};
use crate::predictive_assessment_api::{
    PredictiveAssessmentHandle, keys, parse_fit, parse_law, parse_source, parse_target, target_json,
};
use crate::transport_common::execution_context;

type Refused<T> = (Option<T>, Option<String>);

const ARTIFACT_ID: &str = "conformal_interval";

/// The saved-study kind `ExportedArtifact` writes for a conformal-interval artifact
/// (`antecedent.conformal_interval`).
const FAMILY_KIND: &str = "conformal_interval_v1";

/// The refusal of a container that does not hold a conformal-interval artifact.
fn container_refusal(error: &antecedent::io::IoError) -> ConformalIntervalRefusal {
    let detail = antecedent::reason::reason_details::conformal_interval::INVALID_ARTIFACT;
    match error {
        antecedent::io::IoError::Refused { code, message } => {
            let (detail, rest) = message
                .split_once(": ")
                .filter(|(head, _)| head.starts_with("conformal_interval."))
                .unwrap_or((detail, message.as_str()));
            ConformalIntervalRefusal {
                code: *code,
                detail: detail.to_owned(),
                message: rest.to_owned(),
            }
        }
        other => ConformalIntervalRefusal {
            code: antecedent::reason::reason_code!("invalid_argument"),
            detail: detail.to_owned(),
            message: other.to_string(),
        },
    }
}

fn refusal_json(refusal: &ConformalIntervalRefusal) -> String {
    let stage = refusal.detail.split('.').next().unwrap_or("conformal_interval");
    crate::bridge::compact_refusal_json(
        refusal.code,
        stage,
        &refusal.detail,
        &refusal.message,
        None,
    )
}

fn distances(map: &Map<String, Json>) -> PyResult<Option<Vec<f64>>> {
    present(map, "distances").map(|_| reals(map, "distances")).transpose()
}

fn parse_method(value: &Json) -> PyResult<ConformalMethod> {
    let map = object(value, "conformal method")?;
    Ok(match text(map, "kind")?.as_str() {
        "split" => ConformalMethod::Split,
        "rolling" => {
            ConformalMethod::Rolling { window: index(map, "window")?, distances: distances(map)? }
        }
        "weighted" => ConformalMethod::Weighted {
            weights: reals(map, "weights")?,
            distances: distances(map)?,
        },
        "adaptive" => ConformalMethod::Adaptive {
            gamma: real(map, "gamma")?,
            window: index(map, "window")?,
            initial_alpha: present(map, "initial_alpha")
                .map(|_| real(map, "initial_alpha"))
                .transpose()?,
        },
        "conformalized_quantile" => ConformalMethod::ConformalizedQuantile {
            lower_level: real(map, "lower_level")?,
            upper_level: real(map, "upper_level")?,
            tolerance: real(map, "tolerance")?,
        },
        other => return Err(crate::value_err(format!("unknown conformal method `{other}`"))),
    })
}

fn parse_predictor(value: &Json) -> PyResult<PredictorLaws> {
    let map = object(value, "predictor")?;
    Ok(PredictorLaws {
        name: text(map, "name")?,
        source: parse_source(member(map, "source")?)?,
        target: parse_target(member(map, "target")?)?,
        laws: list(map, "laws")?.iter().map(parse_law).collect::<PyResult<Vec<_>>>()?,
        fit: parse_fit(member(map, "fit")?)?,
    })
}

fn case_laws(value: &Json) -> PyResult<Result<Vec<DeclaredLaw>, ConformalIntervalRefusal>> {
    Ok(declared_laws_of_predictor(&parse_predictor(value)?))
}

fn shape_label(shape: IntervalShape) -> &'static str {
    match shape {
        IntervalShape::Finite => "finite",
        IntervalShape::WholeLine => "whole_line",
        IntervalShape::Empty => "empty",
    }
}

fn standing_json(standing: &IntervalStanding) -> Json {
    let (record_id, level) = match standing {
        IntervalStanding::NotMeasured => (None, None),
        IntervalStanding::Measured { record_id, nominal_level }
        | IntervalStanding::OutsideMeasuredScope { record_id, nominal_level } => {
            (Some(record_id.clone()), Some(*nominal_level))
        }
    };
    json!({ "label": standing.label(), "record_id": record_id, "nominal_level": level })
}

fn report_json(prepared: &PreparedConformalInterval) -> Json {
    let (report, identity, unit) = (prepared.report(), prepared.identity(), prepared.unit());
    let outcome = &report.outcome;
    json!({
        "variant": outcome.variant.name(),
        "alpha": outcome.alpha,
        "level": report.level,
        "premise": outcome.premise.label(),
        "assumption": report.assumption(),
        "calibration_count": outcome.calibration_count,
        "effective_rows": outcome.effective_rows,
        "rank": outcome.rank,
        "width": outcome.width.is_finite().then_some(outcome.width),
        "coverage_lower_bound": outcome.coverage_lower_bound.value(),
        "coverage_gap": outcome.coverage_gap.value(),
        "adaptive": outcome.adaptive.map(|summary| json!({
            "gamma": summary.gamma,
            "window": summary.window,
            "initial_alpha": summary.initial_alpha,
            "steps": summary.steps,
            "misses": summary.misses,
            "miss_frequency": summary.miss_frequency,
            "final_alpha": summary.final_alpha,
            "long_run_bound": summary.long_run_bound,
        })),
        "intervals": outcome.intervals.iter().map(|interval| json!({
            "lower": interval.lower.is_finite().then_some(interval.lower),
            "upper": interval.upper.is_finite().then_some(interval.upper),
            "shape": shape_label(interval.shape),
            "crossed": interval.crossed,
        })).collect::<Vec<_>>(),
        "target": target_json(&report.target),
        "law_identity": report.law_identity.to_hex(),
        "calibration_identity": report.calibration_identity.to_hex(),
        "predictor": report.predictor.name(),
        "reading": report.reading,
        "regime": report.regime.to_hex(),
        "obligations": report.obligations.iter().map(|(kind, digest)| json!({
            "kind": kind,
            "digest": digest.to_hex(),
        })).collect::<Vec<_>>(),
        "unit": unit,
        "standing": standing_json(&report.standing),
        "coordinate": report.coordinate,
        "construction": report.construction,
        "assessment": report.assessment.as_ref().map(|attested| json!({
            "predictor": attested.predictor,
            "assessment_digest": attested.assessment_digest,
            "record_digest": attested.record_digest,
            "scores": attested.scores,
        })),
        "identity": identity,
    })
}

/// Calibrate the declared method and build the intervals, with the artifact bytes.
///
/// `assessment`, when given, is offered for the law as the evidence of the predictor named in
/// the request's `assessment_predictor`.
#[pyfunction]
#[pyo3(signature = (spec_json, assessment=None, *, ledger=None, rolling_source=None, cancel=None, memory_limit_bytes=None))]
fn conformal_interval_calibrate(
    py: Python<'_>,
    spec_json: &str,
    assessment: Option<PyRef<'_, PredictiveAssessmentHandle>>,
    ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
    rolling_source: Option<&str>,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<(String, Py<PyBytes>)>> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let ctx = execution_context(0, memory_limit_bytes, cancel);
    crate::catch_ffi(|| {
        let value = parse(spec_json, "conformal interval")?;
        let map = object(&value, "conformal interval")?;
        let calibration = match case_laws(member(map, "calibration")?)? {
            Ok(laws) => laws,
            Err(refusal) => return Ok((None, Some(refusal_json(&refusal)))),
        };
        let test = match case_laws(member(map, "test")?)? {
            Ok(laws) => laws,
            Err(refusal) => return Ok((None, Some(refusal_json(&refusal)))),
        };
        let mut test = test;
        if let Some(named) = map.get("assumptions").filter(|value| !value.is_null()) {
            let named = named
                .as_array()
                .ok_or_else(|| crate::value_err("assumptions is a list of assumption names"))?;
            for entry in named {
                let kind = entry
                    .as_str()
                    .ok_or_else(|| crate::value_err("an assumption is named by a string"))?;
                let assumption = ConformalIntervalAssumption::from_kind(kind).ok_or_else(|| {
                    crate::value_err(format!("`{kind}` is not an assumption an interval carries"))
                })?;
                test = match declare_conformal_assumption(assumption, &calibration, &test) {
                    Ok(declared) => declared,
                    Err(refusal) => return Ok((None, Some(refusal_json(&refusal)))),
                };
            }
        }
        let spec = ConformalIntervalSpec {
            target: parse_target(member(map, "target")?)?,
            calibration,
            calibration_keys: keys(map, "calibration_keys")?,
            outcomes: reals(map, "outcomes")?,
            fit: parse_fit(member(map, "fit")?)?,
            test,
            method: parse_method(member(map, "method")?)?,
            alpha: real(map, "alpha")?,
        };
        let predictor = opt_text(map, "assessment_predictor")?;
        let offer = match (assessment.as_ref(), predictor.as_deref()) {
            (Some(handle), Some(predictor)) => {
                Some(AssessmentOffer { record: handle.inner.scope(), predictor })
            }
            (None, None) => None,
            _ => {
                return Err(crate::value_err(
                    "an assessment is offered with the name of the predictor it is offered for",
                ));
            }
        };
        let annotations = IntervalAnnotations { coverage_record: None, assessment: offer };
        let calibrated = match (ledger.as_deref(), rolling_source) {
            (None, None) => PreparedConformalInterval::calibrate(&spec, &annotations, &ctx),
            (Some(ledger), Some(source)) => PreparedConformalInterval::calibrate_rolling(
                spec,
                ledger.ledger(),
                source_id(source)?,
                &annotations,
                &ctx,
            ),
            _ => return Err(crate::value_err("supply the ledger and rolling source together")),
        };
        let prepared = match calibrated {
            Ok(prepared) => prepared,
            Err(refusal) => return Ok((None, Some(refusal_json(&refusal)))),
        };
        Ok(match prepared.export(ARTIFACT_ID) {
            Ok(bytes) => {
                let container = crate::bridge::family_output(
                    FAMILY_KIND,
                    &serde_json::json!(prepared.identity()),
                    &bytes,
                )?;
                (
                    Some((
                        report_json(&prepared).to_string(),
                        PyBytes::new(py, &container).unbind(),
                    )),
                    None,
                )
            }
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        })
    })
}

/// Consume a `conformal_interval_v1` artifact by recalibrating from its stored values.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None, *, cancel=None, memory_limit_bytes=None))]
fn conformal_interval_consume(
    artifact: &[u8],
    expected_identity: Option<&str>,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<String>> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let ctx = execution_context(0, memory_limit_bytes, cancel);
    crate::catch_ffi(|| {
        let artifact = match crate::bridge::family_input_io(artifact, FAMILY_KIND) {
            Ok(family) => family,
            Err(error) => return Ok((None, Some(refusal_json(&container_refusal(&error))))),
        };
        Ok(match consume_conformal_interval_artifact(&artifact, expected_identity, &ctx) {
            Ok(prepared) => (Some(report_json(&prepared).to_string()), None),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        })
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(conformal_interval_calibrate, module)?)?;
    module.add_function(wrap_pyfunction!(conformal_interval_consume, module)?)?;
    Ok(())
}
