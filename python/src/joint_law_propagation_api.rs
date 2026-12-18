//! Python bridge for composition-aware uncertainty.
//!
//! Python hands over draws (or artifacts), declarations and numbers; the propagation rule
//! (which dependence information a composition needs), the arithmetic, the artifact and every
//! refusal are Rust's. A refusal comes back as structured JSON for the Python layer to raise as
//! a typed exception. Nothing here pairs draws by index: rows are paired only under one
//! alignment identity, and a dependence envelope is never a point.

use antecedent::analysis::joint_law_propagation::{
    CompiledJointLawPropagation, CorrelationRangeSummary, CoverageRecord, EnvelopeQueryWire,
    ExceedanceQuery, JointLawInputs, JointLawPropagationRefusal, LinearDependence,
    MixtureComponent, MixtureDraws, MomentInput, PropagationClaim, PropagationDraws,
    ValueFunctional, alignment_identity, claim_from_artifact,
    consume_joint_law_propagation_artifact,
};
use antecedent::contract::{
    InputAlignment, InputRole, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, check_propagation, check_propagation_with_ledger,
    check_rows_pairable_across,
};
use antecedent::io::joint_law_propagation_artifact::{PropagationRequestWire, float_bits};
use antecedent::scientific::RequestedReading;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::PyCancellationToken;
use crate::bridge::external_refusal_json;
use crate::distribution_api::PyJointDistributionArtifact;
use crate::evidence_ledger_api::EvidenceLedgerHandle;
use crate::transport_common::execution_context;

type Refused<T> = (Option<T>, Option<String>);
/// Exported artifact bytes and the claim summary JSON.
type ClaimParts = (Py<PyBytes>, String);

const STAGE: &str = "propagate";

fn refusal_json(refusal: &JointLawPropagationRefusal) -> String {
    match refusal.refusals.first() {
        Some(first) => json!({
            "code": first.code,
            "stage": first.stage,
            "detail": first.detail,
            "message": refusal.to_string(),
            "offending": first.offending,
            "expected": first.expected,
            "supplied": first.supplied,
            "remedy": first.remedy,
        })
        .to_string(),
        None => invalid_json("refused".to_owned()),
    }
}

fn parse_coverage_record(text: &str) -> Result<CoverageRecord, String> {
    #[derive(Deserialize)]
    struct Wire {
        record_id: String,
        coordinate_id: String,
        construction: String,
        nominal_level: f64,
        measured: bool,
    }
    let wire: Wire = crate::bridge::from_str_bounded(text)
        .map_err(|error| format!("invalid coverage record: {error}"))?;
    Ok(CoverageRecord {
        record_id: wire.record_id,
        coordinate_id: wire.coordinate_id,
        construction: wire.construction,
        nominal_level: wire.nominal_level,
        measured: wire.measured,
    })
}

fn invalid_json(message: String) -> String {
    json!({
        "code": antecedent::reason::reason_code!("invalid_argument"),
        "stage": STAGE,
        "detail": antecedent::reason::reason_details::joint_law_propagation::INVALID_REQUEST,
        "message": message,
        "offending": Json::Null,
        "remedy": Json::Null,
    })
    .to_string()
}

fn operation(name: &str) -> Result<PropagationOperation, String> {
    PropagationOperation::from_name(name)
        .ok_or_else(|| invalid_json(format!("unknown operation `{name}`")))
}

fn role(name: &str) -> Result<InputRole, String> {
    InputRole::from_name(name).ok_or_else(|| invalid_json(format!("unknown input role `{name}`")))
}

fn claim_parts(py: Python<'_>, claim: &PropagationClaim) -> Refused<ClaimParts> {
    let bytes = match claim.export() {
        Ok(bytes) => bytes,
        Err(refusal) => return (None, Some(refusal_json(&refusal))),
    };
    let values: Vec<Json> = claim.values().map(|(n, v)| json!([n, v])).collect();
    let summary = json!({
        "identity": claim.identity(),
        "operation": claim.operation(),
        "route": claim.route(),
        "label": claim.label(),
        "is_envelope": claim.is_envelope(),
        "alignment_id": claim.alignment_id(),
        "n_rows": claim.n_rows(),
        "verdict": claim.verdict(),
        "values": values,
    });
    (Some((PyBytes::new(py, &bytes).unbind(), summary.to_string())), None)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedJointPropagation {
    program: Box<CompiledJointLawPropagation>,
}

#[derive(IntoPyObject)]
enum JointOutput {
    Plan(PreparedJointPropagation),
    Claim(ClaimParts),
}

#[pymethods]
impl PreparedJointPropagation {
    #[pyo3(signature=(cancel=None))]
    fn run(&self, py: Python<'_>, cancel: Option<PyCancellationToken>) -> Refused<ClaimParts> {
        let ctx = execution_context(0, None, cancel);
        match py.detach(|| self.program.run(&ctx)) {
            Ok(claim) => claim_parts(py, &claim),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        }
    }
}

fn finish(
    py: Python<'_>,
    ctx: &antecedent::prelude::ExecutionContext,
    prepare_only: bool,
    bind: impl FnOnce() -> Result<JointLawInputs, JointLawPropagationRefusal> + Send,
) -> Refused<JointOutput> {
    let compile = || bind()?.compile(ctx);
    if prepare_only {
        return match py.detach(compile) {
            Ok(program) => (
                Some(JointOutput::Plan(PreparedJointPropagation { program: Box::new(program) })),
                None,
            ),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        };
    }
    match py.detach(|| compile()?.run(ctx)) {
        Ok(claim) => {
            let (value, refusal) = claim_parts(py, &claim);
            (value.map(JointOutput::Claim), refusal)
        }
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    }
}

/// A string member that may be absent; a present member of another type is refused.
fn text_member(row: &Json, key: &str) -> Result<String, String> {
    match row.get(key) {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::String(value)) => Ok(value.clone()),
        Some(_) => Err(invalid_json(format!("`{key}` must be a string"))),
    }
}

/// A number that may be absent (read as not-a-number, which the rule refuses); a present
/// member that is not a number is refused here.
fn number_member(row: &Json, key: &str) -> Result<f64, String> {
    match row.get(key) {
        None | Some(Json::Null) => Ok(f64::NAN),
        Some(value) => {
            value.as_f64().ok_or_else(|| invalid_json(format!("`{key}` must be a number")))
        }
    }
}

macro_rules! tri {
    ($e:expr) => {
        match $e {
            Ok(value) => value,
            Err(refusal) => return (None, Some(refusal)),
        }
    };
}

/// Alignment identity and evidence identity of one artifact column, as JSON.
#[pyfunction]
fn joint_law_column(
    input_id: &str,
    artifact: &PyJointDistributionArtifact,
    column: usize,
) -> Refused<String> {
    match PropagationDraws::from_artifact_column(input_id, artifact.inner(), column) {
        Ok(_) => {}
        Err(refusal) => return (None, Some(refusal_json(&refusal))),
    }
    let identity = artifact.inner().metadata().identity.clone();
    let aligned = identity.alignment == antecedent::io::distribution_artifact::DrawAlignment::Joint;
    let alignment_id = if aligned { alignment_identity(artifact.inner()).ok() } else { None };
    (
        Some(
            json!({
                "evidence_id": identity.snapshot_id,
                "alignment": if aligned { "joint" } else { "independent_marginals" },
                "alignment_id": alignment_id,
            })
            .to_string(),
        ),
        None,
    )
}

/// `E[g(X, Y)]` of a closed functional under the aligned law of two artifact columns.
#[pyfunction]
#[pyo3(signature = (operation_name, x_id, x, x_column, y_id, y, y_column, functional, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "two named columns plus the declaration")]
fn joint_law_aligned_functional(
    py: Python<'_>,
    operation_name: &str,
    x_id: &str,
    x: &PyJointDistributionArtifact,
    x_column: usize,
    y_id: &str,
    y: &PyJointDistributionArtifact,
    y_column: usize,
    functional: &str,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    let op = tri!(operation(operation_name));
    let Some(functional) = ValueFunctional::from_name(functional) else {
        return (None, Some(invalid_json(format!("unknown functional `{functional}`"))));
    };
    let dx = match PropagationDraws::from_artifact_column(x_id, x.inner(), x_column) {
        Ok(v) => v,
        Err(r) => return (None, Some(refusal_json(&r))),
    };
    let dy = match PropagationDraws::from_artifact_column(y_id, y.inner(), y_column) {
        Ok(v) => v,
        Err(r) => return (None, Some(refusal_json(&r))),
    };
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || JointLawInputs::aligned_functional(op, &dx, &dy, functional))
}

/// Mean and variance of `a X + b Y` from two aligned artifact columns.
#[pyfunction]
#[pyo3(signature = (operation_name, a, b, x_id, x, x_column, y_id, y, y_column, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "two named columns plus the declaration")]
fn joint_law_aligned_linear(
    py: Python<'_>,
    operation_name: &str,
    a: f64,
    b: f64,
    x_id: &str,
    x: &PyJointDistributionArtifact,
    x_column: usize,
    y_id: &str,
    y: &PyJointDistributionArtifact,
    y_column: usize,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    let op = tri!(operation(operation_name));
    let dx = match PropagationDraws::from_artifact_column(x_id, x.inner(), x_column) {
        Ok(v) => v,
        Err(r) => return (None, Some(refusal_json(&r))),
    };
    let dy = match PropagationDraws::from_artifact_column(y_id, y.inner(), y_column) {
        Ok(v) => v,
        Err(r) => return (None, Some(refusal_json(&r))),
    };
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || JointLawInputs::aligned_linear(op, (a, b), &dx, &dy))
}

/// Linear combination from means and a covariance. `dependence` is
/// `declared_independent`, `covariance` (with `covariance_id`) or `unknown`.
#[pyfunction]
#[pyo3(signature = (operation_name, inputs_json, coefficients, covariance, dependence, covariance_id=None, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "the declaration is several separately named parts")]
fn joint_law_linear_moments(
    py: Python<'_>,
    operation_name: &str,
    inputs_json: &str,
    coefficients: Vec<f64>,
    covariance: Vec<f64>,
    dependence: &str,
    covariance_id: Option<String>,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        inputs_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    linear_moments_call(
        py,
        RequestedReading::Point,
        operation_name,
        inputs_json,
        coefficients,
        covariance,
        dependence,
        covariance_id,
        cancel,
        prepare_only,
    )
}

/// The spread (variance, labelled `uncalibrated_spread`) of a linear combination from means
/// and a covariance. With `operation_name` `transported_composition` the inputs are the pieces
/// of a transported claim (roles `source_sampling`, `target_sampling`, `transport_functional`).
#[pyfunction]
#[pyo3(signature = (operation_name, inputs_json, coefficients, covariance, dependence, covariance_id=None, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "the declaration is several separately named parts")]
fn joint_law_linear_moments_spread(
    py: Python<'_>,
    operation_name: &str,
    inputs_json: &str,
    coefficients: Vec<f64>,
    covariance: Vec<f64>,
    dependence: &str,
    covariance_id: Option<String>,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        inputs_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    linear_moments_call(
        py,
        RequestedReading::Spread,
        operation_name,
        inputs_json,
        coefficients,
        covariance,
        dependence,
        covariance_id,
        cancel,
        prepare_only,
    )
}

#[allow(clippy::too_many_arguments, reason = "the declaration is several separately named parts")]
fn linear_moments_call(
    py: Python<'_>,
    reading: RequestedReading,
    operation_name: &str,
    inputs_json: &str,
    coefficients: Vec<f64>,
    covariance: Vec<f64>,
    dependence: &str,
    covariance_id: Option<String>,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    let op = tri!(operation(operation_name));
    let rows: Vec<Json> =
        tri!(parse_bounded(inputs_json).map_err(|e| invalid_json(format!("inputs: {e}"))));
    let mut inputs = Vec::with_capacity(rows.len());
    for row in &rows {
        let role_name = match row.get("role") {
            None | Some(Json::Null) => "estimate".to_owned(),
            Some(_) => tri!(text_member(row, "role")),
        };
        inputs.push(MomentInput {
            id: tri!(text_member(row, "id")),
            evidence_id: tri!(text_member(row, "evidence_id")),
            role: tri!(role(&role_name)),
            mean: tri!(number_member(row, "mean")),
        });
    }
    let spread = reading == RequestedReading::Spread;
    let ctx = execution_context(0, None, cancel);
    let run = |linear: &LinearDependence| {
        finish(py, &ctx, prepare_only, || {
            if spread {
                JointLawInputs::linear_moments_spread(
                    op,
                    &inputs,
                    &coefficients,
                    &covariance,
                    linear,
                )
            } else {
                JointLawInputs::linear_moments(op, &inputs, &coefficients, &covariance, linear)
            }
        })
    };
    match dependence {
        "declared_independent" => run(&LinearDependence::DeclaredIndependent),
        "covariance" => {
            run(&LinearDependence::Covariance { id: covariance_id.clone().unwrap_or_default() })
        }
        "unknown" => {
            let declared = PropagationRequest {
                operation: op,
                inputs: inputs
                    .iter()
                    .map(|m| PropagationInput {
                        id: m.id.clone(),
                        evidence_id: m.evidence_id.clone(),
                        role: m.role,
                        alignment: InputAlignment::MomentsOnly,
                    })
                    .collect(),
                dependence: PropagationDependence::Unknown,
                reading,
            };
            let means: Vec<f64> = inputs.iter().map(|m| m.mean).collect();
            finish(py, &ctx, prepare_only, || {
                Ok(JointLawInputs::new(
                    declared,
                    PropagationRequestWire::LinearCombination {
                        coefficients: float_bits(&coefficients),
                        means: float_bits(&means),
                        covariance: float_bits(&covariance),
                    },
                ))
            })
        }
        other => (None, Some(invalid_json(format!("unknown dependence `{other}`")))),
    }
}

/// Mixture with known weights. `components_json`: `[{id, evidence_id, weight, mean, variance}]`.
#[pyfunction]
#[pyo3(signature = (components_json, cancel=None, *, prepare_only=false))]
fn joint_law_mixture(
    py: Python<'_>,
    components_json: &str,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        components_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    let rows: Vec<Json> =
        tri!(parse_bounded(components_json).map_err(|e| invalid_json(format!("components: {e}"))));
    let mut components = Vec::with_capacity(rows.len());
    for row in &rows {
        components.push(MixtureComponent {
            id: tri!(text_member(row, "id")),
            evidence_id: tri!(text_member(row, "evidence_id")),
            weight: tri!(number_member(row, "weight")),
            mean: tri!(number_member(row, "mean")),
            variance: tri!(number_member(row, "variance")),
        });
    }
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || JointLawInputs::mixture(&components))
}

/// A mixture whose weights are not declared: always refused by the rule (the bridge for
/// the negative case, so Python never fabricates a refusal).
#[pyfunction]
#[pyo3(signature=(ids_json, weights, means, variances, *, prepare_only=false))]
fn joint_law_mixture_undeclared(
    py: Python<'_>,
    ids_json: &str,
    weights: Vec<f64>,
    means: Vec<f64>,
    variances: Vec<f64>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        ids_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    let ids: Vec<String> =
        tri!(parse_bounded(ids_json).map_err(|e| invalid_json(format!("ids: {e}"))));
    let declared = PropagationRequest {
        operation: PropagationOperation::Mixture,
        inputs: ids
            .iter()
            .map(|id| PropagationInput {
                id: id.clone(),
                evidence_id: format!("evidence:{id}"),
                role: InputRole::Estimate,
                alignment: InputAlignment::MomentsOnly,
            })
            .collect(),
        dependence: PropagationDependence::Unknown,
        reading: RequestedReading::Point,
    };
    let ctx = execution_context(0, None, None);
    finish(py, &ctx, prepare_only, || {
        Ok(JointLawInputs::new(
            declared,
            PropagationRequestWire::Mixture {
                weights: float_bits(&weights),
                means: float_bits(&means),
                variances: float_bits(&variances),
            },
        ))
    })
}

fn query(text: &str) -> Result<EnvelopeQueryWire, String> {
    let value: Json = parse_bounded(text).map_err(|e| invalid_json(format!("query: {e}")))?;
    let number = |key: &str| {
        value
            .get(key)
            .and_then(Json::as_f64)
            .map(f64::to_bits)
            .ok_or_else(|| invalid_json(format!("query needs `{key}`")))
    };
    match value.get("kind").and_then(Json::as_str) {
        Some("sum_cdf") => Ok(EnvelopeQueryWire::SumCdf { threshold: number("threshold")? }),
        Some("difference_cdf") => {
            Ok(EnvelopeQueryWire::DifferenceCdf { threshold: number("threshold")? })
        }
        Some("product_moment") => Ok(EnvelopeQueryWire::ProductMoment),
        Some("covariance") => Ok(EnvelopeQueryWire::Covariance),
        Some("linear_variance") => {
            Ok(EnvelopeQueryWire::LinearVariance { a: number("a")?, b: number("b")? })
        }
        Some("functional") => {
            Ok(EnvelopeQueryWire::Functional { functional: text_member(&value, "functional")? })
        }
        _ => Err(invalid_json("unknown envelope query kind".to_owned())),
    }
}

/// Structural envelope of a functional of two unpaired marginals (draw arrays).
#[pyfunction]
#[pyo3(signature = (operation_name, query_json, x_id, x_evidence, x_values, y_id, y_evidence, y_values, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "two named marginals plus the declaration")]
fn joint_law_envelope(
    py: Python<'_>,
    operation_name: &str,
    query_json: &str,
    x_id: &str,
    x_evidence: &str,
    x_values: Vec<f64>,
    y_id: &str,
    y_evidence: &str,
    y_values: Vec<f64>,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        query_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    let op = tri!(operation(operation_name));
    let q = tri!(query(query_json));
    let x = PropagationDraws::independent_marginal(x_id, x_evidence, x_values);
    let y = PropagationDraws::independent_marginal(y_id, y_evidence, y_values);
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || JointLawInputs::dependence_envelope(op, q, &x, &y))
}

/// Ranges over a declared correlation range.
#[pyfunction]
#[pyo3(signature = (operation_name, x_id, x_evidence, y_id, y_evidence, x_mean, x_sd, y_mean, y_sd, a, b, rho_lo, rho_hi, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "two summaries plus the declared range")]
fn joint_law_correlation_range(
    py: Python<'_>,
    operation_name: &str,
    x_id: &str,
    x_evidence: &str,
    y_id: &str,
    y_evidence: &str,
    x_mean: f64,
    x_sd: f64,
    y_mean: f64,
    y_sd: f64,
    a: f64,
    b: f64,
    rho_lo: f64,
    rho_hi: f64,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    let op = tri!(operation(operation_name));
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || {
        JointLawInputs::correlation_range(
            op,
            (x_id, x_evidence),
            (y_id, y_evidence),
            CorrelationRangeSummary { x_mean, x_sd, y_mean, y_sd, a, b },
            rho_lo,
            rho_hi,
        )
    })
}

/// Verify a sealed artifact and replay it to identical bits; returns the summary JSON.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None, cancel=None))]
fn joint_law_consume(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: Option<&str>,
    cancel: Option<PyCancellationToken>,
) -> Refused<String> {
    let ctx = execution_context(0, None, cancel);
    match py.detach(|| consume_joint_law_propagation_artifact(artifact, expected_identity, &ctx)) {
        Ok(consumed) => {
            let values: Vec<Json> =
                consumed.values().into_iter().map(|(name, value)| json!([name, value])).collect();
            let n_rows = consumed.n_rows();
            let verdict = consumed.verdict().map(antecedent::inference::DecisionVerdict::as_str);
            (
                Some(
                    json!({
                        "identity": consumed.identity,
                        "operation": consumed.operation,
                        "route": consumed.route,
                        "label": consumed.label,
                        "is_envelope": consumed.is_envelope(),
                        "alignment_id": consumed.alignment_id,
                        "n_rows": n_rows,
                        "verdict": verdict,
                        "values": values,
                    })
                    .to_string(),
                ),
                None,
            )
        }
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    }
}

/// The refusal of an interval or posterior reading of a composed quantity (always
/// `uncertainty_representation_insufficient`).
#[pyfunction]
fn joint_law_unsupported_reading(reading: &str) -> String {
    let Some(parsed) = RequestedReading::from_name(reading) else {
        return invalid_json(format!("unknown reading `{reading}`"));
    };
    let aligned = |id: &str| PropagationInput {
        id: id.to_owned(),
        evidence_id: format!("evidence:{id}"),
        role: InputRole::Estimate,
        alignment: InputAlignment::Aligned { alignment_id: "closed_reading".to_owned() },
    };
    let request = PropagationRequest {
        operation: PropagationOperation::Sum,
        inputs: vec![aligned("x"), aligned("y")],
        dependence: PropagationDependence::AlignedJointLaw,
        reading: parsed,
    };
    match antecedent::contract::check_propagation(&request) {
        Err(refusal) => refusal_json(&JointLawPropagationRefusal { refusals: vec![refusal] }),
        Ok(_) => invalid_json("the reading is not a unsupported reading".to_owned()),
    }
}

/// Pull the two artifact columns of an aligned request.
fn two_columns(
    x_id: &str,
    x: &PyJointDistributionArtifact,
    x_column: usize,
    y_id: &str,
    y: &PyJointDistributionArtifact,
    y_column: usize,
) -> Result<(PropagationDraws, PropagationDraws), String> {
    let dx = PropagationDraws::from_artifact_column(x_id, x.inner(), x_column)
        .map_err(|r| refusal_json(&r))?;
    let dy = PropagationDraws::from_artifact_column(y_id, y.inner(), y_column)
        .map_err(|r| refusal_json(&r))?;
    Ok((dx, dy))
}

fn functional_by_name(name: &str) -> Result<ValueFunctional, String> {
    ValueFunctional::from_name(name)
        .ok_or_else(|| invalid_json(format!("unknown functional `{name}`")))
}

/// The spread of `g(X, Y)` under the aligned law of two artifact columns.
#[pyfunction]
#[pyo3(signature = (operation_name, x_id, x, x_column, y_id, y, y_column, functional, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "two named columns plus the declaration")]
fn joint_law_spread(
    py: Python<'_>,
    operation_name: &str,
    x_id: &str,
    x: &PyJointDistributionArtifact,
    x_column: usize,
    y_id: &str,
    y: &PyJointDistributionArtifact,
    y_column: usize,
    functional: &str,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    let op = tri!(operation(operation_name));
    let functional = tri!(functional_by_name(functional));
    let (dx, dy) = tri!(two_columns(x_id, x, x_column, y_id, y, y_column));
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || JointLawInputs::spread(op, &dx, &dy, functional))
}

/// The spread of `a X + b Y` from two aligned artifact columns.
#[pyfunction]
#[pyo3(signature = (operation_name, a, b, x_id, x, x_column, y_id, y, y_column, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "two named columns plus the declaration")]
fn joint_law_aligned_linear_spread(
    py: Python<'_>,
    operation_name: &str,
    a: f64,
    b: f64,
    x_id: &str,
    x: &PyJointDistributionArtifact,
    x_column: usize,
    y_id: &str,
    y: &PyJointDistributionArtifact,
    y_column: usize,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    let op = tri!(operation(operation_name));
    let (dx, dy) = tri!(two_columns(x_id, x, x_column, y_id, y, y_column));
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || JointLawInputs::aligned_linear_spread(op, (a, b), &dx, &dy))
}

/// `P(g(X, Y) > threshold)` from aligned artifact columns, with its Monte Carlo band and verdict.
#[pyfunction]
#[pyo3(signature = (operation_name, x_id, x, x_column, y_id, y, y_column, functional, threshold, cutoff, band_level, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "two named columns plus the declaration and query")]
fn joint_law_composed_exceedance(
    py: Python<'_>,
    operation_name: &str,
    x_id: &str,
    x: &PyJointDistributionArtifact,
    x_column: usize,
    y_id: &str,
    y: &PyJointDistributionArtifact,
    y_column: usize,
    functional: &str,
    threshold: f64,
    cutoff: f64,
    band_level: f64,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    let op = tri!(operation(operation_name));
    let functional = tri!(functional_by_name(functional));
    let (dx, dy) = tri!(two_columns(x_id, x, x_column, y_id, y, y_column));
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || {
        JointLawInputs::composed_exceedance(
            op,
            &dx,
            &dy,
            functional,
            ExceedanceQuery { threshold, cutoff, band_level },
        )
    })
}

/// `P(X > threshold)` of a known-weight mixture of draw sets. `components_json`:
/// `[{id, evidence_id, weight, draws}]`.
#[pyfunction]
#[pyo3(signature = (components_json, threshold, cancel=None, *, prepare_only=false))]
fn joint_law_mixture_exceedance(
    py: Python<'_>,
    components_json: &str,
    threshold: f64,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        components_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    let rows: Vec<Json> =
        tri!(parse_bounded(components_json).map_err(|e| invalid_json(format!("components: {e}"))));
    let mut components = Vec::with_capacity(rows.len());
    for row in &rows {
        let draws = match row.get("draws") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Array(items)) => {
                let mut draws = Vec::with_capacity(items.len());
                for item in items {
                    draws.push(match item.as_f64() {
                        Some(value) => value,
                        None => {
                            return (None, Some(invalid_json("`draws` must hold numbers".into())));
                        }
                    });
                }
                draws
            }
            Some(_) => return (None, Some(invalid_json("`draws` must be a list".into()))),
        };
        components.push(MixtureDraws {
            id: tri!(text_member(row, "id")),
            evidence_id: tri!(text_member(row, "evidence_id")),
            weight: tri!(number_member(row, "weight")),
            draws,
        });
    }
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || JointLawInputs::mixture_exceedance(&components, threshold))
}

/// Parse JSON text after admitting its size against the execution memory limit (a `Value`
/// tree is 10-30x its text); the error is its description.
fn parse_bounded<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, String> {
    crate::bridge::check_declared_size(text, "joint law text")
        .map_err(|error| error.to_string())?;
    crate::bridge::from_str_bounded(text).map_err(|error| error.to_string())
}

/// The spread of a transported claim from the aligned draws of its three pieces (columns of
/// artifacts; one alignment identity for all three).
#[pyfunction]
#[pyo3(signature = (source_id, source, source_column, target_id, target, target_column, functional_id, functional, functional_column, coefficients, cancel=None, *, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "three named columns plus coefficients")]
fn joint_law_transported_spread_aligned(
    py: Python<'_>,
    source_id: &str,
    source: &PyJointDistributionArtifact,
    source_column: usize,
    target_id: &str,
    target: &PyJointDistributionArtifact,
    target_column: usize,
    functional_id: &str,
    functional: &PyJointDistributionArtifact,
    functional_column: usize,
    coefficients: Vec<f64>,
    cancel: Option<PyCancellationToken>,
    prepare_only: bool,
) -> Refused<JointOutput> {
    let coefficients: [f64; 3] = tri!(
        coefficients
            .try_into()
            .map_err(|_| invalid_json("give one coefficient per piece (three)".to_owned()))
    );
    let (ds, dt) =
        tri!(two_columns(source_id, source, source_column, target_id, target, target_column));
    let df = match PropagationDraws::from_artifact_column(
        functional_id,
        functional.inner(),
        functional_column,
    ) {
        Ok(v) => v,
        Err(r) => return (None, Some(refusal_json(&r))),
    };
    let ctx = execution_context(0, None, cancel);
    finish(py, &ctx, prepare_only, || {
        JointLawInputs::transported_spread_aligned(&ds, &dt, &df, coefficients)
    })
}

/// The interval reading of a sealed claim: the artifact is verified and replayed, then resolved
/// against the shipped coverage records for its composed coordinate, construction and the
/// declared evidence size. `record_json`, when set, is the caller's coverage record and replaces
/// the registry record. Returns the support JSON or the typed refusal.
#[pyfunction]
#[pyo3(signature = (artifact, construction, evidence_rows, record_json=None, cancel=None))]
fn joint_law_check_composed_interval(
    py: Python<'_>,
    artifact: &[u8],
    construction: &str,
    evidence_rows: u64,
    record_json: Option<&str>,
    cancel: Option<PyCancellationToken>,
) -> Refused<String> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        record_json.map_or(0, str::len),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    let ctx = execution_context(0, None, cancel);
    let supplied = match record_json {
        None => None,
        Some(text) => match parse_coverage_record(text) {
            Ok(record) => Some(record),
            Err(message) => return (None, Some(invalid_json(message))),
        },
    };
    let claim = match py.detach(|| claim_from_artifact(artifact, None, &ctx)) {
        Ok(claim) => claim,
        Err(refusal) => return (None, Some(refusal_json(&refusal))),
    };
    let checked = match supplied {
        Some(record) => {
            claim.check_composed_interval_for_record_in(construction, evidence_rows, record, &ctx)
        }
        None => claim.check_composed_interval_in(construction, evidence_rows, &ctx),
    };
    match checked {
        Ok(support) => {
            // The deprecated `calibration` key stays until 4.0; `measurement` replaces it.
            #[allow(deprecated)]
            let calibration =
                serde_json::to_value(support.calibration()).unwrap_or(serde_json::Value::Null);
            (
            Some(
                json!({
                    "coordinate_id": support.coordinate_id(),
                    "record_id": support.record_id(),
                    "calibration": calibration,
                    "measurement": crate::measurement_api::measurement_value(&support.measurement()),
                    "construction": support.construction(),
                    "nominal_level": support.nominal_level(),
                    "label": support.label(),
                    "declared_evidence_rows": support.declared_evidence_rows(),
                    "lower": support.bounds().map(|b| b.0),
                    "upper": support.bounds().map(|b| b.1),
                })
                .to_string(),
            ),
            None,
        )
        }
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    }
}

/// The composed coordinate a coverage record for a sealed claim must be measured at.
#[pyfunction]
fn joint_law_coordinate_id(artifact: &[u8]) -> Refused<String> {
    let ctx = execution_context(0, None, None);
    match claim_from_artifact(artifact, None, &ctx).and_then(|claim| claim.coordinate_id()) {
        Ok(id) => (Some(id), None),
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    }
}

/// One input of a composition to check, as the rule reads it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckedInputIn {
    id: String,
    evidence_id: String,
    role: String,
    alignment: String,
    #[serde(default)]
    alignment_id: Option<String>,
}

fn checked_input(entry: &CheckedInputIn) -> Result<PropagationInput, String> {
    let alignment = match entry.alignment.as_str() {
        "joint" | "aligned" => InputAlignment::Aligned {
            alignment_id: entry.alignment_id.clone().ok_or_else(|| {
                invalid_json(format!(
                    "input `{}` is aligned but names no alignment identity",
                    entry.id
                ))
            })?,
        },
        "independent_marginals" => InputAlignment::IndependentMarginals,
        "moments_only" => InputAlignment::MomentsOnly,
        other => return Err(invalid_json(format!("unknown alignment `{other}`"))),
    };
    Ok(PropagationInput {
        id: entry.id.clone(),
        evidence_id: entry.evidence_id.clone(),
        role: role(&entry.role)?,
        alignment,
    })
}

fn checked_inputs(text: &str) -> Result<Vec<PropagationInput>, String> {
    let entries: Vec<CheckedInputIn> = parse_bounded(text).map_err(invalid_json)?;
    entries.iter().map(checked_input).collect()
}

/// The dependence information a caller supplies for a check.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckedDependenceIn {
    kind: String,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    rho_lo: Option<f64>,
    #[serde(default)]
    rho_hi: Option<f64>,
}

fn checked_dependence(text: &str) -> Result<PropagationDependence, String> {
    let entry: CheckedDependenceIn = parse_bounded(text).map_err(invalid_json)?;
    match entry.kind.as_str() {
        "unknown" => Ok(PropagationDependence::Unknown),
        "declared_independent" => Ok(PropagationDependence::DeclaredIndependent),
        "aligned_joint_law" => Ok(PropagationDependence::AlignedJointLaw),
        "known_weights" => Ok(PropagationDependence::KnownWeights),
        "marginals_only" => Ok(PropagationDependence::MarginalsOnly),
        "covariance" => Ok(PropagationDependence::Covariance {
            id: entry.id.ok_or_else(|| {
                invalid_json("a covariance dependence names its identity".to_owned())
            })?,
        }),
        "correlation_range" => match (entry.rho_lo, entry.rho_hi) {
            (Some(rho_lo), Some(rho_hi)) => {
                Ok(PropagationDependence::CorrelationRange { rho_lo, rho_hi })
            }
            _ => Err(invalid_json("a correlation range names both bounds".to_owned())),
        },
        other => Err(invalid_json(format!("unknown dependence `{other}`"))),
    }
}

/// Check a composition against the propagation rule before any number is formed. With a ledger,
/// whether inputs share evidence is decided from the ledger's observation rows (each input's
/// evidence identity read as a ledger source) rather than from the equality of identity strings;
/// an overlap the ledger cannot compute is unknown, never independence.
#[pyfunction]
#[pyo3(signature = (operation_name, inputs_json, dependence_json, reading, ledger=None))]
fn joint_law_check_propagation(
    operation_name: &str,
    inputs_json: &str,
    dependence_json: &str,
    reading: &str,
    ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
) -> Refused<String> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        inputs_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    if let Some(refusal) = crate::bridge::oversize_refusal(
        dependence_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return (None, Some(refusal));
    }
    let operation = tri!(operation(operation_name));
    let inputs = tri!(checked_inputs(inputs_json));
    let dependence = tri!(checked_dependence(dependence_json));
    let reading = tri!(
        RequestedReading::from_name(reading)
            .ok_or_else(|| invalid_json(format!("unknown reading `{reading}`")))
    );
    let request = PropagationRequest { operation, inputs, dependence, reading };
    let checked = match &ledger {
        Some(ledger) => check_propagation_with_ledger(&request, ledger.ledger()),
        None => check_propagation(&request),
    };
    match checked {
        Ok(plan) => (
            Some(
                json!({
                    "operation": plan.operation.as_str(),
                    "route": plan.route.as_str(),
                    "alignment_id": plan.alignment_id,
                    "covariance_id": plan.covariance_id,
                    "shared_evidence": plan.shared_evidence,
                    "label": plan.label,
                    "missing_transport_pieces": plan.missing_transport_pieces,
                })
                .to_string(),
            ),
            None,
        ),
        Err(refusal) => (None, Some(external_refusal_json(&refusal))),
    }
}

/// Whether the rows of several inputs may be paired row by row: the inputs' own alignment
/// identities decide, so draws of different joint laws or of independently produced marginals
/// are never paired. Returns the refusal JSON or `None`.
#[pyfunction]
fn joint_law_check_rows_pairable(inputs_json: &str) -> Option<String> {
    if let Some(refusal) = crate::bridge::oversize_refusal(
        inputs_json.len(),
        STAGE,
        "joint_law_propagation.input_too_large",
    ) {
        return Some(refusal);
    }
    let inputs = match checked_inputs(inputs_json) {
        Ok(inputs) => inputs,
        Err(refusal) => return Some(refusal),
    };
    let pairs: Vec<(&str, &InputAlignment)> =
        inputs.iter().map(|input| (input.id.as_str(), &input.alignment)).collect();
    match check_rows_pairable_across(&pairs) {
        Ok(()) => None,
        Err(refusal) => Some(external_refusal_json(&refusal)),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedJointPropagation>()?;
    module.add_function(wrap_pyfunction!(joint_law_column, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_aligned_functional, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_aligned_linear, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_linear_moments, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_mixture, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_mixture_undeclared, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_envelope, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_correlation_range, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_consume, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_unsupported_reading, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_linear_moments_spread, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_spread, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_aligned_linear_spread, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_composed_exceedance, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_mixture_exceedance, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_transported_spread_aligned, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_check_composed_interval, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_coordinate_id, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_check_propagation, module)?)?;
    module.add_function(wrap_pyfunction!(joint_law_check_rows_pairable, module)?)?;
    Ok(())
}
