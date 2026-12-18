//! The pieces every declared-JSON artifact binding shares: the byte-bound
//! check on a declaration, the mapping of a serialization failure and the
//! structured-refusal JSON the Python layer raises as its own exception.
//!
//! Declared sizes are admitted against the execution context's memory limit, so no
//! binding carries a byte ceiling of its own and the error spelling lives here once.

use antecedent::estimate::ExactEvaluationLimits;
use antecedent::identify::SidLimits;
use antecedent::io::z_transport_artifact::ZTransportConsumeLimits;
use pyo3::prelude::*;

/// Bytes held per declared byte while a declaration is parsed: the text itself, its decoded
/// tree and the owned copy the binding keeps.
const DECLARED_COPY_FACTOR: u64 = 8;

/// The most artifact bytes the caller's execution context admits: its memory limit, or the
/// untrusted-bytes default when it sets none (raise it by setting a larger memory limit).
pub(crate) fn artifact_ceiling() -> usize {
    antecedent::io::artifact_admission::artifact_byte_ceiling(&crate::execution_api::context(0))
}

/// The most cells (`f64` values) of one table or rollout the caller's execution context admits:
/// its memory limit divided by the cell size, or `None` when it sets no memory limit (no count
/// ceiling). It bounds a count of cells only; a row-count bound of an artifact consumer is
/// derived by the Rust consumer from the same context.
pub(crate) fn cell_ceiling() -> Option<usize> {
    crate::execution_api::context(0)
        .memory_limit_bytes()
        .map(|bytes| usize::try_from(bytes).unwrap_or(usize::MAX) / std::mem::size_of::<f64>())
}

/// Admit `len` declared bytes against the memory limit of the caller's execution context.
///
/// No fixed byte ceiling applies: a declaration is refused only when the memory limit of the
/// active execution policy cannot hold its parsed form, and with no memory limit it is
/// admitted. `what` names the declaration, the artifact or the identity as its binding always
/// spelled it.
pub(crate) fn check_declared_len(len: usize, what: &str) -> PyResult<()> {
    check_declared_len_for(len, what, None)
}

/// [`check_declared_len`] for a family that registers its own refusal detail: the resource
/// error carries `detail` (its `reason_code` is `execution_resource_limit` either way).
pub(crate) fn check_declared_len_for(len: usize, what: &str, detail: Option<&str>) -> PyResult<()> {
    let ctx = crate::execution_api::context(0);
    let bytes = (len as u64).saturating_mul(DECLARED_COPY_FACTOR);
    if let Some(limit) = ctx.memory_limit_bytes().filter(|limit| bytes > *limit) {
        return Err(crate::with_detail(
            crate::with_reason_code(
                crate::CausalResourceError::new_err(format!(
                    "{what} is too large: {bytes} bytes of working copies exceed the execution \
                     memory limit of {limit} bytes"
                )),
                antecedent::reason::reason_code!("execution_resource_limit"),
            ),
            detail,
        ));
    }
    Ok(())
}

/// Admit a declared JSON text against the memory limit of the caller's execution context
/// (`"{what} declaration is too large: ..."`).
pub(crate) fn check_declared_size(text: &str, what: &str) -> PyResult<()> {
    check_declared_len(text.len(), &format!("{what} declaration"))
}

/// [`check_declared_size`] for a family that registers its own refusal detail.
pub(crate) fn check_declared_size_for(text: &str, what: &str, detail: &str) -> PyResult<()> {
    check_declared_len_for(text.len(), &format!("{what} declaration"), Some(detail))
}

/// The oversize refusal for caller-supplied JSON of `len` encoded bytes: `(needed, limit)` when
/// it is over the artifact ceiling of the active execution context (its memory limit, else the
/// untrusted-artifact default), or when the decoded tree cannot fit that memory limit.
fn oversize_json(len: usize) -> Option<(u64, u64, &'static str)> {
    let ctx = crate::execution_api::context(0);
    let ceiling = antecedent::io::artifact_admission::artifact_byte_ceiling(&ctx) as u64;
    if len as u64 > ceiling {
        return Some((len as u64, ceiling, "encoded JSON text exceeds the artifact ceiling"));
    }
    let tree = (len as u64).saturating_mul(DECLARED_COPY_FACTOR);
    ctx.memory_limit_bytes()
        .filter(|limit| tree > *limit)
        .map(|limit| (tree, limit, "decoded JSON would exceed the execution memory limit"))
}

fn refuse_oversize_json(len: usize) -> Result<(), String> {
    match oversize_json(len) {
        Some((needed, limit, why)) => {
            Err(format!("{why}: {needed} bytes needed, ceiling {limit} bytes"))
        }
        None => Ok(()),
    }
}

/// The typed refusal (`execution_resource_limit`) for caller text of `len` bytes that the
/// active execution context cannot admit, for entries that return a refusal rather than a
/// `PyErr`. It carries the same message as [`admit_text`].
pub(crate) fn oversize_refusal(len: usize, stage: &str, detail: &str) -> Option<String> {
    oversize_json(len).map(|(needed, limit, why)| {
        compact_refusal_json(
            antecedent::reason::reason_code!("execution_resource_limit"),
            stage,
            detail,
            &format!("{why}: {needed} bytes needed, ceiling {limit} bytes"),
            None,
        )
    })
}

/// Admit caller-supplied JSON text before it is parsed. Oversize text is a resource refusal
/// (`execution_resource_limit`) naming the bytes needed and the ceiling, not a parse error.
pub(crate) fn admit_text(text: &str) -> PyResult<&str> {
    admit_len(text.len())?;
    Ok(text)
}

/// A saved family artifact as its family reader takes it: Python always hands a native consumer
/// the study container it was given, and the binding opens the container's one family node here,
/// under the family's `kind`, before any family reader sees it. Bare family bytes, another family's
/// container and a damaged container refuse as the container reader refuses them.
pub(crate) fn family_input_io(
    bytes: &[u8],
    kind: &str,
) -> Result<Vec<u8>, antecedent::io::IoError> {
    antecedent::io::compiled_study::open_family_artifact(bytes, kind).map(|family| family.bytes)
}

/// A family artifact as a native producer returns it to Python: the study container holding
/// it as the one family node, under the family's `kind` and the `identity` the family retains for
/// it (any JSON value; `null` when it states none). Rust writes every container; Python passes
/// it through unchanged and never wraps or unwraps one.
pub(crate) fn family_output_io(
    kind: &str,
    identity: &serde_json::Value,
    bytes: &[u8],
) -> Result<Vec<u8>, antecedent::io::IoError> {
    let declared = serde_json::to_string(identity)
        .map_err(|error| antecedent::io::IoError::Convert(error.to_string()))?;
    antecedent::io::compiled_study::wrap_family_artifact(kind, &declared, bytes)
        .map(|written| written.bytes)
}

/// [`family_output_io`], refusing as the crate's Python error.
pub(crate) fn family_output(
    kind: &str,
    identity: &serde_json::Value,
    bytes: &[u8],
) -> PyResult<Vec<u8>> {
    family_output_io(kind, identity, bytes).map_err(crate::errors::py_err)
}

/// [`family_input_io`], refusing as the crate's Python error.
pub(crate) fn family_input(bytes: &[u8], kind: &str) -> PyResult<Vec<u8>> {
    family_input_io(bytes, kind).map_err(crate::errors::py_err)
}

/// [`admit_text`] for caller-supplied bytes.
pub(crate) fn admit_bytes(bytes: &[u8]) -> PyResult<&[u8]> {
    admit_len(bytes.len())?;
    Ok(bytes)
}

fn admit_len(len: usize) -> PyResult<()> {
    match oversize_json(len) {
        Some((needed, limit, why)) => Err(crate::with_reason_code(
            crate::CausalResourceError::new_err(format!(
                "{why}: {needed} bytes needed, ceiling {limit} bytes"
            )),
            antecedent::reason::reason_code!("execution_resource_limit"),
        )),
        None => Ok(()),
    }
}

/// `serde_json::from_str` for caller-supplied text: the encoded length is admitted against the
/// execution context before parsing, and `serde_json`'s default 128-level recursion limit
/// bounds the nesting (the `unbounded_depth` feature is not enabled). Sites that can return a
/// `PyErr` call [`admit_text`] first so oversize text is a resource refusal; this check is the
/// fallback for sites that cannot, and its refusal is a `serde_json::Error`.
pub(crate) fn from_str_bounded<'a, T: serde::Deserialize<'a>>(
    text: &'a str,
) -> serde_json::Result<T> {
    refuse_oversize_json(text.len()).map_err(<serde_json::Error as serde::de::Error>::custom)?;
    serde_json::from_str(text)
}

/// [`from_str_bounded`] for caller-supplied bytes.
pub(crate) fn from_slice_bounded<'a, T: serde::Deserialize<'a>>(
    bytes: &'a [u8],
) -> serde_json::Result<T> {
    refuse_oversize_json(bytes.len()).map_err(<serde_json::Error as serde::de::Error>::custom)?;
    serde_json::from_slice(bytes)
}

/// A caller-chosen count limit (`max_rows`, `max_depth`, ...) read from Python.
///
/// A negative or out-of-range integer raises `CausalValueError`; a bare extraction would raise
/// `OverflowError`. Declare the parameter `Option<Limit<usize>>` and read it with
/// `limit.map(Limit::get)`.
pub(crate) struct Limit<T>(T);

impl<T> Limit<T> {
    /// The checked limit.
    pub(crate) fn get(self) -> T {
        self.0
    }
}

impl<'a, 'py, T> FromPyObject<'a, 'py> for Limit<T>
where
    T: TryFrom<i128>,
{
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let value: i128 = obj.extract()?;
        T::try_from(value).map(Self).map_err(|_| {
            crate::with_reason_code(
                crate::value_err(format!(
                    "a limit must be a nonnegative integer within range; got {value}"
                )),
                antecedent::reason::reason_code!("invalid_argument"),
            )
        })
    }
}

/// The operation limit of an exact evaluation: the caller's, else the default of
/// [`ExactEvaluationLimits`].
pub(crate) fn default_operations(limit: Option<Limit<usize>>) -> usize {
    limit.map_or_else(|| ExactEvaluationLimits::default().operations, Limit::get)
}

/// The depth limit of an exact evaluation or search: the caller's, else the default of
/// [`ExactEvaluationLimits`].
pub(crate) fn default_depth(limit: Option<Limit<usize>>) -> usize {
    limit.map_or_else(|| ExactEvaluationLimits::default().depth, Limit::get)
}

/// The step limit of an identification search: the caller's, else the default of
/// [`antecedent::identify::SidLimits`].
pub(crate) fn default_steps(limit: Option<Limit<usize>>) -> usize {
    limit.map_or_else(|| SidLimits::default().steps, Limit::get)
}

/// The support-row limit of a law replay: the caller's, else the bound the execution context
/// admits for the default consumer limits.
pub(crate) fn default_support_rows(limit: Option<Limit<usize>>) -> usize {
    limit.map_or_else(
        || ZTransportConsumeLimits::default().support_rows(&crate::execution_api::context(0)),
        Limit::get,
    )
}

/// Refuse a caller-chosen amount of work the caller's execution cannot pay for.
///
/// `work` logical operations are charged to the execution's fit work limit and the `work` units
/// of `bytes_each` retained bytes to its memory limit (no memory limit means none applies). The
/// refusal is a resource refusal naming the limit and the value.
pub(crate) fn check_work(what: &str, work: u64, bytes_each: u64) -> PyResult<()> {
    let ctx = crate::execution_api::context(0);
    let limit = ctx.fit_work_limit();
    if work > limit {
        return Err(crate::with_reason_code(
            crate::CausalResourceError::new_err(format!(
                "{what} asks for {work} operations; the execution's fit work limit is {limit}"
            )),
            antecedent::reason::reason_code!("execution_resource_limit"),
        ));
    }
    let bytes = work.saturating_mul(bytes_each);
    if let Some(memory) = ctx.memory_limit_bytes().filter(|memory| bytes > *memory) {
        return Err(crate::with_reason_code(
            crate::CausalResourceError::new_err(format!(
                "{what} would retain {bytes} bytes; the execution memory limit is {memory} bytes"
            )),
            antecedent::reason::reason_code!("execution_resource_limit"),
        ));
    }
    Ok(())
}

/// Bound a path enumeration: how many paths (charged to the execution's work and memory), and
/// how long each may be (work, since a longer path only costs more steps).
pub(crate) fn check_paths(max_paths: usize, max_len: usize) -> PyResult<()> {
    check_work("max_paths", max_paths as u64, 8)?;
    check_work("max_len", max_len as u64, 0)
}

/// Bound a graph-MCMC schedule: the steps of every chain are work charged to the execution, and
/// the retained draws of every chain are memory charged to it.
pub(crate) fn check_mcmc_schedule(
    n_chains: u32,
    n_warmup: u32,
    n_draws: u32,
    thin: u32,
) -> PyResult<()> {
    let chains = u64::from(n_chains);
    let steps =
        u64::from(n_warmup).saturating_add(u64::from(n_draws).saturating_mul(u64::from(thin)));
    check_work("n_chains times steps", chains.saturating_mul(steps), 0)?;
    check_work("n_chains times n_draws", chains.saturating_mul(u64::from(n_draws)), 8)
}

/// A failure that can only mean the bytes do not describe what they claim.
pub(crate) fn serialization(e: impl std::fmt::Display) -> PyErr {
    crate::serialization_err(e.to_string())
}

/// The refusal JSON of one coded refusal, as the Python layer reads it.
///
/// Every refusal carries the same eight keys (`code`, `stage`, `detail`,
/// `offending`, `expected`, `supplied`, `remedy`, `message`); the ones a
/// refusal does not know are `null`. A binding with more to say (a plan, a
/// witness) adds named fields with [`RefusalJson::field`].
pub(crate) struct RefusalJson(serde_json::Map<String, serde_json::Value>);

impl RefusalJson {
    /// A refusal with its code, stage, stable detail id and human message.
    pub(crate) fn new(code: &str, stage: &str, detail: &str, message: &str) -> Self {
        use serde_json::Value::{Null, String as Text};
        let mut map = serde_json::Map::new();
        map.insert("code".into(), Text(code.to_owned()));
        map.insert("stage".into(), Text(stage.to_owned()));
        map.insert("detail".into(), Text(detail.to_owned()));
        map.insert("offending".into(), Null);
        map.insert("expected".into(), Null);
        map.insert("supplied".into(), Null);
        map.insert("remedy".into(), Null);
        map.insert("message".into(), Text(message.to_owned()));
        Self(map)
    }

    /// A refusal with no human message beyond its detail id (`message` is `null`).
    pub(crate) fn bare(code: &str, stage: &str, detail: &str) -> Self {
        Self::new(code, stage, detail, "").field("message", serde_json::Value::Null)
    }

    /// A refusal whose message is `"{detail}: {text}"` when it starts with a
    /// dotted identifier, and the whole message under an empty detail otherwise.
    pub(crate) fn from_coded_message(code: &str, stage: &str, message: &str) -> Self {
        let (detail, text) = split_detail(message);
        Self::new(code, stage, detail, text)
    }

    /// The thing the refusal is about (a field, a stage label).
    pub(crate) fn offending(self, offending: Option<&str>) -> Self {
        self.field("offending", offending)
    }

    /// What the caller can do about it.
    pub(crate) fn remedy(self, remedy: Option<&str>) -> Self {
        self.field("remedy", remedy)
    }

    /// Set or add one named field.
    ///
    /// The value is strings, options, or a plan of those. Builders stay on
    /// `String`, so a fallible `Serialize` is not threaded out as `PyResult`.
    pub(crate) fn field(mut self, key: &str, value: impl RefusalField) -> Self {
        self.0.insert(key.to_owned(), value.into_refusal_value());
        self
    }

    /// The JSON value, for a refusal nested in a larger report.
    pub(crate) fn value(self) -> serde_json::Value {
        serde_json::Value::Object(self.0)
    }

    /// The JSON text.
    pub(crate) fn json(self) -> String {
        self.value().to_string()
    }
}

/// Six-field refusal shape used by decision-facing routes.
pub(crate) fn compact_refusal_json(
    code: &str,
    stage: &str,
    detail: &str,
    message: &str,
    remedy: Option<&str>,
) -> String {
    compact_refusal_value(code, stage, detail, message, None, remedy).to_string()
}

/// Six-field refusal value, including an optional offending field.
pub(crate) fn compact_refusal_value(
    code: &str,
    stage: &str,
    detail: &str,
    message: &str,
    offending: Option<&str>,
    remedy: Option<&str>,
) -> serde_json::Value {
    let mut refusal =
        RefusalJson::new(code, stage, detail, message).offending(offending).remedy(remedy);
    refusal.0.remove("expected");
    refusal.0.remove("supplied");
    refusal.value()
}

/// Split `"{detail}: {text}"` where `detail` is a dotted identifier such as
/// `recalc.refused`; any other message has an empty detail.
pub(crate) fn split_detail(message: &str) -> (&str, &str) {
    match message.split_once(": ") {
        Some((head, rest))
            if head.contains('.')
                && head.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') =>
        {
            (head, rest)
        }
        _ => ("", message),
    }
}

/// The refusal JSON of an artifact error's `refusal()` triple
/// `(code, detail, message)`, with the identity field it names as `offending`.
pub(crate) fn artifact_refusal_json(
    stage: &str,
    refusal: (&str, impl AsRef<str>, impl AsRef<str>),
    offending: Option<&str>,
) -> String {
    let (code, detail, message) = refusal;
    RefusalJson::new(code, stage, detail.as_ref(), message.as_ref()).offending(offending).json()
}

/// A refusal field whose JSON is strings, nulls, bools, or a plan of those.
///
/// `serde_json::to_value` returns `Result` because some `Serialize` impls fail
/// (non-finite numbers, maps with non-string keys). These fields do not, so
/// the conversion stays inside the builder and the JSON text is unchanged.
pub(crate) trait RefusalField {
    fn into_refusal_value(self) -> serde_json::Value;
}

impl RefusalField for serde_json::Value {
    fn into_refusal_value(self) -> serde_json::Value {
        self
    }
}

impl RefusalField for &str {
    fn into_refusal_value(self) -> serde_json::Value {
        serde_json::Value::String(self.to_owned())
    }
}

impl RefusalField for &String {
    fn into_refusal_value(self) -> serde_json::Value {
        serde_json::Value::String(self.clone())
    }
}

impl RefusalField for Option<&str> {
    fn into_refusal_value(self) -> serde_json::Value {
        self.map_or(serde_json::Value::Null, |text| serde_json::Value::String(text.to_owned()))
    }
}

impl RefusalField for Option<antecedent::io::recalc_receipt_artifact::PlanWire> {
    fn into_refusal_value(self) -> serde_json::Value {
        match self {
            None => serde_json::Value::Null,
            Some(plan) => plan_wire_value(&plan),
        }
    }
}

fn plan_wire_value(plan: &antecedent::io::recalc_receipt_artifact::PlanWire) -> serde_json::Value {
    let entries = plan
        .entries
        .iter()
        .map(|entry| {
            serde_json::json!({
                "stage": entry.stage,
                "tag": entry.tag,
                "detail": entry.detail,
                "status": entry.status,
                "identity": entry.identity,
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "entries": entries,
        "identity": plan.identity,
        "executable": plan.executable,
    })
}

/// The wire JSON of one structured external refusal.
///
/// Every `ExternalRefusal` a binding returns to Python is spelled here once,
/// through the same `RefusalWire` the external-binding bridge uses, so the
/// missing operation of a capability refusal (`capability`) reaches Python.
/// Key order matches `serde_json::to_string` on that wire.
pub(crate) fn external_refusal_json(value: &antecedent::contract::ExternalRefusal) -> String {
    wire_json(&antecedent::io::external_binding_wire::RefusalWire::from(value.clone()))
}

fn json_string(text: &str) -> String {
    serde_json::Value::String(text.to_owned()).to_string()
}

fn json_opt(text: Option<&String>) -> String {
    match text {
        Some(text) => json_string(text),
        None => "null".to_owned(),
    }
}

fn wire_json(wire: &antecedent::io::external_binding_wire::RefusalWire) -> String {
    format!(
        "{{\"code\":{},\"stage\":{},\"detail\":{},\"offending\":{},\"expected\":{},\"supplied\":{},\"capability\":{},\"remedy\":{}}}",
        json_string(&wire.code),
        json_string(&wire.stage),
        json_string(&wire.detail),
        json_opt(wire.offending.as_ref()),
        json_opt(wire.expected.as_ref()),
        json_opt(wire.supplied.as_ref()),
        json_opt(wire.capability.as_ref()),
        json_opt(wire.remedy.as_ref()),
    )
}

pub(crate) fn invalid_joint_data_identity(
    identity: &antecedent::io::joint_bayesian_transport_artifact::DataIdentityWire,
    rows: usize,
) -> bool {
    let ids: std::collections::HashSet<_> = identity.datum_ids.iter().collect();
    identity.snapshot_digest.trim().is_empty()
        || identity.datum_ids.len() != rows
        || ids.len() != rows
        || identity.datum_ids.iter().any(|id| id.trim().is_empty())
}

#[cfg(test)]
mod tests {
    #[test]
    fn joint_data_identity_preserves_empty_unique_and_blank_rules() {
        use antecedent::io::joint_bayesian_transport_artifact::DataIdentityWire;
        let identity = |digest: &str, ids: &[&str]| DataIdentityWire {
            snapshot_digest: digest.into(),
            datum_ids: ids.iter().map(|id| (*id).into()).collect(),
        };
        assert!(!super::invalid_joint_data_identity(&identity("d", &[]), 0));
        assert!(!super::invalid_joint_data_identity(&identity("d", &["a", "b"]), 2));
        assert!(super::invalid_joint_data_identity(&identity(" ", &["a"]), 1));
        assert!(super::invalid_joint_data_identity(&identity("d", &["a"]), 2));
        assert!(super::invalid_joint_data_identity(&identity("d", &["a", "a"]), 2));
        assert!(super::invalid_joint_data_identity(&identity("d", &[" "]), 1));
    }

    use super::{check_mcmc_schedule, check_paths, check_work, external_refusal_json};
    use antecedent::contract::{ExternalCapability, ExternalRefusal};

    fn refusal(capability: Option<ExternalCapability>) -> ExternalRefusal {
        ExternalRefusal {
            code: antecedent::reason::reason_code!("external_capability_missing"),
            stage: "negotiate",
            detail:
                antecedent::reason::reason_details::provider_capability_negotiation::CAPABILITY_MISSING
                    .to_owned(),
            offending: None,
            expected: None,
            supplied: None,
            capability,
            remedy: None,
        }
    }

    #[test]
    fn the_missing_operation_reaches_the_wire() {
        let json = external_refusal_json(&refusal(Some(ExternalCapability::Cdf)));
        let value: serde_json::Value = serde_json::from_str(&json).expect("json");
        assert_eq!(value["capability"], "cdf");
        assert_eq!(value["code"], "external_capability_missing");
    }

    #[test]
    fn a_refusal_without_one_carries_a_null_capability() {
        let json = external_refusal_json(&refusal(None));
        let value: serde_json::Value = serde_json::from_str(&json).expect("json");
        assert!(value.get("capability").is_some_and(serde_json::Value::is_null));
    }

    #[test]
    fn external_refusal_json_matches_the_wire_serializer() {
        use antecedent::io::external_binding_wire::RefusalWire;
        for capability in [Some(ExternalCapability::Cdf), None] {
            let value = refusal(capability);
            let json = external_refusal_json(&value);
            let via_serde = serde_json::to_string(&RefusalWire::from(value)).expect("wire");
            assert_eq!(json, via_serde);
        }
        let quoted = ExternalRefusal {
            detail: "family.slot \"quoted\" \\ tail".to_owned(),
            offending: Some("line\nbreak".to_owned()),
            ..refusal(None)
        };
        let json = external_refusal_json(&quoted);
        let via_serde = serde_json::to_string(&RefusalWire::from(quoted)).expect("wire");
        assert_eq!(json, via_serde);
    }

    #[test]
    fn compact_refusal_preserves_the_six_field_wire_shape() {
        for remedy in [None, Some("retry \"quoted\"")] {
            let actual =
                super::compact_refusal_json("code", "stage", "detail", "line\nbreak", remedy);
            let expected = serde_json::json!({
                "code": "code", "stage": "stage", "detail": "detail",
                "message": "line\nbreak", "offending": null, "remedy": remedy,
            })
            .to_string();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn compact_refusal_value_preserves_optional_fields_and_escaping() {
        for offending in [None, Some("field\"quoted")] {
            for remedy in [None, Some(""), Some("try\nagain")] {
                let actual = super::compact_refusal_value(
                    "code", "stage", "detail", "message", offending, remedy,
                );
                let expected = serde_json::json!({
                    "code":"code", "stage":"stage", "detail":"detail", "message":"message",
                    "offending":offending, "remedy":remedy,
                });
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn a_plan_field_matches_serde_of_the_wire() {
        use super::RefusalJson;
        use antecedent::io::recalc_receipt_artifact::{PlanEntryWire, PlanWire};
        let plan = PlanWire {
            entries: vec![PlanEntryWire {
                stage: "estimate".to_owned(),
                tag: "recomputed".to_owned(),
                detail: "own:utility".to_owned(),
                status: "recomputed(own:utility)".to_owned(),
                identity: "ab".to_owned(),
            }],
            identity: "cd".to_owned(),
            executable: true,
        };
        let json = RefusalJson::new("c", "s", "d", "m").field("plan", Some(plan.clone())).json();
        let value: serde_json::Value = serde_json::from_str(&json).expect("json");
        let via_serde = serde_json::to_value(plan).expect("plan");
        assert_eq!(value["plan"], via_serde);
        assert_eq!(value["message"], "m");
        assert!(value["offending"].is_null());
    }

    #[test]
    fn caller_sized_counts_are_refused_past_their_limit() {
        pyo3::Python::initialize();
        // Work counts that once exceeded the fixed caps now run at the default work limit.
        assert!(check_work("replicates", 20_000_000, 8).is_ok());
        assert!(check_mcmc_schedule(4, 500, 1000, 1).is_ok());
        assert!(check_mcmc_schedule(100_000, 500, 1000, 1).is_ok());
        assert!(check_mcmc_schedule(4, 500, u32::MAX, u32::MAX).is_err());
        assert!(check_paths(64, 16).is_ok());
        assert!(check_paths(usize::MAX, 16).is_err());
    }
}
