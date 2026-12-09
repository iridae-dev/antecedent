//! Identification verdicts and claim sentences, authored once in Rust.
//!
//! The verdict of a status, the restriction it holds under, its display tone, the
//! identification sentence and the result claim line are all produced here. The Python
//! package gathers the facts (a query's names, an answer's kind and value) and reads the
//! text back; it holds no verdict table and writes no claim sentence.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::schema::IdentificationStatus as S;
use pyo3::prelude::*;

/// A status string as the facade spells it: a native identification status, the facade's
/// design-based status, or the host's noncausal association status.
enum Known {
    Identification(S),
    DesignBased,
    NotClaimed,
}

fn known(status: &str) -> Option<Known> {
    match status {
        "DesignBased" => Some(Known::DesignBased),
        "NotClaimed" => Some(Known::NotClaimed),
        other => S::ALL
            .into_iter()
            .find(|candidate| format!("{candidate:?}") == other)
            .map(Known::Identification),
    }
}

/// Four-value verdict.
fn verdict(status: &Known) -> &'static str {
    match status {
        Known::DesignBased => "identified",
        Known::NotClaimed => "not claimed",
        Known::Identification(status) => match status {
            S::NonparametricallyIdentified
            | S::IdentifiedUnderParametricRestrictions
            | S::IdentifiedUnderPriorRestrictions => "identified",
            S::PartiallyIdentified => "partially identified",
            S::GraphDependent => "graph-dependent",
            S::NotIdentified => "not identified",
        },
    }
}

/// Restriction an identified verdict holds under. Priors never upgrade identification and a
/// parametric restriction is part of the claim, so an identified label never drops it.
fn qualifier(status: &Known) -> Option<&'static str> {
    match status {
        Known::Identification(S::IdentifiedUnderParametricRestrictions) => {
            Some("under parametric restrictions")
        }
        Known::Identification(S::IdentifiedUnderPriorRestrictions) => {
            Some("under prior restrictions")
        }
        _ => None,
    }
}

fn tone(verdict: &str) -> &'static str {
    match verdict {
        "identified" => "identified",
        "partially identified" | "graph-dependent" => "caution",
        "not claimed" => "noncausal",
        _ => "not_identified",
    }
}

/// An unrecognized status closes as not identified, so no text ever reads as an identified
/// claim the status does not carry.
fn known_or_not_identified(status: &str) -> Known {
    known(status).unwrap_or(Known::Identification(S::NotIdentified))
}

fn description(status: &Known) -> String {
    match qualifier(status) {
        Some(qualifier) => format!("{} {qualifier}", verdict(status)),
        None => verdict(status).to_owned(),
    }
}

/// `(verdict, qualifier, tone, description)` of a status string; `None` when it is not a
/// recognized identification status.
#[pyfunction]
fn identification_label(
    status: &str,
) -> Option<(&'static str, Option<&'static str>, &'static str, String)> {
    let status = known(status)?;
    let verdict = verdict(&status);
    Some((verdict, qualifier(&status), tone(verdict), description(&status)))
}

/// Every status string a label exists for, in declaration order.
#[pyfunction]
fn identification_label_statuses() -> Vec<String> {
    S::ALL
        .into_iter()
        .map(|status| format!("{status:?}"))
        .chain(["DesignBased".to_owned(), "NotClaimed".to_owned()])
        .collect()
}

/// The facade spelling of a wire status given in its `snake_case` spelling.
#[pyfunction]
fn identification_status_from_wire(name: &str) -> Option<String> {
    match name {
        "design_based" => Some("DesignBased".to_owned()),
        "not_claimed" => Some("NotClaimed".to_owned()),
        other => S::from_name(other).map(|status| format!("{status:?}")),
    }
}

/// Phrase naming a query from the names its Python object carries.
#[pyfunction]
#[pyo3(signature = (name, treatment=None, outcome=None, mediators=Vec::new(), given=Vec::new()))]
fn query_phrase(
    name: &str,
    treatment: Option<&str>,
    outcome: Option<&str>,
    mediators: Vec<String>,
    given: Vec<String>,
) -> String {
    let (Some(treatment), Some(outcome)) = (treatment, outcome) else {
        return name.to_owned();
    };
    if !mediators.is_empty() {
        format!("{name} of {outcome} from {treatment} via {}", mediators.join(", "))
    } else if !given.is_empty() {
        format!("{name} of {outcome} from {treatment} given {}", given.join(", "))
    } else {
        format!("{name} of {outcome} from {treatment}")
    }
}

/// Phrase naming a question transported into a target population.
#[pyfunction]
fn transport_phrase(question: &str, target: &str) -> String {
    format!("{question} into {target}")
}

fn statement(
    query: &str,
    status: &Known,
    method: Option<&str>,
    adjustment_set: &[String],
) -> String {
    let verdict = verdict(status);
    if verdict == "not identified" {
        return format!("{query} is not identified.");
    }
    if verdict == "not claimed" {
        return format!("{query} is a noncausal association; identification is not claimed.");
    }
    let mut phrase = if verdict == "graph-dependent" {
        format!("{query} is graph-dependent, not a single identified effect")
    } else {
        format!("{query} is {}", description(status))
    };
    if let Some(method) = method.map(str::trim) {
        let lowered = method.to_lowercase();
        if !method.is_empty() && lowered != "none" && lowered != "unavailable" {
            phrase = format!("{phrase} by {method}");
        }
    }
    if !adjustment_set.is_empty() {
        phrase = format!("{phrase}, adjusting for {}", adjustment_set.join(", "));
    }
    format!("{phrase}.")
}

/// One-sentence identification state.
#[pyfunction]
#[pyo3(signature = (query, status, method=None, adjustment_set=Vec::new()))]
fn identification_statement(
    query: &str,
    status: &str,
    method: Option<&str>,
    adjustment_set: Vec<String>,
) -> String {
    statement(query, &known_or_not_identified(status), method, &adjustment_set)
}

/// `%g` formatting: six significant digits, trailing zeros dropped, exponent form outside
/// `1e-4 <= |x| < 1e6`.
fn format_g(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.to_owned();
    }
    let scientific = format!("{value:.5e}");
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let strip = |text: &str| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text.to_owned()
        }
    };
    if !(-4..6).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{}e{sign}{:02}", strip(mantissa), exponent.abs());
    }
    let decimals = usize::try_from(5 - exponent).unwrap_or(0);
    strip(&format!("{value:.decimals$}"))
}

/// Identification sentence plus the executed answer and calibration line.
#[pyfunction]
#[pyo3(signature = (
    query, status, method=None, adjustment_set=Vec::new(), answer_kind=None, value=None,
    bounds=None, detail=None, calibration=None
))]
fn result_claim(
    query: &str,
    status: &str,
    method: Option<&str>,
    adjustment_set: Vec<String>,
    answer_kind: Option<&str>,
    value: Option<f64>,
    bounds: Option<(f64, f64)>,
    detail: Option<&str>,
    calibration: Option<&str>,
) -> String {
    let sentence = statement(query, &known_or_not_identified(status), method, &adjustment_set);
    let mut bits = vec![sentence.trim_end_matches('.').to_owned()];
    let detail = detail.filter(|detail| !detail.is_empty());
    match (answer_kind, value, bounds) {
        (Some("point"), Some(value), _) => bits.push(format!("answer is {}", format_g(value))),
        (Some("bounds"), _, Some((lo, hi))) => {
            bits.push(format!("answer is the identified set [{}, {}]", format_g(lo), format_g(hi)));
        }
        (Some("associational"), _, _) => {
            bits.push(
                "answer is a noncausal association, not an effect of any intervention".into(),
            );
        }
        (Some("response"), _, _) => bits.push("answer is a function-valued response".into()),
        (Some("structured"), _, _) => bits.push("answer is structured".into()),
        (Some("partial"), _, _) => bits.push(match detail {
            Some(detail) => format!("answer is withheld ({detail})"),
            None => "answer is withheld".to_owned(),
        }),
        (Some("unavailable"), _, _) => bits.push(match detail {
            Some(detail) => format!("no claim ({detail})"),
            None => "no claim".to_owned(),
        }),
        _ => {}
    }
    if let Some(calibration) = calibration.filter(|calibration| !calibration.is_empty()) {
        bits.push(format!("calibration {calibration}"));
    }
    format!("{}.", bits.join("; "))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(identification_label, module)?)?;
    module.add_function(wrap_pyfunction!(identification_label_statuses, module)?)?;
    module.add_function(wrap_pyfunction!(identification_status_from_wire, module)?)?;
    module.add_function(wrap_pyfunction!(query_phrase, module)?)?;
    module.add_function(wrap_pyfunction!(transport_phrase, module)?)?;
    module.add_function(wrap_pyfunction!(identification_statement, module)?)?;
    module.add_function(wrap_pyfunction!(result_claim, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_format_matches_the_printf_rule() {
        assert_eq!(format_g(1.0), "1");
        assert_eq!(format_g(0.5), "0.5");
        assert_eq!(format_g(123_456.0), "123456");
        assert_eq!(format_g(1_234_567.0), "1.23457e+06");
        assert_eq!(format_g(0.0001), "0.0001");
        assert_eq!(format_g(0.000_012_5), "1.25e-05");
        assert_eq!(format_g(-2.5), "-2.5");
        assert_eq!(format_g(0.123_456_789), "0.123457");
    }

    #[test]
    fn every_native_status_has_a_label() {
        for status in S::ALL {
            assert!(identification_label(&format!("{status:?}")).is_some());
        }
        assert!(identification_label("Unrecognized").is_none());
    }

    #[test]
    fn statements_keep_the_restriction_and_the_method() {
        let text = identification_statement(
            "AverageEffect of y from t",
            "IdentifiedUnderParametricRestrictions",
            Some("gcm"),
            vec!["z".into()],
        );
        assert_eq!(
            text,
            "AverageEffect of y from t is identified under parametric restrictions by gcm, \
             adjusting for z."
        );
        assert_eq!(
            identification_statement("Q", "NotClaimed", None, Vec::new()),
            "Q is a noncausal association; identification is not claimed."
        );
    }
}
