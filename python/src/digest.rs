//! Shared parsing for Python-facing semantic digest declarations.

use antecedent::contract::evidence_ledger::parse_digest_hex;
use antecedent::identity::ContractIdentities;
use antecedent::scientific::SemanticDigest;
use pyo3::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value as Json};

use crate::measurement_model_api::opt_text;

pub(crate) fn digest(value: &str, what: &str) -> PyResult<SemanticDigest> {
    parse_digest_hex(value)
        .ok_or_else(|| crate::value_err(format!("{what} must be 64 hexadecimal characters")))
}

pub(crate) fn opt_digest(map: &Map<String, Json>, key: &str) -> PyResult<Option<SemanticDigest>> {
    opt_text(map, key)?.map(|t| digest(&t, key)).transpose()
}

/// Decode both sides of claim revalidation with identical optional layers.
pub(crate) fn identities_of(value: &Json) -> PyResult<ContractIdentities> {
    let layers = IdentityMap::deserialize(value).map_err(|_| {
        crate::value_err("contract identities must map names to hex strings or null")
    })?;
    identities_from_map(&layers)
}

pub(crate) type IdentityMap = std::collections::HashMap<String, Option<String>>;

/// The seven identity layers of a contract from their hex spellings (`None` for the two
/// layers a cheap inspection leaves absent).
pub(crate) fn identities_from_map(map: &IdentityMap) -> PyResult<ContractIdentities> {
    const LAYERS: [&str; 7] = [
        "target",
        "identification",
        "identification_product",
        "program",
        "inference_binding",
        "observation",
        "data_snapshot",
    ];
    if let Some(unknown) = map.keys().find(|k| !LAYERS.contains(&k.as_str())) {
        return Err(crate::value_err(format!("unknown identity layer `{unknown}`")));
    }
    let layer = |name: &str, required: bool| -> PyResult<Option<SemanticDigest>> {
        match map.get(name).and_then(Option::as_deref) {
            Some(hex) => antecedent::identity::parse_digest(hex).map(Some).ok_or_else(|| {
                crate::value_err(format!("identity `{name}` must be 64 hexadecimal characters"))
            }),
            None if required => Err(crate::value_err(format!("identity `{name}` is required"))),
            None => Ok(None),
        }
    };
    let required = |name: &str| -> PyResult<SemanticDigest> {
        layer(name, true).map(|digest| digest.expect("required layer present"))
    };
    Ok(ContractIdentities::new(
        required("target")?,
        required("identification")?,
        layer("identification_product", false)?,
        layer("program", false)?,
        required("inference_binding")?,
        required("observation")?,
        required("data_snapshot")?,
    ))
}

#[cfg(test)]
mod tests {
    use pyo3::prelude::*;

    use super::digest;

    #[test]
    fn digest_parser_accepts_hex_case_and_reports_invalid_input() {
        Python::initialize();
        Python::attach(|py| {
            let lower = "abcdef0123456789".repeat(4);
            let upper = lower.to_ascii_uppercase();
            let mixed = "aBcDeF0123456789".repeat(4);
            let expected = digest(&lower, "identity").unwrap();
            assert_eq!(digest(&upper, "identity").unwrap(), expected);
            assert_eq!(digest(&mixed, "identity").unwrap(), expected);
            for invalid in ["a".repeat(63), "a".repeat(65), format!("{}g", "a".repeat(63))] {
                let error = digest(&invalid, "identity").unwrap_err();
                assert!(error.is_instance_of::<crate::CausalValidateError>(py));
                assert_eq!(
                    error.value(py).to_string(),
                    "identity must be 64 hexadecimal characters"
                );
            }
        });
    }
}
