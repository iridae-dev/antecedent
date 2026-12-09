//! Arrow feature boundary and the backends that are outside the contract.
//!
//! Arrow crate types stay in `arrow_adapter.rs`. The C Data
//! Interface lives in `arrow_ffi.rs` and is compiled only with the optional
//! `arrow` feature, which is also this crate's default. This module names no
//! Arrow type, so it builds with `--no-default-features`.
//!
//! Polars is not a dependency and is not a backend of the internal contract.
//! That crate was refused and the empty `polars` feature was retired. See
//! `engineering/polars_decision/decision.toml`. File-backed Parquet and Arrow IPC
//! tables are read by `file_source` into the same library-owned columns.
//! Nothing here selects a default backend.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![deny(missing_docs)]
#![deny(unsafe_code)]

/// Preparation path this repository executes.
///
/// The record is `engineering/polars_decision/decision.toml`. Direct Arrow is that
/// path. A lazy backend is not part of it.
pub const ACCEPTED_PREPARATION_PATH: &str = "direct_arrow";

/// Whether this crate has adopted a lazy execution backend.
///
/// `lazy_identity` records a view of owned storage. It does not lower a plan.
/// Polars is not linked. Nothing else in this crate executes a lazy plan, so
/// the preparation path does not offer one.
pub const LAZY_BACKEND_ADOPTED: bool = false;

/// Backend a preparation plan may name.
///
/// [`Self::DirectArrow`] is the accepted path. [`Self::Lazy`] is admitted only
/// when [`LAZY_BACKEND_ADOPTED`] is true.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PreparationBackend {
    /// Copy or borrow Arrow into library-owned columns.
    DirectArrow,
    /// Lower the plan onto a lazy backend this crate has adopted.
    Lazy,
}

impl PreparationBackend {
    /// The backend the accepted preparation path uses.
    #[must_use]
    pub const fn accepted() -> Self {
        Self::DirectArrow
    }

    /// Stable name. Direct Arrow spells `direct_arrow`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectArrow => ACCEPTED_PREPARATION_PATH,
            Self::Lazy => "lazy",
        }
    }

    /// Admit `self` as the preparation backend.
    ///
    /// # Errors
    ///
    /// [`PreparationBackend::Lazy`] while [`LAZY_BACKEND_ADOPTED`] is false.
    /// Direct Arrow is admitted.
    pub const fn admit(self) -> Result<Self, LazyBackendRefusal> {
        match self {
            Self::DirectArrow => Ok(self),
            Self::Lazy => {
                if LAZY_BACKEND_ADOPTED {
                    Ok(self)
                } else {
                    Err(LazyBackendRefusal)
                }
            }
        }
    }
}

/// A lazy backend was requested and this crate has not adopted one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LazyBackendRefusal;

impl core::fmt::Display for LazyBackendRefusal {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(
            "preparation refused: lazy backend is not adopted; the accepted path is direct_arrow",
        )
    }
}

impl std::error::Error for LazyBackendRefusal {}

#[cfg(test)]
mod tests {
    use toml_edit::{DocumentMut, Item};

    const WORKSPACE_CARGO: &str = include_str!("../../../Cargo.toml");
    const DATA_CARGO: &str = include_str!("../Cargo.toml");
    const POLARS_DECISION: &str =
        include_str!("../../../engineering/polars_decision/decision.toml");

    fn parse(text: &str) -> DocumentMut {
        text.parse().expect("a well-formed TOML document")
    }

    /// The string at `path` of `document`, when it is one.
    fn string_at<'a>(document: &'a DocumentMut, path: &[&str]) -> Option<&'a str> {
        let mut item = document.as_item();
        for key in path {
            item = item.get(key)?;
        }
        item.as_str()
    }

    #[test]
    fn manifests_pin_arrow_60_and_pyo3_0_29_keep_arrow_default_and_declare_no_polars_crate() {
        let workspace = parse(WORKSPACE_CARGO);
        let data = parse(DATA_CARGO);
        for (name, version) in [
            ("arrow-array", "60"),
            ("arrow-schema", "60"),
            ("arrow-buffer", "60"),
            ("pyo3", "0.29"),
        ] {
            assert_eq!(
                string_at(&workspace, &["workspace", "dependencies", name, "version"]),
                Some(version),
                "workspace Cargo.toml must pin {name} to {version}"
            );
        }
        assert!(
            !declares_polars_crate(workspace.as_item()),
            "workspace Cargo.toml must not declare a polars crate"
        );
        let default_features: Vec<&str> = data["features"]["default"]
            .as_array()
            .expect("antecedent-data declares default features")
            .iter()
            .filter_map(toml_edit::Value::as_str)
            .collect();
        assert_eq!(default_features, ["arrow"], "the arrow feature is the antecedent-data default");
        let arrow_array = &data["dependencies"]["arrow-array"];
        assert_eq!(
            arrow_array.get("workspace").and_then(Item::as_bool),
            Some(true),
            "arrow-array stays a workspace dependency"
        );
        assert_eq!(
            arrow_array.get("optional").and_then(Item::as_bool),
            Some(true),
            "arrow-array stays an optional dependency"
        );
        assert!(
            !declares_polars_crate(data.as_item()),
            "antecedent-data must not declare a polars crate"
        );
    }

    #[test]
    fn decision_record_keeps_direct_arrow_and_an_unlinked_polars_crate() {
        let decision = parse(POLARS_DECISION);
        for (path, expected) in [
            (&["item"][..], "polars_refused"),
            (&["preparation_path"], "direct_arrow"),
            (&["polars_feature"], "retired"),
            (&["candidate", "version"], "0.55.2"),
            (&["msrv", "crate_cargo_toml_rust_version"], "absent"),
            (&["msrv", "workspace_cargo_toml_rust_version"], "absent"),
            (&["msrv", "not_linked_because"], "unavailable_rust_version"),
            (&["measurements", "latency"], "not_measured"),
            (&["measurements", "rss"], "not_measured"),
            (&["measurements", "spill"], "not_measured"),
            (&["measurements", "build"], "not_measured"),
            (&["measurements", "msrv"], "not_measured"),
            (&["measurements", "wheel"], "not_measured"),
        ] {
            assert_eq!(
                string_at(&decision, path),
                Some(expected),
                "{} of the Polars decision",
                path.join(".")
            );
        }
        assert_eq!(
            decision["dependency_added"].as_bool(),
            Some(false),
            "the Polars decision adds no dependency"
        );
        let workspace = parse(WORKSPACE_CARGO);
        let data = parse(DATA_CARGO);
        assert!(!declares_polars_crate(data.as_item()));
        assert!(!declares_polars_crate(workspace.as_item()));
        assert!(data["features"].get("polars").is_none(), "the empty polars feature is retired");
    }

    #[test]
    fn accepted_path_is_direct_arrow_and_lazy_is_not_adopted() {
        const { assert!(!super::LAZY_BACKEND_ADOPTED) };
        assert_eq!(
            super::PreparationBackend::accepted().admit(),
            Ok(super::PreparationBackend::DirectArrow)
        );
        assert_eq!(super::PreparationBackend::accepted().as_str(), "direct_arrow");
        assert_eq!(
            super::PreparationBackend::Lazy.admit(),
            Err(super::LazyBackendRefusal),
            "a lazy backend is refused with the typed refusal"
        );
    }

    /// Whether a table other than `[features]` names a `polars` key, at any depth.
    fn declares_polars_crate(manifest: &Item) -> bool {
        fn walk(item: &Item, in_features: bool) -> bool {
            let Some(table) = item.as_table_like() else { return false };
            table.iter().any(|(key, child)| {
                (key == "polars" && !in_features) || walk(child, key == "features")
            })
        }
        walk(manifest, false)
    }
}
