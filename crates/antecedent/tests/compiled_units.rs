//! The compiled-route to support-unit binding is current and agrees with the support data.
//!
//! Each compiled route outside the support matrix runs under the unit of its
//! lowering-registry row; `assurance/support/generated/capability_units.toml`
//! lists the derived bindings (`[routes]`) and `src/support/units_generated.rs` holds a constant
//! per bound unit. This reads both as text, and the derived unit list and the embedded unit
//! status, so that a unit renamed in one place and not in the others is named here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../..")
}

fn read(relative: &str) -> String {
    fs::read_to_string(root().join(relative)).unwrap_or_else(|e| panic!("{relative}: {e}"))
}

/// The `route = "unit"` lines of the `[routes]` table of the derived capability units.
fn bindings() -> Vec<(String, String)> {
    let text = read("assurance/support/generated/capability_units.toml");
    let mut inside = false;
    let mut bound = Vec::new();
    for line in text.lines() {
        if line.starts_with('[') {
            inside = line.trim() == "[routes]";
            continue;
        }
        if !inside {
            continue;
        }
        if let Some((route, unit)) = line.split_once(" = ") {
            bound.push((route.trim().to_owned(), unit.trim().trim_matches('"').to_owned()));
        }
    }
    bound
}

fn bound_units() -> BTreeSet<String> {
    bindings().into_iter().map(|(_, unit)| unit).collect()
}

#[test]
fn the_generated_table_names_every_bound_route_and_unit() {
    let bound = bindings();
    let generated = read("crates/antecedent/src/support/units_generated.rs");
    let units = bound_units();
    assert!(!bound.is_empty(), "no bound routes");
    for unit in &units {
        assert!(generated.contains(&format!("UnitId::new(\"{unit}\")")), "{unit} is not generated");
    }
    assert_eq!(
        generated.matches("UnitId::new(\"").count(),
        units.len(),
        "the generated file holds a unit no route binds"
    );
}

/// The `units = [...]` list of the derived capability units: every unit the compiler lowers.
fn derived_units() -> BTreeSet<String> {
    let text = read("assurance/support/generated/capability_units.toml");
    let mut inside = false;
    let mut units = BTreeSet::new();
    for line in text.lines() {
        if line.starts_with("units = [") {
            inside = true;
            continue;
        }
        if inside && line.trim() == "]" {
            break;
        }
        if inside {
            units.insert(line.trim().trim_end_matches(',').trim_matches('"').to_owned());
        }
    }
    units
}

#[test]
fn every_bound_unit_is_derived_and_has_an_embedded_status() {
    let derived = derived_units();
    assert!(!derived.is_empty(), "no derived units");
    let status: serde_json::Value =
        serde_json::from_str(antecedent_io_core::graphless_support::UNIT_STATUS)
            .expect("the embedded unit status decodes");
    let listed: BTreeSet<&str> = status["capabilities"]
        .as_array()
        .expect("capabilities list")
        .iter()
        .filter_map(|unit| unit["id"].as_str())
        .collect();
    for unit in bound_units() {
        assert!(derived.contains(&unit), "{unit} is not a derived capability unit");
        assert!(listed.contains(unit.as_str()), "{unit} has no embedded status");
    }
}

#[test]
fn a_bound_module_holds_no_hand_written_unit_id() {
    let modules = [
        "crates/antecedent/src/analysis/observational_policy.rs",
        "crates/antecedent/src/analysis/composition.rs",
        "crates/antecedent/src/analysis/composition_decision_terminal.rs",
        "crates/antecedent/src/analysis/composition_sequential_bundle.rs",
        "crates/antecedent/src/analysis/joint_panel/compiled.rs",
        "crates/antecedent/src/analysis/events/mod.rs",
        "crates/antecedent/src/analysis/observation_query.rs",
        "crates/antecedent/src/analysis/sequential_policy_reliability.rs",
        "crates/antecedent/src/analysis/graph_imputation.rs",
        "crates/antecedent/src/analysis/categorical_posterior_candidate.rs",
        "crates/antecedent/src/analysis/cyclic.rs",
    ];
    let units = bound_units();
    for module in modules {
        // A test's `evidence_unit!` declaration names the unit it checks; the derivation of the
        // verification tests reads that literal, so it is not a hand-written binding.
        let mut declaration = false;
        let text: String = read(module)
            .lines()
            .filter(|line| {
                let part_of_declaration =
                    declaration || line.trim_start().starts_with("crate::evidence_unit!(");
                declaration = part_of_declaration && !line.contains(");");
                !part_of_declaration
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!declaration, "{module} ends inside an evidence_unit! declaration");
        for unit in &units {
            assert!(
                !text.contains(&format!("\"{unit}\"")),
                "{module} spells the unit {unit}; use the generated constant"
            );
        }
    }
}
