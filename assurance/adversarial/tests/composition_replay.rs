//! Expand the independent Lean declaration graph and compare the production table.
//! The table generator also exposes every carried declaration before compression.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../../crates/antecedent-stats/examples/composition_acceptance.rs"]
mod generator;

use std::collections::{BTreeMap, BTreeSet};

use antecedent_stats::result_law::{DeclaredLaw, OperationOrigin};
use serde_json::{Value, json};

type Key<'a> = (&'a str, bool, &'a str, &'a str, &'a str);

fn key(law: &DeclaredLaw) -> Key<'_> {
    let d = law.declaration();
    (
        law.law().form().name(),
        matches!(law.origin(), OperationOrigin::ModelBacked),
        d.reading().kind().name(),
        d.subject().name(),
        d.basis().name(),
    )
}

fn fixture(v: &Value) -> Key<'_> {
    (
        v["form"].as_str().unwrap(),
        v["model_backed"].as_bool().unwrap(),
        v["reading"].as_str().unwrap(),
        v["subject"].as_str().unwrap(),
        v["basis"].as_str().unwrap(),
    )
}

fn rows(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}

fn index(v: &Value) -> usize {
    usize::try_from(v.as_u64().unwrap()).unwrap()
}

fn admission(group: &Value, fixtures: &[Value], source: usize) -> Value {
    let edge = &group["steps"][source];
    if let Some(reasons) = edge.get("reasons") {
        assert!(!rows(reasons).is_empty());
        return json!({"status":"refused", "reasons":reasons});
    }
    let mut result = json!({"status":"admitted", "standing": group["standing"],
        "output": group["output"], "carries_law": !edge.is_null(),
        "reading": fixtures[source]["reading"]});
    if !edge.is_null() {
        let target = &fixtures[index(&edge["next"])];
        for field in ["form", "model_backed", "reading"] {
            result[field] = target[field].clone();
        }
    }
    result
}

// The extra methods and request-time checks are reviewed specification data.
// They do not execute in the first-method matrix. Keep this table independent
// of the Rust generator so rewriting its output cannot bless a changed method.
fn compare_methods(specs: &[Value]) {
    let contract = include_str!("../../proofs/composition_methods.tsv");
    let mut lines = contract.lines().skip(1);
    for spec in specs {
        let fields: Vec<_> = lines.next().unwrap().split('\t').collect();
        let [id, premises, reading, alignment, coordinates, methods] = fields.as_slice() else {
            panic!("bad composition method contract");
        };
        assert_eq!(spec["id"], *id);
        let effect = &spec["effect"];
        assert_eq!(effect["reading"], *reading);
        assert_eq!(effect["alignment"], *alignment);
        let meaning = if *id == "nowcast" { json!(["outcome", "predictive"]) } else { Value::Null };
        assert_eq!(effect["meaning"], meaning);
        let describe = |items: &[Value], keys: &[&str]| {
            if items.is_empty() {
                return "-".to_owned();
            }
            items
                .iter()
                .map(|item| {
                    keys.iter()
                        .map(|key| item[*key].as_str().unwrap())
                        .collect::<Vec<_>>()
                        .join(":")
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let request: Vec<_> = rows(&spec["premises"])
            .iter()
            .filter(|p| p["checked_at_admission"] == false)
            .cloned()
            .collect();
        assert_eq!(describe(&request, &["id", "supply"]), *premises, "{id}");
        assert_eq!(
            describe(rows(&effect["law_outputs"]), &["method", "form", "operations"]),
            *methods,
            "{id}"
        );
        let expected: Vec<_> = coordinates.split_whitespace().filter(|c| *c != "-").collect();
        assert_eq!(effect["coordinates"], json!(expected), "{id}");
    }
    assert!(lines.next().is_none());
}

fn compare(oracle: &Value, table: &Value) -> usize {
    let groups = rows(&oracle["groups"]);
    let fixtures = rows(&oracle["fixtures"]);
    assert_eq!(groups.len(), 14);
    assert_eq!(fixtures.len(), 126);
    assert_eq!(oracle["fixtures"], table["fixtures"]);
    let specs = rows(&table["specifications"]);
    assert_eq!(specs.len(), groups.len());
    compare_methods(specs);
    let admissions = rows(&table["admissions"]);
    let find = |expected: Value| {
        admissions
            .iter()
            .position(|a| *a == expected)
            .unwrap_or_else(|| panic!("missing admission {expected}"))
    };
    let stopped = find(json!({"status":"no_law_input"}));
    // The sentinel fixture after refusal or a terminal report consumes no more laws.
    let stop = fixtures.len();
    let mut edges = Vec::new();
    for (spec, group) in specs.iter().zip(groups) {
        assert_eq!(spec["id"], group["id"]);
        for field in ["obligations", "standing", "output"] {
            assert_eq!(spec["effect"][field], group[field], "{} {field}", group["id"]);
        }
        let checks: Vec<_> = rows(&spec["premises"])
            .iter()
            .filter(|p| p["checked_at_admission"] == true)
            .map(|p| json!({"premise":p["id"],"supply":p["supply"]}))
            .collect();
        assert_eq!(rows(&group["checks"]), checks, "{}", group["id"]);
        assert_eq!(rows(&group["steps"]).len(), stop);
        let mut row = Vec::new();
        for source in 0..stop {
            let next = group["steps"][source].get("next").map_or(stop, index);
            row.push((find(admission(group, fixtures, source)), next));
        }
        row.push((stopped, stop));
        edges.push(row);
    }
    // Compare the entire relation, including the fixture set for each prefix.
    // Do not infer the domain of triples from the Rust generator's successes.
    let mut carried = 0;
    let mut pairs = rows(&table["pairs"]).iter();
    let mut triples = rows(&table["triples"]).iter();
    for (i, first) in edges.iter().enumerate() {
        for (j, second) in edges.iter().enumerate() {
            let mut prefixes = Vec::new();
            let mut expected = BTreeMap::new();
            for (source, &(a, next)) in first[..stop].iter().enumerate() {
                let (b, end) = second[next];
                carried += usize::from(next != stop) + usize::from(end != stop);
                expected.insert(source, vec![a, b]);
                if end != stop {
                    prefixes.push((source, a, b, end));
                }
            }
            compare_row(pairs.next().unwrap(), &[i, j], groups, &expected);
            if !prefixes.is_empty() {
                for (k, third) in edges.iter().enumerate() {
                    carried += prefixes.iter().filter(|p| third[p.3].1 != stop).count();
                    let expected = prefixes
                        .iter()
                        .map(|&(source, a, b, end)| (source, vec![a, b, third[end].0]))
                        .collect();
                    compare_row(triples.next().unwrap(), &[i, j, k], groups, &expected);
                }
            }
        }
    }
    assert!(pairs.next().is_none() && triples.next().is_none());
    carried
}

fn compare_row(
    row: &Value,
    sequence: &[usize],
    groups: &[Value],
    expected: &BTreeMap<usize, Vec<usize>>,
) {
    let ids: Vec<_> = sequence.iter().map(|&i| groups[i]["id"].clone()).collect();
    assert_eq!(rows(&row["operations"]), ids);
    let mut seen = BTreeMap::new();
    for outcome in rows(&row["outcomes"]) {
        let steps: Vec<_> = rows(&outcome["steps"]).iter().map(index).collect();
        assert!(!rows(&outcome["fixtures"]).is_empty());
        for case in rows(&outcome["fixtures"]) {
            assert!(seen.insert(index(case), steps.clone()).is_none());
        }
    }
    assert_eq!(&seen, expected, "{ids:?}");
}

#[test]
fn generated_composition_sequences_replay_on_production_admission() {
    let oracle: Value =
        serde_json::from_str(include_str!("../../proofs/traces/composition_traces.json")).unwrap();
    let fixtures = rows(&oracle["fixtures"]);
    let positions: BTreeMap<_, _> =
        fixtures.iter().enumerate().map(|(i, f)| (fixture(f), i)).collect();
    assert_eq!(positions.len(), fixtures.len());
    let groups: BTreeMap<_, _> =
        rows(&oracle["groups"]).iter().map(|g| (g["id"].as_str().unwrap(), g)).collect();
    assert_eq!(groups.len(), 14);
    let inspected = std::cell::Cell::new(0);
    let replayed = generator::generate_with(|id, input, output| {
        inspected.set(inspected.get() + 1);
        let group = &groups[id];
        let edge = &group["steps"][positions[&key(input)]];
        let d = output.declaration();
        assert_eq!(key(output), fixture(&fixtures[index(&edge["next"])]), "{id}");
        let observed = d.coordinates().columns().iter().all(|c| c.regime().is_observed());
        assert_eq!(edge["observed"], observed, "{id}");
        let inherited = input.declaration().obligations().iter().map(|o| o.kind());
        let added = rows(&group["obligations"]).iter().map(|o| o.as_str().unwrap());
        let expected: BTreeSet<_> = inherited.chain(added).collect();
        assert_eq!(
            d.obligations().iter().map(|o| o.kind()).collect::<BTreeSet<_>>(),
            expected,
            "{id}"
        );
    });
    let committed = include_str!("../../../contract/composition_acceptance.json");
    assert!(committed == replayed, "stale composition acceptance table");
    assert_eq!(inspected.get(), compare(&oracle, &serde_json::from_str(&replayed).unwrap()));
}

#[test]
fn composition_oracle_rejects_mutations() {
    let oracle: Value =
        serde_json::from_str(include_str!("../../proofs/traces/composition_traces.json")).unwrap();
    let mut table: Value = serde_json::from_str(&generator::generate()).unwrap();
    // Check an intact control first. Each fault is applied after generation, bypassing
    // the byte freshness check so only the independent comparison can detect it.
    compare(&oracle, &table);
    let faults = [
        ("/specifications/1/premises", None),
        ("/specifications/0/premises", None),
        ("/specifications/0/effect/law_outputs/1/form", Some(json!("input"))),
        ("/specifications/0/effect/standing", Some(json!("preserves"))),
        ("/specifications/0/effect/obligations", None),
        ("/triples", None),
    ];
    for (path, replacement) in faults {
        let field = table.pointer_mut(path).unwrap();
        let original = field.clone();
        if let Some(value) = replacement {
            *field = value;
        } else {
            field.as_array_mut().unwrap().remove(0);
        }
        assert_ne!(*field, original);
        assert!(
            std::panic::catch_unwind(|| compare(&oracle, &table)).is_err(),
            "undetected mutation at {path}"
        );
        *table.pointer_mut(path).unwrap() = original;
    }
}
