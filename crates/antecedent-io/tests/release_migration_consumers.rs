//! Independent consumers of the previous-release route inventory.
//!
//! The consumer here reads the frozen route inventory of the published predecessor
//! (`tests/fixtures/previous_release_route_inventory.toml`) and the units the compiler lowers
//! (`assurance/support/generated/*.toml`, and the test sources a previous graphless route cites)
//! as plain text, with no use of the inventory parsers elsewhere
//! in the workspace. The inventory's `[[route]]` records are the previous-release routes; the
//! current methods are the units: one per admitted estimator and inference of a coordinate with a
//! compile recipe, and one per previous route that is an entry point of an admitted estimator, a
//! graphless route or a lowered capability. Every route is carried onto the
//! methods that carry it; each gets an explicit one-to-one, split, retired or kept-refusal
//! outcome, or an explicit error that names the remedy. A frozen previous-release route
//! artifact is read through the current reader.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use antecedent_io::release_migration::{
    CurrentMethod, ManifestRouteRecord, PreviousReleaseError, RouteAxis, RouteRecordError,
    RouteRecordOutcome, added_methods, consume_previous_route_records, migrate_route_record,
};

struct Route {
    id: String,
    status: String,
    design_time_model: String,
    inference: String,
    graph_class: String,
    notes: String,
    retained_route_test: Option<String>,
    capability_records: Vec<String>,
}

/// The first `key = "value"` string on a line.
fn field(line: &str, key: &str) -> Option<String> {
    let rest = line.strip_prefix(key)?.trim_start().strip_prefix('=')?.trim();
    let start = rest.find('"')? + 1;
    let end = rest.rfind('"')?;
    (end >= start).then(|| rest[start..end].to_owned())
}

fn read(relative: &str) -> String {
    let path = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../..")
    .join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{relative} is readable"))
}

/// The top-level lines of every `[[header]]` table; a nested table ends its parent.
fn tables(text: &str, header: &str) -> Vec<Vec<String>> {
    let mut found: Vec<Vec<String>> = Vec::new();
    let mut open = false;
    for line in text.lines() {
        if line.starts_with("[[") {
            open = line.trim() == header;
            if open {
                found.push(Vec::new());
            }
        } else if open {
            if let Some(table) = found.last_mut() {
                table.push(line.to_owned());
            }
        }
    }
    found
}

fn value(table: &[String], key: &str) -> Option<String> {
    table.iter().find_map(|line| field(line, key))
}

/// Every quoted string of the first `key = [...]` or `key = "..."` line.
fn strings(table: &[String], key: &str) -> Vec<String> {
    table
        .iter()
        .find_map(|line| {
            let rest = line.strip_prefix(key)?.trim_start().strip_prefix('=')?;
            Some(rest.split('"').skip(1).step_by(2).map(str::to_owned).collect())
        })
        .unwrap_or_default()
}

fn design_of(graph_class: &str, route_id: &str) -> &'static str {
    if graph_class.starts_with("Temporal") || route_id.contains("temporal") {
        "temporal"
    } else {
        "static"
    }
}

/// The inference realization a route record states.
fn inference_of(text: &str) -> &'static str {
    let first = text.split(';').next().unwrap_or("");
    if text.starts_with("Frequentist") && !first.contains("Bayesian") {
        "frequentist"
    } else if text.starts_with("Bayesian") {
        "bayesian"
    } else if text.contains("Bayesian") && text.contains("Frequentist") {
        "both"
    } else {
        "unlisted"
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "All migration registry sources are decoded together to check route identity."
)]
fn routes_and_methods() -> (Vec<Route>, Vec<CurrentMethod>) {
    let routes: Vec<Route> = tables(
        &read("crates/antecedent-io/tests/fixtures/previous_release_route_inventory.toml"),
        "[[route]]",
    )
    .iter()
    .map(|t| Route {
        id: value(t, "id").unwrap_or_default(),
        status: value(t, "status").unwrap_or_default(),
        design_time_model: value(t, "design_time_model").unwrap_or_default(),
        inference: value(t, "inference").unwrap_or_default(),
        graph_class: value(t, "graph_class").unwrap_or_default(),
        notes: value(t, "notes").unwrap_or_default(),
        retained_route_test: value(t, "retained_route_test"),
        capability_records: strings(t, "capability_record"),
    })
    .collect();

    // Coordinates with a compile recipe: one method per (query, graph class, estimator,
    // inference). A recipe row is `"query/graph/structure/inference/validation" = { route = ..,
    // estimators = [..] }`.
    let mut units: BTreeSet<(String, String, String, String)> = BTreeSet::new();
    let mut estimators: BTreeSet<String> = BTreeSet::new();
    let recipes = read("assurance/support/generated/matrix_recipes.toml");
    let mut inside = false;
    for line in recipes.lines() {
        if line.starts_with('[') {
            inside = line.trim() == "[recipes]";
            continue;
        }
        let Some((coordinate, recipe)) = line.split_once(" = ").filter(|_| inside) else {
            continue;
        };
        let axes: Vec<&str> = coordinate.trim_matches('"').split('/').collect();
        let (query, graph, inference) = (axes[0], axes[1], axes[3]);
        let listed = recipe.split("estimators = [").nth(1).unwrap_or("");
        for estimator in listed.split('"').skip(1).step_by(2) {
            estimators.insert(estimator.to_owned());
            units.insert((
                query.to_owned(),
                graph.to_owned(),
                estimator.to_owned(),
                inference.to_owned(),
            ));
        }
    }
    // An estimator no recipe lists runs as the construction the generated file names for it,
    // on every coordinate that carries that construction (`"<coordinate>#<key>"`).
    let constructions = read("assurance/support/generated/construction_units.toml");
    let (listed, selected) =
        constructions.split_once("\n[estimators]\n").unwrap_or((&constructions, ""));
    // The estimator table ends where the declared constructions begin.
    let selected = selected.split("\n[[").next().unwrap_or("");
    for (estimator, key) in selected.lines().filter_map(|line| line.split_once(" = ")) {
        let (estimator, key) = (estimator.trim_matches('"'), key.trim_matches('"'));
        for unit in listed.split('"').skip(1).step_by(2) {
            let Some(coordinate) = unit.strip_suffix(&format!("#{key}")) else { continue };
            let axes: Vec<&str> = coordinate.split('/').collect();
            estimators.insert(estimator.to_owned());
            units.insert((
                axes[0].to_owned(),
                axes[1].to_owned(),
                estimator.to_owned(),
                axes[3].to_owned(),
            ));
        }
    }
    let mut methods: Vec<CurrentMethod> = units
        .iter()
        .map(|(query, graph, estimator, inference)| CurrentMethod {
            id: format!("method.{query}.{graph}.{estimator}.{}", inference.to_lowercase()),
            route: format!("supported.{query}.{graph}"),
            estimator: estimator.clone(),
            design: design_of(graph, "").to_owned(),
            inference: inference.to_lowercase(),
            status: "supported".to_owned(),
        })
        .collect();

    // Graphless routes, by the route id they extend or the retained test that still exists.
    let graphless_ids = graphless_ids();
    // A retained test moved beside the assertions of its file keeps its name: the previous
    // inventory cites `<stem>.rs::name`, the tree may hold it in `<stem>_engineering.rs`.
    let retained_test_exists = |test: &str| -> bool {
        let Some((path, name)) = test.split_once("::") else {
            return false;
        };
        let engineering = format!("{}_engineering.rs", path.strip_suffix(".rs").unwrap_or(path));
        let root = PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR")
                .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                .leak() as &'static str,
        )
        .join("../..");
        [path, engineering.as_str()].iter().any(|candidate| {
            std::fs::read_to_string(root.join(candidate))
                .is_ok_and(|text| text.contains(&format!("fn {name}(")))
        })
    };
    // Capability units a compiled route or a raw native product runs under.
    let lowered = read("assurance/support/generated/capability_units.toml");
    let supported_records: BTreeSet<String> = lowered
        .split("\nunits = [")
        .nth(1)
        .and_then(|rest| rest.split(']').next())
        .unwrap_or("")
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect();

    // Every other route is an entry point of one support unit.
    for route in routes.iter().filter(|r| !r.id.starts_with("supported.")) {
        let mut estimator = "unlisted".to_owned();
        let carried = match route.status.as_str() {
            "supported" => {
                let named = estimators
                    .iter()
                    .find(|e| **e == route.id || route.notes.contains(&format!("stimator {e} ")));
                if let Some(wire_id) = named {
                    estimator.clone_from(wire_id);
                }
                named.is_some()
            }
            "graphless" => {
                route.retained_route_test.as_deref().is_some_and(retained_test_exists)
                    || graphless_ids
                        .iter()
                        .any(|g| route.id == *g || route.id.starts_with(&format!("{g}.")))
            }
            "capability" => route.capability_records.iter().any(|r| supported_records.contains(r)),
            _ => false,
        };
        if carried {
            methods.push(CurrentMethod {
                id: format!("method.{}", route.id),
                route: route.id.clone(),
                estimator,
                design: design_of(&route.graph_class, &route.id).to_owned(),
                inference: inference_of(&route.inference).to_owned(),
                status: route.status.clone(),
            });
        }
    }
    (routes, methods)
}

/// The current graphless routes as `graphless.<family>.<design>.<method>`: a route record
/// carries one when its id is that id or extends it.
fn graphless_ids() -> Vec<String> {
    tables(&read("assurance/support/generated/graphless_units.toml"), "[[unit]]")
        .iter()
        .map(|r| {
            let get = |key: &str| value(r, key).unwrap_or_default();
            format!("graphless.{}.{}.{}", get("family"), get("design"), get("method"))
        })
        .collect()
}

/// The record the next release freezes for each current graphless route: one per row of
/// `graphless_units.toml`, its id extending the route's id by its inference claim.
fn current_graphless_records() -> Vec<Route> {
    tables(&read("assurance/support/generated/graphless_units.toml"), "[[unit]]")
        .iter()
        .map(|r| {
            let get = |key: &str| value(r, key).unwrap_or_default();
            Route {
                id: format!(
                    "graphless.{}.{}.{}.{}",
                    get("family"),
                    get("design"),
                    get("method"),
                    get("inference_claim")
                ),
                status: "graphless".to_owned(),
                design_time_model: get("design"),
                inference: get("inference_claim"),
                graph_class: String::new(),
                notes: String::new(),
                retained_route_test: None,
                capability_records: Vec::new(),
            }
        })
        .collect()
}

fn migrate(
    route: &Route,
    methods: &[CurrentMethod],
) -> Result<RouteRecordOutcome, RouteRecordError> {
    migrate_route_record(
        &ManifestRouteRecord {
            id: &route.id,
            status: &route.status,
            design_time_model: &route.design_time_model,
            inference: &route.inference,
        },
        methods,
    )
}

fn fixture() -> Vec<u8> {
    let path = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("tests/fixtures/previous_release_routes_v1.json");
    std::fs::read(path).expect("previous-release route fixture is readable")
}

#[test]
fn every_previous_route_gets_an_explicit_outcome_and_none_is_a_break() {
    let (routes, methods) = routes_and_methods();
    assert!(routes.len() > 250 && methods.len() > 300, "{} {}", routes.len(), methods.len());
    let (mut kept, mut one, mut split, mut retired, mut narrowed) = (0, 0, 0, 0, 0);
    let mut occupied: BTreeMap<RouteAxis, usize> = BTreeMap::new();
    let mut carried: usize = 0;
    for route in &routes {
        assert!(!route.id.is_empty() && !route.status.is_empty(), "route {}", route.id);
        let outcome = migrate(route, &methods)
            .unwrap_or_else(|error| panic!("{}: genuine break: {error}", route.id));
        let assigned = match outcome {
            RouteRecordOutcome::RefusalKept => {
                assert_eq!(route.status, "not_supported", "{}", route.id);
                kept += 1;
                continue;
            }
            RouteRecordOutcome::Retired => {
                retired += 1;
                continue;
            }
            RouteRecordOutcome::OneToOne { method, .. } => {
                one += 1;
                vec![method]
            }
            RouteRecordOutcome::Split { methods, .. } => {
                assert!(methods.len() > 1, "{}", route.id);
                split += 1;
                methods
            }
        };
        for method in assigned {
            carried += 1;
            narrowed += usize::from(method.narrowed);
            for axis in method.axes {
                *occupied.entry(axis).or_default() += 1;
            }
        }
    }
    assert_eq!(kept + one + split + retired, routes.len());
    assert_eq!(retired, 0, "no previous route left the inventory");
    assert!(one > 0 && split > 0, "kept {kept}, one {one}, split {split}");
    // Every method that names a previous route is carried by exactly that route's outcome.
    let ids: Vec<&str> = routes.iter().map(|r| r.id.as_str()).collect();
    let added = added_methods(&methods, &ids);
    assert_eq!(carried + added.len(), methods.len());
    let new_routes: BTreeSet<_> = added
        .iter()
        .filter_map(|method| (method.route != "unlisted").then_some(method.route.as_str()))
        .collect();
    assert_eq!(
        new_routes,
        BTreeSet::from([
            "supported.InterferenceQuery.TemporalCpdag",
            "supported.InterferenceQuery.TemporalDag",
            "supported.InterferenceQuery.TemporalPag",
            "supported.TransportQuery.TemporalCpdag",
            "supported.TransportQuery.TemporalDag",
            "supported.TransportQuery.TemporalPag",
        ]),
        "only the newly compiled temporal design routes are absent from the previous inventory"
    );
    assert_eq!(narrowed, 0, "current linked method statuses carry their route support kind");
    for axis in RouteAxis::ALL {
        assert!(
            occupied.get(&axis).copied().unwrap_or(0) > 0,
            "no migrated method occupies {axis}, so its migration is unverified"
        );
    }
}

/// Every current graphless route is carried into the next release: the record the next
/// release freezes for it migrates, by the rule that carries the previous graphless routes, onto
/// exactly one graphless method. A route new since the previous release is carried as the
/// previous ones are.
#[test]
fn every_current_graphless_route_is_carried_into_the_next_release() {
    let (_, mut methods) = routes_and_methods();
    let records = current_graphless_records();
    let ids: BTreeSet<&str> = records.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids.len(), records.len(), "one record id names one route");
    assert!(records.len() > 100, "{}", records.len());
    let graphless_ids = graphless_ids();
    for record in &records {
        // A route the previous release already carried has its method from the inventory.
        let carried_already = methods.iter().any(|m| m.route == record.id);
        if !carried_already
            && graphless_ids
                .iter()
                .any(|g| record.id == *g || record.id.starts_with(&format!("{g}.")))
        {
            methods.push(CurrentMethod {
                id: format!("method.{}", record.id),
                route: record.id.clone(),
                estimator: "unlisted".to_owned(),
                design: design_of(&record.graph_class, &record.id).to_owned(),
                inference: inference_of(&record.inference).to_owned(),
                status: record.status.clone(),
            });
        }
    }
    for record in &records {
        let outcome = migrate(record, &methods)
            .unwrap_or_else(|error| panic!("{}: not carried: {error}", record.id));
        let RouteRecordOutcome::OneToOne { method, .. } = outcome else {
            panic!("{}: one method carries the route", record.id);
        };
        assert_eq!(method.method, format!("method.{}", record.id));
        assert!(method.status == "graphless" && !method.narrowed, "{}", record.id);
    }
}

#[test]
fn a_split_route_keeps_each_estimator_as_its_own_method() {
    let (routes, methods) = routes_and_methods();
    let route = routes.iter().find(|r| r.id == "supported.AverageEffect.Dag").unwrap();
    let RouteRecordOutcome::Split { methods: assigned, unserved_axes } =
        migrate(route, &methods).unwrap()
    else {
        panic!("the average-effect route splits across its estimators");
    };
    assert!(assigned.len() >= 10, "{}", assigned.len());
    assert!(unserved_axes.is_empty());
    let mut estimators: Vec<&str> = assigned.iter().map(|m| m.estimator.as_str()).collect();
    estimators.sort_unstable();
    estimators.dedup();
    assert!(estimators.len() > 5, "{estimators:?}");
    for axis in [RouteAxis::StaticFrequentist, RouteAxis::StaticBayesian] {
        assert!(assigned.iter().any(|m| m.axes.contains(&axis)), "{axis}");
    }
    assert!(assigned.iter().all(|m| !m.axes.contains(&RouteAxis::TemporalFrequentist)));
}

#[test]
fn the_current_method_decides_the_axis_a_previous_text_over_named() {
    let (routes, methods) = routes_and_methods();
    let route = routes.iter().find(|r| r.id == "gcm.simulate").unwrap();
    let RouteRecordOutcome::OneToOne { method, unserved_axes } = migrate(route, &methods).unwrap()
    else {
        panic!("one method carries the simulator");
    };
    assert_eq!(method.axes, [RouteAxis::StaticFrequentist]);
    // The previous text names temporal rollouts; the method records a static Dag.
    assert_eq!(unserved_axes, [RouteAxis::TemporalFrequentist]);
}

#[test]
fn a_frozen_previous_release_route_artifact_is_consumed_by_the_current_reader() {
    let (_, methods) = routes_and_methods();
    let migrated = consume_previous_route_records(&fixture(), &methods).unwrap();
    assert_eq!(migrated.len(), 10);
    let by_id: BTreeMap<&str, &RouteRecordOutcome> = migrated
        .iter()
        .map(|m| (m.id.as_str(), m.result.as_ref().expect("no fixture record is a break")))
        .collect();
    assert!(matches!(by_id["supported.AverageEffect.Dag"], RouteRecordOutcome::Split { .. }));
    // No current method carries this historical refused route, so its refusal remains.
    assert_eq!(by_id["refused.AnomalyAttribution.Admg"], &RouteRecordOutcome::RefusalKept);
    let RouteRecordOutcome::Split { methods: response, .. } =
        by_id["supported.InterventionResponse.CoDetermined"]
    else {
        panic!("the response route splits");
    };
    // Both current method records carry the supported status; this is a route-status
    // comparison, not an assertion that a calibration record attests coverage.
    assert_eq!(response.len(), 2);
    assert!(response.iter().all(|m| !m.narrowed && m.status == "supported"));
    assert!(response.iter().any(|m| m.estimator == "cell.aipw"));
    assert!(response.iter().any(|m| m.estimator == "response.bayesian"));
    let RouteRecordOutcome::Split { methods: temporal, .. } =
        by_id["supported.AnomalyAttribution.TemporalDag"]
    else {
        panic!("temporal attribution splits by realization");
    };
    let axes: Vec<RouteAxis> = temporal.iter().flat_map(|m| m.axes.clone()).collect();
    assert_eq!(axes, [RouteAxis::TemporalFrequentist, RouteAxis::TemporalBayesian]);
    let RouteRecordOutcome::OneToOne { method, unserved_axes } =
        by_id["gcm.attribute.temporal.bayesian"]
    else {
        panic!("one method carries the execution-only route");
    };
    assert_eq!(method.axes, [RouteAxis::TemporalBayesian]);
    assert_eq!(unserved_axes, &[RouteAxis::StaticBayesian]);
}

#[test]
fn a_fixture_with_a_removed_route_reports_each_break_beside_the_carried_records() {
    let (_, methods) = routes_and_methods();
    let artifact = br#"{"routes":[
        {"id":"supported.AverageEffect.Dag","status":"supported","design_time_model":"static","inference":"Frequentist"},
        {"id":"supported.RemovedQuery.Dag","status":"supported","design_time_model":"static","inference":"Frequentist"},
        {"id":"graphless.removed.design","status":"graphless","design_time_model":"static","inference":"unlisted"},
        {"id":"execution.removed.design","status":"execution_only","design_time_model":"static","inference":"unlisted"},
        {"id":"unknown.status.route","status":"withdrawn","design_time_model":"static","inference":"Frequentist"}
    ]}"#;
    let migrated = consume_previous_route_records(artifact, &methods).unwrap();
    assert_eq!(migrated.len(), 5);
    assert!(matches!(migrated[0].result, Ok(RouteRecordOutcome::Split { .. })));
    let error = migrated[1].result.clone().unwrap_err();
    assert_eq!(
        error,
        RouteRecordError::RouteWithoutCurrentMethod { id: "supported.RemovedQuery.Dag".into() }
    );
    assert!(error.to_string().contains("method that replaced it"));
    assert_eq!(
        migrated[2].result,
        Err(RouteRecordError::RouteWithoutCurrentMethod { id: "graphless.removed.design".into() })
    );
    assert_eq!(migrated[3].result, Ok(RouteRecordOutcome::Retired));
    assert!(matches!(migrated[4].result, Err(RouteRecordError::UnknownStatus { .. })));
}

#[test]
fn bytes_that_are_not_a_route_artifact_are_not_decoded() {
    let (_, methods) = routes_and_methods();
    assert_eq!(
        consume_previous_route_records(b"{\"routes\":[{\"id\":\"x\"}]}", &methods).unwrap_err(),
        PreviousReleaseError::ArtifactNotDecoded
    );
    let duplicate = br#"{"routes":[
        {"id":"repeated","status":"not_supported","design_time_model":"static","inference":"Frequentist"},
        {"id":"repeated","status":"not_supported","design_time_model":"static","inference":"Frequentist"}
    ]}"#;
    assert_eq!(
        consume_previous_route_records(duplicate, &methods).unwrap_err(),
        PreviousReleaseError::ArtifactNotDecoded
    );
    assert_eq!(
        consume_previous_route_records(b"[]", &methods).unwrap_err(),
        PreviousReleaseError::ArtifactNotDecoded
    );
}
