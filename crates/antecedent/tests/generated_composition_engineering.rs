//! Engineering check: the generated compositions, executed from generated fixtures.
//!
//! `contract/composition_acceptance.json` lists every ordered pair of operations and every
//! reachable triple with the outcome the specifications predict, per fixture. A fixture is a law
//! described by its form, model backing, reading, subject and basis. This target realises each
//! fixture as the output of a concrete producer on the plan graph (the fitted model, or the
//! fitted model after one operation), derives each operation's declaration from the columns of
//! the node it follows, runs the plan under the development build, and compares every executed
//! node with the predicted admission.
//!
//! A composition the graph cannot yet build is reported as unexecuted with the missing piece
//! named; it is never counted as passed. This is an engineering check and earns no record.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent::analysis::law_plan::{
    AttributionDeclaration, AttributionLayer, LawPlan, LawPlanNode, LawPlanOperation,
    LawPlanResult, ModelIntervalDeclaration, RollForwardDeclaration,
};
use antecedent::analysis::nowcast::{
    ErrorCovarianceDeclaration, NowcastRefusal, ReconciliationDeclaration, StructureRow, details,
};
use antecedent_core::reason_code::RefusalClass;
use antecedent_core::{ExecutionContext, reason_details};

#[path = "common/composition_acceptance.rs"]
mod composition_acceptance;

use composition_acceptance::{
    CompiledAcceptance, Signature, fitted_transport_plan, fixture_signature, law_plan,
    node_disagreement, node_signature, transport_declaration,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

/// Why a composition stopped before it could be compared.
enum Stop {
    /// The plan graph has no producer or operation for this step; the piece is named.
    Missing(&'static str),
    /// The graph refused the step.
    Refused(NowcastRefusal),
}

const TERMINAL: [&str; 3] = ["interval.model_based", "attribute", "decide"];

/// The declaration of `operation` over the law of the node `input`, whose columns are `names`.
/// Values are small and derived from the columns, so every case is deterministic.
fn operation(
    kind: &str,
    input: &str,
    names: &[String],
    ordinal: usize,
    transports: usize,
) -> Result<LawPlanOperation, &'static str> {
    let input = input.to_owned();
    let first = names.first().ok_or("law_without_columns")?.clone();
    let last = names.last().ok_or("law_without_columns")?.clone();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    Ok(match kind {
        "transport" => {
            // A transport leaves the population of the law it takes: the first leaves the
            // fitted source, each next one the population the one before it reached. The
            // declaration refits the variables of the fitted model, so no other law has one.
            if names.iter().map(String::as_str).ne(["x", "y"]) {
                return Err("transport_declaration_is_for_the_fitted_source_variables");
            }
            let population = |generation: usize| match generation {
                0 => "source".to_owned(),
                1 => "target".to_owned(),
                more => format!("population_{more}"),
            };
            LawPlanOperation::Transport {
                input,
                declaration: transport_declaration(
                    &population(transports),
                    &population(transports + 1),
                ),
            }
        }
        "condition" => LawPlanOperation::Condition { input, evidence: vec![(last, 5.0)] },
        "intervene" => LawPlanOperation::Intervene { input, values: vec![(first, 5.0)] },
        "roll_forward" => {
            let n = names.len();
            let mut identity = vec![0.0; n * n];
            for at in 0..n {
                identity[at * n + at] = 1.0;
            }
            LawPlanOperation::RollForward {
                input,
                declaration: RollForwardDeclaration {
                    state_columns: names.to_vec(),
                    steps: 2,
                    transition: identity.clone(),
                    innovation_covariance: identity,
                    schedule: None,
                },
            }
        }
        "reconcile" => {
            if names.len() < 2 {
                return Err("reconciliation_needs_two_columns");
            }
            LawPlanOperation::Reconcile {
                input,
                declaration: ReconciliationDeclaration {
                    bottom: names[..names.len() - 1].to_vec(),
                    aggregates: vec![StructureRow::sum_of(last.as_str(), &refs[..refs.len() - 1])],
                    covariance: ErrorCovarianceDeclaration::Identity,
                    draws: 32,
                    seed: 1,
                },
            }
        }
        "aggregate" => LawPlanOperation::Aggregate {
            input,
            rows: vec![StructureRow::sum_of(format!("total_{ordinal}"), &refs)],
        },
        "interval.model_based" => LawPlanOperation::ModelInterval {
            input,
            declaration: ModelIntervalDeclaration { column: first, level: 0.5, tolerance: 1e-8 },
        },
        "attribute" => {
            if names.len() < 2 {
                return Err("attribution_needs_two_columns");
            }
            LawPlanOperation::Attribute {
                input,
                declaration: AttributionDeclaration {
                    outcome: last,
                    layers: vec![AttributionLayer { name: "layer".into(), columns: vec![first] }],
                    seed: 0,
                    neighbours: Some(2),
                },
            }
        }
        "nowcast" => return Err("nowcast_has_no_law_input_on_the_plan_graph"),
        "stack" => return Err("stack_candidate_set_and_validation_ledger"),
        "decide" => return Err("decision_contract_and_bindings"),
        "counterfactual" => return Err("counterfactual_operation_not_on_the_plan_graph"),
        "interval.conformal" => return Err("conformal_interval_not_on_the_plan_graph"),
        "assess" => return Err("assessment_not_on_the_plan_graph"),
        _ => return Err("operation_not_known_to_the_generator"),
    })
}

/// Append `name` after the node `last` of `plan`, compile and run the result.
fn extend(
    plan: &LawPlan,
    last: &str,
    names: &[String],
    name: &str,
    ordinal: usize,
    context: &ExecutionContext,
) -> Result<(LawPlan, String, LawPlanResult), Stop> {
    let transports = plan
        .nodes
        .iter()
        .filter(|node| matches!(node.operation, LawPlanOperation::Transport { .. }))
        .count();
    let declared = operation(name, last, names, ordinal, transports).map_err(Stop::Missing)?;
    // A node id is unique on the plan, whatever chain produced the law the step extends.
    let id = format!("{}_{}", name.replace('.', "_"), plan.nodes.len());
    let mut next = plan.clone();
    next.nodes.push(LawPlanNode { id: id.clone(), operation: declared });
    next.output.clone_from(&id);
    let run = next
        .compile(context)
        .and_then(|compiled| compiled.execute(context))
        .map_err(Stop::Refused)?;
    Ok((next, id, run))
}

/// A concrete way to produce a law on the plan graph: the fitted model, after a chain of
/// operations. The fixture it realises is read from the executed node, not assumed.
struct Producer {
    plan: LawPlan,
    last: String,
    names: Vec<String>,
}

fn producers(context: &ExecutionContext) -> BTreeMap<Signature, Producer> {
    let chains: [&[&str]; 8] = [
        &[],
        &["intervene"],
        &["transport"],
        &["roll_forward"],
        &["condition"],
        &["aggregate"],
        &["reconcile"],
        &["intervene", "roll_forward"],
    ];
    let source = fitted_transport_plan().nodes.remove(0);
    let mut found = BTreeMap::new();
    for chain in chains {
        let mut plan = LawPlan { nodes: vec![source.clone()], output: source.id.clone() };
        let mut last = source.id.clone();
        let Ok(mut run) = plan.compile(context).and_then(|compiled| compiled.execute(context))
        else {
            continue;
        };
        let mut built = true;
        for (ordinal, name) in chain.iter().enumerate() {
            let names = run.output().names().to_vec();
            match extend(&plan, &last, &names, name, ordinal + 1, context) {
                Ok((next, id, next_run)) => {
                    plan = next;
                    last = id;
                    run = next_run;
                }
                Err(_) => {
                    built = false;
                    break;
                }
            }
        }
        if built {
            let names = run.output().names().to_vec();
            found.entry(node_signature(run.output())).or_insert(Producer { plan, last, names });
        }
    }
    found
}

/// The outcome of one composition at one fixture.
enum Case {
    Agreed,
    Disagreed(String),
    Unexecuted(String),
}

fn index(value: &serde_json::Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}

/// Compare a refusal with the refused admission the specifications predict.
fn refusal_disagreement(
    prediction: &serde_json::Value,
    refusal: &NowcastRefusal,
    at: &str,
) -> Option<String> {
    if prediction["status"] != "refused" {
        return Some(format!(
            "the graph refused at `{at}` ({refusal}) where the specification predicts {}",
            prediction["status"]
        ));
    }
    for external in &refusal.refusals {
        match reason_details::class_of(&external.detail, external.code) {
            Some(RefusalClass::Scientific | RefusalClass::Standing) => {}
            other => {
                return Some(format!(
                    "refusal at `{at}` is {other:?}, not a scientific premise: {}",
                    external.detail
                ));
            }
        }
    }
    let detail_named = |detail: &str| refusal.details().contains(&detail);
    for reason in prediction["reasons"].as_array().into_iter().flatten() {
        let expected = match reason["premise"].as_str() {
            Some("quantile_or_cdf") => Some(reason_details::law_plan::QUANTILE_OR_CDF),
            Some("intervention_law") => Some(details::OPERATION_UNDECLARED),
            _ => None,
        };
        if let Some(expected) = expected {
            if !detail_named(expected) {
                return Some(format!(
                    "refusal at `{at}` does not name `{expected}`: {:?}",
                    refusal.details()
                ));
            }
        }
    }
    None
}

/// Run one composition from `start` and compare each step with `steps`.
fn run_composition(
    acceptance: &CompiledAcceptance,
    operations: &[String],
    steps: &[serde_json::Value],
    start: (LawPlan, String, Vec<String>),
    already: usize,
    context: &ExecutionContext,
) -> Case {
    let (mut plan, mut last, mut names) = start;
    for (at, name) in operations.iter().enumerate().skip(already) {
        let Some(step) = steps.get(at) else {
            return Case::Disagreed(format!("the prediction has no step for `{name}` at {at}"));
        };
        let prediction = &acceptance.matrix["admissions"][index(step)];
        if prediction["status"] == "no_law_input" {
            return Case::Unexecuted("operation_without_a_law_input_after_a_producer".to_owned());
        }
        match extend(&plan, &last, &names, name, at, context) {
            Err(Stop::Missing(piece)) => return Case::Unexecuted(piece.to_owned()),
            Err(Stop::Refused(refusal)) => {
                // A missing route is not a disagreement with the specification: the case did
                // not run to its prediction, and is counted as unexecuted under the detail.
                if !refusal.refusals.is_empty()
                    && refusal.refusals.iter().all(|external| {
                        reason_details::class_of(&external.detail, external.code)
                            == Some(RefusalClass::Engineering)
                    })
                {
                    return Case::Unexecuted(format!(
                        "engineering_refusal:{}",
                        refusal.refusals[0].detail
                    ));
                }
                // A refusal ends the chain: the specification states the steps after it as
                // having no law to take as input.
                let ended = steps[at + 1..].iter().all(|later| {
                    acceptance.matrix["admissions"][index(later)]["status"] == "no_law_input"
                });
                if !ended {
                    return Case::Disagreed(format!(
                        "refused at `{name}` ({refusal}) but the prediction continues"
                    ));
                }
                return refusal_disagreement(prediction, &refusal, name)
                    .map_or(Case::Agreed, Case::Disagreed);
            }
            Ok((next, id, run)) => {
                if TERMINAL.contains(&name.as_str()) {
                    if prediction["status"] != "admitted"
                        || prediction["carries_law"] != false
                        || steps.len() != operations.len()
                    {
                        return Case::Disagreed(format!(
                            "terminal `{name}` executed but the prediction is {prediction}"
                        ));
                    }
                    // A terminal publishes no law: the operations after it have no input, which
                    // is what the prediction states for them.
                    if at + 1 != operations.len()
                        && acceptance.matrix["admissions"][index(&steps[at + 1])]["status"]
                            != "no_law_input"
                    {
                        return Case::Disagreed(format!(
                            "terminal `{name}` carries no law but the prediction continues"
                        ));
                    }
                    let reported = match name.as_str() {
                        "interval.model_based" => run.model_interval().is_some(),
                        "attribute" => run.attribution().is_some(),
                        _ => run.decision().is_some(),
                    };
                    return if reported && at + 1 != operations.len() {
                        Case::Unexecuted(
                            "operation_without_a_law_input_after_a_terminal".to_owned(),
                        )
                    } else if reported {
                        Case::Agreed
                    } else {
                        Case::Disagreed(format!("terminal `{name}` published no report"))
                    };
                }
                if let Some(difference) = node_disagreement(prediction, run.output()) {
                    return Case::Disagreed(difference);
                }
                names = run.output().names().to_vec();
                plan = next;
                last = id;
            }
        }
    }
    if steps.len() == operations.len() {
        Case::Agreed
    } else {
        Case::Disagreed("the graph ran to the end where the prediction refuses".into())
    }
}

#[derive(Default)]
struct Summary {
    agreed: usize,
    disagreed: Vec<String>,
    unexecuted: BTreeMap<String, usize>,
}

impl Summary {
    fn record(&mut self, label: &str, case: Case) {
        match case {
            Case::Agreed => self.agreed += 1,
            Case::Disagreed(difference) => self.disagreed.push(format!("{label}: {difference}")),
            Case::Unexecuted(piece) => *self.unexecuted.entry(piece).or_default() += 1,
        }
    }

    fn total(&self) -> usize {
        self.agreed + self.disagreed.len() + self.unexecuted.values().sum::<usize>()
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one pass over the matrix builds, runs and reports every composition"
)]
fn generated_compositions_execute_from_generated_fixtures() {
    let context = ctx();
    let acceptance = CompiledAcceptance::new();
    let producers = producers(&context);
    assert!(!producers.is_empty(), "the fitted model must be a producer");

    // The nowcast has no input law on the plan graph: it produces one. It realises the fixture
    // its own node declares, and no other.
    let nowcast_start = {
        let plan = LawPlan { nodes: vec![law_plan().nodes.remove(0)], output: "forecast".into() };
        let run = plan.compile(&context).unwrap().execute(&context).unwrap();
        let names = run.output().names().to_vec();
        (node_signature(run.output()), plan, names)
    };

    let fixtures: Vec<Signature> =
        acceptance.matrix["fixtures"].as_array().unwrap().iter().map(fixture_signature).collect();
    let mut reports = Vec::new();
    for section in ["pairs", "triples"] {
        let mut summary = Summary::default();
        for row in acceptance.matrix[section].as_array().unwrap() {
            let operations: Vec<String> = row["operations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|name| name.as_str().unwrap().to_owned())
                .collect();
            for outcome in row["outcomes"].as_array().unwrap() {
                let steps = outcome["steps"].as_array().unwrap();
                for fixture in outcome["fixtures"].as_array().unwrap() {
                    let at = index(fixture);
                    let label = format!("{} @ fixture {at}", operations.join(" > "));
                    let case = if operations[0] == "nowcast" {
                        if fixtures[at] == nowcast_start.0 {
                            let start = (
                                nowcast_start.1.clone(),
                                "forecast".to_owned(),
                                nowcast_start.2.clone(),
                            );
                            let first = &acceptance.matrix["admissions"][index(&steps[0])];
                            run_nowcast_first(
                                &acceptance,
                                &operations,
                                steps,
                                first,
                                start,
                                &context,
                            )
                        } else {
                            Case::Unexecuted("nowcast_input_law_not_on_the_plan_graph".to_owned())
                        }
                    } else if let Some(producer) = producers.get(&fixtures[at]) {
                        run_composition(
                            &acceptance,
                            &operations,
                            steps,
                            (producer.plan.clone(), producer.last.clone(), producer.names.clone()),
                            0,
                            &context,
                        )
                    } else {
                        Case::Unexecuted("no_producer_for_the_fixture".to_owned())
                    };
                    summary.record(&label, case);
                }
            }
        }
        reports.push((section, summary));
    }

    for (section, summary) in &reports {
        println!(
            "Generated compositions, {section}: {} cases, {} executed and agreed, {} disagreed, {} unexecuted",
            summary.total(),
            summary.agreed,
            summary.disagreed.len(),
            summary.unexecuted.values().sum::<usize>()
        );
        for (piece, count) in &summary.unexecuted {
            println!("  unexecuted, {section}: {count} x {piece}");
        }
    }
    let disagreements: Vec<&String> =
        reports.iter().flat_map(|(_, summary)| &summary.disagreed).collect();
    // A path in this variable receives every disagreement, one per line, for triage.
    if let Some(path) = std::env::var_os("GENERATED_COMPOSITION_DISAGREEMENTS") {
        let lines: Vec<&str> = disagreements.iter().map(|line| line.as_str()).collect();
        std::fs::write(path, lines.join("\n")).expect("the disagreement report is written");
    }
    assert!(
        disagreements.is_empty(),
        "{} executed compositions disagree with their prediction; first {}: {:#?}",
        disagreements.len(),
        disagreements.len().min(25),
        &disagreements[..disagreements.len().min(25)]
    );
    let expected: usize = ["pairs", "triples"]
        .iter()
        .map(|section| {
            acceptance.matrix[*section]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|row| row["outcomes"].as_array().unwrap())
                .map(|outcome| outcome["fixtures"].as_array().unwrap().len())
                .sum::<usize>()
        })
        .sum();
    assert_eq!(reports.iter().map(|(_, summary)| summary.total()).sum::<usize>(), expected);
    if std::env::var_os("ANTECEDENT_REQUIRE_FULL_COMPOSITION_EXECUTION").is_some() {
        assert!(
            reports.iter().all(|(_, summary)| summary.unexecuted.is_empty()),
            "unexecuted compositions remain"
        );
    }
}

/// A composition that starts at the nowcast: the producer is the first operation itself, so its
/// node is compared with the first predicted step and the rest follow it.
fn run_nowcast_first(
    acceptance: &CompiledAcceptance,
    operations: &[String],
    steps: &[serde_json::Value],
    first: &serde_json::Value,
    start: (LawPlan, String, Vec<String>),
    context: &ExecutionContext,
) -> Case {
    // The nowcast fits its own model: a prediction that refuses it for want of a model concerns
    // an input law that is not the one it produces, and no plan graph declares such an input.
    if first["status"] == "refused" {
        return Case::Unexecuted(
            "nowcast_refusal_concerns_a_law_the_graph_cannot_supply".to_owned(),
        );
    }
    let compiled = start.0.compile(context).and_then(|plan| plan.execute(context));
    match compiled {
        Ok(run) => {
            if let Some(difference) = node_disagreement(first, run.output()) {
                return Case::Disagreed(difference);
            }
        }
        Err(refusal) => {
            return Case::Disagreed(format!("the nowcast producer was refused: {refusal}"));
        }
    }
    run_composition(acceptance, operations, steps, start, 1, context)
}
