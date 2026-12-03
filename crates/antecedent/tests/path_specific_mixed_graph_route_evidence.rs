//! Coordinate-specific closure evidence for path-specific execution on a supplied ADMG, the
//! contemporaneous projection of a `TemporalAdmg`, a CPDAG and a PAG.
//!
//! Every expected value is read from `assurance/verification/conformance/estimate/path_specific_mixed_graphs`, where an
//! independent generator enumerates the noise cells of the structural models and evaluates the
//! cross-world assignment on each (no identification formula is involved); the retained tables are
//! the exact observed law.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::RetainedOperation;
use antecedent::{
    AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, StructureSource, Study,
};
use antecedent_contract::SlotAvailability;
use antecedent_core::{CausalQuery, ExecutionContext, PathSpecificEffectQuery, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, Cpdag, DenseNodeId, Pag, TemporalAdmg};
use antecedent_io::replay_analysis_result;
use serde_json::Value;

/// Posterior-mean tolerance around the enumerated truth on the retained tables.
const BAYESIAN_TOLERANCE: f64 = 2.0e-2;

fn pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/path_specific_mixed_graphs/expected.json"
    ))
    .unwrap()
}

fn expand(case: &Value) -> TabularData {
    let columns: Vec<&str> =
        case["columns"].as_array().unwrap().iter().map(|column| column.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in case["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (index, name) in columns.iter().enumerate() {
            values[index].extend(std::iter::repeat_n(cell[name].as_f64().unwrap(), count));
        }
    }
    // The rows are read in a fixed interleaved order, so that consecutive rows (the blocks a
    // TemporalAdmg draw weights together) do not follow the sorted cells of the table.
    let rows = values[0].len();
    let order: Vec<usize> = (0..rows).map(|row| (row * 97) % rows).collect();
    assert_eq!(order.iter().collect::<std::collections::BTreeSet<_>>().len(), rows);
    let shuffled: Vec<Vec<f64>> =
        values.iter().map(|column| order.iter().map(|&row| column[row]).collect()).collect();
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(&shuffled).map(|(name, values)| (*name, values.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn node(case: &Value, name: &str) -> u32 {
    let index = case["columns"]
        .as_array()
        .unwrap()
        .iter()
        .position(|column| column.as_str() == Some(name))
        .unwrap();
    u32::try_from(index).unwrap()
}

fn query(case: &Value) -> PathSpecificEffectQuery {
    let query = &case["query"];
    PathSpecificEffectQuery::binary(
        VariableId::from_raw(node(case, query["treatment"].as_str().unwrap())),
        VariableId::from_raw(node(case, query["outcome"].as_str().unwrap())),
    )
    .with_path_nodes(
        query["path_nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| VariableId::from_raw(node(case, name.as_str().unwrap())))
            .collect::<Vec<_>>(),
    )
    .with_max_len(4)
}

fn edges(case: &Value, graph: &Value, key: &str) -> Vec<(DenseNodeId, DenseNodeId)> {
    graph[key]
        .as_array()
        .map(|list| {
            list.iter()
                .map(|edge| {
                    (
                        DenseNodeId::from_raw(node(case, edge[0].as_str().unwrap())),
                        DenseNodeId::from_raw(node(case, edge[1].as_str().unwrap())),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn admg(case: &Value) -> Admg {
    let graph = &case["graph"];
    let mut admg =
        Admg::with_variables(u32::try_from(case["columns"].as_array().unwrap().len()).unwrap());
    for (from, to) in edges(case, graph, "directed_edges") {
        admg.insert_directed(from, to).unwrap();
    }
    for (left, right) in edges(case, graph, "bidirected_edges") {
        admg.insert_bidirected(left, right).unwrap();
    }
    admg
}

/// The Markovian graph with every edge oriented, as a class with a single completion.
fn compelled_cpdag(case: &Value) -> Cpdag {
    let mut cpdag =
        Cpdag::with_variables(u32::try_from(case["columns"].as_array().unwrap().len()).unwrap());
    for (from, to) in edges(case, &case["graph"], "directed_edges") {
        cpdag.insert_directed(from, to).unwrap();
    }
    cpdag
}

/// The Markovian graph with every mark decided: each edge out of the treatment and into the
/// outcome is visible because the root `w` points into the treatment.
fn decided_pag(case: &Value) -> Pag {
    let mut pag =
        Pag::with_variables(u32::try_from(case["columns"].as_array().unwrap().len()).unwrap());
    for (from, to) in edges(case, &case["graph"], "directed_edges") {
        pag.insert_directed(from, to).unwrap();
    }
    pag
}

fn rebind_estimate(
    prepared: &mut antecedent::PreparedStudy,
    data: TabularData,
    ctx: &ExecutionContext,
) -> Result<antecedent::StudyResult, antecedent::CausalError> {
    let branch = prepared.rebind_data(data, ctx)?.materialize(ctx)?;
    let result = branch.estimate_retained(ctx)?;
    *prepared = branch;
    Ok(result)
}

#[allow(clippy::too_many_lines, reason = "one function walks a coordinate's full lifecycle")]
fn verify_coordinate(
    coordinate: &str,
    class: &str,
    accepted: bool,
    bayesian: bool,
    validation: &str,
) {
    let fixture = pin();
    let case = match class {
        "Admg" | "TemporalAdmg" => &fixture["district_admg"],
        "Cpdag" | "Pag" => &fixture["routed_markov"],
        other => panic!("unexpected graph class {other}"),
    };
    // The validation states resample the table, so they run on the same law at 40 times the rows.
    let case = &if validation == "none" { case.clone() } else { scaled(case, 40) };
    let data = expand(case);
    let query = query(case);
    let ctx = ExecutionContext::for_tests(2_124);
    let suite = match validation {
        "none" => RefuteSuite::None,
        "cheap" => RefuteSuite::Cheap,
        "full" => RefuteSuite::Full,
        other => panic!("unexpected validation {other}"),
    };
    let base = Study::tabular(data.clone())
        .query(CausalQuery::PathSpecific(query.clone()))
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(100).prior_scale(10.0))
        } else {
            InferenceMode::Frequentist
        })
        .refute(suite)
        .bootstrap_replicates(0);
    let builder = match (class, accepted) {
        ("Admg", false) => base.graph(admg(case)),
        ("Admg", true) => base.graph(AcceptedGraph::from(admg(case))),
        ("TemporalAdmg", false) => {
            base.graph(TemporalAdmg::from_static_contemporaneous(&admg(case)).unwrap())
        }
        ("TemporalAdmg", true) => base.graph(AcceptedGraph::from(
            TemporalAdmg::from_static_contemporaneous(&admg(case)).unwrap(),
        )),
        ("Cpdag", false) => base.graph(compelled_cpdag(case)),
        ("Cpdag", true) => base.graph(AcceptedGraph::from(compelled_cpdag(case))),
        ("Pag", false) => base.graph(decided_pag(case)),
        ("Pag", true) => base.graph(AcceptedGraph::from(decided_pag(case))),
        _ => unreachable!(),
    };
    let study = builder.clone().build().unwrap_or_else(|error| panic!("{coordinate}: {error}"));
    let mut prepared = study.prepare(&ctx).unwrap_or_else(|error| panic!("{coordinate}: {error}"));
    drop(builder);
    drop(study);

    assert_eq!(prepared.query(), &CausalQuery::PathSpecific(query));
    assert_eq!(
        prepared.structure_source(),
        if accepted { StructureSource::Accepted } else { StructureSource::Explicit },
        "{coordinate} structure source"
    );
    assert_eq!(prepared.support_status(), Some(antecedent::CellStatus::Supported), "{coordinate}");
    let (contract, inspection_work) =
        antecedent_expr::execution_counts::count_static_work(|| prepared.contract().unwrap());
    assert_eq!(inspection_work.factor_builds, 0, "{coordinate}: contract scanned factors");
    assert_eq!(inspection_work.provider_bindings, 0, "{coordinate}: contract rebound providers");
    assert_eq!(contract.query_kind.as_ref(), "PathSpecificEffect", "{coordinate}");
    assert_eq!(contract.inference.as_ref(), if bayesian { "bayesian" } else { "frequentist" });
    match &contract.reasoning.support {
        SlotAvailability::Available(slot) => assert_eq!(
            slot.matrix_coordinate.as_deref(),
            Some(coordinate),
            "prepared handle must bind this exact coordinate"
        ),
        other => panic!("{coordinate} support unavailable: {other:?}"),
    }
    assert!(
        matches!(prepared.retained_operation(), RetainedOperation::StaticCrossWorld),
        "{coordinate} retains its static cross-world operation"
    );

    let result =
        prepared.estimate(&data, &ctx).unwrap_or_else(|error| panic!("{coordinate}: {error}"));
    let truth = case["truth"]["path_specific_effect"].as_f64().unwrap();
    let tolerance = if bayesian {
        assert!(
            BAYESIAN_TOLERANCE <= fixture["bayesian"]["posterior_mean_tolerance"].as_f64().unwrap()
        );
        BAYESIAN_TOLERANCE
    } else {
        fixture["frequentist"]["absolute_tolerance"].as_f64().unwrap()
    };
    assert!(
        (result.effect() - truth).abs() < tolerance,
        "{coordinate}: {} vs {truth}",
        result.effect()
    );
    assert_validation_states(coordinate, &result, truth, validation);
    // A discriminator: neither the total effect nor the unselected-path effect is the answer.
    let total = case["truth"]["total_effect"].as_f64().unwrap();
    assert!((result.effect() - total).abs() > 0.05, "{coordinate}: read the total effect");
    let refreshed = rebind_estimate(&mut prepared, data.clone(), &ctx).unwrap();
    assert_eq!(refreshed.effect().to_bits(), result.effect().to_bits(), "{coordinate} refresh");
    assert!(
        matches!(prepared.retained_operation(), RetainedOperation::StaticCrossWorld),
        "{coordinate} lost its operation on refresh"
    );

    let artifact = prepared
        .encode_contracted_result(&refreshed, &format!("path-specific-{coordinate}"), &ctx)
        .unwrap();
    let consumed = replay_analysis_result(&artifact).unwrap();
    assert_eq!(consumed.body.estimate, Some(refreshed.effect()), "{coordinate} artifact scalar");
}

/// The posterior-predictive reference law of a discrete outcome conditions on what the
/// estimator's own outcome fit reads. On the district ADMG the outcome has a parent (`b`) that
/// is not on the selected path: a reference conditioned on the treatment alone folds that
/// parent's path into the treatment slope, so the target recomputed on a draw of the reference
/// law is the total effect (0.25) and the check fails. Conditioned on the fit's cells, the
/// draws centre on the path-specific effect the data carry.
#[test]
fn path_specific_posterior_predictive_reference_keeps_a_non_path_parent_of_the_outcome() {
    let fixture = pin();
    let case = scaled(&fixture["district_admg"], 40);
    let data = expand(&case);
    let query = query(&case);
    let ctx = ExecutionContext::for_tests(2_124);
    let result = Study::tabular(data)
        .query(CausalQuery::PathSpecific(query))
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(100).prior_scale(10.0),
        ))
        .refute(RefuteSuite::Full)
        .bootstrap_replicates(0)
        .graph(admg(&case))
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let truth = case["truth"]["path_specific_effect"].as_f64().unwrap();
    let total = case["truth"]["total_effect"].as_f64().unwrap();
    let report = result
        .refutations
        .iter()
        .find(|report| report.refuter.as_ref() == "target.posterior_predictive")
        .expect("the full suite runs the posterior-predictive check");
    assert!(report.passed, "{:?}", report.failure_condition);
    for value in [report.original_ate, report.refuted_ate] {
        assert!((value - truth).abs() < 0.02, "{value} is not the path-specific effect {truth}");
        assert!((value - total).abs() > 0.05, "{value} is the total effect {total}");
    }
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_explicit_frequentist_none() {
    verify_coordinate(
        "PathSpecificEffect:Admg:explicit:Frequentist:none",
        "Admg",
        false,
        false,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_explicit_bayesian_none() {
    verify_coordinate(
        "PathSpecificEffect:Admg:explicit:Bayesian:none",
        "Admg",
        false,
        true,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/accepted/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_accepted_frequentist_none() {
    verify_coordinate(
        "PathSpecificEffect:Admg:accepted:Frequentist:none",
        "Admg",
        true,
        false,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/accepted/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_accepted_bayesian_none() {
    verify_coordinate("PathSpecificEffect:Admg:accepted:Bayesian:none", "Admg", true, true, "none");
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/explicit/Frequentist/none`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_explicit_frequentist_none() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:explicit:Frequentist:none",
        "TemporalAdmg",
        false,
        false,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/explicit/Bayesian/none`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_explicit_bayesian_none() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:explicit:Bayesian:none",
        "TemporalAdmg",
        false,
        true,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/accepted/Frequentist/none`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_accepted_frequentist_none() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:accepted:Frequentist:none",
        "TemporalAdmg",
        true,
        false,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/accepted/Bayesian/none`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_accepted_bayesian_none() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:accepted:Bayesian:none",
        "TemporalAdmg",
        true,
        true,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_explicit_frequentist_none() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:explicit:Frequentist:none",
        "Cpdag",
        false,
        false,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_explicit_bayesian_none() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:explicit:Bayesian:none",
        "Cpdag",
        false,
        true,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/accepted/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_accepted_frequentist_none() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:accepted:Frequentist:none",
        "Cpdag",
        true,
        false,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/accepted/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_accepted_bayesian_none() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:accepted:Bayesian:none",
        "Cpdag",
        true,
        true,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_explicit_frequentist_none() {
    verify_coordinate(
        "PathSpecificEffect:Pag:explicit:Frequentist:none",
        "Pag",
        false,
        false,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_explicit_bayesian_none() {
    verify_coordinate("PathSpecificEffect:Pag:explicit:Bayesian:none", "Pag", false, true, "none");
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/accepted/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_accepted_frequentist_none() {
    verify_coordinate(
        "PathSpecificEffect:Pag:accepted:Frequentist:none",
        "Pag",
        true,
        false,
        "none",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/accepted/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_accepted_bayesian_none() {
    verify_coordinate("PathSpecificEffect:Pag:accepted:Bayesian:none", "Pag", true, true, "none");
}

/// The case's table with every count multiplied by `scale`, the same law on more rows.
fn scaled(case: &Value, scale: u64) -> Value {
    let mut case = case.clone();
    for cell in case["contingency_table"].as_array_mut().unwrap() {
        let count = cell["count"].as_u64().unwrap();
        cell["count"] = Value::from(count * scale);
    }
    case
}

/// The refuter states of a validation suite against the enumerated truth: the placebos give the
/// null value and the stability refuters give the effect (the sensitivity grid is a diagnostic
/// the reference does not assert).
fn assert_validation_states(
    coordinate: &str,
    result: &antecedent::StudyResult,
    truth: f64,
    validation: &str,
) {
    if validation == "none" {
        assert!(result.refutations.is_empty(), "{coordinate}");
        return;
    }
    let names: Vec<&str> = result.refutations.iter().map(|r| r.refuter.as_ref()).collect();
    assert!(names.contains(&"target.placebo_treatment"), "{coordinate}: {names:?}");
    // The Bayesian functional-effect posterior is a Rubin bootstrap that reads no prior: its
    // prior sensitivity is reported not applicable, and its subset stability carries the check.
    let prior_not_applicable = result.diagnostics.iter().any(|d| {
        d.code.as_ref() == "refute.validator.not_applicable"
            && d.fields
                .iter()
                .any(|(k, v)| k.as_ref() == "reason" && v.as_ref() == "estimator_reads_no_prior")
    });
    assert!(
        names.iter().any(|n| n.ends_with("subset_stability")) || prior_not_applicable,
        "{coordinate}: {names:?}"
    );
    assert!(!names.iter().any(|n| n.ends_with("prior_sensitivity")), "{coordinate}: {names:?}");
    if validation == "full" {
        assert!(names.contains(&"target.placebo_outcome"), "{coordinate}: {names:?}");
    }
    for report in &result.refutations {
        let name = report.refuter.as_ref();
        if name.contains("cross_world_sensitivity") {
            continue;
        }
        assert!(report.passed, "{coordinate}: {name} {:?}", report.failure_condition);
        let expected = if name.contains("placebo") { 0.0 } else { truth };
        assert!(
            (report.refuted_ate - expected).abs() < 0.02,
            "{coordinate}: {name} {} vs {expected}",
            report.refuted_ate
        );
    }
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/explicit/Frequentist/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_explicit_frequentist_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Admg:explicit:Frequentist:cheap",
        "Admg",
        false,
        false,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/explicit/Frequentist/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_explicit_frequentist_full() {
    verify_coordinate(
        "PathSpecificEffect:Admg:explicit:Frequentist:full",
        "Admg",
        false,
        false,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/explicit/Bayesian/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_explicit_bayesian_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Admg:explicit:Bayesian:cheap",
        "Admg",
        false,
        true,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/explicit/Bayesian/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_explicit_bayesian_full() {
    verify_coordinate(
        "PathSpecificEffect:Admg:explicit:Bayesian:full",
        "Admg",
        false,
        true,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/accepted/Frequentist/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_accepted_frequentist_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Admg:accepted:Frequentist:cheap",
        "Admg",
        true,
        false,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/accepted/Frequentist/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_accepted_frequentist_full() {
    verify_coordinate(
        "PathSpecificEffect:Admg:accepted:Frequentist:full",
        "Admg",
        true,
        false,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/accepted/Bayesian/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_accepted_bayesian_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Admg:accepted:Bayesian:cheap",
        "Admg",
        true,
        true,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Admg/accepted/Bayesian/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_admg_accepted_bayesian_full() {
    verify_coordinate("PathSpecificEffect:Admg:accepted:Bayesian:full", "Admg", true, true, "full");
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/explicit/Frequentist/cheap`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_explicit_frequentist_cheap() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:explicit:Frequentist:cheap",
        "TemporalAdmg",
        false,
        false,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/explicit/Frequentist/full`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_explicit_frequentist_full() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:explicit:Frequentist:full",
        "TemporalAdmg",
        false,
        false,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/explicit/Bayesian/cheap`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_explicit_bayesian_cheap() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:explicit:Bayesian:cheap",
        "TemporalAdmg",
        false,
        true,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/explicit/Bayesian/full`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_explicit_bayesian_full() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:explicit:Bayesian:full",
        "TemporalAdmg",
        false,
        true,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/accepted/Frequentist/cheap`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_accepted_frequentist_cheap() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:accepted:Frequentist:cheap",
        "TemporalAdmg",
        true,
        false,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/accepted/Frequentist/full`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_accepted_frequentist_full() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:accepted:Frequentist:full",
        "TemporalAdmg",
        true,
        false,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/accepted/Bayesian/cheap`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_accepted_bayesian_cheap() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:accepted:Bayesian:cheap",
        "TemporalAdmg",
        true,
        true,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/TemporalAdmg/accepted/Bayesian/full`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn path_specific_temporal_admg_accepted_bayesian_full() {
    verify_coordinate(
        "PathSpecificEffect:TemporalAdmg:accepted:Bayesian:full",
        "TemporalAdmg",
        true,
        true,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/explicit/Frequentist/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_explicit_frequentist_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:explicit:Frequentist:cheap",
        "Cpdag",
        false,
        false,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/explicit/Frequentist/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_explicit_frequentist_full() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:explicit:Frequentist:full",
        "Cpdag",
        false,
        false,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/explicit/Bayesian/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_explicit_bayesian_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:explicit:Bayesian:cheap",
        "Cpdag",
        false,
        true,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/explicit/Bayesian/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_explicit_bayesian_full() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:explicit:Bayesian:full",
        "Cpdag",
        false,
        true,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/accepted/Frequentist/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_accepted_frequentist_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:accepted:Frequentist:cheap",
        "Cpdag",
        true,
        false,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/accepted/Frequentist/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_accepted_frequentist_full() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:accepted:Frequentist:full",
        "Cpdag",
        true,
        false,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/accepted/Bayesian/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_accepted_bayesian_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:accepted:Bayesian:cheap",
        "Cpdag",
        true,
        true,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Cpdag/accepted/Bayesian/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_cpdag_accepted_bayesian_full() {
    verify_coordinate(
        "PathSpecificEffect:Cpdag:accepted:Bayesian:full",
        "Cpdag",
        true,
        true,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/explicit/Frequentist/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_explicit_frequentist_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Pag:explicit:Frequentist:cheap",
        "Pag",
        false,
        false,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/explicit/Frequentist/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_explicit_frequentist_full() {
    verify_coordinate(
        "PathSpecificEffect:Pag:explicit:Frequentist:full",
        "Pag",
        false,
        false,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/explicit/Bayesian/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_explicit_bayesian_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Pag:explicit:Bayesian:cheap",
        "Pag",
        false,
        true,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/explicit/Bayesian/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_explicit_bayesian_full() {
    verify_coordinate("PathSpecificEffect:Pag:explicit:Bayesian:full", "Pag", false, true, "full");
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/accepted/Frequentist/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_accepted_frequentist_cheap() {
    verify_coordinate(
        "PathSpecificEffect:Pag:accepted:Frequentist:cheap",
        "Pag",
        true,
        false,
        "cheap",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/accepted/Frequentist/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_accepted_frequentist_full() {
    verify_coordinate(
        "PathSpecificEffect:Pag:accepted:Frequentist:full",
        "Pag",
        true,
        false,
        "full",
    );
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/accepted/Bayesian/cheap`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_accepted_bayesian_cheap() {
    verify_coordinate("PathSpecificEffect:Pag:accepted:Bayesian:cheap", "Pag", true, true, "cheap");
}

/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Pag/accepted/Bayesian/full`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn path_specific_pag_accepted_bayesian_full() {
    verify_coordinate("PathSpecificEffect:Pag:accepted:Bayesian:full", "Pag", true, true, "full");
}
