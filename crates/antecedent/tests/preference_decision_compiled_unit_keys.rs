//! Shared evidence between separately estimated outcomes, judged by where the rows came from
//! and by the units they observe.
//!
//! The value of an action is `benefit - harm_rate * harm - excess_weight * max(harm - cap, 0)`
//! (and, across three studies, minus a cost), so the decision needs one aligned law of the
//! outcomes and the evidence ledger must judge, at compile, which studies share observations.
//!
//! * Studies without declarations keep the table-content judgement and its encoding exactly.
//! * A study of a column projection declares the provenance of its source's rows, carried beside
//!   the table, and shares that table's rows with every other study of it, so different columns
//!   of the same rows are not distinct evidence; row selections taken with their provenance
//!   share exactly the rows they both took.
//! * Studies of different tables keyed in one identifier space are judged by the units they
//!   share, each unit counted once and masked rows excluded; keys in different spaces, or a key
//!   on one study only, leave the overlap unknown and are refused.
//! * Each overlapping pair gets its own chain factor, so across three studies only the pairs
//!   that share units need a declared block.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::preference_decision::{
    AcceptedPreferences, ActionInput, ActionKind, Attribute, CrossStudyCovariance,
    DecisionCriterion, OutcomeDependence, PreferenceAction, PreferenceContract,
    PreferenceContractParts, PreferenceEvaluationOptions, PreferenceExpr, PreferenceParameter,
    PreferencePolicy, PreferenceRouteError, PreferenceSet, RowProvenance, SharedEvidence,
    StructuralPolicy, UnitKey, ValueModel, compile_preference_decision_across_studies,
    compile_preference_decision_with_shared_evidence, shape,
};
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study, StudyBuilder};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::reason_details::preference_compile;
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    SemanticDigest, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

const NAMESPACE: &str = "hospital_mrn";

fn wobble(i: u32, rate: f64) -> f64 {
    (f64::from(i) * rate).sin()
}

fn quantity(variable: &str, units: &str, dose: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "patients".into(),
        regime_id: format!("do(t={dose})"),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn parameters() -> PreferenceSet {
    PreferenceSet::new(
        vec![
            PreferenceParameter {
                id: "harm_rate".into(),
                units: "points/events".into(),
                lower: 0.1,
                upper: 0.3,
                assumption_id: "assumption.price_of_harm".into(),
            },
            PreferenceParameter {
                id: "excess_weight".into(),
                units: "points/events".into(),
                lower: 0.0,
                upper: 2.0,
                assumption_id: "assumption.weight_of_excess_harm".into(),
            },
        ],
        vec![],
    )
}

/// `benefit - harm_rate * harm - excess_weight * max(harm - 1.2, 0)`.
fn kinked() -> PreferenceExpr {
    PreferenceExpr::difference(
        PreferenceExpr::difference(
            PreferenceExpr::Attribute(0),
            PreferenceExpr::product(PreferenceExpr::Parameter(0), PreferenceExpr::Attribute(1)),
        ),
        PreferenceExpr::product(PreferenceExpr::Parameter(1), shape::excess(1, 1.2)),
    )
}

fn parts(actions: Vec<PreferenceAction>) -> PreferenceContractParts {
    PreferenceContractParts {
        actions,
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "patients".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
        preference_policy: PreferencePolicy::RequireInvariantBestAction,
    }
}

fn contract() -> PreferenceContract {
    let model = ValueModel {
        attributes: vec![
            Attribute { id: "benefit".into(), units: "points".into() },
            Attribute { id: "harm".into(), units: "events".into() },
        ],
        preferences: parameters(),
        value: kinked(),
        utility_units: "points".into(),
    };
    let action = |id: &str, dose: &str| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![
            ActionInput::Quantity(quantity("b", "points", dose)),
            ActionInput::Quantity(quantity("h", "events", dose)),
        ],
    };
    AcceptedPreferences::declared(model)
        .unwrap()
        .contract(parts(vec![action("high", "1.5"), action("low", "0.5")]))
}

fn dose_table(outcome: &str, rows: u32, (intercept, slope): (f64, f64), rate: f64) -> TabularData {
    let t: Vec<f64> = (0..rows).map(|i| 2.0 * f64::from(i) / f64::from(rows - 1)).collect();
    let y: Vec<f64> = (0..rows)
        .zip(&t)
        .map(|(i, dose)| intercept + slope * dose + 0.6 * wobble(i, rate))
        .collect();
    TabularData::from_f64_columns([("t", t.as_slice()), (outcome, y.as_slice())]).unwrap()
}

fn benefit_table() -> TabularData {
    dose_table("b", 200, (2.0, 1.2), 1.7)
}

fn harm_table() -> TabularData {
    dose_table("h", 200, (0.5, 0.5), 2.9)
}

/// One table holding `t`, `b` and `h` over the same 200 rows.
fn shared_table() -> TabularData {
    let rows = 200_u32;
    let t: Vec<f64> = (0..rows).map(|i| 2.0 * f64::from(i) / f64::from(rows - 1)).collect();
    let b: Vec<f64> =
        (0..rows).zip(&t).map(|(i, t)| 2.0 + 1.2 * t + 0.6 * wobble(i, 1.7)).collect();
    let h: Vec<f64> =
        (0..rows).zip(&t).map(|(i, t)| 0.5 + 0.5 * t + 0.6 * wobble(i, 2.9)).collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("b", b.as_slice()), ("h", h.as_slice())])
        .unwrap()
}

/// A Bayesian dose-response study of `outcome` over `variables` columns, before build.
fn dose_builder(data: &TabularData, variables: u32, outcome: u32) -> StudyBuilder {
    let mut graph = Dag::with_variables(variables);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(outcome)).unwrap();
    Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(outcome),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.5, 1.5])),
            ),
        })))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
}

fn study(data: &TabularData) -> Study {
    dose_builder(data, 2, 1).row_provenance(RowProvenance::of_table(data).unwrap()).build().unwrap()
}

/// A study of a two-column table whose rows observe the units `labels`.
fn keyed(data: &TabularData, namespace: &str, labels: Vec<String>) -> Study {
    dose_builder(data, 2, 1).unit_key(UnitKey::canonical_labels(namespace, labels)).build().unwrap()
}

fn patients(range: impl Iterator<Item = u32>) -> Vec<String> {
    range.map(|i| format!("text:p{i}")).collect()
}

fn distinct() -> OutcomeDependence {
    OutcomeDependence::DistinctEvidence { draws: 2000, seed: 7 }
}

fn shared(cross: Vec<CrossStudyCovariance>) -> SharedEvidence {
    SharedEvidence { draws: 2000, seed: 7, cross }
}

fn block(first: usize, second: usize) -> CrossStudyCovariance {
    CrossStudyCovariance { first, second, covariance: vec![1e-5; 4] }
}

fn refusal_of(error: &PreferenceRouteError) -> (&str, &str, Option<&str>) {
    let refusal = error.refusal().expect("a route refusal");
    (refusal.code, refusal.detail.as_str(), refusal.supplied.as_deref())
}

fn digest(table: &TabularData) -> String {
    SemanticDigest::from_bytes(table.storage().content_digest()).to_hex()
}

#[test]
fn projections_of_one_table_share_its_rows() {
    let ctx = ExecutionContext::for_tests(5);
    let source = shared_table();
    let (t, b, h) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
    let whole = RowProvenance::of_table(&source).unwrap();
    let (benefit, _) = source.project(&[t, b]).unwrap();
    let (harm, _) = source.project(&[t, h]).unwrap();
    let projected = |table: &TabularData, provenance: RowProvenance| {
        dose_builder(table, 2, 1).row_provenance(provenance).build().unwrap()
    };
    let same_rows = |first: &Study, second: &Study, shared: &str| {
        let refused = compile_preference_decision_across_studies(
            &[first, second],
            &contract(),
            distinct(),
            &ctx,
        )
        .unwrap_err();
        assert_eq!(
            refusal_of(&refused),
            ("evidence_double_counted", preference_compile::STUDIES_SHARE_EVIDENCE, Some(shared))
        );
    };
    let apart = |first: &Study, second: &Study| {
        let compiled = compile_preference_decision_across_studies(
            &[first, second],
            &contract(),
            distinct(),
            &ctx,
        );
        assert!(compiled.is_ok(), "{compiled:?}");
    };

    // The projections keep the source's provenance and share its 200 rows, with each other
    // and with a study of the source itself.
    let (first, second) = (projected(&benefit, whole.clone()), projected(&harm, whole.clone()));
    same_rows(&first, &second, "200 shared observations");
    same_rows(&dose_builder(&source, 3, 1).build().unwrap(), &second, "200 shared observations");
    let compiled = compile_preference_decision_with_shared_evidence(
        &[&first, &second],
        &contract(),
        &shared(vec![block(0, 1)]),
        &ctx,
    )
    .unwrap();
    let fact = compiled.joint_law().unwrap().fact();
    assert_eq!(fact.inputs()[0].factor(), digest(&source));
    assert_eq!(fact.inputs()[2].factor(), digest(&source));

    // The source named by its identity is the same judgement.
    let named = projected(&harm, RowProvenance::new(&digest(&source), None));
    same_rows(&first, &named, "200 shared observations");

    // Row selections share exactly the rows both took; disjoint selections are distinct.
    let rows_of = |rows: Vec<usize>, outcome: VariableId| {
        let (picked, provenance) = whole.select_rows(&source, &rows).unwrap();
        let (table, _) = picked.project(&[t, outcome]).unwrap();
        projected(&table, provenance)
    };
    let even = rows_of((0..200).step_by(2).collect(), b);
    let odd = rows_of((1..200).step_by(2).collect(), h);
    apart(&even, &odd);
    let early = rows_of((0..150).collect(), b);
    let late = rows_of((50..200).collect(), h);
    same_rows(&early, &late, "100 shared observations");

    // Selecting again composes onto the first source: rows 100..150 of the late selection are
    // rows 150..200 of the source, none of which the early selection took.
    let (late_rows, late_provenance) =
        whole.select_rows(&source, &(50..200).collect::<Vec<_>>()).unwrap();
    let (tail, tail_provenance) =
        late_provenance.select_rows(&late_rows, &(100..150).collect::<Vec<_>>()).unwrap();
    assert_eq!(tail_provenance.rows(), Some(&(150..200).collect::<Vec<u64>>()[..]));
    let (tail, _) = tail.project(&[t, h]).unwrap();
    apart(&early, &projected(&tail, tail_provenance));

    // Rows taken from other positions of the source are other observations.
    let elsewhere = RowProvenance::new(&digest(&source), Some((200..400).collect()));
    apart(&first, &projected(&harm, elsewhere));

    // A row index per row, of a named table.
    let short = RowProvenance::new(&digest(&source), Some(vec![0, 1, 2]));
    assert!(dose_builder(&harm, 2, 1).row_provenance(short).build().is_err());
    let blank = RowProvenance::new("  ", None);
    assert!(dose_builder(&harm, 2, 1).row_provenance(blank).build().is_err());

    use antecedent::analysis::{BoundStudy, ledger_of};
    let observations = |origin: &str, rows: &[u64]| {
        let (ledger, sources) = ledger_of(
            &[BoundStudy::rows_for_ledger(origin, rows)],
            &ExecutionContext::for_tests(1),
        )?;
        let source = ledger.sources().iter().find(|source| source.id == sources[0]).unwrap();
        Ok::<_, antecedent::analysis::PreferenceRouteError>(
            source.effective.known().expect("known observations").as_ref().to_vec(),
        )
    };
    assert_eq!(
        observations("table", &[1, 2, 3]).unwrap(),
        observations("table", &[3, 1, 2]).unwrap()
    );
    assert!(observations("table", &[1, 2, 3, 1]).is_err(), "a repeated row is refused");
    assert_ne!(observations("table", &[1, 2, 3]).unwrap(), observations("table", &[2, 3]).unwrap());
    assert_ne!(observations("table", &[1]).unwrap(), observations("other", &[1]).unwrap());
    assert_ne!(observations("ab", &[1]).unwrap(), observations("a", &[12]).unwrap());
}

#[test]
fn keyed_studies_of_different_tables_are_judged_by_the_units_they_share() {
    antecedent::evidence_unit!("capability", "propagation_chain.preference_attached_decision");
    let ctx = ExecutionContext::for_tests(7);
    let (benefit, harm) = (benefit_table(), harm_table());

    // 100 of the patients are in both tables.
    let first = keyed(&benefit, NAMESPACE, patients(0..200));
    let second = keyed(&harm, NAMESPACE, patients(100..300));
    let refused = compile_preference_decision_across_studies(
        &[&first, &second],
        &contract(),
        distinct(),
        &ctx,
    )
    .unwrap_err();
    assert_eq!(
        refusal_of(&refused),
        (
            "evidence_double_counted",
            preference_compile::STUDIES_SHARE_EVIDENCE,
            Some("100 shared units in namespace hospital_mrn")
        )
    );

    // A patient with several rows is one unit.
    let repeated =
        keyed(&benefit, NAMESPACE, (0..200).map(|i| format!("text:p{}", i / 2)).collect());
    let refused = compile_preference_decision_across_studies(
        &[&repeated, &keyed(&harm, NAMESPACE, patients(0..200))],
        &contract(),
        distinct(),
        &ctx,
    )
    .unwrap_err();
    assert_eq!(refusal_of(&refused).2, Some("100 shared units in namespace hospital_mrn"));

    // With the pair's block declared, the chain names the shared units on both studies.
    let compiled = compile_preference_decision_with_shared_evidence(
        &[&first, &second],
        &contract(),
        &shared(vec![block(0, 1)]),
        &ctx,
    )
    .unwrap();
    let fact = compiled.joint_law().unwrap().fact();
    let pair = fact.inputs()[0].factors().to_vec();
    assert_eq!(pair.len(), 1);
    assert!(pair[0].starts_with("shared_units:"), "{pair:?}");
    for input in fact.inputs() {
        assert_eq!(input.factors(), pair.as_slice());
        assert_eq!(input.basis(), "unit_key");
        assert_eq!(input.namespace(), Some(NAMESPACE));
    }
    let executed = compiled.execute(None, PreferenceEvaluationOptions::default(), &ctx).unwrap();
    assert!(executed.receipt.programs.contains(&fact.program()));

    // Patients seen by one table only: distinct evidence, each study naming its own units.
    let disjoint = keyed(&harm, NAMESPACE, patients(500..700));
    let compiled = compile_preference_decision_across_studies(
        &[&first, &disjoint],
        &contract(),
        distinct(),
        &ctx,
    )
    .unwrap();
    let fact = compiled.joint_law().unwrap().fact();
    assert!(fact.inputs()[0].factor().starts_with("units:"));
    assert_ne!(fact.inputs()[0].factor(), fact.inputs()[2].factor());
    // A keyed declaration is another declaration than the same tables judged by content.
    let unkeyed = compile_preference_decision_across_studies(
        &[&study(&benefit), &study(&harm)],
        &contract(),
        distinct(),
        &ctx,
    )
    .unwrap();
    assert_ne!(unkeyed.joint_law().unwrap().fact().declaration(), fact.declaration());
}
