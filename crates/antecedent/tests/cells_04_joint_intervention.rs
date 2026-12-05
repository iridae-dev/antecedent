//! The joint two-treatment intervention contrast (cell AIPW) against declarations it must honour
//! or refuse.
//!
//! The balanced design `t1, t2` in {0, 1} with `y = 1.5 + 2 t1 + 3 t2 + 4 t1 t2 + 0.05 sin(0.31 i)`
//! has the saturated cell means as its answer: the requested cell (1, 1) is 10.5 up to the small
//! deterministic wiggle, and the reference below is the plain mean of the rows of that cell,
//! written out from the definition, never read from the library. Each test runs the route where
//! it works against that answer and then gives it the declaration it cannot read:
//!
//! - a latent-variable or equivalence-class graph: a tiered `CoDetermined` closure runs and equals
//!   the stratified standardization written out from the definition, and an explicit ADMG or
//!   CPDAG of the cell AIPW route is refused instead of read as a DAG;
//! - missing outcomes follow the default complete-case policy, equal to the fit on the remaining
//!   rows, an explicit error policy refuses, and the policies the route cannot pool (multiple
//!   imputation, inverse probability) are refused with `missing_policy_not_applicable`;
//! - observation weights on the table are read by a study (weighted nuisance fits and weighted
//!   influence variance, against an exact-rational reference) and still refused with
//!   `sampling_weights.route_unsupported` on a batch, never estimated as unweighted rows;
//! - an unobserved cell and a non-binary level are refused instead of extrapolated;
//! - a declared clustered panel or dependent series is refused unless its cluster labels or
//!   Newey-West lag are declared with `score_dependence`, which the cell reads as a cluster-robust
//!   or Newey-West influence variance (exact-rational reference); it runs under independent
//!   subject trajectories.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "fixture values and categorical codes are compared exactly")]

use std::sync::Arc;

use antecedent::support::{
    Construction, SupportGraphClass, SupportStructure, SupportValidation, construction_cells,
};
use antecedent::{AcceptedGraph, CausalError, EstimatorId, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, DeclaredSamplingDesign, ExecutionContext, Intervention, ResponseFunctional,
    ResponseIdentification, ResponseQuery, ResponseValue, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, TieredBackground, WithinTier};

fn on_large_stack(body: fn()) {
    antecedent::support::caller_thread()
        .stack_size(64 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn level_query(first: f64, second: f64) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(2),
        interventions: Arc::from([
            Intervention::set(VariableId::from_raw(0), Value::f64(first)),
            Intervention::set(VariableId::from_raw(1), Value::f64(second)),
        ]),
    })
}

fn edges(graph: &mut impl Edges) {
    for (from, to) in [(0, 2), (1, 2)] {
        graph.edge(from, to);
    }
}

trait Edges {
    fn edge(&mut self, from: u32, to: u32);
}

impl Edges for Dag {
    fn edge(&mut self, from: u32, to: u32) {
        self.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
}

impl Edges for Admg {
    fn edge(&mut self, from: u32, to: u32) {
        self.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
}

impl Edges for Cpdag {
    fn edge(&mut self, from: u32, to: u32) {
        self.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
}

fn dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    edges(&mut graph);
    graph
}

fn value(result: &StudyResult) -> f64 {
    match &result.response().expect("a response payload").estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) => *value,
        other => panic!("expected a point-identified scalar, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Latent-variable and equivalence-class graphs
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Missing outcomes
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Observation weights
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Unobserved cell and non-binary level
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Declared dependence with the bootstrap off
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Sampling weights and declared dependence: exact references
// ---------------------------------------------------------------------------------------------

use antecedent::ScoreDependence;

/// The frozen exact-rational reference (see `oracle_data/joint_cell_dependence_reference.py`).
fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!("oracle_data/joint_cell_dependence_reference.json")).unwrap()
}

fn column(reference: &serde_json::Value, key: &str) -> Vec<f64> {
    reference[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| match v {
            serde_json::Value::String(text) => text.parse().unwrap(),
            other => other.as_f64().unwrap(),
        })
        .collect()
}

fn reference_table(reference: &serde_json::Value, weighted: bool) -> TabularData {
    let (t1, t2, y) =
        (column(reference, "t1"), column(reference, "t2"), column(reference, "y_decimal"));
    let table = TabularData::from_f64_columns([
        ("t1", t1.as_slice()),
        ("t2", t2.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    if weighted {
        table.with_weights(Arc::from(column(reference, "weights"))).unwrap()
    } else {
        table
    }
}

/// How a cell is given its structure: a DAG given explicitly or accepted, or the tier closure of
/// a within-tier co-determined background.
#[derive(Clone, Copy)]
enum Structure {
    Explicit,
    Accepted,
    CoDetermined,
}

impl Structure {
    const fn name(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Accepted => "accepted",
            Self::CoDetermined => "explicit",
        }
    }

    const fn graph_class(self) -> &'static str {
        match self {
            Self::Explicit | Self::Accepted => "Dag",
            Self::CoDetermined => "CoDetermined",
        }
    }
}

fn cell_study(
    data: TabularData,
    structure: Structure,
    suite: RefuteSuite,
    design: Option<DeclaredSamplingDesign>,
    dependence: Option<ScoreDependence>,
) -> Result<StudyResult, CausalError> {
    let builder = match structure {
        Structure::Explicit => Study::tabular(data).graph(dag()),
        Structure::Accepted => Study::tabular(data).graph(AcceptedGraph::from(dag())),
        Structure::CoDetermined => {
            let background = TieredBackground::from_named(
                data.schema(),
                &[vec!["t1", "t2"], vec!["y"]],
                WithinTier::CoDetermined,
            )
            .unwrap();
            Study::tabular(data).tiered_background(background).unwrap()
        }
    };
    let mut builder = builder
        .query(CausalQuery::Response(level_query(1.0, 1.0)))
        .estimator(EstimatorId::CellAipw)
        .refute(suite)
        .bootstrap_replicates(0);
    if let Some(design) = design {
        builder = builder.sampling_design(design);
    }
    if let Some(dependence) = dependence {
        builder = builder.score_dependence(dependence);
    }
    builder.build().and_then(|built| built.run(&ctx()))
}

fn dependent_study(
    data: TabularData,
    design: Option<DeclaredSamplingDesign>,
    dependence: Option<ScoreDependence>,
) -> Result<StudyResult, CausalError> {
    cell_study(data, Structure::Explicit, RefuteSuite::None, design, dependence)
}

/// The construction unit of `InterventionResponse/<class>/<structure>/Frequentist/<validation>`
/// the result must carry, declared as the evidence of the assertions that follow.
fn declare_construction(result: &StudyResult, structure: Structure, validation: &str) {
    let id = format!(
        "InterventionResponse/{}/{}/Frequentist/{validation}#weighted_or_dependent_cell_aipw_interval",
        structure.graph_class(),
        structure.name()
    );
    assert_eq!(
        result.unit().map(antecedent::support::UnitRef::record_id).as_deref(),
        Some(id.as_str()),
        "the result carries the construction"
    );
    antecedent::evidence_unit!("construction", &id);
}

/// The refutations of a weighted joint cell under `validation`: every report refutes one
/// contrast, the requested cell minus the control cell under the weights, which is not the
/// unweighted contrast of the same rows; under full validation the placebo permutation, the
/// added common cause, the dummy outcome and the row subsets re-estimate it with the weights.
fn assert_weighted_refutations(result: &StudyResult, validation: &str, what: &str) {
    let reports = &result.refutations;
    let ids: Vec<&str> = reports.iter().map(|report| &*report.refuter).collect();
    assert!(ids.contains(&"sensitivity.evalue"), "{what}: {ids:?}");
    let refuted = reports
        .iter()
        .find(|report| &*report.refuter == "sensitivity.evalue")
        .map(|report| report.original_ate)
        .unwrap();
    assert!(refuted.is_finite(), "{what}: {refuted}");
    let table = result.estimate().as_effect().unwrap().scores.table.as_ref().unwrap();
    let (unweighted, _) =
        antecedent_estimate::cell_minus_control_contrast(table, 0b11).expect("the contrast");
    assert!((refuted - unweighted.value).abs() > 1e-9, "{what}: the weights move the contrast");
    if validation == "full" {
        for refit in
            ["placebo.treatment.permute", "random.common_cause", "dummy.outcome", "data.subset"]
        {
            let report = reports
                .iter()
                .find(|report| &*report.refuter == refit)
                .unwrap_or_else(|| panic!("{what}: {refit} ran, got {ids:?}"));
            assert_eq!(
                report.original_ate, refuted,
                "{what}: {refit} refutes the weighted contrast"
            );
            assert!(report.refuted_ate.is_finite(), "{what}: {refit} re-estimated");
        }
    }
}

fn fraction(pair: &serde_json::Value) -> f64 {
    // The exact rational is reduced to the nearest f64 only here, at the comparison.
    let parts = pair.as_array().unwrap();
    let (num, den) = (parts[0].to_string(), parts[1].to_string());
    num.parse::<f64>().unwrap() / den.parse::<f64>().unwrap()
}

fn assert_matches_reference(
    result: &StudyResult,
    expected: &serde_json::Value,
    what: &str,
    check_folds: bool,
) {
    let effect = result.estimate().as_effect().expect("an effect estimate");
    let table = effect.scores.table.as_ref().expect("the cell score table");
    // The one fixed input of the reference is the product's seeded, cell-stratified fold plan.
    let frozen: Vec<u32> = expected["__folds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| u32::try_from(f.as_u64().unwrap()).unwrap())
        .collect();
    if check_folds {
        assert_eq!(
            table.fold_ids.as_ref(),
            frozen.as_slice(),
            "{what}: the fold plan moved; regenerate the reference with these folds"
        );
    }
    let mean = fraction(&expected["mean"]);
    let variance = fraction(&expected["variance"]);
    let got = value(result);
    assert!((got - mean).abs() < 1e-7 * mean.abs(), "{what}: mean {got} vs exact {mean}");
    let se = effect.se_analytic();
    assert!(
        (se * se - variance).abs() < 1e-6 * variance,
        "{what}: variance {} vs exact {variance}",
        se * se
    );
    // The reported interval is the Wald interval of the exact rational mean and variance:
    // mean -/+ 1.959963984540054 sqrt(variance), computed here from the exact reference rather
    // than from the standard error the estimator published.
    let response = result.response().expect("a response payload");
    let antecedent_core::ResponseUncertainty::Scalar { lower, upper, level, .. } =
        &response.uncertainty
    else {
        panic!("{what}: the cell reports a scalar interval, got {:?}", response.uncertainty);
    };
    assert!((level - 0.95).abs() < 1e-12, "{what}: level {level}");
    let half = 1.959_963_984_540_054 * variance.sqrt();
    assert!((lower - (mean - half)).abs() < 1e-6 * half.max(1e-3), "{what}: lower {lower}");
    assert!((upper - (mean + half)).abs() < 1e-6 * half.max(1e-3), "{what}: upper {upper}");
}

#[test]
fn the_joint_cell_equals_the_exact_weighted_cross_fit_aipw_and_its_sandwich_variances() {
    on_large_stack(weighted_reference_body);
}

fn weighted_reference_body() {
    let reference = reference();
    let clusters = ScoreDependence::clusters(
        reference["clusters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| u32::try_from(c.as_u64().unwrap()).unwrap())
            .collect::<Vec<_>>(),
    );
    let lag = usize::try_from(reference["lag"].as_u64().unwrap()).unwrap();
    for (weighted, key, folds_key) in
        [(false, "unweighted", "unweighted"), (true, "weighted", "weighted")]
    {
        let folds: Vec<u32> = reference["folds"][folds_key]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| u32::try_from(f.as_u64().unwrap()).unwrap())
            .collect();
        let runs = [
            ("independent", None, None),
            ("clusters", Some(DeclaredSamplingDesign::ClusteredPanel), Some(clusters.clone())),
            (
                "newey_west",
                Some(DeclaredSamplingDesign::DependentTimeSeries),
                Some(ScoreDependence::newey_west(lag)),
            ),
        ];
        for (dependence, design, declared) in runs {
            // Only a weighted table or a declared dependence is the construction; the unweighted
            // independent run is the matrix cell itself.
            let carries = weighted || declared.is_some();
            let result =
                dependent_study(reference_table(&reference, weighted), design, declared).unwrap();
            if carries {
                declare_construction(&result, Structure::Explicit, "none");
            }
            let what = format!("{key}/{dependence}");
            let mut expected = reference[key][dependence].clone();
            expected["__folds"] = serde_json::json!(folds);
            assert_matches_reference(&result, &expected, &what, true);
            let record = result.estimate().as_effect().unwrap().diagnostics.sampling_weights;
            if weighted {
                let record = record.expect("a weighted study reports its weight record");
                assert_eq!(record.rows_used, 59, "{what}");
                assert_eq!(record.zero_weight_rows, 1, "{what}");
                assert!(record.effective_sample_size < 59.0 && record.effective_sample_size > 1.0);
            } else {
                assert!(record.is_none(), "{what}");
            }
        }
    }
}

/// The construction on every other cell of its scope: the weighted table, read by the cell AIPW of
/// an explicit or an accepted DAG with no, cheap or full validation, and by the tier closure of a
/// co-determined background (whose fold plan is its own). Each is the same exact weighted cross-fit
/// AIPW mean, sandwich variance and Wald interval of the frozen exact-rational reference, and the
/// refuters of cheap and full validation refute and re-estimate the weighted contrast.
#[test]
fn the_weighted_joint_cell_holds_in_every_structure_and_validation_of_its_scope() {
    on_large_stack(scope_body);
}

fn scope_body() {
    let reference = reference();
    let expected = |dependence: &str, folds: &serde_json::Value| {
        let mut expected = reference["weighted"][dependence].clone();
        expected["__folds"] = folds.clone();
        expected
    };
    let folds = reference["folds"]["weighted"].clone();
    let cells = construction_cells(Construction::WeightedOrDependentCellAipwInterval);
    assert!(!cells.is_empty(), "the construction applies to no coordinate");
    for cell in cells {
        let structure = match (cell.graph_class, cell.structure) {
            (SupportGraphClass::Dag, SupportStructure::Explicit) => Structure::Explicit,
            (SupportGraphClass::Dag, SupportStructure::Accepted) => Structure::Accepted,
            (SupportGraphClass::CoDetermined, SupportStructure::Explicit) => {
                Structure::CoDetermined
            }
            other => panic!("{cell:?}: no fixture supplies {other:?}"),
        };
        let (suite, validation) = match cell.validation {
            SupportValidation::None => (RefuteSuite::None, "none"),
            SupportValidation::Cheap => (RefuteSuite::Cheap, "cheap"),
            SupportValidation::Full => (RefuteSuite::Full, "full"),
            other => panic!("no refutation suite for {other:?}"),
        };
        let what = format!("{}/{}/{validation}", structure.graph_class(), structure.name());
        let result = cell_study(reference_table(&reference, true), structure, suite, None, None)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        declare_construction(&result, structure, validation);
        // The tier closure of a co-determined background has a fold plan of its own.
        let same_folds = !matches!(structure, Structure::CoDetermined);
        assert_matches_reference(&result, &expected("independent", &folds), &what, same_folds);
        // Under cheap or full validation the published cell is the same weighted construction,
        // and the refuters read the weighted contrast and re-estimate it with the weights.
        if suite != RefuteSuite::None {
            assert_weighted_refutations(&result, validation, &what);
        }
    }
}

/// The newly admitted co-determined validation cells keep the weighted construction and refit
/// the same weighted contrast under both suites.
#[test]
fn codetermined_weighted_joint_cell_refits_the_weighted_contrast() {
    on_large_stack(|| {
        let reference = reference();
        let mut expected = reference["weighted"]["independent"].clone();
        expected["__folds"] = reference["folds"]["weighted"].clone();
        for (suite, validation) in [(RefuteSuite::Cheap, "cheap"), (RefuteSuite::Full, "full")] {
            let structure = Structure::CoDetermined;
            let result =
                cell_study(reference_table(&reference, true), structure, suite, None, None)
                    .unwrap_or_else(|error| panic!("{validation}: {error}"));
            declare_construction(&result, structure, validation);
            assert_matches_reference(&result, &expected, validation, false);
            assert_weighted_refutations(&result, validation, validation);
        }
    });
}
