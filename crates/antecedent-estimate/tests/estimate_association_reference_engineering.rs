//! Engineering tests of the surface `estimate_association_reference.rs` covers. `estimate_association_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    AssociationFunctional, AssociationMeasure, AssociationOutcome, AssociationQuery,
    CategoryDomainId, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
    SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    CategoricalColumn, CategoryCode, CategoryDomain, CategoryLevel, Float64Column, OwnedColumn,
    OwnedColumnarStorage, UnknownCategoryPolicy, ValidityBitmap,
};
use antecedent_estimate::{
    AssociationEstimate, AssociationEstimator, BayesianSettings, Modality,
    select_analysis,
};
use serde_json::Value;

const SEED: u64 = 17;

fn reference() -> Value {
    serde_json::from_str(include_str!("oracle_data/estimate_association_reference.json")).unwrap()
}

// ---------------------------------------------------------------------------------- data
enum Col {
    Num(Vec<f64>),
    Cat { codes: Vec<u32>, labels: Vec<String>, reference: Option<u32> },
}

fn parse_col(v: &Value) -> Col {
    if let Some(array) = v.as_array() {
        return Col::Num(array.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect());
    }
    Col::Cat {
        codes: v["codes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| u32::try_from(x.as_u64().unwrap()).expect("fixture value fits"))
            .collect(),
        labels: v["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_owned())
            .collect(),
        reference: v["reference"].as_u64().map(|x| u32::try_from(x).expect("fixture value fits")),
    }
}

/// Storage of the columns in order; the second field of each entry is the schema type.
fn storage(columns: &[(String, ValueType, Col)]) -> OwnedColumnarStorage {
    let mut builder = CausalSchemaBuilder::new();
    let mut built = Vec::new();
    let n = match &columns[0].2 {
        Col::Num(v) => v.len(),
        Col::Cat { codes, .. } => codes.len(),
    };
    for (i, (name, value_type, col)) in columns.iter().enumerate() {
        let id = VariableId::from_raw(u32::try_from(i).unwrap());
        let domain = matches!(col, Col::Cat { .. })
            .then(|| CategoryDomainId::from_raw(u32::try_from(i).unwrap() + 1));
        builder
            .add_variable(
                name.as_str(),
                value_type.clone(),
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                domain,
                MeasurementSpec::default(),
            )
            .unwrap();
        built.push(match col {
            Col::Num(values) => {
                let cleaned: Vec<f64> = values.clone();
                OwnedColumn::Float64(
                    Float64Column::new(id, Arc::from(cleaned), ValidityBitmap::all_valid(n))
                        .unwrap(),
                )
            }
            Col::Cat { codes, labels, reference } => {
                let domain = CategoryDomain::try_new(
                    CategoryDomainId::from_raw(u32::try_from(i).unwrap() + 1),
                    labels
                        .iter()
                        .map(|l| CategoryLevel { label: Arc::from(l.as_str()) })
                        .collect::<Vec<_>>(),
                    false,
                    reference.map(CategoryCode::from_raw),
                    UnknownCategoryPolicy::Fail,
                )
                .unwrap();
                OwnedColumn::Categorical(
                    CategoricalColumn::try_new(
                        id,
                        codes.iter().map(|c| CategoryCode::from_raw(*c)).collect::<Vec<_>>(),
                        ValidityBitmap::all_valid(n),
                        Arc::new(domain),
                    )
                    .unwrap(),
                )
            }
        });
    }
    OwnedColumnarStorage::try_new(builder.build().unwrap(), built, None, None).unwrap()
}

// ---------------------------------------------------------------------------------- selection
#[test]
fn the_selection_rule_matches_its_documented_decision_table() {
    let reference = reference();
    for spec in reference["selection"].as_array().unwrap() {
        let name = spec["name"].as_str().unwrap();
        let mut columns: Vec<(String, ValueType, Col)> = Vec::new();
        let typed = |label: &str, c: &Value| -> (String, ValueType, Col) {
            let kind = c["type"].as_str().unwrap();
            let value_type = match kind {
                "continuous" => ValueType::Continuous,
                "binary" => ValueType::Binary,
                "count" => ValueType::Count,
                "unspecified" => ValueType::Unspecified,
                "categorical" => ValueType::Categorical,
                "ordinal" => ValueType::Ordinal,
                other => panic!("{other}"),
            };
            (label.to_owned(), value_type, parse_col(&c["values"]))
        };
        columns.push(typed("y", &spec["outcome"]));
        let mut predictors = Vec::new();
        let mut conditioning = Vec::new();
        for (i, c) in spec["predictors"].as_array().unwrap().iter().enumerate() {
            columns.push(typed(&format!("p{i}"), c));
            predictors.push(VariableId::from_raw(u32::try_from(columns.len() - 1).unwrap()));
        }
        for (i, c) in spec["conditioning"].as_array().unwrap().iter().enumerate() {
            columns.push(typed(&format!("c{i}"), c));
            conditioning.push(VariableId::from_raw(u32::try_from(columns.len() - 1).unwrap()));
        }
        let functional = match spec["functional"].as_str().unwrap() {
            "auto" => AssociationFunctional::Auto,
            "conditional" => AssociationFunctional::Conditional,
            "coefficients" => AssociationFunctional::Coefficients,
            "pearson" => AssociationFunctional::Measure(AssociationMeasure::Pearson),
            "distance" => AssociationFunctional::Measure(AssociationMeasure::Distance),
            _ => AssociationFunctional::Predictive { folds: 5 },
        };
        let scale = match spec["scale"].as_str().unwrap() {
            "schema" => AssociationOutcome::Schema,
            "continuous" => AssociationOutcome::Continuous,
            "binary" => AssociationOutcome::Binary,
            _ => AssociationOutcome::Count,
        };
        let query = AssociationQuery::new(VariableId::from_raw(0), predictors)
            .with_conditioning(conditioning)
            .with_functional(functional)
            .with_outcome_scale(scale);
        let storage = storage(&columns);
        let got = select_analysis(&storage, &query, Modality::CrossSection);
        let want = &spec["expect"];
        if want["refused"] == true {
            assert!(got.is_err(), "{name}: should be refused");
            continue;
        }
        let selection = got.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            format!("{:?}", selection.analysis),
            want["analysis"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:?}", selection.outcome_kind),
            want["kind"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(selection.outcome_source, want["source"].as_str().unwrap(), "{name}");
    }
}

// ---------------------------------------------------------------------------------- refusals
fn run(
    columns: &[(&str, Vec<f64>)],
    outcome: u32,
    predictors: &[u32],
    functional: AssociationFunctional,
    scale: AssociationOutcome,
    weight: Option<u32>,
    estimator: &AssociationEstimator,
) -> Result<AssociationEstimate, antecedent_estimate::EstimationError> {
    let cols: Vec<(String, ValueType, Col)> = columns
        .iter()
        .map(|(n, v)| ((*n).to_owned(), ValueType::Continuous, Col::Num(v.clone())))
        .collect();
    let mut query = AssociationQuery::new(
        VariableId::from_raw(outcome),
        predictors.iter().map(|p| VariableId::from_raw(*p)).collect::<Vec<_>>(),
    )
    .with_functional(functional)
    .with_outcome_scale(scale);
    if let Some(w) = weight {
        query = query.with_weight(VariableId::from_raw(w));
    }
    let storage = storage(&cols);
    let prepared = estimator.prepare(&storage, &query)?;
    estimator.estimate(&prepared, &ExecutionContext::for_tests(SEED))
}

fn code<T>(result: Result<T, antecedent_estimate::EstimationError>) -> &'static str {
    result.err().expect("should be refused").reason_code().unwrap_or("uncoded")
}

#[test]
#[allow(
    clippy::cast_sign_loss,
    reason = "the reference fixture preserves its exact values and bounded inputs"
)]
fn declarations_the_estimator_cannot_honour_are_refused_with_their_reason() {
    let n = 30;
    let x: Vec<f64> = (0..n).map(|i| f64::from(i) / 4.0).collect();
    let y: Vec<f64> = (0..n).map(|i| f64::from(i % 7) + f64::from(i) / 5.0).collect();
    let flat = vec![1.0; n as usize];
    let two = |a: &[f64]| ("x", a.to_vec());
    let cols = [("y", y.clone()), two(&x)];
    let coef = AssociationFunctional::Coefficients;
    let auto = AssociationOutcome::Schema;
    let freq = AssociationEstimator::new(Modality::CrossSection);
    // Fewer than twenty draws form no posterior interval.
    let few = AssociationEstimator::new(Modality::CrossSection)
        .with_bayesian(BayesianSettings { draws: 19, prior_scale: 1.0 });
    let weighted =
        [("y", y.clone()), two(&x), ("w", (0..n).map(|i| f64::from(i % 3 + 1)).collect())];
    assert_eq!(
        code(run(&weighted, 0, &[1], coef, auto, Some(2), &few)),
        "posterior_draws_below_supported"
    );
    // A Bayesian reading takes draws, not replicates.
    let both = AssociationEstimator::new(Modality::CrossSection)
        .with_bayesian(BayesianSettings { draws: 30, prior_scale: 1.0 })
        .with_bootstrap_replicates(30);
    assert_eq!(code(run(&cols, 0, &[1], coef, auto, None, &both)), "option_not_applicable");
    // The distance correlation has no weighted form.
    let distance = AssociationFunctional::Measure(AssociationMeasure::Distance);
    assert_eq!(
        code(run(&weighted, 0, &[1], distance, auto, Some(2), &freq)),
        "route_not_supported"
    );
    let bayes = AssociationEstimator::new(Modality::CrossSection)
        .with_bayesian(BayesianSettings { draws: 30, prior_scale: 1.0 });
    assert_eq!(code(run(&cols, 0, &[1], distance, auto, None, &bayes)), "route_not_supported");
    // Weights: negative is invalid, all zero is invalid.
    let negative = [("y", y.clone()), two(&x), ("w", vec![-1.0; n as usize])];
    assert_eq!(
        code(run(&negative, 0, &[1], coef, auto, Some(2), &freq)),
        "sampling_weights_invalid"
    );
    let zero = [("y", y.clone()), two(&x), ("w", vec![0.0; n as usize])];
    assert_eq!(code(run(&zero, 0, &[1], coef, auto, Some(2), &freq)), "sampling_weights_invalid");
    // A model with no residual degree of freedom, a duplicated column, a constant correlation.
    let tiny = [("y", vec![1.0, 2.0]), ("x", vec![0.0, 1.0])];
    assert_eq!(code(run(&tiny, 0, &[1], coef, auto, None, &freq)), "invalid_argument");
    let twin = [("y", y.clone()), two(&x), ("z", x.clone())];
    assert_eq!(code(run(&twin, 0, &[1, 2], coef, auto, None, &freq)), "design_rank_deficient");
    let pearson = AssociationFunctional::Measure(AssociationMeasure::Pearson);
    let constant = [("y", y.clone()), ("x", flat.clone())];
    assert_eq!(code(run(&constant, 0, &[1], pearson, auto, None, &freq)), "invalid_argument");
    // The distance correlation of a constant column is as undefined as the Pearson one: refused,
    // never reported as zero.
    assert_eq!(code(run(&constant, 0, &[1], distance, auto, None, &freq)), "invalid_argument");
    // Scale violations: a 0/1 outcome holding 2, a count holding a fraction.
    let not_binary =
        [("y", vec![0.0, 1.0, 2.0, 1.0, 0.0, 1.0]), ("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 7.0])];
    assert_eq!(
        code(run(&not_binary, 0, &[1], coef, AssociationOutcome::Binary, None, &freq)),
        "invalid_argument"
    );
    assert_eq!(
        code(run(&cols, 0, &[1], coef, AssociationOutcome::Count, None, &freq)),
        "invalid_argument"
    );
    // A perfectly separated outcome has no finite logistic fit.
    let separated = [
        ("y", (0..n).map(|i| f64::from(i >= 15)).collect()),
        ("x", (0..n).map(f64::from).collect()),
    ];
    assert_eq!(code(run(&separated, 0, &[1], coef, auto, None, &freq)), "design_rank_deficient");
    // The declared sampling design must be the one the modality can honour.
    let wrong = AssociationEstimator::new(Modality::CrossSection).with_sampling_design(
        antecedent_estimate::util::SamplingDeclaration::Declared(
            antecedent_core::DeclaredSamplingDesign::DependentTimeSeries,
        ),
    );
    assert_eq!(code(run(&cols, 0, &[1], coef, auto, None, &wrong)), "route_not_supported");
}

#[test]
fn predictors_crossing_into_too_many_strata_are_refused() {
    let rows = 5000_usize;
    let level = |div: usize| (0..rows).map(|i| ((i / div) % 17) as f64).collect::<Vec<f64>>();
    let columns = [
        ("y", (0..rows).map(|i| (i % 5) as f64).collect()),
        ("a", level(1)),
        ("b", level(17)),
        ("c", level(289)),
    ];
    let result = run(
        &columns,
        0,
        &[1, 2, 3],
        AssociationFunctional::Conditional,
        AssociationOutcome::Schema,
        None,
        &AssociationEstimator::new(Modality::CrossSection),
    );
    assert_eq!(code(result), "invalid_argument");
}

#[test]
fn the_reference_covers_every_branch_it_names() {
    let reference = reference();
    assert!(reference["cases"].as_array().unwrap().len() >= 29);
    assert!(reference["resampling"].as_array().unwrap().len() >= 24);
    assert!(reference["selection"].as_array().unwrap().len() >= 33);
}
