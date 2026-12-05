//! A streamed weighted fit and a transported linear-Gaussian law.
//!
//! The file summary is weighted least squares of `y` on `[1, x1, x2]`. The transported
//! law sets `M = 1.5 + 0.5 X` and keeps `Y = -1 + 0.5 X + 3 M + 0.5 e`, so `do(X = 2)`
//! has mean 7.5 and variance 36.25.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::file_table::{
    CapacityControl, CapacityOptions, GaussianSummarySpec, TableFile, TableFileFormat,
    WriteOptions, summarize_weighted_gaussian, write_table_file,
};
use antecedent::analysis::mechanism_composition::{CompositionQueryWire, CompositionResultWire};
use antecedent::analysis::transported_mechanism::MechanismTransportDeclaration;
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismRefit, MechanismSource,
    StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_core::execution_facts::OutputRetention;
use antecedent_data::TabularData;
use antecedent_model::compile::MechanismSlot;
use antecedent_model::compose::{Domain, SelectionNodeDeclaration};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

/// Weighted normal equations of `[1, x1, x2]`, solved here and not by the library.
fn weighted_coefficients(x1: &[f64], x2: &[f64], w: &[f64], y: &[f64]) -> [f64; 3] {
    let mut a = [[0.0; 3]; 3];
    let mut b = [0.0; 3];
    for i in 0..y.len() {
        let row = [1.0, x1[i], x2[i]];
        for r in 0..3 {
            b[r] += w[i] * row[r] * y[i];
            for c in 0..3 {
                a[r][c] += w[i] * row[r] * row[c];
            }
        }
    }
    for p in 0..3 {
        let pivot = (p..3).max_by(|&u, &v| a[u][p].abs().total_cmp(&a[v][p].abs())).unwrap();
        a.swap(p, pivot);
        b.swap(p, pivot);
        for r in (p + 1)..3 {
            let factor = a[r][p] / a[p][p];
            for c in p..3 {
                a[r][c] -= factor * a[p][c];
            }
            b[r] -= factor * b[p];
        }
    }
    let mut beta = [0.0; 3];
    for r in (0..3).rev() {
        let tail = ((r + 1)..3).map(|c| a[r][c] * beta[c]).sum::<f64>();
        beta[r] = (b[r] - tail) / a[r][r];
    }
    beta
}

#[doc = "antecedent-measurement-group 2116 once"]
#[doc = "antecedent-measurement-assay capability:associational.file_weighted_gaussian data.file_weighted_gaussian.point.1 cov.weighted_gaussian.not_applicable.frequentist.none.l95.weighted_gaussian_matches_the_normal_equations.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weighted_gaussian_matches_the_normal_equations() {
    let x1 = [0.0, 1.0, 0.0, 1.0];
    let x2 = [0.0, 0.0, 1.0, 1.0];
    let w = [1.0, 1.0, 1.0, 4.0];
    let y = [1.0, 3.0, 2.0, 0.0];
    let data = TabularData::from_f64_columns([
        ("x1", &x1[..]),
        ("x2", &x2[..]),
        ("w", &w[..]),
        ("y", &y[..]),
    ])
    .unwrap();
    let path =
        std::env::temp_dir().join(format!("antecedent-weighted-{}.parquet", std::process::id()));
    write_table_file(&path, TableFileFormat::Parquet, &data, WriteOptions { rows_per_group: 4 })
        .unwrap();
    let table = TableFile::open(&path).unwrap();
    let mut spec = GaussianSummarySpec::new(vec!["x1".into(), "x2".into()], "y");
    spec.weight = Some("w".into());
    let summary = summarize_weighted_gaussian(
        &table,
        &spec,
        CapacityControl::Glm,
        &CapacityOptions::new(4, 1 << 20, OutputRetention::SummaryOnly),
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    let _ = std::fs::remove_file(&path);
    let streamed = summary.output.into_resident().unwrap();
    let want = weighted_coefficients(&x1, &x2, &w, &y);
    let got = [streamed.coefficients[0], streamed.coefficients[1], streamed.coefficients[2]];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-8), "{got:?} vs {want:?}");
    score(
        "associational.file_weighted_gaussian",
        "weighted_gaussian_matches_the_normal_equations",
        "data.file_weighted_gaussian.point.1",
        "WeightedGaussian",
        &got,
    );
}

fn quantity(variable: &str) -> ScientificQuantity {
    let role = match variable {
        "X" => QuantityRole::Treatment,
        "M" => QuantityRole::Mediator,
        _ => QuantityRole::Outcome,
    };
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role,
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn linear(variable: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismInput {
    let names: Vec<&str> = parents.iter().map(|(name, _)| *name).collect();
    let slot = MechanismSlot::LinearGaussian {
        intercept,
        coeffs: Arc::from(parents.iter().map(|(_, coefficient)| *coefficient).collect::<Vec<_>>()),
        sigma,
    };
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: names.iter().copied().map(quantity).collect(),
            conditioning_variable_ids: names.iter().map(|name| (*name).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::from_fitted_slot(&slot, &names).unwrap(),
        output_support: Domain::Real,
        parent_domains: names.iter().map(|name| ((*name).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

#[doc = "antecedent-measurement-group 2117 once"]
#[doc = "antecedent-measurement-assay capability:structural.fitted_mechanism_query transport.fitted_mechanism_query.values.1 cov.fitted_mechanism.not_applicable.frequentist.none.l95.fitted_mechanism_matches_the_transported_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn fitted_mechanism_matches_the_transported_law() {
    let mechanisms = vec![
        linear("X", 1.0, 2.0, &[]),
        linear("M", 0.5, 1.0, &[("X", 2.0)]),
        linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ];
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    let ctx = ExecutionContext::for_tests(1);
    let source = StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: false,
        },
        &ctx,
    )
    .unwrap();
    let transported = source
        .transport_compiled(
            &MechanismTransportDeclaration {
                target_population_id: "clinic_b".into(),
                target_regime_id: "observational".into(),
                selection_nodes: vec![SelectionNodeDeclaration {
                    name: "S".into(),
                    points_into: vec!["M".into()],
                }],
                target_refits: vec![MechanismRefit {
                    variable_id: "M".into(),
                    source: MechanismSource::FittedLinear {
                        intercept: 1.5,
                        sigma: 2.0,
                        coefficients: vec![("X".into(), 0.5)],
                    },
                    artifact_id: "fit:M:target".into(),
                    evidence_id: "data:M:target".into(),
                    uncertainty: None,
                }],
                invariances: Vec::new(),
                dependence: DependenceInput::Unknown,
            },
            &ctx,
        )
        .unwrap();
    let exported = transported
        .export(
            CompositionQueryWire::GaussianInterventionLaw {
                interventions: vec![("X".into(), 2.0)],
                outcome: "Y".into(),
            },
            &ctx,
        )
        .unwrap();
    let CompositionResultWire::GaussianLaw { mean_bits, variance_bits, .. } = &exported.result
    else {
        panic!("the query asks for the Gaussian law");
    };
    let mean = f64::from_bits(*mean_bits);
    let variance = f64::from_bits(*variance_bits);
    let mediator = 1.5 + 0.5 * 2.0;
    let want_mean = -1.0 + 0.5 * 2.0 + 3.0 * mediator;
    let want_variance = 3.0 * 3.0 * (2.0 * 2.0) + 0.5 * 0.5;
    assert!((mean - want_mean).abs() < 1e-9 && (variance - want_variance).abs() < 1e-9);
    score(
        "structural.fitted_mechanism_query",
        "fitted_mechanism_matches_the_transported_law",
        "transport.fitted_mechanism_query.values.1",
        "FittedMechanism",
        &[mean, variance],
    );
}
