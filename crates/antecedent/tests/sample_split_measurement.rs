//! Point records for the sample-split analysis effects whose fixtures already pin a value.
//!
//! The HC3 effect is the frozen rational reference. The HC1 and clustered effects are the
//! hand sandwiches in `sample_split_analysis_facade.rs`. Each tolerance is the one that
//! fixture already uses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::analysis::sample_split_analysis::{
    AnalysisEffectRequest, SplitRule, discover_on_split,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::{OwnedColumnarStorage, TableView, TabularData, ValidityBitmap};
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};
use serde_json::Value;

const LEVEL: f64 = 0.95;
const TEST: &str = "sample_split_effect_matches_the_fixture";
const ROWS: usize = 500;

#[allow(
    clippy::too_many_arguments,
    reason = "Each argument names one independent coordinate of the scored measurement cell."
)]
fn score_components(
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test: TEST, dgp, interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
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
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

fn rel_tol(want: f64) -> f64 {
    1e-9 * want.abs()
}

fn v(index: u32) -> VariableId {
    VariableId::from_raw(index)
}

fn doc() -> Value {
    serde_json::from_str(include_str!("oracle_data/sample_split_analysis_reference.json")).unwrap()
}

fn cells(column: &Value) -> Vec<f64> {
    column.as_array().unwrap().iter().map(|c| c.as_f64().unwrap_or(f64::NAN)).collect()
}

fn reference_contract(test: &str) -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..3).map(v).collect(),
        CiTestSpec::named(test),
        9,
    );
    contract.fdr = None;
    contract.constraints.alpha = 0.01;
    contract.constraints.max_cond_size = 2;
    contract
}

fn reference_request() -> AnalysisEffectRequest {
    AnalysisEffectRequest {
        treatment: v(0),
        outcome: v(2),
        adjustment: vec![v(1)],
        levels: (0.0, 1.0),
        clusters: None,
        level: 0.95,
    }
}

fn weighted_masked_table(doc: &Value) -> TabularData {
    let columns: Vec<Vec<f64>> = doc["columns"].as_array().unwrap().iter().map(cells).collect();
    let names = ["a", "b", "c", "d"];
    let plain =
        TabularData::from_f64_columns(names.iter().copied().zip(columns.iter().map(Vec::as_slice)))
            .unwrap();
    let keep: Vec<bool> =
        doc["mask"].as_array().unwrap().iter().map(|b| b.as_bool().unwrap()).collect();
    let mut bytes = vec![0u8; keep.len().div_ceil(8)];
    for (i, kept) in keep.iter().enumerate() {
        if *kept {
            bytes[i / 8] |= 1 << (i % 8);
        }
    }
    let weights: Vec<f64> =
        doc["weights"].as_array().unwrap().iter().map(|w| w.as_f64().unwrap()).collect();
    let storage = plain.storage();
    TabularData::new(
        OwnedColumnarStorage::try_new(
            storage.schema().clone(),
            storage.columns().to_vec(),
            Some(ValidityBitmap::from_bytes(bytes, keep.len()).unwrap()),
            Some(Arc::from(weights)),
        )
        .unwrap(),
    )
}

struct Lcg(u64);

impl Lcg {
    fn normal(&mut self) -> f64 {
        let mut unit = || {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (f64::from(u32::try_from(self.0 >> 40).unwrap()) + 0.5) / f64::from(1u32 << 24)
        };
        let (u, v) = (unit(), unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

fn generated_table(seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut x, mut y, mut z, mut row) = (vec![], vec![], vec![], vec![]);
    for i in 0..ROWS {
        let a = rng.normal();
        let b = 0.8 * a + 0.6 * rng.normal();
        let c = 0.8 * b + 0.6 * rng.normal();
        x.push(a);
        y.push(b);
        z.push(c);
        row.push(i as f64);
    }
    TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("row", row.as_slice()),
    ])
    .unwrap()
}

fn generated_contract(test: &str) -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..3).map(v).collect(),
        CiTestSpec::named(test),
        8_675,
    );
    contract.fdr = None;
    contract.constraints.alpha = 0.001;
    contract
}

fn weighted_slope(x: &[f64], y: &[f64], weights: &[f64], hc3: bool) -> (f64, f64) {
    let rows: Vec<usize> = (0..x.len()).filter(|&i| weights[i] > 0.0).collect();
    let n = rows.len() as f64;
    let scale = n / rows.iter().map(|&i| weights[i]).sum::<f64>();
    let w = |i: usize| weights[i] * scale;
    let (sw, sx, sxx, sy, sxy) = rows.iter().fold((0.0, 0.0, 0.0, 0.0, 0.0), |a, &i| {
        (
            a.0 + w(i),
            a.1 + w(i) * x[i],
            a.2 + w(i) * x[i] * x[i],
            a.3 + w(i) * y[i],
            a.4 + w(i) * x[i] * y[i],
        )
    });
    let det = sw * sxx - sx * sx;
    let slope = (sw * sxy - sx * sy) / det;
    let intercept = (sxx * sy - sx * sxy) / det;
    let inv = [[sxx / det, -sx / det], [-sx / det, sw / det]];
    let mut meat = [[0.0_f64; 2]; 2];
    for &i in &rows {
        let e = y[i] - intercept - slope * x[i];
        let design = [1.0, x[i]];
        let leverage = w(i)
            * (0..2)
                .map(|a| (0..2).map(|b| design[a] * inv[a][b] * design[b]).sum::<f64>())
                .sum::<f64>();
        let residual = if hc3 { e / (1.0 - leverage) } else { e };
        for a in 0..2 {
            for b in 0..2 {
                meat[a][b] += (w(i) * residual).powi(2) * design[a] * design[b];
            }
        }
    }
    let mut variance = 0.0;
    for a in 0..2 {
        for b in 0..2 {
            variance += inv[1][a] * meat[a][b] * inv[b][1];
        }
    }
    let correction = if hc3 { 1.0 } else { n / (n - 2.0) };
    (slope, (variance * correction).sqrt())
}

#[doc = "antecedent-measurement-group 1990 once"]
#[doc = "antecedent-measurement-assay capability:design_based.sample_split_effect_hc3 discovery.sample_split_analysis_effect_hc3.product.1 cov.hc3_effect.not_applicable.frequentist.none.l95.sample_split_effect_matches_the_fixture.v2_validation_not_applicable.hc3"]
#[doc = "antecedent-measurement-assay capability:design_based.sample_split_effect_hc1 discovery.sample_split_analysis_effect_hc1.product.1 cov.hc1_effect.not_applicable.frequentist.none.l95.sample_split_effect_matches_the_fixture.v2_validation_not_applicable.hc1"]
#[doc = "antecedent-measurement-assay capability:design_based.sample_split_effect_cluster discovery.sample_split_analysis_effect_cluster.product.1 cov.cluster_effect.not_applicable.frequentist.none.l95.sample_split_effect_matches_the_fixture.v2_validation_not_applicable.cluster"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[allow(
    clippy::doc_markdown,
    reason = "The measurement-assay doc attributes carry capability and coverage identifiers, not prose."
)]
#[allow(
    clippy::too_many_lines,
    reason = "One sequential measurement over the fixture's components that shares its locals."
)]
fn sample_split_effect_matches_the_fixture() {
    let doc = doc();
    let weighted_want = &doc["weighted"];
    let plain_want = &doc["unweighted"];
    let pins = [
        weighted_want["point"].as_f64().unwrap(),
        weighted_want["se"].as_f64().unwrap(),
        plain_want["point"].as_f64().unwrap(),
        plain_want["se"].as_f64().unwrap(),
    ];
    score_components(
        "hc3",
        "design_based.sample_split_effect_hc3",
        "discovery.sample_split_analysis_effect_hc3.product.1",
        "sample_split_reference",
        "Hc3Effect",
        70,
        || {
            let ctx = ExecutionContext::for_tests(9);
            let weighted = discover_on_split(
                &reference_contract("weighted_parcorr"),
                &weighted_masked_table(&doc),
                SplitRule::SeededPermutation { seed: 9, discovery_fraction: 0.5 },
                &ctx,
            )
            .unwrap();
            let weighted_effect =
                weighted.estimate_analysis_effect(&reference_request(), &ctx).unwrap();
            let plain_columns: Vec<Vec<f64>> =
                doc["unweighted"]["columns"].as_array().unwrap().iter().map(cells).collect();
            let plain = TabularData::from_f64_columns(
                ["a", "b", "c"].into_iter().zip(plain_columns.iter().map(Vec::as_slice)),
            )
            .unwrap();
            let plain_effect = discover_on_split(
                &reference_contract("parcorr"),
                &plain,
                SplitRule::SeededPermutation { seed: 9, discovery_fraction: 0.5 },
                &ctx,
            )
            .unwrap()
            .estimate_analysis_effect(&reference_request(), &ctx)
            .unwrap();
            vec![
                weighted_effect.effect,
                weighted_effect.standard_error,
                plain_effect.effect,
                plain_effect.standard_error,
            ]
        },
        &pins.map(|want| (want, rel_tol(want))),
    );

    let weights: Vec<f64> = (0..ROWS).map(|i| [0.0, 1.0, 2.5, 4.0][i % 4]).collect();
    let generated = generated_table(9);
    let storage = generated.storage();
    let weighted_rows = TabularData::new(
        OwnedColumnarStorage::try_new(
            storage.schema().clone(),
            storage.columns().to_vec(),
            None,
            Some(Arc::from(weights)),
        )
        .unwrap(),
    );
    let ctx = ExecutionContext::for_tests(8_675);
    let split = discover_on_split(
        &generated_contract("weighted_parcorr"),
        &weighted_rows,
        SplitRule::SeededPermutation { seed: 3, discovery_fraction: 0.4 },
        &ctx,
    )
    .unwrap();
    let request = AnalysisEffectRequest {
        treatment: v(0),
        outcome: v(1),
        adjustment: vec![],
        levels: (0.0, 1.0),
        clusters: None,
        level: 0.95,
    };
    let rows = split.analysis_rows();
    let x = rows.float64_values(v(0)).unwrap();
    let y = rows.float64_values(v(1)).unwrap();
    let (slope, se) = weighted_slope(&x, &y, split.analysis_weights().unwrap(), false);
    score_components(
        "hc1",
        "design_based.sample_split_effect_hc1",
        "discovery.sample_split_analysis_effect_hc1.product.1",
        "weighted_generated_table",
        "Hc1Effect",
        ROWS as u64,
        || {
            let ctx = ExecutionContext::for_tests(8_675);
            let weights: Vec<f64> = (0..ROWS).map(|i| [0.0, 1.0, 2.5, 4.0][i % 4]).collect();
            let generated = generated_table(9);
            let storage = generated.storage();
            let weighted_rows = TabularData::new(
                OwnedColumnarStorage::try_new(
                    storage.schema().clone(),
                    storage.columns().to_vec(),
                    None,
                    Some(Arc::from(weights)),
                )
                .unwrap(),
            );
            let hc1 = discover_on_split(
                &generated_contract("weighted_parcorr"),
                &weighted_rows,
                SplitRule::SeededPermutation { seed: 3, discovery_fraction: 0.4 },
                &ctx,
            )
            .unwrap()
            .estimate_analysis_effect_hc1(&request, &ctx)
            .unwrap();
            vec![hc1.effect, hc1.standard_error]
        },
        &[(slope, 1e-9), (se, 1e-9)],
    );

    let split = discover_on_split(
        &generated_contract("parcorr"),
        &generated_table(10),
        SplitRule::SeededPermutation { seed: 4, discovery_fraction: 0.4 },
        &ctx,
    )
    .unwrap();
    let x = split.analysis_rows().float64_values(v(0)).unwrap();
    let y = split.analysis_rows().float64_values(v(1)).unwrap();
    let groups: Vec<u32> = (0..x.len()).map(|i| u32::try_from(i % 10).unwrap()).collect();
    let n = x.len() as f64;
    let x_mean = x.iter().sum::<f64>() / n;
    let y_mean = y.iter().sum::<f64>() / n;
    let sxx = x.iter().map(|value| (value - x_mean).powi(2)).sum::<f64>();
    let slope = x.iter().zip(&y).map(|(x, y)| (x - x_mean) * (y - y_mean)).sum::<f64>() / sxx;
    let mut scores = [0.0_f64; 10];
    for ((x, y), group) in x.iter().zip(&y).zip(groups.iter().copied()) {
        let dx = x - x_mean;
        scores[group as usize] += dx * (y - y_mean - slope * dx);
    }
    let se = (10.0 / 9.0 * (n - 1.0) / (n - 2.0)
        * scores.iter().map(|score| score * score).sum::<f64>())
    .sqrt()
        / sxx;
    score_components(
        "cluster",
        "design_based.sample_split_effect_cluster",
        "discovery.sample_split_analysis_effect_cluster.product.1",
        "ten_groups",
        "ClusterEffect",
        ROWS as u64,
        || {
            let ctx = ExecutionContext::for_tests(8_675);
            let groups: Vec<u32> = (0..x.len()).map(|i| u32::try_from(i % 10).unwrap()).collect();
            let clustered = discover_on_split(
                &generated_contract("parcorr"),
                &generated_table(10),
                SplitRule::SeededPermutation { seed: 4, discovery_fraction: 0.4 },
                &ctx,
            )
            .unwrap()
            .estimate_analysis_effect(
                &AnalysisEffectRequest {
                    treatment: v(0),
                    outcome: v(1),
                    adjustment: vec![],
                    levels: (0.0, 1.0),
                    clusters: Some(groups),
                    level: 0.95,
                },
                &ctx,
            )
            .unwrap();
            vec![clustered.effect, clustered.standard_error]
        },
        &[(slope, 1e-9), (se, 1e-9)],
    );
}
