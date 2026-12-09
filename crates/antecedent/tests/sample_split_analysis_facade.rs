//! Discovery followed by analysis on a row split, through the facade.
//!
//! Oracles: the seeded permutation assigns `round(fraction * n)` rows to discovery, so the part
//! sizes are arithmetic; a `row` column carrying each row's index in the unsplit table witnesses
//! that the parts are disjoint and cover the table; and the discovery on the split must equal,
//! bit for bit, a direct run of the same contract on the discovery part.

use std::sync::Arc;

use antecedent::analysis::sample_split_analysis::{
    AnalysisEffectRequest, SplitAnalysisEffect, SplitRule, discover_on_split,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::{OwnedColumnarStorage, TableView, TabularData, ValidityBitmap};
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};

const SEED: u64 = 8_675;
const ROWS: usize = 500;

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

/// `x -> y -> z` plus a `row` column holding each row's index (not searched).
fn table(seed: u64) -> TabularData {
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

fn contract() -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..3).map(VariableId::from_raw).collect(),
        CiTestSpec::named("parcorr"),
        SEED,
    );
    contract.fdr = None;
    contract.constraints.alpha = 0.001;
    contract
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

fn rule(seed: u64) -> SplitRule {
    SplitRule::SeededPermutation { seed, discovery_fraction: 0.4 }
}

/// `data` with the observation weights and analysis mask given (`mask[i]` keeps row `i`).
fn with_rows(data: &TabularData, weights: Option<Vec<f64>>, mask: Option<&[bool]>) -> TabularData {
    let storage = data.storage();
    let mask = mask.map(|keep| {
        let mut bytes = vec![0u8; keep.len().div_ceil(8)];
        for (i, kept) in keep.iter().enumerate() {
            if *kept {
                bytes[i / 8] |= 1 << (i % 8);
            }
        }
        ValidityBitmap::from_bytes(bytes, keep.len()).unwrap()
    });
    TabularData::new(
        OwnedColumnarStorage::try_new(
            storage.schema().clone(),
            storage.columns().to_vec(),
            mask,
            weights.map(Arc::from),
        )
        .unwrap(),
    )
}

/// Weighted least squares of `y` on `[1, x]` over rows of positive weight, and an HC1 or HC3 sandwich
/// standard error of the slope, from independent normal equations.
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
    // Bread rows (2x2 inverse) and the meat sum of w^2 e^2 [1 x]'[1 x].
    let inv = [[sxx / det, -sx / det], [-sx / det, sw / det]];
    let mut meat = [[0.0_f64; 2]; 2];
    for &i in &rows {
        let e = y[i] - intercept - slope * x[i];
        let v = [1.0, x[i]];
        let leverage = w(i)
            * (0..2).map(|a| (0..2).map(|b| v[a] * inv[a][b] * v[b]).sum::<f64>()).sum::<f64>();
        let residual = if hc3 { e / (1.0 - leverage) } else { e };
        for a in 0..2 {
            for b in 0..2 {
                meat[a][b] += (w(i) * residual).powi(2) * v[a] * v[b];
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

#[test]
fn the_analysis_part_is_estimated_under_its_own_weights_with_its_effective_size() {
    antecedent::evidence_unit!("capability", "discovery.sample_split_discovery");
    antecedent::evidence_unit!("capability", "design_based.sample_split_effect_hc3");
    antecedent::evidence_unit!("capability", "design_based.sample_split_effect_hc1");
    let data = table(9);
    let weights: Vec<f64> = (0..ROWS).map(|i| [0.0, 1.0, 2.5, 4.0][i % 4]).collect();
    let weighted = with_rows(&data, Some(weights.clone()), None);
    let mut weighted_contract = contract();
    weighted_contract.ci_test = CiTestSpec::named("weighted_parcorr");
    let split = discover_on_split(&weighted_contract, &weighted, rule(3), &ctx()).unwrap();

    let request = AnalysisEffectRequest {
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(1),
        adjustment: vec![],
        levels: (0.0, 1.0),
        clusters: None,
        level: 0.95,
    };
    let effect: SplitAnalysisEffect = split.estimate_analysis_effect(&request, &ctx()).unwrap();

    let rows = split.analysis_rows();
    let x = rows.float64_values(VariableId::from_raw(0)).unwrap();
    let y = rows.float64_values(VariableId::from_raw(1)).unwrap();
    let analysis_weights = split.analysis_weights().unwrap();
    let (slope, se) = weighted_slope(&x, &y, analysis_weights, true);
    assert!((effect.effect - slope).abs() < 1e-9, "{} vs {slope}", effect.effect);
    assert!((effect.standard_error - se).abs() < 1e-9, "{} vs {se}", effect.standard_error);

    assert_eq!(effect.se_kind, antecedent_estimate::AnalyticSeKind::Hc3);
    let legacy = split.estimate_analysis_effect_hc1(&request, &ctx()).unwrap();
    let (_, legacy_se) = weighted_slope(&x, &y, analysis_weights, false);
    assert_eq!(legacy.se_kind, antecedent_estimate::AnalyticSeKind::Hc1);
    assert_eq!(legacy.effect.to_bits(), effect.effect.to_bits());
    assert!((legacy.standard_error - legacy_se).abs() < 1e-9);

    // The weights' accounting: zero-weight rows are counted, the Kish size is the part's own.
    let record = effect.sampling_weights.expect("a weighted analysis part reports its record");
    let zeros = analysis_weights.iter().filter(|w| **w == 0.0).count() as u64;
    assert_eq!(record.zero_weight_rows, zeros);
    assert_eq!(record.rows_used + zeros, rows.row_count() as u64);
    let kish = split.analysis_effective_sample_size().unwrap();
    assert!((record.effective_sample_size - kish).abs() < 1e-9 * kish);
    assert_eq!(effect.analysis_row_ids, split.analysis_row_ids());
    assert_eq!(effect.binding, split.check_analysis_table(rows).unwrap());

    // Rescaling the source weights changes no estimate and no effective size.
    let scaled = with_rows(&data, Some(weights.iter().map(|w| w * 250.0).collect()), None);
    let scaled_split = discover_on_split(&weighted_contract, &scaled, rule(3), &ctx()).unwrap();
    let again = scaled_split.estimate_analysis_effect(&request, &ctx()).unwrap();
    assert!((again.effect - effect.effect).abs() < 1e-9);
    assert!((again.standard_error - effect.standard_error).abs() < 1e-9);
    let rescaled = again.sampling_weights.unwrap();
    assert!((rescaled.effective_sample_size - record.effective_sample_size).abs() < 1e-9 * kish);
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[test]
fn clustered_split_uses_grouped_scores_under_either_public_request() {
    antecedent::evidence_unit!("capability", "design_based.sample_split_effect_cluster");
    let data = table(10);
    let split = discover_on_split(&contract(), &data, rule(4), &ctx()).unwrap();
    let x = split.analysis_rows().float64_values(VariableId::from_raw(0)).unwrap();
    let y = split.analysis_rows().float64_values(VariableId::from_raw(1)).unwrap();
    let groups: Vec<u32> = (0..x.len()).map(|i| (i % 10) as u32).collect();
    let request = AnalysisEffectRequest {
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(1),
        adjustment: vec![],
        levels: (0.0, 1.0),
        clusters: Some(groups.clone()),
        level: 0.95,
    };
    let n = x.len() as f64;
    let x_mean = x.iter().sum::<f64>() / n;
    let y_mean = y.iter().sum::<f64>() / n;
    let sxx = x.iter().map(|v| (v - x_mean).powi(2)).sum::<f64>();
    let slope = x.iter().zip(&y).map(|(x, y)| (x - x_mean) * (y - y_mean)).sum::<f64>() / sxx;
    let mut scores = [0.0_f64; 10];
    for ((x, y), group) in x.iter().zip(&y).zip(groups) {
        let dx = x - x_mean;
        scores[group as usize] += dx * (y - y_mean - slope * dx);
    }
    let se = (10.0 / 9.0 * (n - 1.0) / (n - 2.0)
        * scores.iter().map(|score| score * score).sum::<f64>())
    .sqrt()
        / sxx;
    let current = split.estimate_analysis_effect(&request, &ctx()).unwrap();
    let legacy = split.estimate_analysis_effect_hc1(&request, &ctx()).unwrap();
    assert_eq!(current.se_kind, antecedent_estimate::AnalyticSeKind::Cluster);
    assert_eq!(current, legacy);
    assert!((current.effect - slope).abs() < 1e-9);
    assert!((current.standard_error - se).abs() < 1e-9, "{} vs {se}", current.standard_error);
}
