//! Engineering tests of the surface `penalized_aipw.rs` covers. `penalized_aipw.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    reason = "test fixtures index small literals and build dense designs element by element"
)]

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec,
    RoleHint, SmallRoleSet, StreamDomain, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_estimate::{
    AipwAte, AipwWorkspace, EffectEstimate, EstimationError, PropensityNuisance, RidgeTuning,
    ScoreTable,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::standard_normal;

/// Raw columns of one synthetic data set.
#[derive(Clone)]
struct Raw {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<Vec<f64>>,
}

#[derive(Clone, Copy)]
enum Regime {
    /// Moderate overlap: `P(T = 1 | z) = expit(0.8 z0 - 0.5 z1)`.
    Moderate,
    /// `T = 1{z0 > 0}`: complete separation, so the unpenalized logistic has no MLE.
    Separated,
    /// Moderate overlap, with the last covariate an exact copy of the second.
    Duplicated,
}

/// `Y = 2 T + z0 + 0.5 z1 + noise`: the true average effect is 2.
fn draw(n: usize, p: usize, seed: u64, regime: Regime) -> Raw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xE2);
    let mut z = vec![vec![0.0; n]; p];
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        for column in &mut z {
            column[i] = standard_normal(&mut rng);
        }
        t[i] = match regime {
            Regime::Separated => f64::from(u8::from(z[0][i] > 0.0)),
            Regime::Moderate | Regime::Duplicated => {
                let eta = 0.8 * z[0][i] - 0.5 * z[1][i];
                f64::from(u8::from(rng.next_f64() < 1.0 / (1.0 + (-eta).exp())))
            }
        };
        y[i] = 2.0 * t[i] + z[0][i] + 0.5 * z[1][i] + 0.5 * standard_normal(&mut rng);
    }
    if matches!(regime, Regime::Duplicated) {
        let duplicate = z[1].clone();
        z[p - 1].clone_from(&duplicate);
    }
    Raw { t, y, z }
}

fn build(raw: &Raw) -> (TabularData, IdentifiedEstimand, AverageEffectQuery) {
    let n = raw.t.len();
    let p = raw.z.len();
    let mut builder = CausalSchemaBuilder::new();
    for index in 0..p + 2 {
        let (name, hint) = match index {
            0 => ("t".to_string(), RoleHint::TreatmentCandidate),
            1 => ("y".to_string(), RoleHint::OutcomeCandidate),
            j => (format!("z{}", j - 2), RoleHint::Context),
        };
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let mut values = vec![raw.t.clone(), raw.y.clone()];
    values.extend(raw.z.iter().cloned());
    let columns = values
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(i).unwrap()),
                    Arc::from(v),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    let adjustment: Vec<VariableId> =
        (0..p).map(|j| VariableId::from_raw(u32::try_from(j + 2).unwrap())).collect();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(adjustment),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (TabularData::new(storage), estimand, query)
}

fn ridge(grid: &[f64], inner_folds: usize) -> AipwAte {
    AipwAte {
        propensity: PropensityNuisance::ridge_logistic(
            RidgeTuning::new(grid, inner_folds).unwrap(),
        ),
        ..AipwAte::new()
    }
    .with_bootstrap_replicates(0)
}

fn lasso(grid: &[f64], inner_folds: usize) -> AipwAte {
    AipwAte {
        propensity: PropensityNuisance::lasso_with(RidgeTuning::new(grid, inner_folds).unwrap()),
        ..AipwAte::new()
    }
    .with_bootstrap_replicates(0)
}

fn with_bootstrap(est: AipwAte, replicates: u32) -> AipwAte {
    est.with_bootstrap_replicates(replicates)
}

fn run(est: &AipwAte, raw: &Raw, seed: u64) -> Result<EffectEstimate, EstimationError> {
    let (data, estimand, query) = build(raw);
    let problem = est.prepare(&data, &estimand, &query)?;
    est.fit(
        &problem,
        &mut AipwWorkspace::default(),
        &ExecutionContext::for_tests(seed),
        AssumptionSet::new(),
    )
}

fn selected_lambdas(estimate: &EffectEstimate) -> Vec<f64> {
    estimate
        .crossfit
        .learner_provenance
        .iter()
        .map(|p| {
            let (_, bits) = p.spec.split_once(':').expect("a penalized fold's spec");
            f64::from_bits(bits.parse::<u64>().unwrap())
        })
        .collect()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

// ---- independent score calculation (written here, not taken from the crate) ----------------

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn table(estimate: &EffectEstimate) -> &ScoreTable {
    estimate.scores.table.as_ref().expect("the penalized route keeps its score table")
}

#[test]
fn binary_strata_lasso_scores_and_influence_variance_match_closed_form() {
    const FOLDS: u32 = 5;
    const PER_STRATUM: u32 = 24;
    const LAMBDA: f64 = 4.0;
    let mut raw = Raw { t: Vec::new(), y: Vec::new(), z: vec![Vec::new()] };
    let mut folds = Vec::new();
    for fold in 0..FOLDS {
        for z in 0..2_u32 {
            for row in 0..PER_STRATUM {
                let treated = f64::from(row < if z == 0 { 6 } else { 18 });
                let stratum = f64::from(z);
                raw.t.push(treated);
                raw.z[0].push(stratum);
                raw.y.push(
                    stratum
                        + (2.0 + stratum + 0.1 * f64::from(fold)) * treated
                        + 0.08 * (f64::from(row % 5) - 2.0),
                );
                folds.push(fold);
            }
        }
    }

    let est = lasso(&[LAMBDA], 3);
    let (data, estimand, query) = build(&raw);
    let mut problem = est.prepare(&data, &estimand, &query).unwrap();
    problem.fold_assignment = Some(Arc::from(folds.clone()));
    let fitted = est
        .fit(
            &problem,
            &mut AipwWorkspace::default(),
            &ExecutionContext::for_tests(19),
            AssumptionSet::new(),
        )
        .unwrap();
    let table = table(&fitted);
    assert_eq!(&*table.fold_ids, folds.as_slice());
    assert_eq!(selected_lambdas(&fitted), vec![LAMBDA; FOLDS as usize]);

    // Each training complement has equal stratum sizes, so standardization maps
    // 0 and 1 to -1 and +1. The lasso score equation transfers lambda/2 treated
    // observations from the higher-propensity stratum to the lower one.
    let per_group = f64::from((FOLDS - 1) * PER_STRATUM);
    let shrinkage = LAMBDA / (2.0 * per_group);
    let propensities = [0.25 + shrinkage, 0.75 - shrinkage];
    let mut expected_contrast = vec![0.0; raw.t.len()];
    for fold in 0..FOLDS {
        let mut sums = [[0.0; 2]; 2];
        let mut counts = [[0_u32; 2]; 2];
        for (i, &owner) in folds.iter().enumerate() {
            if owner != fold {
                let z = raw.z[0][i] as usize;
                let arm = raw.t[i] as usize;
                sums[z][arm] += raw.y[i];
                counts[z][arm] += 1;
            }
        }
        for (i, &owner) in folds.iter().enumerate() {
            if owner == fold {
                let z = raw.z[0][i] as usize;
                let t = raw.t[i];
                let p = propensities[z];
                let [control, treated] =
                    std::array::from_fn(|arm| sums[z][arm] / f64::from(counts[z][arm]));
                let phi0 = control + (1.0 - t) * (raw.y[i] - control) / (1.0 - p);
                let phi1 = treated + t * (raw.y[i] - treated) / p;
                assert!((table.column(0).unwrap()[i] - phi0).abs() < 1e-7, "control, row {i}");
                assert!((table.column(1).unwrap()[i] - phi1).abs() < 1e-7, "treated, row {i}");
                expected_contrast[i] = phi1 - phi0;
            }
        }
    }
    let n = expected_contrast.len() as f64;
    let point = expected_contrast.iter().sum::<f64>() / n;
    let se = (expected_contrast.iter().map(|score| (score - point).powi(2)).sum::<f64>()
        / (n * (n - 1.0)))
        .sqrt();
    assert!((fitted.ate - point).abs() < 1e-8);
    assert!((fitted.se_analytic() - se).abs() < 1e-8);
}
