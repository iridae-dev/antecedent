//! Shared DML-AIPW / DR-Learner recalculation against finite structural truth.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_estimate::ScoreTable;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(97)
}
fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-8, "actual={actual}, expected={expected}");
}

/// Every (T,Z) cell occurs 40 times. Both potential-outcome regressions are exact:
/// Y(0)=1+Z; Y(1)=3+1.5Z, so tau(Z)=2+.5Z independently of nuisance fitting.
fn columns() -> Vec<(String, Vec<f64>)> {
    let (mut t, mut z, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..40 {
        for treatment in [0.0, 1.0] {
            for confounder in [-1.0, 1.0] {
                t.push(treatment);
                z.push(confounder);
                y.push(1.0 + confounder + treatment * (2.0 + 0.5 * confounder));
            }
        }
    }
    vec![("t".into(), t), ("y".into(), y), ("z".into(), z)]
}

/// Plain independent score-mean and IID covariance formula; does not call law helpers.
fn oracle(table: &ScoreTable, weights: &[f64]) -> (f64, f64) {
    let control = table
        .column(table.columns.iter().position(|c| c.arm == 0 && c.threshold.is_none()).unwrap())
        .unwrap();
    let active = table
        .column(table.columns.iter().position(|c| c.arm == 1 && c.threshold.is_none()).unwrap())
        .unwrap();
    let phi: Vec<f64> = active.iter().zip(control).map(|(a, c)| a - c).collect();
    let total: f64 = weights.iter().sum();
    let theta = phi.iter().zip(weights).map(|(p, w)| p * w).sum::<f64>() / total;
    let n = f64::from(u32::try_from(phi.len()).unwrap());
    let variance = n / (n - 1.0)
        * phi.iter().zip(weights).map(|(p, w)| (w / total * (p - theta)).powi(2)).sum::<f64>();
    (theta, variance.sqrt())
}

fn original_engine(
    dr: bool,
    columns: &[(String, Vec<f64>)],
) -> antecedent_estimate::EffectEstimate {
    use antecedent::{RefuteSuite, Study};
    use antecedent_core::AverageEffectQuery;
    use antecedent_data::TabularData;
    use antecedent_estimate::{DmlAte, DrLearner};
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_learn::{LearnerSpec, LinearSpec};
    let borrowed: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (name.as_str(), values.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let builder = Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .refute(RefuteSuite::None);
    let learner = LearnerSpec::Linear(LinearSpec::default());
    let study = if dr {
        builder.estimator(DrLearner::new().with_outcome(learner).with_folds(4)).build().unwrap()
    } else {
        builder.estimator(DmlAte::new().with_outcome(learner).with_folds(4)).build().unwrap()
    };
    study.run(&ctx()).unwrap().estimate().as_effect().unwrap().clone()
}

#[test]
fn dr_existing_score_sources_match_heterogeneous_structural_truth() {
    use antecedent_learn::fit_counts::count_resolved_fits;
    let columns = columns();
    for dr in [false, true] {
        let (original, fits) = count_resolved_fits(|| original_engine(dr, &columns));
        assert_eq!(fits, if dr { 13 } else { 12 });
        close(original.ate, 2.0);
        close(original.se_analytic(), (0.25_f64 / 159.0).sqrt());
        let table = original.scores.table.as_ref().unwrap();
        let known = oracle(table, &vec![1.0; 160]);
        close(known.0, original.ate);
        close(known.1, original.se_analytic());
        for (row, score) in table
            .row_index
            .iter()
            .zip(table.column(1).unwrap().iter().zip(table.column(0).unwrap()).map(|(a, c)| a - c))
        {
            close(score, 2.0 + 0.5 * columns[2].1[usize::try_from(row.get()).unwrap()]);
        }
        if dr {
            let fitted = original.heterogeneity.fitted_effect.as_ref().unwrap();
            let bytes = serde_json::to_vec(fitted.as_ref()).unwrap();
            let portable: antecedent_estimate::FittedEffect =
                serde_json::from_slice(&bytes).unwrap();
            let (predictions, fits) = count_resolved_fits(|| {
                portable.predict(&[VariableId::from_raw(2)], &[&[-1.0, 1.0]], 2, &ctx()).unwrap()
            });
            assert_eq!(fits, 0);
            close(predictions[0], 1.5);
            close(predictions[1], 2.5);
        }
    }
}

