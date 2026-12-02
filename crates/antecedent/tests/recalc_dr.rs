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

/// `DrSession` on balanced exact-regression fixture: effect 2, se sqrt(.25/159), net benefit 3.5,
/// weighted 2.25 vs independent score oracle
#[test]
fn dr_recalculation_session_publishes_the_hand_effect_decision_and_weighted_retarget() {
    use antecedent::analysis::recalc_dr::{
        DrEstimator, DrRequest, DrSession, execute_dr_with_receipt,
    };
    use antecedent::analysis::recalc_receipt::{TargetWeights, UtilitySpec};
    use antecedent_estimate::{DmlAte, DrLearner};
    use antecedent_learn::{LearnerSpec, LinearSpec};
    antecedent::evidence_unit!("capability", "recalculation.doubly_robust");
    for dr in [false, true] {
        let outcome = LearnerSpec::Linear(LinearSpec::default());
        let mut request = DrRequest {
            columns: columns().into(),
            edges: vec![(2, 0), (2, 1), (0, 1)],
            treatment: 0,
            outcome: 1,
            estimator: if dr {
                DrEstimator::Cate(DrLearner::new().with_outcome(outcome).with_folds(4))
            } else {
                DrEstimator::Dml(DmlAte::new().with_outcome(outcome).with_folds(4))
            },
            target: None,
            utility: UtilitySpec { benefit_per_unit: 2.0, cost: 0.5 },
        };
        let mut session = DrSession::new();
        let first = execute_dr_with_receipt(&mut session, &request, &ctx()).unwrap();
        // Every (T,Z) cell is balanced and the regressions are exact: tau(Z) = 2 + Z/2 with
        // Z = +-1 in equal halves, so the effect is 2, the score variance 1/4 over n = 160
        // with the n/(n-1) correction, and the net benefit 2 * 2 - 0.5.
        close(first.law.ate, 2.0);
        close(first.law.std_error, (0.25_f64 / 159.0).sqrt());
        close(first.decision.net_benefit, 3.5);
        assert!(first.decision.treat);
        // Target weights 3 on Z = 1 and 1 on Z = -1: (3 * 2.5 + 1.5) / 4 = 2.25 from the
        // plain weighted score mean, with its own weighted sandwich variance.
        let weights: Vec<f64> =
            request.columns[2].1.iter().map(|z| if *z > 0.0 { 3.0 } else { 1.0 }).collect();
        request.target = Some(TargetWeights {
            weights: weights.clone(),
            depends_on: vec![VariableId::from_raw(2)],
        });
        let weighted = execute_dr_with_receipt(&mut session, &request, &ctx()).unwrap();
        let known = oracle(session.score_table().unwrap(), &weights);
        close(weighted.law.ate, 2.25);
        close(weighted.law.ate, known.0);
        close(weighted.law.std_error, known.1);
        close(weighted.decision.net_benefit, 2.0 * 2.25 - 0.5);
    }
}
