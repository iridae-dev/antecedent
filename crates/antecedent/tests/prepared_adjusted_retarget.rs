//! Engineering contracts for prepared fitted-model reuse; numerical truth is separately registered.
use antecedent::{PreparedStudy, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::{AnalyticSeKind, GlmAdjustmentAte, LinearAdjustmentAte};
use antecedent_graph::{Dag, DenseNodeId};

fn fixture(logit: bool) -> (TabularData, Dag, Vec<f64>) {
    let (mut t, mut y, mut z, mut weights) = (vec![], vec![], vec![], vec![]);
    for (a, b, successes) in [(0.0, 0.0, 15), (1.0, 0.0, 30), (0.0, 1.0, 24), (1.0, 1.0, 40)] {
        for row in 0..60 {
            t.push(a);
            z.push(b);
            weights.push(if b > 0.5 { 3.0 } else { 1.0 });
            y.push(if logit {
                f64::from(row < successes)
            } else {
                1.0 + 2.0 * a + 0.3 * b + if row % 2 == 0 { 0.4 } else { -0.4 }
            });
        }
    }
    let data = TabularData::from_f64_columns(vec![
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (a, b) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    (data, graph, weights)
}
fn prepare_model(
    logit: bool,
    se: AnalyticSeKind,
    ctx: &ExecutionContext,
) -> (PreparedStudy, Vec<f64>) {
    let (data, graph, weights) = fixture(logit);
    let builder = Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .refute(RefuteSuite::None);
    let study = if logit {
        builder
            .estimator(GlmAdjustmentAte::new().with_bootstrap_replicates(0).with_se_kind(se))
            .build()
            .unwrap()
    } else {
        builder
            .estimator(LinearAdjustmentAte::new().with_bootstrap_replicates(0).with_se_kind(se))
            .build()
            .unwrap()
    };
    (study.prepare(ctx).unwrap(), weights)
}

/// Independent four-cell logit algebra. Intentionally owed; excluded from engineering runs.
#[test]
fn adjusted_retarget_matches_independent_logit_standardization_and_fisher_covariance() {
    antecedent::evidence_unit!("capability", "design_based.prepared_adjusted_recalculation");
    let ctx = ExecutionContext::for_tests(31);
    let (prepared, weights) = prepare_model(true, AnalyticSeKind::Homoskedastic, &ctx);
    prepared.estimate_retained(&ctx).unwrap();
    let result = prepared.retarget(&weights, &[VariableId::from_raw(2)], &ctx).unwrap();
    // Four exact binomial cells satisfy logit(p)=-log(3)+log(3)*t+log(2)*z.
    let cells = [(0.0, 0.0, 0.25), (1.0, 0.0, 0.5), (0.0, 1.0, 0.4), (1.0, 1.0, 2.0 / 3.0)];
    let mut info = [[0.0; 3]; 3];
    for (t, z, p) in cells {
        let x = [1.0, t, z];
        for i in 0..3 {
            for j in 0..3 {
                info[i][j] += 60.0 * p * (1.0 - p) * x[i] * x[j];
            }
        }
    }
    // Adjugate inverse independently specified, rather than production linear algebra.
    let a = info[0][0];
    let b = info[0][1];
    let c = info[0][2];
    let d = info[1][1];
    let e = info[1][2];
    let f = info[2][2];
    let det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d);
    let inv = [
        [d * f - e * e, c * e - b * f, b * e - c * d],
        [c * e - b * f, a * f - c * c, b * c - a * e],
        [b * e - c * d, b * c - a * e, a * d - b * b],
    ];
    let mut gradient = [0.0; 3];
    for (z, q, p0, p1) in [(0.0, 0.25, 0.25, 0.5), (1.0, 0.75, 0.4, 2.0 / 3.0)] {
        gradient[0] += q * (p1 * (1.0 - p1) - p0 * (1.0 - p0));
        gradient[1] += q * p1 * (1.0 - p1);
        gradient[2] += q * z * (p1 * (1.0 - p1) - p0 * (1.0 - p0));
    }
    let mut variance: f64 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            variance += gradient[i] * inv[i][j] * gradient[j] / det;
        }
    }
    let effect = result.estimate().as_effect().unwrap();
    assert!((effect.ate - 21.0 / 80.0).abs() < 1e-8);
    assert!((effect.uncertainty.analytic.se - variance.sqrt()).abs() < 1e-8);
}
