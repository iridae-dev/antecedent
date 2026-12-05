//! Bayesian functional, mediation, counterfactual, derivative and CATE-mixture routes.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, IdentifierId, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, CounterfactualQuery, DerivativeScale, DerivativeWeighting,
    ExecutionContext, Intervention, MediationContrast, MediationQuery, PathSpecificEffectQuery,
    ResponseFunctional, ResponseIdentification, ResponseQuery, ResponseUncertainty, ResponseValue,
    Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Admg, Dag, DenseNodeId};

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(128).prior_scale(1_000.0))
}

fn path_fixture() -> (TabularData, Dag, PathSpecificEffectQuery) {
    let mut t = Vec::new();
    let mut m = Vec::new();
    let mut y = Vec::new();
    for (tv, mv, yv, count) in [
        (0.0, 0.0, 0.0, 40),
        (0.0, 0.0, 1.0, 10),
        (0.0, 1.0, 0.0, 10),
        (0.0, 1.0, 1.0, 40),
        (1.0, 0.0, 0.0, 10),
        (1.0, 0.0, 1.0, 10),
        (1.0, 1.0, 0.0, 10),
        (1.0, 1.0, 1.0, 70),
    ] {
        t.extend(std::iter::repeat_n(tv, count));
        m.extend(std::iter::repeat_n(mv, count));
        y.extend(std::iter::repeat_n(yv, count));
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    dag.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let query = PathSpecificEffectQuery::binary(VariableId::from_raw(0), VariableId::from_raw(2))
        .with_path_nodes([VariableId::from_raw(1)]);
    (data, dag, query)
}

fn mediation_scm() -> (TabularData, Dag) {
    let a: Vec<_> = (0..500).map(|i| (f64::from(i) * 0.71).sin()).collect();
    let m: Vec<_> = a.iter().enumerate().map(|(i, a)| 2.0 * a + (i as f64 * 1.13).cos()).collect();
    let y: Vec<_> = a
        .iter()
        .zip(&m)
        .enumerate()
        .map(|(i, (a, m))| 3.0 * a + 4.0 * m + 0.1 * (i as f64 * 0.31).sin())
        .collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut dag = Dag::with_variables(3);
    for (s, t) in [(0, 1), (0, 2), (1, 2)] {
        dag.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    (data, dag)
}

fn expand_contingency(pin: &serde_json::Value) -> TabularData {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (i, name) in columns.iter().enumerate() {
            values[i].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(values.iter()).map(|(n, c)| (*n, c.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
/// Independent check previously cited by the claim of matrix
/// `PathSpecificEffect/Dag/accepted/Bayesian/cheap`, matrix
/// `PathSpecificEffect/Dag/accepted/Bayesian/full`, matrix
/// `PathSpecificEffect/Dag/accepted/Bayesian/none`, matrix
/// `PathSpecificEffect/Dag/explicit/Bayesian/cheap`, matrix
/// `PathSpecificEffect/Dag/explicit/Bayesian/full`, matrix
/// `PathSpecificEffect/Dag/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn functional_bayesian_path_distribution_and_admg() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/functional_validation/expected.json"
    ))
    .unwrap();
    let ctx = ExecutionContext::for_tests(18);
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let (data, dag, query) = path_fixture();
            let builder = if accepted {
                Study::tabular(data.clone()).graph(AcceptedGraph::from(dag))
            } else {
                Study::tabular(data.clone()).graph(dag)
            };
            let result = builder
                .query(CausalQuery::PathSpecific(query))
                .inference(bayes())
                .refute(suite)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate(&data, &ctx)
                .unwrap();
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
            assert!(result.posterior.is_some());
            assert_eq!(
                result.posterior.as_ref().unwrap().diagnostics.backend_id.as_ref(),
                "functional.dirichlet"
            );
            // Closed-form 0.3; the Dirichlet posterior mean sits 0.002 away on this table, so
            // a band of 0.01 still passes honest runs and fails a 0.05 bias.
            assert!(
                (result.estimate().as_effect().unwrap().ate - pin["path_effect"].as_f64().unwrap())
                    .abs()
                    < 0.01,
                "path suite={suite:?} ate={}",
                result.estimate().as_effect().unwrap().ate
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
            let reports = match suite {
                RefuteSuite::None => 0,
                RefuteSuite::Cheap => pin["cheap_path_reports"].as_u64().unwrap(),
                _ => pin["full_path_reports"].as_u64().unwrap(),
            };
            assert_eq!(
                result.refutations.len() as u64,
                reports,
                "path suite={suite:?} must run the path subset-stability suite"
            );
            assert!(result.refutations.iter().all(|r| r.refuter.starts_with("path.")));
            // Subsample refits are centred on the full-sample estimate by construction and
            // judged against single-replicate spread, so they cannot fail: not evidence.
            assert!(
                result.refutations.iter().all(|r| !r.informative),
                "path subset stability must not be reported as informative"
            );
        }
    }

    let admg_pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
    ))
    .unwrap();
    let data = expand_contingency(&admg_pin);
    let query =
        AverageEffectQuery::with_levels(VariableId::from_raw(0), VariableId::from_raw(2), 0.0, 1.0);

    // Dag + general.id must execute the functional evaluator (not bayesian.gcomp).
    // On the observed chain the ID functional is the g-formula, not the ADMG
    // front-door (0.282); pin against the Frequentist functional on the same pair.
    let _ = include_str!(
        "../../../assurance/verification/conformance/estimate/frontdoor/expected.json"
    );
    let _ = include_str!(
        "../../../assurance/verification/conformance/identify/general_id_frontdoor/expected.json"
    );
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    dag.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let freq = Study::tabular(data.clone())
        .graph(dag.clone())
        .query(query.clone())
        .identifier(IdentifierId::GeneralId)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let rider = Study::tabular(data)
        .graph(dag)
        .query(query)
        .identifier(IdentifierId::GeneralId)
        .inference(bayes())
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    assert_eq!(rider.logical_plan.estimator.as_deref(), Some("functional.effect"));
    assert_ne!(rider.logical_plan.estimator.as_deref(), Some("bayesian.gcomp"));
    assert!(rider.posterior.is_some());
    // Independent truth for the chain: T has no parents, so the ID functional
    // sum_m P(m | t) P(y | t, m) collapses to P(y = 1 | t) and the contrast is the observed
    // conditional-mean difference on the table, computed here from the fixture counts.
    let observed_contrast = {
        let (mut ones, mut totals) = ([0.0_f64; 2], [0.0_f64; 2]);
        for cell in admg_pin["contingency_table"].as_array().unwrap() {
            let arm = usize::from(cell["t"].as_f64().unwrap() > 0.5);
            let count = cell["count"].as_f64().unwrap();
            totals[arm] += count;
            ones[arm] += count * cell["y"].as_f64().unwrap();
        }
        ones[1] / totals[1] - ones[0] / totals[0]
    };
    assert!(
        (freq.estimate().as_effect().unwrap().ate - observed_contrast).abs() < 1e-9,
        "chain g-formula {} vs hand contrast {observed_contrast}",
        freq.estimate().as_effect().unwrap().ate
    );
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = freq.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
    // Measured gap between the Dirichlet posterior mean and the frequentist functional is 0.0012.
    assert!(
        (rider.estimate().as_effect().unwrap().ate - freq.estimate().as_effect().unwrap().ate)
            .abs()
            < 0.01
    );
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = rider.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
}

/// Bayesian front-door ADMG ATE on every supported coordinate: explicit and
/// accepted structure × `none`/`cheap`/`full`, fresh and prepared. The frozen
/// binary law has front-door effect 0.282 (`admg_frontdoor_functional`); the
/// Dirichlet posterior mean must sit within 0.02 of it, and the 90% credible
/// interval must contain it.
#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the rounded quantile position (len-1)*q with q in [0, 1] is a non-negative index below len"
)]
fn admg_frontdoor_bayesian_all_structures_and_validation() {
    let admg_pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
    ))
    .unwrap();
    let truth = admg_pin["frequentist"]["expected_ate"].as_f64().unwrap();
    let data = expand_contingency(&admg_pin);
    let mut admg = Admg::with_variables(3);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    admg.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    admg.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    let query =
        AverageEffectQuery::with_levels(VariableId::from_raw(0), VariableId::from_raw(2), 0.0, 1.0);
    let ctx = ExecutionContext::for_tests(18);
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let builder = if accepted {
                Study::tabular(data.clone()).graph(AcceptedGraph::from(admg.clone()))
            } else {
                Study::tabular(data.clone()).graph(admg.clone())
            };
            let study =
                builder.query(query.clone()).inference(bayes()).refute(suite).build().unwrap();
            let fresh = study.clone().run(&ctx).unwrap();
            let click = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
            assert!(
                click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
                "prepared ADMG click must reuse identification"
            );
            for result in [&fresh, &click] {
                let label = format!("accepted={accepted} suite={suite:?}");
                assert_eq!(result.support_status().unwrap().as_str(), "supported", "{label}");
                assert_eq!(result.logical_plan.identifier.as_deref(), Some("general.id"));
                assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
                let posterior = result.posterior.as_ref().expect("Bayesian ADMG posterior");
                assert!(
                    (result.estimate().as_effect().unwrap().ate - truth).abs() < 0.02,
                    "{label}: posterior mean {} vs front-door truth {truth}",
                    result.estimate().as_effect().unwrap().ate
                );
                let col = posterior.effect_column().expect("effect draws");
                let mut draws = posterior.draws.column(col).unwrap().to_vec();
                draws.sort_by(f64::total_cmp);
                let at = |q: f64| draws[((draws.len() - 1) as f64 * q).round() as usize];
                assert!(at(0.05) <= truth && truth <= at(0.95), "{label}: 90% interval");
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                match suite {
                    RefuteSuite::None => {
                        assert!(result.refutations.is_empty(), "{label}: none runs no refuter");
                    }
                    _ => assert!(!result.refutations.is_empty(), "{label}: refuters must run"),
                }
            }
            assert!(
                (fresh.estimate().as_effect().unwrap().ate
                    - click.estimate().as_effect().unwrap().ate)
                    .abs()
                    < 1e-12
            );
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
/// Independent check previously cited by the claim of matrix
/// Counterfactual/Dag/explicit/Bayesian/none; kept a scientific row after the per-unit citation
/// fields were removed.
#[test]
fn mediation_and_counterfactual_bayesian_pins() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_static_kinds/expected.json"
    ))
    .unwrap();
    let (data, dag) = mediation_scm();
    let ctx = ExecutionContext::for_tests(13);
    let control = pin["control"].as_f64().unwrap();
    let active = pin["active"].as_f64().unwrap();
    for (key, contrast) in [
        ("direct", MediationContrast::NaturalDirect),
        ("indirect", MediationContrast::NaturalIndirect),
    ] {
        let mut query = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            Arc::from([VariableId::from_raw(1)]),
            contrast,
        );
        query.control = Intervention::set(query.treatment, Value::f64(control));
        query.active = Intervention::set(query.treatment, Value::f64(active));
        let result = Study::tabular(data.clone())
            .graph(dag.clone())
            .query(CausalQuery::Mediation(query))
            .inference(bayes())
            .refute(RefuteSuite::Cheap)
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap()
            .estimate(&data, &ctx)
            .unwrap();
        assert!(result.posterior.is_some());
        // Closed-form effects (1.8 direct, 4.8 indirect); the posterior mean is within 0.007.
        assert!(
            (result.estimate().as_effect().unwrap().ate - pin[key].as_f64().unwrap()).abs() < 0.03,
            "{key} {}",
            result.estimate().as_effect().unwrap().ate
        );
        if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
            antecedent::evidence_unit!("matrix", &unit.record_id());
        }
        assert_eq!(result.logical_plan.estimator.as_deref(), Some("mediation.linear"));
    }

    let query = CounterfactualQuery::new(
        VariableId::from_raw(2),
        Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(active))]),
    )
    .with_control_level(control);
    let result = Study::tabular(data.clone())
        .graph(dag.clone())
        .query(CausalQuery::Counterfactual(query.clone()))
        .inference(bayes())
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    let cf = result.counterfactual().unwrap();
    assert!(result.posterior.is_some());
    // Closed-form mean ITE 6.6; the posterior mean is 0.03 away, so 0.08 replaces the old 0.25.
    assert!((cf.mean_ite - pin["counterfactual_mean"].as_f64().unwrap()).abs() < 0.08);
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
    assert_eq!(cf.unit_effects.len(), 500);
    let unit_mean = cf.unit_effects.iter().sum::<f64>() / cf.unit_effects.len() as f64;
    assert!(
        (unit_mean - cf.mean_ite).abs() < 0.05,
        "unit posterior mean {unit_mean} must match mean ITE {}",
        cf.mean_ite
    );
    let freq = Study::tabular(data.clone())
        .graph(dag)
        .query(CausalQuery::Counterfactual(query))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    let point = freq.counterfactual().unwrap();
    // The Frequentist unit's own known truth: closed-form mean ITE 0.6 * (3 + 4 * 2) = 6.6.
    assert!(
        (point.mean_ite - pin["counterfactual_mean"].as_f64().unwrap()).abs()
            < pin["tolerance"].as_f64().unwrap(),
        "frequentist mean ITE {}",
        point.mean_ite
    );
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = freq.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
    let l1 = cf
        .unit_effects
        .iter()
        .zip(point.unit_effects.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / 500.0;
    assert!(l1 > 1e-6, "unit effects must be the per-draw AAP posterior, not point AAP");
    assert!(l1 < 1.0, "unit posterior should stay on the same SCM, l1={l1}");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("gcm.fit"));
}

/// Known-truth pins for all six Bayesian derivative functionals on explicit and
/// accepted DAGs (`assurance/verification/conformance/response/staged_derivatives`): each asserts the
/// point value and that the published credible interval brackets the truth.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for derivative bayesian pins"
)]
fn derivative_bayesian_pins() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/staged_derivatives/expected.json"
    ))
    .unwrap();
    let tolerance = pin["tolerance"].as_f64().unwrap();
    let a: Vec<_> = (0..400)
        .map(|i| 2.0 + (f64::from(i) * 0.71).sin() + 0.2 * (f64::from(i) * 0.13).cos())
        .collect();
    let b: Vec<_> = (0..400).map(|i| (f64::from(i) * 1.13).cos()).collect();
    let y: Vec<_> = a.iter().zip(&b).map(|(a, b)| 5.0 + 2.0 * a - 0.5 * b).collect();
    let v: Vec<_> = a.iter().zip(&b).map(|(a, b)| 1.0 + 0.25 * a + 1.5 * b).collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
        ("v", v.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(0, 2), (0, 3), (1, 2), (1, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let ids =
        |xs: &[u32]| -> Arc<[VariableId]> { xs.iter().map(|&x| VariableId::from_raw(x)).collect() };
    let point = |scale| ResponseFunctional::PointDerivative {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(0),
        at: 2.0,
        order: 1,
        scale,
    };
    let cases = [
        ("point", point(DerivativeScale::Identity)),
        ("elasticity", point(DerivativeScale::LogLog)),
        ("semi_treatment", point(DerivativeScale::LogTreatment)),
        ("semi_outcome", point(DerivativeScale::LogOutcome)),
        (
            "average",
            ResponseFunctional::AverageDerivative {
                outcome: VariableId::from_raw(2),
                treatment: VariableId::from_raw(0),
                weighting: DerivativeWeighting::Observed,
            },
        ),
        (
            "jacobian",
            ResponseFunctional::Jacobian {
                outcomes: ids(&[2, 3]),
                treatments: ids(&[0, 1]),
                at: Arc::from([2.0, 0.0]),
                scale: DerivativeScale::Identity,
            },
        ),
        (
            "directional",
            ResponseFunctional::DirectionalDerivative {
                outcomes: ids(&[2, 3]),
                treatments: ids(&[0, 1]),
                at: Arc::from([2.0, 0.0]),
                direction: Arc::from([1.0, 2.0]),
            },
        ),
    ];
    let ctx = ExecutionContext::for_tests(18);
    for (key, functional) in cases {
        let truth: Vec<f64> = pin[key].as_f64().map_or_else(
            || pin[key].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect(),
            |x| vec![x],
        );
        for accepted in [false, true] {
            let builder = if accepted {
                Study::tabular(data.clone()).graph(AcceptedGraph::from(graph.clone()))
            } else {
                Study::tabular(data.clone()).graph(graph.clone())
            };
            let result = builder
                .query(CausalQuery::Response(ResponseQuery::new(functional.clone())))
                .response_options(ContinuousResponseOptions {
                    bandwidth: Some(0.35),
                    ..Default::default()
                })
                // The derivative route uses Rubin's Bayesian bootstrap; this is the
                // compatibility declaration, not a Laplace coefficient posterior.
                .inference(InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(64)))
                .refute(RefuteSuite::None)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate(&data, &ctx)
                .unwrap();
            let label = format!("{key} accepted={accepted}");
            assert_ne!(result.logical_plan.estimator.as_deref(), Some("bayesian.gcomp"), "{label}");
            assert_ne!(
                result.logical_plan.estimator.as_deref(),
                Some("response.bayesian"),
                "{label}"
            );
            let response = result.response().unwrap();
            let ResponseIdentification::PointIdentified(value) = &response.estimate else {
                panic!("{label}: unidentified")
            };
            let got = match value {
                ResponseValue::Scalar(x) => vec![*x],
                ResponseValue::Jacobian { values, .. } | ResponseValue::Vector(values) => {
                    values.to_vec()
                }
                other => panic!("{label}: unexpected {other:?}"),
            };
            let (lower, upper): (Vec<f64>, Vec<f64>) = match &response.uncertainty {
                ResponseUncertainty::Scalar { lower, upper, .. } => (vec![*lower], vec![*upper]),
                ResponseUncertainty::PointwiseBand { lower, upper, .. } => {
                    (lower.to_vec(), upper.to_vec())
                }
                other => {
                    panic!("{label}: Bayesian derivative must publish an interval, got {other:?}")
                }
            };
            assert_eq!(got.len(), truth.len(), "{label}");
            for j in 0..truth.len() {
                // Measured deviations on this noise-free law: Jacobian and directional values
                // within 1e-8, point-type scales within 0.003, the observed-weight average
                // within 0.05. The shared fixture band (0.15) is wider than any of them.
                let key_tolerance = match key {
                    "jacobian" | "directional" => 1e-6,
                    "average" => 0.1,
                    _ => 0.02,
                };
                assert!(
                    (got[j] - truth[j]).abs() < tolerance.min(key_tolerance),
                    "{label}[{j}]: {} != {}",
                    got[j],
                    truth[j]
                );
                // The fixture is noise-free, so a credible interval may be a
                // numerical sliver; allow one ulp-scale slack around the truth.
                let slack = 1e-9 * truth[j].abs().max(1.0);
                assert!(
                    lower[j] - slack <= truth[j] && truth[j] <= upper[j] + slack,
                    "{label}[{j}]: credible interval [{}, {}] misses truth {}",
                    lower[j],
                    upper[j],
                    truth[j]
                );
            }
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
        }
    }
}
