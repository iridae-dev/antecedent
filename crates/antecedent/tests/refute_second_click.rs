//! Second-click refute after prepared estimate (BACKLOG E).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{BayesianConfig, InferenceMode, LatencyMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    VariableId,
};

#[path = "fixtures_common/mod.rs"]
mod common;

// The confounded static ATE study five suites run, in one owner.
use common::fixtures::confounded_scm;

#[test]
fn prepared_refute_second_click_preserves_ate() {
    let (data, dag, query) = confounded_scm(400, 11);
    let ctx = ExecutionContext::for_tests(5);
    let prepared = Study::tabular(data.clone())
        .graph(dag.clone())
        .query(query.clone())
        .latency_mode(LatencyMode::Interactive)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();

    let first = prepared.estimate(&data, &ctx).unwrap();
    assert!(first.refutations.is_empty());
    let ate = first.estimate().as_effect().unwrap().ate;

    let second = prepared.refute(&first, &data, RefuteSuite::PlaceboAndRcc, &ctx).unwrap();
    assert!((second.estimate().as_effect().unwrap().ate - ate).abs() < 1e-15);
    assert!(!second.refutations.is_empty());
    assert!(second.diagnostics.iter().any(|d| d.code.as_ref() == "exec.refute.second_click"));
    let owner = second.unit().expect("the returned refutation has an exact unit");
    assert!(owner.record_id().ends_with("/full"));
    #[cfg(feature = "evidence-trace")]
    if let Some(path) = std::env::var_os(antecedent::support::TRACE_ENV) {
        let trace = std::fs::read_to_string(path).unwrap();
        let id = owner.record_id();
        assert!(
            trace.lines().any(|line| {
                let mut fields = line.split('\t');
                fields.next() == Some("route")
                    && fields.nth(1) == Some("prepared_refute_second_click_preserves_ate")
                    && fields.nth(1) == Some(owner.kind())
                    && fields.next() == Some(id.as_str())
            }),
            "the completed refutation must witness its exact destination validation scope"
        );
    }

    let one_shot = Study::tabular(data)
        .graph(dag)
        .query(query)
        .refute(RefuteSuite::PlaceboAndRcc)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    assert_eq!(second.refutations.len(), one_shot.refutations.len());
}

#[test]
fn prepared_bayesian_refute_includes_predictive_checks() {
    let (data, dag, query) = confounded_scm(160, 17);
    let ctx = ExecutionContext::for_tests(7);
    let inference = InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(32));
    let prepared = Study::tabular(data.clone())
        .graph(dag.clone())
        .query(query.clone())
        .inference(inference.clone())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();

    let first = prepared.estimate(&data, &ctx).unwrap();
    let second = prepared.refute(&first, &data, RefuteSuite::Cheap, &ctx).unwrap();
    assert_eq!(second.predictive_checks.len(), 2);
    assert!(second.refutations.iter().any(|report| report.refuter.as_ref() == "prior_predictive"));
    assert!(
        second.refutations.iter().any(|report| report.refuter.as_ref() == "posterior_predictive")
    );

    let one_shot = Study::tabular(data)
        .graph(dag)
        .query(query)
        .inference(inference)
        .refute(RefuteSuite::Cheap)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let second_ids: Vec<&str> =
        second.refutations.iter().map(|report| report.refuter.as_ref()).collect();
    let one_shot_ids: Vec<&str> =
        one_shot.refutations.iter().map(|report| report.refuter.as_ref()).collect();
    assert_eq!(second_ids, one_shot_ids);
}

/// A caller who never touches `.refute(..)` and lands on a `ResponseCurve` on an explicit `Dag`
/// keeps the default suite (`RefuteSuite::PlaceboAndRcc`): the cell is supported with validation,
/// so the curve refuters run and nothing is downgraded. (A family whose default suite is not
/// supported is still told that validation was dropped; see
/// `latency_tiers::omitted_refute_suite_is_dropped_for_a_quantile_but_an_explicit_one_is_refused`.)
#[test]
fn implicit_default_refute_runs_the_curve_suite_without_a_downgrade() {
    let n = 120;
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> =
        (0..n).map(|i| z[i] + (i as f64 / 11.0).cos() + (i % 7) as f64 * 0.03).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i] + (i as f64 / 13.0).sin() * 0.05)
        .collect();
    let data = antecedent_data::TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("confounder", z.as_slice()),
    ])
    .unwrap();

    let mut graph = antecedent_graph::Dag::with_variables(3);
    graph
        .insert_directed(
            antecedent_graph::DenseNodeId::from_raw(2),
            antecedent_graph::DenseNodeId::from_raw(0),
        )
        .unwrap();
    graph
        .insert_directed(
            antecedent_graph::DenseNodeId::from_raw(2),
            antecedent_graph::DenseNodeId::from_raw(1),
        )
        .unwrap();
    graph
        .insert_directed(
            antecedent_graph::DenseNodeId::from_raw(0),
            antecedent_graph::DenseNodeId::from_raw(1),
        )
        .unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.0, 0.5].into()),
        ),
    });

    // No `.refute(..)` call: the builder default (`PlaceboAndRcc`) is left in place.
    let study = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let result = study.run(&ExecutionContext::for_tests(11)).unwrap();

    for name in ["curve.support", "curve.placebo_treatment", "curve.random_common_cause"] {
        assert!(
            result.refutations.iter().any(|report| report.refuter.as_ref() == name),
            "the default suite must run `{name}`: {:?}",
            result.refutations.iter().map(|r| r.refuter.as_ref()).collect::<Vec<_>>()
        );
    }
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "exec.refute.default_suite_unsupported"),
        "{:?}",
        result.diagnostics
    );
}

/// Same shape as above, but on a family whose default suite IS supported
/// (`AverageEffect` on a confounded `Dag`, `RefuteSuite::PlaceboAndRcc` is
/// supported) — no downgrade happens, so the diagnostic must not appear.
#[test]
fn implicit_default_refute_no_downgrade_is_not_diagnosed() {
    let (data, dag, query) = confounded_scm(200, 23);
    let ctx = ExecutionContext::for_tests(9);
    let study =
        Study::tabular(data).graph(dag).query(query).bootstrap_replicates(0).build().unwrap();
    let result = study.run(&ctx).unwrap();

    assert!(!result.refutations.is_empty());
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "exec.refute.default_suite_unsupported"),
        "{:?}",
        result.diagnostics
    );
}

/// The curve study's table, graph and mean-curve query.
fn curve_study_inputs() -> (antecedent_data::TabularData, antecedent_graph::Dag, CausalQuery) {
    let n = 160;
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> =
        (0..n).map(|i| z[i] + (i as f64 / 11.0).cos() + (i % 7) as f64 * 0.03).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i] + (i as f64 / 13.0).sin() * 0.05)
        .collect();
    let data = antecedent_data::TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("confounder", z.as_slice()),
    ])
    .unwrap();
    let mut graph = antecedent_graph::Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph
            .insert_directed(
                antecedent_graph::DenseNodeId::from_raw(from),
                antecedent_graph::DenseNodeId::from_raw(to),
            )
            .unwrap();
    }
    let query = CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.0, 0.5].into()),
        ),
    }));
    (data, graph, query)
}

/// A query with no second-click refuter of its own is refuted by running the prepared analysis
/// again under the suite: the result equals a direct analysis under that suite, in its
/// estimate, its refutations, its support and the constructions its calibration binds.
#[test]
fn prepared_refute_under_each_suite_equals_a_direct_analysis() {
    let (data, graph, query) = curve_study_inputs();
    let ctx = ExecutionContext::for_tests(13);
    let study = |suite| {
        Study::tabular(data.clone())
            .graph(graph.clone())
            .query(query.clone())
            .refute(suite)
            .bootstrap_replicates(20)
            .build()
            .unwrap()
    };
    let prepared = study(RefuteSuite::None).prepare(&ctx).unwrap();
    let prior = prepared.estimate(&data, &ctx).unwrap();
    for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
        let refuted = prepared.refute(&prior, &data, suite, &ctx).unwrap();
        let direct_study = study(suite);
        let direct = direct_study.run(&ctx).unwrap();
        assert_eq!(
            format!("{:?}", refuted.response()),
            format!("{:?}", direct.response()),
            "{suite:?}: the estimate"
        );
        let reports = |result: &antecedent::StudyResult| {
            result
                .refutations
                .iter()
                .map(|report| {
                    (
                        report.refuter.to_string(),
                        report.original_ate.to_bits(),
                        report.refuted_ate.to_bits(),
                        report.comparison.to_bits(),
                        report.passed,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(reports(&refuted), reports(&direct), "{suite:?}: the refutations");
        assert_eq!(refuted.support_status(), direct.support_status(), "{suite:?}: the support");
        assert_eq!(
            refuted.unit().map(antecedent::support::UnitRef::record_id),
            direct.unit().map(antecedent::support::UnitRef::record_id),
            "{suite:?}: the unit"
        );
        let contract = direct_study.inspect().unwrap();
        let bases = |result: &antecedent::StudyResult| {
            format!("{:?}", result.calibration_bases(&contract).unwrap())
        };
        assert_eq!(bases(&refuted), bases(&direct), "{suite:?}: the calibration bases");
    }
}

/// Every variant run against one prepared handle returns what its own run returns.
#[test]
fn runs_sharing_a_prepared_base_equal_their_own_runs() {
    let (data, graph, query) = curve_study_inputs();
    let ctx = ExecutionContext::for_tests(21);
    let study = |suite| {
        Study::tabular(data.clone())
            .graph(graph.clone())
            .query(query.clone())
            .refute(suite)
            .bootstrap_replicates(20)
            .build()
            .unwrap()
    };
    let prepared = study(RefuteSuite::Full).prepare_deferred(&ctx).unwrap();
    for suite in [RefuteSuite::Full, RefuteSuite::None, RefuteSuite::Cheap] {
        let variant = study(suite);
        let shared = prepared.run_sharing_base(&variant, &ctx).unwrap();
        let own = variant.run(&ctx).unwrap();
        assert_eq!(format!("{:?}", shared.response()), format!("{:?}", own.response()));
        assert_eq!(shared.refutations.len(), own.refutations.len(), "{suite:?}");
    }
}
