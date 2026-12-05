//! Fixed-population temporal counterfactual.
//!
//! Four units of a two-slice linear mechanism are abduced once. Replaying treat
//! and never-treat on that same noise moves every final outcome by 4.9.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::temporal_counterfactual::{
    ActionHistoryWire, FactualUnitWire, FitWire, TemporalCounterfactual,
    TemporalCounterfactualRequestWire,
};
use antecedent::{InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint, SmallRoleSet,
    TemporalEffectQuery, TemporalPolicy, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_discovery::{GraphPosterior, SamplingSummary, set_edge};
use antecedent_io::temporal_counterfactual_artifact::{
    CounterfactualTemporalGraphWire, TemporalCounterfactualMechanismWire,
};
use antecedent_prob::InferenceDiagnostics;

use common::measurement;
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;
const NOISE: [[f64; 3]; 4] =
    [[0.3, -0.2, 0.5], [-0.4, 0.6, -0.1], [0.0, 0.1, 0.9], [1.1, -0.7, -0.3]];
const FACTUAL: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
const PLUS: [f64; 2] = [1.0, 1.0];
const MINUS: [f64; 2] = [0.0, 0.0];
const CONTRAST: f64 = 4.9;

fn simulate(noise: [f64; 3], action: [f64; 2]) -> f64 {
    let covariate_0 = 1.0 + noise[0];
    let covariate_1 = 0.5 + 0.8 * covariate_0 + 1.5 * action[0] + noise[1];
    -1.0 + 0.5 * covariate_0 + 0.7 * action[0] + 2.0 * covariate_1 + 1.2 * action[1] + noise[2]
}

fn mechanism(
    node: &str,
    intercept: f64,
    parents: &[(&str, f64)],
) -> TemporalCounterfactualMechanismWire {
    TemporalCounterfactualMechanismWire {
        node: node.into(),
        intercept,
        parent_coefficients: parents
            .iter()
            .map(|(parent, coefficient)| ((*parent).to_owned(), *coefficient))
            .collect(),
        noise_halfwidth: None,
    }
}

fn request() -> TemporalCounterfactualRequestWire {
    let units: Vec<String> = (0..4).map(|index| format!("unit-{index}")).collect();
    TemporalCounterfactualRequestWire {
        graph: CounterfactualTemporalGraphWire {
            horizon: 2,
            edges: [
                ("covariate_0", "covariate_1"),
                ("action_0", "covariate_1"),
                ("covariate_0", "outcome"),
                ("action_0", "outcome"),
                ("covariate_1", "outcome"),
                ("action_1", "outcome"),
            ]
            .into_iter()
            .map(|(parent, child)| (parent.to_owned(), child.to_owned()))
            .collect(),
            latent_confounding: false,
        },
        fit: FitWire {
            fit_id: "fit-known-coefficients".into(),
            mechanisms: vec![
                mechanism("covariate_0", 1.0, &[]),
                mechanism("covariate_1", 0.5, &[("covariate_0", 0.8), ("action_0", 1.5)]),
                mechanism(
                    "outcome",
                    -1.0,
                    &[
                        ("covariate_0", 0.5),
                        ("action_0", 0.7),
                        ("covariate_1", 2.0),
                        ("action_1", 1.2),
                    ],
                ),
            ],
        },
        snapshot: "snapshot-1".into(),
        factual: (0..4)
            .map(|index| {
                let action = FACTUAL[index];
                let noise = NOISE[index];
                let covariate_0 = 1.0 + noise[0];
                let covariate_1 = 0.5 + 0.8 * covariate_0 + 1.5 * action[0] + noise[1];
                FactualUnitWire {
                    unit: units[index].clone(),
                    history: format!("hist-{index}"),
                    times: [0, 1],
                    values: [
                        covariate_0,
                        action[0],
                        covariate_1,
                        action[1],
                        simulate(noise, action),
                    ],
                }
            })
            .collect(),
        plus: ActionHistoryWire {
            name: "always_treat".into(),
            times: [0, 1],
            actions: PLUS,
            units: units.clone(),
        },
        minus: ActionHistoryWire {
            name: "never_treat".into(),
            times: [0, 1],
            actions: MINUS,
            units,
        },
    }
}

#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
#[doc = "antecedent-measurement-group 2032 once"]
#[doc = "antecedent-measurement-assay capability:temporal.temporal_fixed_population temporal_fixed_population_counterfactual.1 cov.temporal_fixed_population.not_applicable.frequentist.none.l95.paired_histories_match_the_closed_form.v2_validation_not_applicable.shared_noise"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn paired_histories_match_the_closed_form() {
    let test = "paired_histories_match_the_closed_form";
    let unit = "temporal.temporal_fixed_population";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "two_slice_linear_mechanisms", interval: "none" },
        LEVEL,
    )
    .labelled("shared_noise")
    .measures("capability", unit)
    .for_product("temporal_fixed_population_counterfactual.1");
    let construction = Construction {
        query: "TemporalFixedPopulation".into(),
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
        row_count: 4,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| {
        let report = TemporalCounterfactual::evaluate(&request(), &ExecutionContext::for_tests(7))
            .unwrap()
            .report()
            .clone();
        let mut values = vec![report.mean_contrast];
        for ((row, noise), factual) in report.units.iter().zip(NOISE).zip(FACTUAL) {
            values.push(row.factual_outcome - simulate(noise, factual));
            values.push(row.plus_outcome - simulate(noise, PLUS));
            values.push(row.minus_outcome - simulate(noise, MINUS));
            values.push(row.plus_outcome - row.minus_outcome);
        }
        values.push(f64::from(report.receipt.shared_by_both_worlds));
        values
    }) {
        let matched = returned.len() == 18
            && (returned[0] - CONTRAST).abs() <= 1e-9
            && returned[1..17].chunks(4).all(|unit| {
                unit[0].abs() <= 1e-9
                    && unit[1].abs() <= 1e-9
                    && unit[2].abs() <= 1e-9
                    && (unit[3] - CONTRAST).abs() <= 1e-9
            })
            && returned[17] == 1.0;
        assert!(matched, "shared noise: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_1e-9_of_the_closed_form");
}

const TREATMENT: VariableId = VariableId::from_raw(0);
const OUTCOME: VariableId = VariableId::from_raw(1);
const CONFOUNDER: VariableId = VariableId::from_raw(2);

fn dbn_posterior(lag_masks: &[u64], weights: &[f64]) -> GraphPosterior {
    assert_eq!(lag_masks.len(), weights.len());
    // Both atoms share Z_t -> T_t and therefore the same public graph key.
    let contemporaneous = set_edge(0, 3, 2, 0, true);
    let mut edge_marginals = vec![0.0; 9];
    edge_marginals[6] = 1.0;
    let mut lagged_marginals = vec![0.0; 9];
    for (&weight, &mask) in weights.iter().zip(lag_masks) {
        for (bit, marginal) in lagged_marginals.iter_mut().enumerate() {
            if mask & (1_u64 << bit) != 0 {
                *marginal += weight;
            }
        }
    }
    let ess = 1.0 / weights.iter().map(|weight| weight * weight).sum::<f64>();
    GraphPosterior::new(
        3,
        weights.to_vec(),
        vec![contemporaneous; weights.len()],
        edge_marginals.clone(),
        edge_marginals,
        SamplingSummary {
            ess,
            diagnostics: InferenceDiagnostics::analytic("dbn_atom_identity"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, lagged_marginals)
    .unwrap()
    .with_lag_masks(lag_masks.to_vec())
    .unwrap()
}

/// A series whose lagged treatment effect is 1 on the first 100 periods and 3 on the last 100:
/// `outcome[t] = effect(t) * treatment[t - 1] + 0.05 * e[t]` with `treatment` iid uniform on
/// `[0, 1]` and `e` standard normal.
fn noisy_two_regime_series(seed: u64) -> TimeSeriesData {
    let mut schema = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("treatment", RoleHint::TreatmentCandidate),
        ("outcome", RoleHint::OutcomeCandidate),
        ("confounder", RoleHint::Context),
    ] {
        schema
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
    let schema = schema.build().unwrap();
    let n = 200_usize;
    let mut noise = measurement::gaussian(seed);
    let treatment: Vec<f64> = (0..n)
        .map(|t| measurement::unit_uniform(measurement::stream_seed(seed, t as u64)))
        .collect();
    let confounder: Vec<f64> = (0..n).map(|_| noise()).collect();
    let mut outcome = vec![0.0; n];
    for t in 1..n {
        let effect = if t < 100 { 1.0 } else { 3.0 };
        outcome[t] = effect * treatment[t - 1] + 0.05 * noise();
    }
    let columns = vec![
        OwnedColumn::Float64(
            Float64Column::new(TREATMENT, Arc::from(treatment), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(OUTCOME, Arc::from(outcome), ValidityBitmap::all_valid(n)).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(CONFOUNDER, Arc::from(confounder), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

/// Coverage of the effect carried by the estimation half of a declared discovery/estimation
/// split, for a Frequentist DBN-posterior estimate on that half.
///
/// Design: [`noisy_two_regime_series`]; discovery rows 95, a 10-row gap and estimation rows 95,
/// so the estimation rows are the last 95 periods (all in the regime with effect 3). The single
/// atom has weight one and `treatment[t - 1] -> outcome[t]`, so the estimate is the least-squares
/// slope of `outcome` on `treatment[t - 1]` over those rows. Its design standard error is
/// `sd(e) / sqrt(n_est * var(treatment)) = 0.05 / sqrt(95 / 12)` (`var` of a uniform on `[0, 1]`
/// is `1/12`; `confounder` is independent of both and does not change it). The band
/// `estimate +- 1.96 * se` is scored against the estimation half's effect `3` at level `0.95`.
#[doc = "antecedent-measurement-group 2604 once"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn dbn_posterior_estimation_split_interval_covers_the_estimation_half_effect_l95() {
    let query = TemporalEffectQuery::pulse(TREATMENT, OUTCOME, 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1);
    let design_se = 0.05 / (95.0_f64 / 12.0).sqrt();
    let mut tally = measurement::CoverageTally::new(
        "dbn_posterior_estimation_split_interval_covers_the_estimation_half_effect_l95",
        0.95,
    );
    let bands = measurement::map_replicates(measurement::n_sim(), |rep| {
        let seed = measurement::grid_seed(0xDB_0000 + rep);
        let split = antecedent_data::DiscoveryEstimationSplit::from_sizes(200, 95, 10, 95).unwrap();
        let ate = Study::series(noisy_two_regime_series(seed))
            .graph_posterior(dbn_posterior(&[1_u64 << 1], &[1.0]))
            .temporal_query(query.clone())
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .split(split)
            .build()
            .ok()?
            .run(&ExecutionContext::for_tests(seed))
            .ok()?
            .estimate()
            .as_effect()?
            .ate;
        measurement::normal_interval(ate, Some(design_se), measurement::Z95)
    });
    for band in bands {
        match band {
            Some(_) => tally.record(band, 3.0),
            None => tally.skip(),
        }
    }
    tally.assert();
}

/// Null-series false-rejection rate of the window placebo refuter.
///
/// Design: `x`, `w` and `y` are independent fair bit streams of 300 periods, so the pulse
/// contrast of `x(t)` on `y(t + 1)` is exactly zero and the placebo assumption (rotating the
/// treatment changes nothing) holds by construction. The Cheap suite's `window.placebo_treatment`
/// publishes a verdict at the stated tolerance `alpha = 0.05`; a replicate "covers" when the
/// verdict is not a rejection, so the non-rejection rate must be at least `1 - alpha = 0.95`
/// (the one-sided claim `assert_at_least` gates; over-coverage never fails). A replicate that
/// publishes no placebo report is a skip.
#[doc = "antecedent-measurement-group 2605 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn window_placebo_refuter_does_not_reject_a_null_series() {
    use antecedent_core::Lag;
    use antecedent_graph::TemporalAdmg;
    use common::measurement::{n_sim, stream_seed};

    const LEN: usize = 300;
    fn v(raw: u32) -> VariableId {
        VariableId::from_raw(raw)
    }
    fn bits(seed: u64) -> Vec<f64> {
        let mut state = u32::try_from(seed & 0xFFFF_FFFF).unwrap();
        (0..LEN)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f64::from((state >> 16) & 1)
            })
            .collect()
    }
    let mut graph = TemporalAdmg::empty();
    let x1 = graph.add_lagged(v(0), Lag::from_raw(1)).unwrap();
    let w1 = graph.add_lagged(v(2), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(v(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(w1, y0).unwrap();
    let query = TemporalEffectQuery::pulse(v(0), v(1), 1.0).with_horizon_steps(2);

    let verdicts = map_replicates(n_sim(), |replicate| {
        let x = bits(stream_seed(0x7A01, 3 * replicate));
        let y = bits(stream_seed(0x7A01, 3 * replicate + 1));
        let w = bits(stream_seed(0x7A01, 3 * replicate + 2));
        let data = TimeSeriesData::from_f64_columns(
            [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
            1,
        )
        .unwrap();
        let result = Study::series(data)
            .graph(graph.clone())
            .temporal_query(query.clone())
            .refute(RefuteSuite::Cheap)
            .bootstrap_replicates(0)
            .build()
            .ok()?
            .run(&ExecutionContext::for_tests(replicate + 1))
            .ok()?;
        result
            .refutations
            .iter()
            .find(|report| report.refuter.as_ref() == "window.placebo_treatment")
            .map(|report| report.passed)
    });
    let mut tally = CoverageTally::new("window_placebo_refuter_null_series", 0.95);
    for verdict in verdicts {
        match verdict {
            // Containment of 0.5 in `[0, 1]` is a non-rejection; in `[2, 3]` it is a rejection.
            Some(true) => tally.record(Some((0.0, 1.0)), 0.5),
            Some(false) => tally.record(Some((2.0, 3.0)), 0.5),
            None => tally.skip(),
        }
    }
    tally.assert_at_least();
}
