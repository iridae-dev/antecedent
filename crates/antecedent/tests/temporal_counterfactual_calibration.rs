//! Fixed-population temporal counterfactual.
//!
//! Four units of a two-slice linear mechanism are abduced once. Replaying treat
//! and never-treat on that same noise moves every final outcome by 4.9.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::temporal_counterfactual::{
    ActionHistoryWire, FactualUnitWire, FitWire, TemporalCounterfactual,
    TemporalCounterfactualRequestWire,
};
use antecedent_core::ExecutionContext;
use antecedent_io::temporal_counterfactual_artifact::{
    CounterfactualTemporalGraphWire, TemporalCounterfactualMechanismWire,
};

use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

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

#[doc = "antecedent-calibration-group 2032 once"]
#[doc = "antecedent-calibration-assay capability:counterfactual.temporal_fixed_population temporal_fixed_population_counterfactual.1 cov.temporal_fixed_population.not_applicable.frequentist.none.l95.paired_histories_match_the_closed_form.v2_validation_not_applicable.shared_noise"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn paired_histories_match_the_closed_form() {
    let test = "paired_histories_match_the_closed_form";
    let unit = "counterfactual.temporal_fixed_population";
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
    for returned in map_replicates(n_sim(), |_| {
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
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("within_1e-9_of_the_closed_form");
}
