//! Fixed dose-grid level.
//!
//! The table is exactly `1 + 0.5 d + 0.25 d²`. The local quadratic at four
//! doses recovers those levels.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::dose_grid_functional::{
    DoseClaimsWire, DoseFunctionalWire, DoseGridFunctional, DoseGridRequestWire,
};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;
const ROWS: usize = 201;
const EXPECTED: [(f64, f64); 4] = [(0.5, 1.3125), (1.0, 1.75), (2.0, 3.0), (3.5, 5.8125)];

fn request() -> DoseGridRequestWire {
    let dose: Vec<f64> = (0..ROWS).map(|i| f64::from(u16::try_from(i).unwrap()) / 50.0).collect();
    let outcome: Vec<f64> = dose.iter().map(|dose| 1.0 + 0.5 * dose + 0.25 * dose * dose).collect();
    DoseGridRequestWire {
        design: "randomized_dose".into(),
        quadratic_mean: false,
        functional: DoseFunctionalWire { kind: "level".into(), from: None, to: None },
        grid: EXPECTED.iter().map(|(dose, _)| *dose).collect(),
        bandwidth: 0.4,
        bandwidth_range: (0.1, 1.0),
        minimum_local_ess: 10.0,
        claims: DoseClaimsWire {
            pointwise_level: true,
            derivative: false,
            simultaneous_band: false,
        },
        dose,
        outcome,
        bias_aware: None,
        sampling_weights: None,
        cluster: None,
        serial_lag: None,
    }
}

#[doc = "antecedent-measurement-group 2033 once"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_functional_estimate dose_grid_functional.1 cov.dose_grid_functional.not_applicable.frequentist.none.l95.local_quadratic_matches_the_levels.v2_validation_not_applicable.exact_quadratic"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn local_quadratic_matches_the_levels() {
    let test = "local_quadratic_matches_the_levels";
    let unit = "design_based.dose_grid_functional_estimate";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "exact_quadratic_table", interval: "none" },
        LEVEL,
    )
    .labelled("exact_quadratic")
    .measures("capability", unit)
    .for_product("dose_grid_functional.1");
    let construction = Construction {
        query: "DoseGridFunctional".into(),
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
        row_count: u64::try_from(ROWS).unwrap(),
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| {
        let result =
            DoseGridFunctional::evaluate_with_context(request(), &ExecutionContext::for_tests(0))
                .unwrap();
        let levels = &result.result().levels;
        let mut values = Vec::new();
        for point in levels {
            values.push(point.dose);
            values.push(point.value);
            values.push(f64::from(point.support == "supported"));
        }
        values
    }) {
        let matched = returned.len() == EXPECTED.len() * 3
            && returned.chunks(3).zip(EXPECTED).all(|(got, (dose, value))| {
                (got[0] - dose).abs() <= 1e-12 && (got[1] - value).abs() <= 1e-7 && got[2] == 1.0
            });
        assert!(matched, "exact quadratic: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_1e-7_of_the_quadratic");
}
