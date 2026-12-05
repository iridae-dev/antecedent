//! The principal-surrogate bounds match the scaled Frechet margins.
//!
//! Each arm's four cells are `(S, Y) = 00, 01, 10, 11`. Scaling both arms to
//! the product of their totals, the improver mass is treated `S = 1` minus
//! control `S = 1`. The benefit cell's lower numerator is control `00` minus
//! every mass that cannot sit in treated `11`, and its upper numerator is the
//! minimum of that row, that column and the improver mass.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::Study;
use antecedent::analysis::kernel_programs::patient_surrogate::{
    PatientSurrogateDesign, PatientSurrogateEvidence, PatientSurrogateRequest,
};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const LAWS: [([u32; 4], [u32; 4]); 2] =
    [([3, 0, 1, 0], [0, 0, 1, 3]), ([2, 1, 1, 0], [1, 0, 1, 2])];

fn frechet(control: [u32; 4], treatment: [u32; 4]) -> [f64; 3] {
    let n0 = f64::from(control.iter().sum::<u32>());
    let n1 = f64::from(treatment.iter().sum::<u32>());
    let denominator = n0 * n1;
    let control: Vec<f64> = control.iter().map(|cell| f64::from(*cell) * n1).collect();
    let treatment: Vec<f64> = treatment.iter().map(|cell| f64::from(*cell) * n0).collect();
    let improver = (treatment[2] + treatment[3]) - (control[2] + control[3]);
    let lower = (control[0] - (denominator - treatment[3])).max(0.0);
    let upper = control[0].min(treatment[3]).min(improver);
    [lower / improver, upper / improver, improver / denominator]
}

fn request(control: [u32; 4], treatment: [u32; 4]) -> PatientSurrogateRequest {
    PatientSurrogateRequest {
        design: PatientSurrogateDesign {
            trial_id: "trial-001".into(),
            population: "adults".into(),
            surrogate: "early".into(),
            outcome: "terminal_benefit".into(),
            surrogate_visit: 1,
            outcome_visit: 4,
            control: "usual-care".into(),
            treatment: "active".into(),
            consistency_and_no_interference: true,
            randomized_exchangeability: true,
            complete_joint_follow_up: true,
            monotone_surrogate: true,
        },
        evidence: PatientSurrogateEvidence::PopulationJointLaw {
            evidence_id: "joint-population-law".into(),
            control_cells: control,
            treatment_cells: treatment,
        },
    }
}

#[doc = "antecedent-measurement-group 2142 once"]
#[doc = "antecedent-measurement-assay capability:design_based.patient_surrogate_identification identify.patient_surrogate.values.1 cov.surrogate_bounds.randomized_trial.frequentist.none.l95.surrogate_bounds_match_the_frechet_margins.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn surrogate_bounds_match_the_frechet_margins() {
    let ctx = ExecutionContext::for_tests(16);
    let mut got = Vec::new();
    for (control, treatment) in LAWS {
        let result = Study::compile_patient_surrogate(request(control, treatment), &ctx)
            .unwrap()
            .execute(&ctx)
            .unwrap();
        let bounds = result.bounds();
        got.extend(bounds.endpoints());
        got.push(bounds.improver_probability());
    }
    let want: Vec<f64> =
        LAWS.into_iter().flat_map(|(control, treatment)| frechet(control, treatment)).collect();
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "surrogate_bounds_match_the_frechet_margins",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "design_based.patient_surrogate_identification")
    .for_product("identify.patient_surrogate.values.1");
    tally.bind_validation(
        &Construction {
            query: "SurrogateBounds".into(),
            graph_class: "RandomizedTrial".into(),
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
            unit: Some("capability\tdesign_based.patient_surrogate_identification".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
