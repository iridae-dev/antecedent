//! The transported natural direct effect matches the edge formula.
//!
//! `m = 0.5 z + (2 - 0.5 z) a` and `y = (3 + 0.75 z) a + 4 m + 1.5 z`, with the
//! outcome edge at 2 and the mediator at 0.5, give the contrast `4.5 + 1.125 z`.
//! The target law puts mass 0.75 on z = 1, so the mean is 5.34375; the source
//! law has mean z of 0.8, so its contrast is 5.4.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::transported_counterfactual::{
    AffineWire, AssignmentWire, EvidenceWire, LawWire, ModelWire, PremisesWire, SelectionWire,
    SupportPointWire, TransportedCounterfactual, TransportedCounterfactualRequestWire,
};
use antecedent_core::ExecutionContext;
use antecedent_io::transported_counterfactual_artifact::TransportedCounterfactualMechanismWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const CONTRASTS: [f64; 2] = [5.34375, 5.4];

fn aff(constant: f64, slopes: &[(&str, f64)]) -> AffineWire {
    AffineWire {
        constant,
        covariate_slopes: slopes.iter().map(|(n, s)| ((*n).to_owned(), *s)).collect(),
    }
}

fn law(points: &[(f64, f64)]) -> LawWire {
    LawWire {
        points: points
            .iter()
            .map(|(z, w)| SupportPointWire { values: vec![("z".into(), *z)], weight: *w })
            .collect(),
    }
}

fn request() -> TransportedCounterfactualRequestWire {
    TransportedCounterfactualRequestWire {
        model: ModelWire {
            treatment: "a".into(),
            covariates: vec!["z".into()],
            mechanisms: vec![
                TransportedCounterfactualMechanismWire {
                    node: "m".into(),
                    intercept: aff(0.0, &[]),
                    parents: vec![
                        ("z".into(), aff(0.5, &[])),
                        ("a".into(), aff(2.0, &[("z", -0.5)])),
                    ],
                },
                TransportedCounterfactualMechanismWire {
                    node: "y".into(),
                    intercept: aff(0.0, &[]),
                    parents: vec![
                        ("a".into(), aff(3.0, &[("z", 0.75)])),
                        ("m".into(), aff(4.0, &[])),
                        ("z".into(), aff(1.5, &[])),
                    ],
                },
            ],
        },
        source_law: law(&[(0.0, 0.4), (1.0, 0.4), (2.0, 0.2)]),
        target_law: law(&[(0.0, 0.25), (1.0, 0.75)]),
        selections: vec![SelectionWire { label: "S".into(), target: "z".into() }],
        assignment: AssignmentWire {
            outcome: "y".into(),
            treated_value: 2.0,
            control_value: 0.5,
            plus: vec!["y".into()],
            minus: Vec::new(),
        },
        premises: PremisesWire {
            additive_noise: true,
            noise_laws_shared: true,
            cross_world_independence: true,
        },
        evidence: ["source", "target"]
            .iter()
            .map(|role| EvidenceWire {
                role: (*role).into(),
                regime: "observational".into(),
                label: "evidence".into(),
            })
            .collect(),
    }
}

#[doc = "antecedent-measurement-group 2130 once"]
#[doc = "antecedent-measurement-assay capability:structural.transported_path_specific transported_additive_counterfactual.1 cov.transported_contrast.not_applicable.frequentist.none.l95.target_contrast_matches_the_edge_formula.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn target_contrast_matches_the_edge_formula() {
    let ctx = ExecutionContext::for_tests(1);
    let compiled = TransportedCounterfactual::compile(&request(), &ctx).unwrap();
    let result = compiled.counterfactual().result();
    let got = vec![result.target_contrast, result.source_contrast];
    assert!(
        got.iter().zip(CONTRASTS).all(|(a, b)| (a - b).abs() <= 1e-12),
        "{got:?} vs {CONTRASTS:?}"
    );
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "target_contrast_matches_the_edge_formula",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "structural.transported_path_specific")
    .for_product("transported_additive_counterfactual.1");
    tally.bind_validation(
        &Construction {
            query: "TransportedContrast".into(),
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
            unit: Some("capability\tstructural.transported_path_specific".into()),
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
