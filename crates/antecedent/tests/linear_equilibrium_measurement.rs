//! A linear feedback equilibrium matches the solved system.
//!
//! `x0 = 0.4 x1 + 1` and `x1 = 0.5 x0` give `(1.25, 0.625)`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::compiled_local_cyclic::{
    DeclaredCyclicMechanism, LocalCyclicRun, compile_local_cyclic,
};
use antecedent::gcm::local_cyclic::LocalCyclicPolicy;
use antecedent_core::{
    BatchCallback, CallbackError, CallbackImplementation, CallbackOutput, CallbackSpec,
    ExecutionContext,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const EQUILIBRIUM: [f64; 2] = [1.25, 0.625];

type Mechanism = fn(&[f64]) -> (f64, Vec<f64>);

fn first(inputs: &[f64]) -> (f64, Vec<f64>) {
    (0.4 * inputs[0], vec![0.4])
}

fn second(inputs: &[f64]) -> (f64, Vec<f64>) {
    (0.5 * inputs[0], vec![0.5])
}

#[derive(Debug)]
struct Declared {
    spec: CallbackSpec,
    f: Mechanism,
}

impl Declared {
    fn callback(id: &str, f: Mechanism) -> Arc<dyn BatchCallback> {
        Arc::new(Self {
            spec: CallbackSpec {
                name: id.to_owned(),
                inputs: Arc::from(vec!["x".to_owned()]),
                output: CallbackOutput::Real,
                dependencies: Arc::from([]),
                implementation: CallbackImplementation::Runtime,
            },
            f,
        })
    }
}

impl BatchCallback for Declared {
    fn spec(&self) -> &CallbackSpec {
        &self.spec
    }
    fn call(&self, inputs: &[&[f64]], out: &mut [f64]) -> Result<(), CallbackError> {
        for (row, slot) in out.iter_mut().enumerate() {
            *slot = self.value_and_derivatives(&[inputs[0][row]])?.0;
        }
        Ok(())
    }
    fn value_and_derivatives(&self, inputs: &[f64]) -> Result<(f64, Vec<f64>), CallbackError> {
        Ok((self.f)(inputs))
    }
}

#[doc = "antecedent-measurement-group 2129 once"]
#[doc = "antecedent-measurement-assay capability:cyclic.local_cyclic_callback cyclic.general_systems.values.1 cov.equilibrium.not_applicable.frequentist.none.l95.linear_equilibrium_matches_the_closed_form.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn linear_equilibrium_matches_the_closed_form() {
    let mechanisms = vec![
        DeclaredCyclicMechanism {
            id: "x0".into(),
            reads: vec![1],
            callback: Declared::callback("x0", first),
        },
        DeclaredCyclicMechanism {
            id: "x1".into(),
            reads: vec![0],
            callback: Declared::callback("x1", second),
        },
    ];
    let run = LocalCyclicRun {
        noise: vec![1.0, 0.0],
        clamps: Vec::new(),
        initial: vec![0.0, 0.0],
        factual: None,
        policy: LocalCyclicPolicy::default(),
    };
    let ctx = ExecutionContext::for_tests(1);
    let compiled = compile_local_cyclic(&mechanisms, &run, &ctx).unwrap();
    let got = compiled.result().values.clone();
    assert!(
        got.iter().zip(EQUILIBRIUM).all(|(a, b)| (a - b).abs() <= 1e-9),
        "{got:?} vs {EQUILIBRIUM:?}"
    );
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "linear_equilibrium_matches_the_closed_form",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "cyclic.local_cyclic_callback")
    .for_product("cyclic.general_systems.values.1");
    tally.bind_validation(
        &Construction {
            query: "Equilibrium".into(),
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
            unit: Some("capability\tcyclic.local_cyclic_callback".into()),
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
