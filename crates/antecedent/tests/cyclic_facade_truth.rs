//! Facade truth for the general cyclic systems family: a specified nonlinear-equilibrium model
//! run through `Study::prepare_cyclic_family` as named structural-action worlds, on the linear
//! two-equation fixture of `antecedent-model`'s
//! `nonlinear_equilibrium_linear_truth_clamps_and_shared_noise`.
//!
//! Model `a = 0.4 b + u_a`, `b = 0.5 a + u_b` (identity activations). With `u = (1, 0)` the
//! equilibrium solves `a = 0.4 (0.5 a) + 1`, so `a = 1.25` and `b = 0.625`; the system is a
//! contraction (`0.4 * 0.5 < 1`), so the equilibrium is globally unique. Clamping `a` to 2
//! removes its mechanism, leaving `b = 0.5 * 2 + 0 = 1`. From the factual state `(1.25, 0.625)`
//! abduction recovers `u = (1.25 - 0.4 * 0.625, 0.625 - 0.5 * 1.25) = (1, 0)`, so the shared-noise
//! counterfactual under the clamp is again `b = 1`, and the no-action world returns the factual
//! state.
//!
//! The family report returns no unit, so the test declares the capability the family route
//! gates and publishes.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::Study;
use antecedent_core::ExecutionContext;
use antecedent_io::cyclic_family_artifact::{
    CyclicFamilyAnswer, CyclicFamilyRequest, consume_cyclic_family,
};
use antecedent_model::cyclic_actions::{EquilibriumAction, EquilibriumActionWorld};
use antecedent_model::nonlinear_equilibrium::{
    Activation, Equation, EquilibriumModel, EquilibriumOutcome, SolvePolicy,
};

fn equation(id: &str, weights: [f64; 2]) -> Equation {
    Equation {
        id: id.into(),
        intercept: 0.0,
        weights: weights.to_vec(),
        activation: Activation::Identity,
        expression: None,
        parameters: vec![],
    }
}

fn model() -> EquilibriumModel {
    EquilibriumModel {
        equations: vec![equation("a", [0.0, 0.4]), equation("b", [0.5, 0.0])],
        noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
    }
}

fn solved(outcome: &EquilibriumOutcome) -> &[f64] {
    match outcome {
        EquilibriumOutcome::Solved(result) => {
            assert!(result.globally_unique);
            &result.values
        }
        EquilibriumOutcome::Failed(failure) => panic!("unsolved equilibrium: {failure:?}"),
    }
}

fn close(values: &[f64], expected: [f64; 2], what: &str) {
    assert!(
        values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-9),
        "{what}: {values:?} vs {expected:?}"
    );
}

#[test]
fn family_action_worlds_reproduce_the_linear_equilibrium_clamp_and_shared_noise_truth() {
    antecedent::evidence_unit!("capability", "cyclic.cyclic_family");
    let ctx = ExecutionContext::for_tests(1);
    let request = CyclicFamilyRequest::EquilibriumActions {
        model: model(),
        worlds: vec![
            EquilibriumActionWorld { id: "factual".into(), actions: vec![] },
            EquilibriumActionWorld {
                id: "clamp_a".into(),
                actions: vec![EquilibriumAction::Clamp { mechanism: "a".into(), value: 2.0 }],
            },
        ],
        noise: vec![vec![1.0, 0.0]],
        initial: vec![0.0; 2],
        factual: Some(vec![1.25, 0.625]),
        policy: SolvePolicy::default(),
    };
    let prepared = Study::prepare_cyclic_family(&request, &ctx).unwrap();
    let (report, bytes) = prepared.export(&ctx).unwrap();
    let CyclicFamilyAnswer::EquilibriumActions(worlds) = &report.answer else {
        panic!("an action-world answer: {:?}", report.answer)
    };
    assert_eq!(worlds.len(), 2);
    let (factual, clamp) = (&worlds[0], &worlds[1]);
    assert_eq!((factual.id.as_str(), clamp.id.as_str()), ("factual", "clamp_a"));
    close(solved(&factual.rows[0]), [1.25, 0.625], "equilibrium at u = (1, 0)");
    close(solved(&clamp.rows[0]), [2.0, 1.0], "clamp a = 2");
    close(
        solved(factual.counterfactual.as_ref().expect("a factual state was supplied")),
        [1.25, 0.625],
        "no-action counterfactual",
    );
    close(
        solved(clamp.counterfactual.as_ref().expect("a factual state was supplied")),
        [2.0, 1.0],
        "shared-noise counterfactual under the clamp",
    );
    // After the clamp only `b` is free.
    assert_eq!(clamp.blocks, vec![vec![1]]);
    // An independent consumer replays the exported family to the same report.
    assert_eq!(consume_cyclic_family(&bytes, &report.identity, &ctx).unwrap(), report);
}

/// The clamped external-mechanism fit is least squares through the origin: every row is
/// `x0 = 0.7 tanh(x1) +- 0.1` with `x1` held fixed (clamped), so the paired noise cancels, the
/// closed-form gain `sum tanh(x1) x0 / sum tanh(x1)^2` is `0.7`, and the fitted gain equals it.
mod external_mechanism {
    use std::sync::Arc;

    use antecedent::analysis::Study;
    use antecedent::analysis::compiled_external_feedback::ExternalFeedbackFitRequest;
    use antecedent::estimate::external_cyclic_fit::ExternalFitPolicy;
    use antecedent_core::ExecutionContext;
    use antecedent_model::external_mechanism::{
        DerivativeDeclaration, ExternalFeedbackSystem, ExternalFitParameter,
        ExternalMechanismImplementation, ExternalMechanismSpec, MechanismRegistry, SystemEquation,
    };
    use antecedent_model::nonlinear_equilibrium::{
        Activation, Clamp, Equation, EquilibriumError, RegimeRow,
    };

    const CONTENT: &[u8] = b"lab/saturating v1: p0 * tanh(x)";

    struct Saturating {
        spec: ExternalMechanismSpec,
    }

    impl Saturating {
        fn new() -> Arc<Self> {
            let mut spec = ExternalMechanismSpec::for_content(
                "lab/saturating",
                "1",
                CONTENT,
                vec![1],
                vec!["gain".into()],
                DerivativeDeclaration::Analytic,
            );
            spec.input_lipschitz = Some(vec![0.9]);
            Arc::new(Self { spec })
        }
    }

    impl ExternalMechanismImplementation for Saturating {
        fn spec(&self) -> ExternalMechanismSpec {
            self.spec.clone()
        }
        fn content(&self) -> &[u8] {
            CONTENT
        }
        fn value(&self, inputs: &[f64], parameters: &[f64]) -> Result<f64, EquilibriumError> {
            Ok(parameters[0] * inputs[0].tanh())
        }
        fn input_gradient(
            &self,
            inputs: &[f64],
            parameters: &[f64],
        ) -> Result<Option<Vec<f64>>, EquilibriumError> {
            Ok(Some(vec![parameters[0] * (1.0 - inputs[0].tanh().powi(2))]))
        }
        fn parameter_gradient(
            &self,
            inputs: &[f64],
            _parameters: &[f64],
        ) -> Result<Option<Vec<f64>>, EquilibriumError> {
            Ok(Some(vec![inputs[0].tanh()]))
        }
    }

    fn rows() -> Vec<RegimeRow> {
        [-2.0_f64, -1.0, 0.5, 1.0, 2.0]
            .into_iter()
            .flat_map(|x| {
                [-0.1, 0.1].map(|noise| RegimeRow {
                    values: vec![0.7 * x.tanh() + noise, x],
                    clamps: vec![Clamp { variable: 1, value: x }],
                })
            })
            .collect()
    }

    /// clamped external tanh mechanism: fitted gain equals the closed-form least-squares gain 0.7
    /// (paired noise cancels)
    #[test]
    fn the_compiled_external_fit_recovers_the_least_squares_gain() {
        antecedent::evidence_unit!("capability", "cyclic.external_feedback_fit");
        let implementation = Saturating::new();
        let rows = rows();
        let closed = {
            let xs: Vec<f64> = rows.iter().map(|row| row.values[1].tanh()).collect();
            let ys: Vec<f64> = rows.iter().map(|row| row.values[0]).collect();
            xs.iter().zip(&ys).map(|(x, y)| x * y).sum::<f64>()
                / xs.iter().map(|x| x * x).sum::<f64>()
        };
        assert!((closed - 0.7).abs() < 1e-12, "{closed}");
        let mut registry = MechanismRegistry::new();
        registry.register(implementation.clone()).unwrap();
        let system = ExternalFeedbackSystem {
            equations: vec![
                SystemEquation::External {
                    id: "response".into(),
                    intercept: 0.0,
                    parameters: vec![0.0],
                    mechanism: implementation.spec(),
                },
                SystemEquation::Builtin {
                    equation: Equation {
                        id: "feedback".into(),
                        intercept: 0.0,
                        weights: vec![0.2, 0.0],
                        activation: Activation::Tanh,
                        expression: None,
                        parameters: vec![],
                    },
                },
            ],
            noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
        };
        let ctx = ExecutionContext::for_tests(7);
        let run = Study::compile_external_feedback_fit(ExternalFeedbackFitRequest::new(
            system,
            vec![ExternalFitParameter::Parameter { equation: 0, parameter: 0 }],
            rows,
            ExternalFitPolicy::default(),
        ))
        .unwrap()
        .execute(Some(&registry), &ctx)
        .unwrap();
        let SystemEquation::External { parameters, .. } = &run.fit.system.equations[0] else {
            panic!("external equation");
        };
        assert!((parameters[0] - closed).abs() < 1e-6, "{} vs {closed}", parameters[0]);
    }
}

mod local_callback {
    use std::sync::Arc;

    use antecedent::analysis::compiled_local_cyclic::{
        DeclaredCyclicMechanism, LocalCyclicRun, compile_local_cyclic,
    };
    use antecedent::gcm::local_cyclic::LocalCyclicPolicy;
    use antecedent::gcm::nonlinear_equilibrium::Clamp;
    use antecedent_core::{
        BatchCallback, CallbackError, CallbackImplementation, CallbackOutput, CallbackSpec,
        ExecutionContext,
    };

    /// `a = 0.4 b + u_a`: the module's linear fixture, declared as a callback with its derivative.
    const A_ON_B: f64 = 0.4;
    /// `b = 0.5 a + u_b`.
    const B_ON_A: f64 = 0.5;

    #[derive(Debug)]
    struct Linear {
        spec: CallbackSpec,
        weight: f64,
    }

    impl Linear {
        fn callback(id: &str, weight: f64) -> Arc<dyn BatchCallback> {
            Arc::new(Self {
                spec: CallbackSpec {
                    name: id.to_owned(),
                    inputs: Arc::from(vec!["x".to_owned()]),
                    output: CallbackOutput::Real,
                    dependencies: Arc::from([]),
                    implementation: CallbackImplementation::Runtime,
                },
                weight,
            })
        }
    }

    impl BatchCallback for Linear {
        fn spec(&self) -> &CallbackSpec {
            &self.spec
        }
        fn call(&self, inputs: &[&[f64]], out: &mut [f64]) -> Result<(), CallbackError> {
            for (row, slot) in out.iter_mut().enumerate() {
                *slot = self.weight * inputs[0][row];
            }
            Ok(())
        }
        fn value_and_derivatives(&self, inputs: &[f64]) -> Result<(f64, Vec<f64>), CallbackError> {
            Ok((self.weight * inputs[0], vec![self.weight]))
        }
    }

    fn mechanisms() -> Vec<DeclaredCyclicMechanism> {
        vec![
            DeclaredCyclicMechanism {
                id: "a".into(),
                reads: vec![1],
                callback: Linear::callback("a", A_ON_B),
            },
            DeclaredCyclicMechanism {
                id: "b".into(),
                reads: vec![0],
                callback: Linear::callback("b", B_ON_A),
            },
        ]
    }

    fn close(values: &[f64], expected: [f64; 2], what: &str) {
        assert_eq!(values.len(), 2, "{what}");
        for (got, want) in values.iter().zip(expected) {
            assert!((got - want).abs() < 1e-9, "{what}: {got} vs {want}");
        }
    }

    /// The compiled local feedback callback program solves the linear loop `a = 0.4 b + u_a`,
    /// `b = 0.5 a + u_b` to its closed-form equilibrium `a = (u_a + 0.4 u_b) / 0.8`,
    /// `b = (u_b + 0.5 u_a) / 0.8`; under the clamp `b = 0.9` it returns `a = 0.4 * 0.9 + u_a`;
    /// and from the factual state `(1.25, 0.625)` it abduces `u = (1, 0)` and returns the
    /// hand-solved shared-noise counterfactual under the clamp, `a = 0.36 + 1`, `b = 0.9`.
    #[test]
    fn the_compiled_callback_loop_solves_to_the_closed_form_equilibria() {
        let ctx = ExecutionContext::for_tests(1);
        let (u_a, u_b) = (0.4, -0.2);
        let determinant = 1.0 - A_ON_B * B_ON_A;
        let unclamped = LocalCyclicRun {
            noise: vec![u_a, u_b],
            clamps: Vec::new(),
            initial: vec![0.0, 0.0],
            factual: None,
            policy: LocalCyclicPolicy::default(),
        };
        let solved = compile_local_cyclic(&mechanisms(), &unclamped, &ctx)
            .expect("the callback loop compiles");
        antecedent::evidence_unit!("capability", "cyclic.local_cyclic_callback");
        close(
            &solved.result().values,
            [(u_a + A_ON_B * u_b) / determinant, (u_b + B_ON_A * u_a) / determinant],
            "unclamped equilibrium",
        );
        assert!(solved.counterfactual().is_none(), "no factual state, no counterfactual");

        let clamp = 0.9;
        let factual = vec![1.25, 0.625];
        let clamped = LocalCyclicRun {
            noise: vec![u_a, u_b],
            clamps: vec![Clamp { variable: 1, value: clamp }],
            initial: vec![0.0, 0.0],
            factual: Some(factual.clone()),
            policy: LocalCyclicPolicy::default(),
        };
        let solved =
            compile_local_cyclic(&mechanisms(), &clamped, &ctx).expect("the clamped loop compiles");
        close(&solved.result().values, [A_ON_B * clamp + u_a, clamp], "clamped equilibrium");
        // Abduction: u_a = 1.25 - 0.4 * 0.625 = 1, u_b = 0.625 - 0.5 * 1.25 = 0.
        let abduced = (factual[0] - A_ON_B * factual[1], factual[1] - B_ON_A * factual[0]);
        assert!((abduced.0 - 1.0).abs() < 1e-15 && abduced.1.abs() < 1e-15);
        let counterfactual =
            solved.counterfactual().expect("a factual state gives a counterfactual");
        close(
            &counterfactual.values,
            [A_ON_B * clamp + abduced.0, clamp],
            "shared-noise counterfactual",
        );
    }
}
