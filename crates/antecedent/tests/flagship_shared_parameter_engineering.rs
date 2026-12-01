//! Engineering tests of the surface `flagship_shared_parameter.rs` covers. `flagship_shared_parameter.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::{FlagshipDependence, FlagshipError, FlagshipWorkflow, load_decision};
use antecedent_contract::mixed_module::{
    CutFeedback, GaussianLaw, MixedModulePolicy, SharedParameterModel,
};
use antecedent_core::ExecutionContext;

fn model(feedback_weight: f64) -> SharedParameterModel {
    SharedParameterModel {
        margin_prior: GaussianLaw { mean: 0.5, variance: 2.0 },
        cost_prior: GaussianLaw { mean: -0.4, variance: 1.0 },
        pooling_weight: 0.4,
        margin_observation: GaussianLaw { mean: 1.3, variance: 0.25 },
        cost_observation: GaussianLaw { mean: 2.1, variance: 0.5 },
        specific_prior: GaussianLaw { mean: 0.3, variance: 1.5 },
        feedback_weight,
    }
}

fn dependence(model: SharedParameterModel) -> FlagshipDependence {
    FlagshipDependence::SharedParameter {
        id: "shared-theta".to_owned(),
        model,
        margin_temporal: 0.0,
        temporal_cost: 0.0,
    }
}

fn variance_under(
    ctx: &ExecutionContext,
    model: SharedParameterModel,
    policy: &MixedModulePolicy,
) -> (f64, f64, String) {
    let workflow =
        FlagshipWorkflow::execute_with_policy(ctx, dependence(model), policy).expect("workflow");
    let artifact = workflow.export_decision().expect("export");
    let authority = workflow.into_authority();
    let loaded =
        load_decision(&artifact.bytes, Some(&artifact.identity), &authority, ctx).expect("load");
    (loaded.mean, loaded.variance, artifact.identity)
}

#[test]
fn the_cut_dependence_responds_to_the_second_module_precision() {
    let ctx = ExecutionContext::for_tests(0xF1A6);
    let cut = MixedModulePolicy::declared_modular("pooled theta", CutFeedback::Cut).unwrap();
    let base = model(1.0);
    let noisier =
        SharedParameterModel { cost_observation: GaussianLaw { mean: 2.1, variance: 4.0 }, ..base };
    let (_, tight, _) = variance_under(&ctx, base, &cut);
    let (_, loose, _) = variance_under(&ctx, noisier, &cut);
    // The cut posterior of theta ignores the second observation, but phi's
    // conditional on theta does not: a noisier second module weakens the link.
    assert!((tight - loose).abs() > 1.0e-9 * tight);
}

#[test]
fn a_malformed_shared_parameter_declaration_is_refused() {
    let ctx = ExecutionContext::for_tests(0xF1A6);
    let joint = MixedModulePolicy::coherent_joint();
    let bad = SharedParameterModel { pooling_weight: 1.5, ..model(1.0) };
    assert!(matches!(
        FlagshipWorkflow::execute_with_policy(&ctx, dependence(bad), &joint),
        Err(FlagshipError::Dependence(_))
    ));
    let unnamed = FlagshipDependence::SharedParameter {
        id: String::new(),
        model: model(1.0),
        margin_temporal: 0.0,
        temporal_cost: 0.0,
    };
    assert!(matches!(
        FlagshipWorkflow::execute_with_policy(&ctx, unnamed, &joint),
        Err(FlagshipError::Dependence(_))
    ));
}
