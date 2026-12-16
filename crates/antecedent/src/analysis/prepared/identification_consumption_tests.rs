//! Consumption of a retained identification by the sealed linear estimator.
//!
//! The pure decision is replayed on every single-field fact. The same verdicts are
//! then replayed, before any fit, through lowering install, prepared rebind, and
//! the sealed replay.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, Diagnostic, DiagnosticKind, DiagnosticSeverity,
    ExecutionContext, IdentificationStatus, InterventionContrast, InterventionWorld,
    ScientificTarget, ScientificWorldId, TargetForm, WorldCollection,
};
use antecedent_data::TabularData;
use antecedent_graph::Dag;
use antecedent_identify::{
    CompiledIdentificationProduct, CompiledProductParts, Consumption, ConsumptionFacts,
    IdentificationClaimClass, IdentificationObligation, IdentificationOutcome,
    IdentificationResult, consumption_decision,
};

use super::{CheckedLinearOperation, PreparedExecution, PreparedStudy};
use crate::Study;
use crate::analysis::builder::RefuteSuite;
use crate::analysis::lowering::reinstall_for_consumption;
use crate::error::CausalError;

fn ready_facts() -> ConsumptionFacts {
    ConsumptionFacts {
        bound: true,
        target: true,
        form_supported: true,
        worlds: true,
        assembled: true,
        handoff: true,
        outcome: IdentificationOutcome::Identified,
        class: IdentificationClaimClass::IdentifiedClaim,
        assembled_outcome: IdentificationOutcome::Identified,
        assembled_class: IdentificationClaimClass::IdentifiedClaim,
        assembled_present: true,
        bounded_search: false,
        licensed_nonparametric: true,
        premises: true,
        factors: true,
        functional: true,
        estimator_matches: true,
        estimator_eligible: true,
    }
}

#[test]
fn consumption_decision_names_each_single_field_mismatch() {
    let ready = ready_facts();
    assert_eq!(consumption_decision(ready), Consumption::Accepted);
    let cases = [
        (ConsumptionFacts { bound: false, ..ready }, Consumption::Binding),
        (ConsumptionFacts { target: false, ..ready }, Consumption::Target),
        (ConsumptionFacts { form_supported: false, ..ready }, Consumption::Form),
        (ConsumptionFacts { worlds: false, ..ready }, Consumption::World),
        (ConsumptionFacts { assembled: false, ..ready }, Consumption::Assembled),
        (ConsumptionFacts { handoff: false, ..ready }, Consumption::Handoff),
        (ConsumptionFacts { bounded_search: true, ..ready }, Consumption::SearchExhausted),
        (
            ConsumptionFacts { outcome: IdentificationOutcome::TimedOut, ..ready },
            Consumption::SearchExhausted,
        ),
        (
            ConsumptionFacts {
                outcome: IdentificationOutcome::Unidentified,
                class: IdentificationClaimClass::ModelConditional,
                ..ready
            },
            Consumption::NotIdentified,
        ),
        (
            ConsumptionFacts {
                outcome: IdentificationOutcome::Unidentified,
                class: IdentificationClaimClass::ModelConditional,
                bounded_search: true,
                ..ready
            },
            Consumption::SearchExhausted,
        ),
        (
            ConsumptionFacts {
                outcome: IdentificationOutcome::Unsupported,
                class: IdentificationClaimClass::ModelConditional,
                ..ready
            },
            Consumption::Unsupported,
        ),
        (
            ConsumptionFacts { class: IdentificationClaimClass::ModelConditional, ..ready },
            Consumption::Status,
        ),
        (ConsumptionFacts { premises: false, ..ready }, Consumption::MissingPremises),
        (ConsumptionFacts { factors: false, ..ready }, Consumption::Factor),
        (ConsumptionFacts { functional: false, ..ready }, Consumption::Functional),
        (ConsumptionFacts { estimator_matches: false, ..ready }, Consumption::Estimator),
        (ConsumptionFacts { estimator_eligible: false, ..ready }, Consumption::Unsupported),
    ];
    for (facts, verdict) in cases {
        assert_eq!(consumption_decision(facts), verdict);
    }
}

fn no_fit<T, E>(body: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    let attempt = antecedent_core::execution_attempt::observe_execution(body);
    let fits = attempt.report.physical(antecedent_core::execution_attempt::PhysicalEvent::ModelFit);
    assert_eq!(fits.unwrap_or(0), 0, "the consumption decision runs before fit");
    attempt.result
}

fn expect_verdict(result: Result<(), CausalError>, verdict: &str) {
    match verdict {
        "accepted" => {
            result.expect("the sealed estimator consumes the retained product");
        }
        "handoff" => {
            let error = result.expect_err("a different retained product");
            assert_eq!(error.reason_code(), Some("quantity_semantics_mismatch"));
            assert!(error.to_string().contains("differs from the estimator"), "{error}");
        }
        other => {
            let error = result.expect_err(other);
            assert_eq!(error.reason_code(), Some("quantity_semantics_mismatch"), "{error}");
            let needle = format!("linear admission mismatch: {other}");
            assert!(error.to_string().contains(&needle), "{error}");
        }
    }
}

fn linear_mut(study: &mut PreparedStudy) -> &mut CheckedLinearOperation {
    let PreparedExecution::CheckedLinear(operation) = &mut study.state.execution else {
        panic!("the static linear route seals a linear operation");
    };
    operation
}

fn parts_from(product: &CompiledIdentificationProduct) -> CompiledProductParts {
    let mut parts = CompiledProductParts::new(product.outcome(), product.claim_class());
    parts.required_factors = product.required_factors().to_vec();
    parts.world_obligations = product.world_obligations().to_vec();
    parts.assembled = product.assembled_obligation().cloned();
    parts.unresolved_obligations = product.unresolved_obligations().to_vec();
    parts
}

fn relabel_obligations(
    product: &CompiledIdentificationProduct,
    outcome: IdentificationOutcome,
    class: IdentificationClaimClass,
) -> (Vec<IdentificationObligation>, Option<IdentificationObligation>) {
    let worlds = product
        .world_obligations()
        .iter()
        .map(|obligation| {
            IdentificationObligation::for_world(
                obligation.world().expect("a world obligation names its world"),
                outcome,
                class,
                Vec::new(),
                None,
            )
        })
        .collect();
    let assembled = product
        .assembled_obligation()
        .map(|_| IdentificationObligation::assembled(outcome, class, Vec::new(), None));
    (worlds, assembled)
}

fn failure_product(
    result: &IdentificationResult,
    product: &CompiledIdentificationProduct,
    target: &ScientificTarget,
    outcome: IdentificationOutcome,
    class: IdentificationClaimClass,
    search: bool,
) -> CompiledIdentificationProduct {
    let mut source = result.clone();
    source.estimands.clear();
    source.status = IdentificationStatus::NotIdentified;
    source.diagnostics.clear();
    if search {
        source.diagnostics.push(Diagnostic::new(
            "identify.backdoor.search_bounded",
            DiagnosticKind::Execution,
            DiagnosticSeverity::Warning,
            "the search stopped",
        ));
    }
    let (worlds, assembled) = relabel_obligations(product, outcome, class);
    let mut parts = CompiledProductParts::new(outcome, class);
    parts.world_obligations = worlds;
    parts.assembled = assembled;
    CompiledIdentificationProduct::retain_for_target(&source, parts, target)
        .expect("a non-identified product can bind its worlds")
}

fn relabelled_target(target: &ScientificTarget) -> ScientificTarget {
    let TargetForm::Contrast(contrast) = target.form() else {
        panic!("the linear route is a contrast");
    };
    let shifted: Vec<_> = contrast
        .worlds()
        .worlds()
        .iter()
        .map(|world| {
            InterventionWorld::new(
                ScientificWorldId::from_raw(world.id().raw() + 10),
                world.action().clone(),
                world.is_reference(),
                world.binding().clone(),
                world.time().clone(),
            )
            .expect("the same action under a new label")
        })
        .collect();
    let reference = shifted.iter().find(|world| world.is_reference()).expect("reference").id();
    let active = shifted.iter().find(|world| !world.is_reference()).expect("active").id();
    let worlds = WorldCollection::new(shifted).expect("two worlds");
    let contrast = InterventionContrast::difference(worlds, active, reference, reference)
        .expect("the same contrast");
    let relabelled = ScientificTarget::new(
        TargetForm::Contrast(contrast),
        target.assumptions().clone(),
        target.inference(),
    );
    assert_eq!(relabelled.identity(), target.identity(), "labels are not part of the target");
    relabelled
}

fn apply(operation: &mut CheckedLinearOperation, case: &str) {
    let plan = operation.common.physical.as_ref();
    let linear = plan.linear.as_ref().expect("compiled linear operation");
    let result = linear.identification.identification.clone();
    let target = operation.compiled.target().clone();
    let product = operation.compiled.identification().clone();
    match case {
        "accepted" => {}
        "binding" => {
            let unbound = CompiledIdentificationProduct::retain(&result, parts_from(&product))
                .expect("retain");
            assert!(unbound.target_identity().is_none());
            operation.testing_use_product(unbound);
        }
        "target" => {
            let query = AverageEffectQuery::with_levels(
                antecedent_core::VariableId::from_raw(0),
                antecedent_core::VariableId::from_raw(1),
                0.0,
                2.0,
            );
            let changed = crate::planner::linear_gaussian_scientific_problem_in_units(
                &query,
                false,
                "unspecified",
            )
            .expect("target");
            operation.testing_map_plan(|plan| {
                if let Some(lowered) = plan.lowered.as_mut() {
                    *lowered = Arc::new(lowered.as_ref().clone().with_target(changed));
                }
            });
        }
        "world" => {
            let relabelled = relabelled_target(&target);
            operation.testing_map_plan(|plan| {
                if let Some(lowered) = plan.lowered.as_mut() {
                    *lowered = Arc::new(lowered.as_ref().clone().with_target(relabelled));
                }
            });
        }
        "assembled" => {
            let mut parts = parts_from(&product);
            parts.assembled = None;
            let raw = CompiledIdentificationProduct::retain(&result, parts).expect("retain");
            operation.testing_use_product(raw.with_target_digest(&target));
        }
        "handoff" => operation.testing_map_plan(|plan| {
            if let Some(lowered) = plan.lowered.as_mut() {
                *lowered = Arc::new(lowered.as_ref().clone().with_retained_product(None));
            }
        }),
        "search_exhaustion" => {
            let mut source = result.clone();
            source.diagnostics.push(Diagnostic::new(
                "identify.backdoor.search_bounded",
                DiagnosticKind::Execution,
                DiagnosticSeverity::Warning,
                "the search stopped",
            ));
            let rebound = CompiledIdentificationProduct::retain_for_target(
                &source,
                parts_from(&product),
                &target,
            )
            .expect("identified product with a bounded search");
            assert!(!rebound.bounded_search_diagnostics().is_empty());
            operation.testing_use_product(rebound);
        }
        "timed_out" => operation.testing_use_product(failure_product(
            &result,
            &product,
            &target,
            IdentificationOutcome::TimedOut,
            IdentificationClaimClass::ModelConditional,
            false,
        )),
        "non_identification" => operation.testing_use_product(failure_product(
            &result,
            &product,
            &target,
            IdentificationOutcome::Unidentified,
            IdentificationClaimClass::ModelConditional,
            false,
        )),
        "search_on_unidentified" => operation.testing_use_product(failure_product(
            &result,
            &product,
            &target,
            IdentificationOutcome::Unidentified,
            IdentificationClaimClass::ModelConditional,
            true,
        )),
        _ => apply_remaining(operation, case),
    }
}

fn apply_remaining(operation: &mut CheckedLinearOperation, case: &str) {
    let plan = operation.common.physical.as_ref();
    let linear = plan.linear.as_ref().expect("compiled linear operation");
    let result = linear.identification.identification.clone();
    let target = operation.compiled.target().clone();
    let product = operation.compiled.identification().clone();
    match case {
        "premise" => {
            let mut source = result.clone();
            assert!(!source.required_assumptions.entries.is_empty(), "the route names a premise");
            source.required_assumptions.entries.pop();
            let rebound = CompiledIdentificationProduct::retain_for_target(
                &source,
                parts_from(&product),
                &target,
            )
            .expect("identified product missing a premise");
            operation.testing_use_product(rebound);
        }
        "unsupported" => operation.testing_use_product(failure_product(
            &result,
            &product,
            &target,
            IdentificationOutcome::Unsupported,
            IdentificationClaimClass::ModelConditional,
            false,
        )),
        "factor" => {
            let mut parts = parts_from(&product);
            assert!(!parts.required_factors.is_empty(), "the estimator requires a factor");
            parts.required_factors.clear();
            let rebound = CompiledIdentificationProduct::retain_for_target(&result, parts, &target)
                .expect("product without factors");
            operation.testing_use_product(rebound);
        }
        "expression" => {
            let mut source = result.clone();
            source.estimands[0].method = Arc::from("frontdoor");
            let rebound = CompiledIdentificationProduct::retain_for_target(
                &source,
                parts_from(&product),
                &target,
            )
            .expect("product with a different functional");
            operation.testing_use_product(rebound);
        }
        "method" => operation.testing_map_plan(|plan| {
            plan.logical.record.estimator = None;
        }),
        "ineligible" => operation.testing_map_plan(|plan| {
            plan.logical.record.estimator = Some(Arc::from("propensity.weighting"));
            if let Some(lowered) = plan.lowered.as_mut() {
                *lowered =
                    Arc::new(lowered.as_ref().clone().with_estimator(Some(
                        crate::strategy_table::EstimatorId::PropensityWeighting,
                    )));
            }
        }),
        "status" => {
            let mut source = result;
            source.status = IdentificationStatus::IdentifiedUnderParametricRestrictions;
            let rebound = crate::analysis::compiled_linear::retain_from_structure(&source, &target)
                .expect("model-conditional product");
            operation.testing_use_product(rebound);
        }
        _ => panic!("unknown case {case}"),
    }
}

fn drive(
    operation: &mut CheckedLinearOperation,
    study: &Study,
    data: &TabularData,
    ctx: &ExecutionContext,
    verdict: &str,
) {
    let plan = operation.common.physical.as_ref().clone();
    let lowered = plan.lowered().expect("lowered").clone();
    let installed = no_fit(|| reinstall_for_consumption(study, plan, lowered, ctx));
    expect_verdict(installed.map(drop), verdict);

    let rebound = no_fit(|| operation.rebind_with_context(data, ctx));
    expect_verdict(rebound.map(drop), verdict);

    let replayed = no_fit(|| operation.replay_consumed_identification());
    expect_verdict(replayed, verdict);
    if verdict != "accepted" {
        let executed = no_fit(|| operation.execute(data, ctx));
        expect_verdict(executed.map(drop), verdict);
    }
}

fn study() -> (Study, TabularData) {
    let schema = CausalSchemaBuilder::new()
        .continuous("t")
        .treatment()
        .continuous("y")
        .outcome()
        .build()
        .unwrap();
    let treatment = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let outcome = [1.0, 3.1, 0.9, 2.9, 1.0, 3.0];
    let columns: [(&str, &[f64]); 2] = [("t", &treatment), ("y", &outcome)];
    let data = TabularData::try_from_schema_f64(schema.clone(), columns).unwrap();
    let graph = Dag::from_named_edges(&schema, &[("t", "y")]).unwrap();
    let query =
        AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
    let study = Study::tabular(data.clone())
        .graph(graph)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    (study, data)
}

#[test]
fn sealed_estimator_consumption_is_replayed_before_fit() {
    let (study, data) = study();
    let ctx = ExecutionContext::for_tests(1);
    let baseline = study.prepare(&ctx).expect("prepare the static linear route");
    assert!(baseline.compiled_linear_program().is_some());
    let cases = [
        ("accepted", "accepted"),
        ("binding", "binding"),
        ("target", "target"),
        ("world", "world"),
        ("assembled", "assembled"),
        ("handoff", "handoff"),
        ("search_exhaustion", "search_exhaustion"),
        ("timed_out", "search_exhaustion"),
        ("non_identification", "non_identification"),
        ("search_on_unidentified", "search_exhaustion"),
        ("premise", "premise"),
        ("unsupported", "unsupported"),
        ("factor", "factor"),
        ("expression", "expression"),
        ("method", "method"),
        ("ineligible", "unsupported"),
        ("status", "status"),
    ];
    for (case, verdict) in cases {
        let mut prepared = baseline.clone();
        apply(linear_mut(&mut prepared), case);
        drive(linear_mut(&mut prepared), &study, &data, &ctx, verdict);
    }
}
