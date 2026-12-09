//! General finite counterfactual transport end to end: prepare once, evaluate
//! and refresh on exact laws, export the `counterfactual_transport_v2`
//! artifact, replay it from bytes and an expected identity in this process and
//! in a fresh one, and refuse every negative gate by name.
//!
//! Every expected number is enumerated by the independent finite-SCM oracle
//! from the target population's own structural model; the route only ever sees
//! the supplied regime laws. The fixtures live with the identifier's tests and
//! are included by path so one oracle serves every layer.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    dead_code,
    reason = "test fixtures: dyadic enumerated probabilities and exact bit comparisons are the assertion"
)]

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

use antecedent::analysis::temporal_path_transport::{
    TemporalPathSpec, compile_temporal_path_transport, consume_temporal_path_transport,
};
use antecedent::{
    CounterfactualTransportOptions, CounterfactualTransportPreparation,
    PreparedCounterfactualTransport, prepare_counterfactual_transport,
};
use antecedent_core::ExecutionContext;
use antecedent_expr::{ExactDiscreteLaw, ExactTransportData};
use antecedent_io::IoError;
use antecedent_io::counterfactual_transport_artifact::{
    ConsumedCounterfactualTransport, ConsumedCounterfactualTransportOutcome,
    CounterfactualTransportConsumeLimits as Limits, consume_counterfactual_transport_with_limits,
    identified_counterfactual_transport_artifact,
};
use antecedent_io::counterfactual_transport_wire::{
    CounterfactualTransportArtifactError as E, CounterfactualTransportArtifactWire as Wire,
    CounterfactualTransportExpectedIdentity,
};
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::{Case, Target, all_cases};
use std::sync::Arc;

const TOLERANCE: f64 = 1e-12;

/// A time-ordered path intervention is identified under the declared selection diagram, evaluated
/// against an independent finite-SCM target truth, and replayed from a portable artifact. This
/// source assertion is unearned.
#[test]
fn time_ordered_direct_path_transport_matches_independent_oracle() {
    antecedent::evidence_unit!("capability", "temporal.temporal_path_transport");
    let case = case_named("nonlinear_mediation_covariate_shift");
    let problem = adapter::problem(&case);
    let adapted = adapter::catalog(&case);
    let sources = Arc::from(adapter::sources(&case, &controllable_for(&case)));
    let data = adapter::laws(&case, &adapted);
    let id = |name: &str| adapter::variable_id(&case, name).raw();
    let spec = TemporalPathSpec {
        treatment: id("X"),
        outcome: id("Y"),
        control_bits: 0.0_f64.to_bits(),
        active_bits: 1.0_f64.to_bits(),
        outcome_level_bits: 1.0_f64.to_bits(),
        times: [("Z", 0), ("X", 1), ("M", 2), ("Y", 3)]
            .into_iter()
            .map(|(name, time)| (id(name), time))
            .collect(),
        active_edges: vec![(id("X"), id("Y"))],
    };
    let plan = compile_temporal_path_transport(
        problem,
        Arc::from("target"),
        sources,
        adapted.catalog,
        data,
        spec.clone(),
        options_of(&case),
        &ctx(),
    )
    .expect("time-ordered path transport compiler");
    assert_eq!(plan.plan_view().route().as_str(), "TemporalPathTransport");
    let result = plan.execute(&ctx()).expect("two identified target worlds");
    let active = target_labelled(&case, "Y_{x1,M_{x0}}").expected_value.unwrap();
    let baseline = target_labelled(&case, "Y_{x0,M_{x0}}").expected_value.unwrap();
    assert!((result.active.probability() - active).abs() <= TOLERANCE);
    assert!((result.baseline.probability() - baseline).abs() <= TOLERANCE);
    assert!((result.contrast - (active - baseline)).abs() <= TOLERANCE);
    let bytes = plan.export(&result, &ctx()).expect("path artifact");
    let replay = consume_temporal_path_transport(&bytes, plan.lowered().identity(), &ctx())
        .expect("independent path transport replay");
    assert_eq!(replay.contrast.to_bits(), result.contrast.to_bits());

    let mut invalid = spec;
    invalid.times[2].1 = 1;
    let adapted = adapter::catalog(&case);
    let invalid_data = adapter::laws(&case, &adapted);
    assert!(
        compile_temporal_path_transport(
            adapter::problem(&case),
            Arc::from("target"),
            Arc::from(adapter::sources(&case, &controllable_for(&case))),
            adapted.catalog,
            invalid_data,
            invalid,
            options_of(&case),
            &ctx(),
        )
        .is_err()
    );
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn case_named(name: &str) -> Case {
    all_cases().into_iter().find(|c| c.name == name).expect("fixture exists")
}

fn target_labelled<'a>(case: &'a Case, label: &str) -> &'a Target {
    case.targets.iter().find(|t| t.label == label).expect("target exists")
}

fn controllable_for(case: &Case) -> Vec<&'static str> {
    if case.name == "missing_interventional_evidence" {
        vec!["X"]
    } else {
        adapter::evidence_controllable(case)
    }
}

fn names_of(case: &Case) -> Vec<String> {
    case.graph.observed.iter().map(|n| (*n).to_owned()).collect()
}

fn options_of(case: &Case) -> CounterfactualTransportOptions {
    CounterfactualTransportOptions { variable_names: names_of(case), ..Default::default() }
}

fn prepare(
    case: &Case,
    target: &Target,
    with_evidence: bool,
    options: &CounterfactualTransportOptions,
    ctx: &ExecutionContext,
) -> Result<CounterfactualTransportPreparation, IoError> {
    let problem = adapter::problem(case);
    let adapted = adapter::catalog(case);
    let sources = adapter::sources(case, &controllable_for(case));
    let query = adapter::query(case, &target.query, sources);
    let evidence = with_evidence.then(|| adapter::laws(case, &adapted));
    prepare_counterfactual_transport(&problem, &query, &adapted.catalog, evidence, options, ctx)
}

fn identified(case: &Case, target: &Target) -> PreparedCounterfactualTransport {
    match prepare(case, target, true, &options_of(case), &ctx())
        .unwrap_or_else(|e| panic!("{} / {}: {e}", case.name, target.label))
    {
        CounterfactualTransportPreparation::Identified(prepared) => *prepared,
        other @ CounterfactualTransportPreparation::ProvenNonTransportable(_) => {
            panic!("{} / {}: expected a derivation, got {other:?}", case.name, target.label)
        }
    }
}

fn live_counterfactual_supported() -> bool {
    cfg!(feature = "development")
        || antecedent_io_core::unit_support::capability_status(
            "design_based.counterfactual_transport_evaluation",
        )
        .is_some_and(|(admitted, _)| admitted)
}

fn refusal(error: &IoError) -> (&'static str, String) {
    match error {
        IoError::Refused { code, message } => (*code, message.clone()),
        other => panic!("expected a coded refusal, got {other:?}"),
    }
}

fn consume_typed(
    bytes: &[u8],
    expected: &CounterfactualTransportExpectedIdentity,
    ctx: &ExecutionContext,
) -> Result<ConsumedCounterfactualTransport, E> {
    consume_counterfactual_transport_with_limits(bytes, expected, Limits::default(), ctx)
}

fn consumed_probability(consumed: &ConsumedCounterfactualTransport) -> f64 {
    match &consumed.outcome {
        ConsumedCounterfactualTransportOutcome::Identified(identified) => {
            identified.point.probability
        }
        ConsumedCounterfactualTransportOutcome::Obstructed(_) => {
            panic!("expected an identified artifact")
        }
    }
}

/// A producer's exported artifact together with the independent truth.
struct Exported {
    case: Case,
    bytes: Vec<u8>,
    identity: CounterfactualTransportExpectedIdentity,
    truth: f64,
}

fn export_case(name: &str, label: &str) -> Exported {
    let case = case_named(name);
    let target = target_labelled(&case, label).clone();
    let opts = options_of(&case);
    let prepared = prepare(&case, &target, false, &opts, &ctx()).unwrap();
    let derivation = prepared.identified().unwrap().derivation();
    let adapted = adapter::catalog(&case);
    let data = adapter::laws(&case, &adapted);
    let point = antecedent_estimate::evaluate_counterfactual_transport(
        derivation,
        &data,
        opts.evaluation,
        &ctx(),
    )
    .unwrap();
    let wire = identified_counterfactual_transport_artifact(
        derivation,
        &data,
        opts.evaluation,
        &opts.variable_names,
        &point,
    )
    .unwrap();
    Exported {
        bytes: wire.export().unwrap(),
        identity: wire.identity(),
        truth: target.expected_value.expect("an identified target is defined"),
        case,
    }
}

/// The two-source conditional fixture most mutations act on.
fn joint_case() -> Exported {
    export_case("joint_counterfactual_two_source_regimes", "Y_{x1}=1,X=0")
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the fixture has finite dyadic masses; multiplying maps them to whole counts"
)]
fn counterfactual_bundle_replays_exact_and_sampled_affine_decisions() {
    use antecedent::analysis::composition::{
        BundleBuilder, BundleStage, NodeKind, SuppliedSources, consume, describe_artifact,
        export_bundle, mean_decision_bytes_in,
    };
    use antecedent_contract::ScientificQuantity;
    use antecedent_design::decision_artifact::DecisionContractArtifact;
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
        UtilityExpr,
    };
    use antecedent_estimate::counterfactual_transport_sampled::{
        OverlapDeclaration, SampledAxis, SampledRegimeCounts, SampledRegimeCountsParts,
        SampledTransportLimits, SampledTransportRequest, SamplingDesign, UnseenCellRule,
    };
    use antecedent_io::sampled_counterfactual_transport_artifact::sampled_counterfactual_transport_artifact;
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.counterfactual_transport_decision_bundle_recomputation"
    );

    if !live_counterfactual_supported() {
        // A traced evidence run that skipped here would record a pass with no assertion.
        assert!(
            !std::hint::black_box(cfg!(feature = "evidence-trace")),
            "the evidence build must admit the live route"
        );
        return;
    }
    let case = case_named("joint_counterfactual_two_source_regimes");
    let target = &case.targets[0];
    let truth = target.expected_value.unwrap();
    let context = ctx();
    let identified_target = identified(&case, target);
    let fit = identified_target.estimate(&context).unwrap();
    let derivation = fit.derivation();
    let tables = fit
        .data()
        .laws()
        .iter()
        .filter(|law| {
            derivation.cited.iter().any(|cited| {
                cited.regime == law.regime() && cited.population.as_ref() == law.population()
            })
        })
        .map(|law| {
            SampledRegimeCounts::try_new(SampledRegimeCountsParts {
                population: Arc::from(law.population()),
                regime: law.regime(),
                interventions: law
                    .interventions()
                    .iter()
                    .map(|atom| (atom.variable, atom.value.as_f64().unwrap()))
                    .collect(),
                axes: law
                    .axes()
                    .iter()
                    .map(|axis| SampledAxis {
                        variable: axis.variable,
                        levels: axis.values.iter().map(|value| value.as_f64().unwrap()).collect(),
                    })
                    .collect(),
                counts: law
                    .probabilities()
                    .iter()
                    .map(|&p| (p * 1_048_576.0).round() as u64)
                    .collect(),
                snapshot_identity: Arc::from(law.snapshot_identity()),
                design: SamplingDesign::IndependentUnits,
                structural_zeros: law
                    .probabilities()
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &p)| (p == 0.0).then_some(index))
                    .collect(),
            })
            .unwrap()
        })
        .collect();
    let request = SampledTransportRequest {
        tables,
        overlap: OverlapDeclaration::all_independent(),
        unseen_rule: UnseenCellRule::Refuse,
        limits: SampledTransportLimits::default(),
    };
    let (sample, _) =
        sampled_counterfactual_transport_artifact(derivation, &request, &names_of(&case), &context)
            .unwrap();
    for bytes in [fit.export_artifact().unwrap(), sample.export().unwrap()] {
        let kind = NodeKind::CounterfactualTransportResult;
        let described = describe_artifact(kind, &bytes).unwrap();
        let wire: antecedent_io::quantity_wire::ScientificQuantityWire =
            serde_json::from_str(&described.facts["quantity"]).unwrap();
        let quantity = ScientificQuantity::try_from(wire).unwrap();
        let action = |id: &str, utility: UtilityExpr| DecisionAction {
            id: id.into(),
            kind: ActionKind::Intervention,
            inputs: vec![quantity.clone()],
            utility,
        };
        let mut contract = DecisionContract {
            actions: vec![
                action("include", UtilityExpr::Input(0)),
                action(
                    "hold",
                    UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
                ),
            ],
            utility_units: "utility".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: Vec::new(),
            target_population: quantity.population_id.clone(),
            horizon: 0,
            structural_policy: StructuralPolicy::ReportOnly,
        };
        let terminal = mean_decision_bytes_in(
            &contract,
            &bytes,
            "decision",
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap();
        let declared =
            DecisionContractArtifact::new(contract.clone()).unwrap().to_bytes("contract").unwrap();
        let mut builder = BundleBuilder::new();
        builder.add_detected_artifact(Some("transport"), &bytes).unwrap();
        builder.add_detected_artifact(Some("contract"), &declared).unwrap();
        builder.add_detected_artifact(Some("decision"), &terminal).unwrap();
        builder.connect("transport", "decision").unwrap();
        builder.connect("contract", "decision").unwrap();
        let bundle = builder.build().unwrap();
        let encoded = export_bundle(&bundle, "counterfactual-transport").unwrap();
        let consumed = consume(&encoded, bundle.identity(), &SuppliedSources::default()).unwrap();
        consumed.require_verified().unwrap();
        assert!(
            (consumed.value("decision", "include.expected_utility").unwrap() - truth).abs() < 1e-4
        );
        assert_compiled_transport_bundle(&bundle, &context);
        contract.criterion = DecisionCriterion::Quantile { p: 0.5 };
        assert_eq!(
            mean_decision_bytes_in(
                &contract,
                &bytes,
                "requires-draws",
                &antecedent_core::ExecutionContext::for_tests(0)
            )
            .unwrap_err()
            .stage,
            BundleStage::UnsupportedLaw,
        );
    }
}

fn assert_compiled_transport_bundle(
    bundle: &antecedent::analysis::composition::CompositionBundle,
    context: &ExecutionContext,
) {
    use antecedent::analysis::composition::{
        BundleStage, compile_counterfactual_transport_decision_bundle_recomputation,
        consume_portable_counterfactual_transport_decision_bundle_recomputation,
    };
    use antecedent::analysis::composition_decision_terminal::DecisionBundleRecomputeError;
    use antecedent_core::execution::AdmissionPool;

    let plan =
        compile_counterfactual_transport_decision_bundle_recomputation(bundle.clone(), "decision")
            .unwrap();
    let run = plan.execute(context).unwrap();
    assert_eq!(run.bundle_identity, bundle.identity());
    assert_eq!(run.dependencies.len(), 3);
    assert_eq!(run.lowered_program_identity, *plan.lowered().identity().as_bytes());
    let portable = plan.export_portable(&run, context).unwrap();
    let replay = |ctx| {
        consume_portable_counterfactual_transport_decision_bundle_recomputation(
            &portable,
            bundle.identity(),
            plan.lowered().identity(),
            ctx,
        )
    };
    assert_eq!(replay(context).unwrap(), run);
    let check_stage = |error| match error {
        DecisionBundleRecomputeError::Bundle(error) => error.stage(),
        _ => None,
    };
    let limited = ctx().with_admission(AdmissionPool::fixed(1, 1));
    assert_eq!(
        check_stage(plan.execute(&limited).unwrap_err()),
        Some(BundleStage::ResourceRefused)
    );
    assert_eq!(check_stage(replay(&limited).unwrap_err()), Some(BundleStage::ResourceRefused));
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    assert_eq!(
        check_stage(plan.execute(&cancelled).unwrap_err()),
        Some(BundleStage::ExecutionCancelled)
    );

    assert!(
        consume_portable_counterfactual_transport_decision_bundle_recomputation(
            &portable,
            bundle.identity(),
            antecedent_core::SemanticDigest::from_bytes([0; 32]),
            context,
        )
        .is_err()
    );
}

fn reseal(mut wire: Wire) -> Vec<u8> {
    wire.data_digest = wire.expected_data_digest().unwrap();
    wire.premises_digest = wire.expected_premises_digest().unwrap();
    antecedent_io::to_cbor(&wire).unwrap()
}

// ---------------------------------------------------------------------------
// Positive: producer -> artifact -> independent consumer equals enumerated truth.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Lifecycle: prepare once, refresh rebuilds numbers, failures keep state.
// ---------------------------------------------------------------------------

fn shifted_mediation() -> Case {
    // The target population's covariate law changes; the structure does not.
    let case = case_named("nonlinear_mediation_covariate_shift");
    let source = finite_scm_oracle::population(&case.populations, "source").clone();
    let new_target = finite_scm_oracle::population(&case.populations, "target")
        .with_exo_law("Uz", finite_scm_oracle::bern(0.5));
    let mut shifted = case;
    shifted.populations = vec![
        finite_scm_oracle::Population::new("source", source),
        finite_scm_oracle::Population::new("target", new_target),
    ];
    shifted
}

#[test]
fn prepare_once_then_refresh_rebuilds_the_numbers_and_a_refused_refresh_keeps_state() {
    antecedent::evidence_unit!("capability", "design_based.counterfactual_transport_evaluation");
    if !live_counterfactual_supported() {
        // A traced evidence run that skipped here would record a pass with no assertion.
        assert!(
            !std::hint::black_box(cfg!(feature = "evidence-trace")),
            "the evidence build must admit the live route"
        );
        return;
    }
    let case = case_named("nonlinear_mediation_covariate_shift");
    // Y_{x0,M_{x0}} depends on the covariate law (Y_{x1,M_{x0}} does not).
    let target = target_labelled(&case, "Y_{x0,M_{x0}}").clone();
    let before_truth = target.expected_value.unwrap();

    // Prepared without evidence: decided once, nothing bound, no number.
    let unbound = match prepare(&case, &target, false, &options_of(&case), &ctx()).unwrap() {
        CounterfactualTransportPreparation::Identified(prepared) => *prepared,
        other @ CounterfactualTransportPreparation::ProvenNonTransportable(_) => {
            panic!("expected a derivation, got {other:?}")
        }
    };
    assert!(unbound.data().is_none());
    let error = unbound.estimate(&ctx()).unwrap_err();
    assert_eq!(refusal(&error).0, "transport_missing_provider");
    let canonical = unbound.derivation().canonical_text();
    let consumed_ops = unbound.derivation().search.operations_consumed;
    assert!(consumed_ops > 0);

    // Evaluate on supplied evidence without binding it.
    let adapted = adapter::catalog(&case);
    let original = adapter::laws(&case, &adapted);
    let one_off = unbound.evaluate(&original, &ctx()).unwrap();
    assert!((one_off.probability() - before_truth).abs() <= TOLERANCE);
    assert!(unbound.data().is_none(), "evaluate does not bind");

    // Refresh binds the evidence and builds the numerical state.
    let first = unbound.refresh(original.clone(), &ctx()).unwrap();
    let state = first.estimate(&ctx()).unwrap().probability();
    assert!((state - before_truth).abs() <= TOLERANCE);

    // Same shape, changed numbers: the new enumerated truth, not the stale one.
    let shifted = shifted_mediation();
    let shifted_truth = target.query.value(&shifted.populations).unwrap();
    assert!((shifted_truth - before_truth).abs() > 1e-3, "the shift moves the target value");
    let shifted_catalog = adapter::catalog(&shifted);
    let shifted_laws = adapter::laws(&shifted, &shifted_catalog);
    let second = first.refresh(shifted_laws, &ctx()).unwrap();
    let moved = second.estimate(&ctx()).unwrap().probability();
    assert!((moved - shifted_truth).abs() <= TOLERANCE, "{moved} vs {shifted_truth}");
    // The derivation is the one decided once: no search happened again.
    assert_eq!(second.derivation().canonical_text(), canonical);
    assert_eq!(second.derivation().search.operations_consumed, consumed_ops);
    // The earlier prepared value is untouched.
    assert_eq!(first.estimate(&ctx()).unwrap().probability().to_bits(), state.to_bits());

    // A refused refresh (a counted law) and a cancelled one leave the state.
    let mut laws = original.laws().to_vec();
    let law = &laws[0];
    laws[0] = ExactDiscreteLaw::try_empirical(
        law.population(),
        law.regime(),
        law.interventions().to_vec(),
        law.axes().to_vec(),
        law.probabilities().to_vec(),
        law.snapshot_identity(),
        law.tolerance(),
    )
    .unwrap();
    let counted = ExactTransportData::try_new(laws, 1 << 16).unwrap();
    let error = second.refresh(counted, &ctx()).unwrap_err();
    assert_eq!(refusal(&error).0, "route_not_supported");
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    let error = second.refresh(original, &cancelled).unwrap_err();
    assert_eq!(refusal(&error).0, "transport_budget_cancel");
    assert_eq!(second.estimate(&ctx()).unwrap().probability().to_bits(), moved.to_bits());

    // Refreshing exported evidence changes the data identity, not the premises.
    let first_identity = first.estimate(&ctx()).unwrap().identity().unwrap();
    let second_identity = second.estimate(&ctx()).unwrap().identity().unwrap();
    assert_eq!(first_identity.premises_digest, second_identity.premises_digest);
    assert_ne!(first_identity.data_digest, second_identity.data_digest);
}

// ---------------------------------------------------------------------------
// Obstructions: a replayed two-model witness, never a mere failure to derive.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Negative gates of the producer: missing factors, zero support, labels, bounds.
// ---------------------------------------------------------------------------

fn rebuilt(law: &ExactDiscreteLaw, population: &str) -> ExactDiscreteLaw {
    ExactDiscreteLaw::try_new(
        population,
        law.regime(),
        law.interventions().to_vec(),
        law.axes().to_vec(),
        law.probabilities().to_vec(),
        law.snapshot_identity(),
        law.tolerance(),
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// The consumer trusts nothing: resealed semantic mutations by slot.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// A fresh process holding only the file and the expected identity.
// ---------------------------------------------------------------------------
