//! Discovery, forest, model, holdout and calibration entries refuse inputs outside their stated
//! domains and keep the identities and values their documentation fixes.
//!
//! Each test states a documented rule and checks it on constructed inputs: temporal discovery
//! refuses an alpha outside (0, 1), an unknown variable, a series shorter than its lag window and
//! a context variable listed as a system variable; the causal forest refuses zero trees, a
//! treatment outside {0, 1}, a covariate column that does not match the rows and a target other
//! than all observed units; the discretized linear-Gaussian bridge and the noise table refuse
//! what their documentation lists, and a contrast of equal arms is exactly zero. Every control
//! input that differs only in the offending value is admitted, and no expected value comes from
//! an earlier output.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "exercises the deprecated direct facade entries")]

use std::fmt::Debug;
use std::sync::Arc;

use antecedent::CausalError;
use antecedent::discovery::{BackgroundKnowledge, DiscoverParams};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, Lag, MeasurementSpec,
    NodeRef, RoleHint, SmallRoleSet, TargetPopulation, ValueType, VariableId,
};
use antecedent_data::{
    EnvHoldoutSplit, Float64Column, LaggedFrame, MultiEnvironmentData, OwnedColumn,
    OwnedColumnarStorage, SamplingRegularity, TabularData, TimeIndex, TimeSeriesData,
    ValidityBitmap,
};
use antecedent_discovery::selective::structure::{DiscoveredStructure, StructureNode};
use antecedent_discovery::{
    DiscoveryConstraints, DiscoveryError, DiscoveryWorkspace, JpcmciPlus, MultiDatasetConstraints,
    Pcmci, PcmciPlus, TemporalConstraints,
};
use antecedent_estimate::joint_panel::decomposition::{
    ChangeComponent, PanelDecomposition, decompose_hybrid_law,
};
use antecedent_estimate::joint_panel::time_varying::{TemporalModelChoice, TemporalPanelDraw};
use antecedent_estimate::joint_panel::{
    PanelDraw, PanelError, PanelFamilyParameters, PanelParameters,
};
use antecedent_estimate::{
    CausalForest, EstimationError, LearnerSpec, LinearSpec, LogisticSpec, PreparedPropensityProblem,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::{Cpdag, Dag, DenseNodeId, Pag};
use antecedent_learn::PredictionTask;
use antecedent_model::compose::{
    ComposedLinearGaussian, ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor,
    MechanismForm, MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
};
use antecedent_model::discretized_scm::{
    DETAIL_COMPOSITION_INCOHERENT, DETAIL_DEGENERATE_MARGINAL, DETAIL_INTERVENTION_INVALID,
    DETAIL_LEVELS_OUT_OF_RANGE, DETAIL_LEVELS_UNDECLARED, DETAIL_UNKNOWN_VARIABLE, DiscreteArm,
    DiscreteContrast, DiscretizationMethod, DiscretizationPlan, DiscretizedLinearGaussian,
};
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, InterventionOverlay, MechanismSlot, ModelError,
    ModelView, NoiseOrigin, NoiseTable,
};
use antecedent_validate::{EnvironmentHoldout, SyntheticNullCalibration, ValidationError};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn id(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// The control input was admitted; its value.
fn admitted<T, E: Debug>(what: &str, result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: the control was refused: {error:?}"),
    }
}

/// The refusal of an input that must not be admitted.
fn refused<T: Debug, E>(what: &str, result: Result<T, E>) -> E {
    match result {
        Ok(value) => panic!("{what}: the input was admitted: {value:?}"),
        Err(error) => error,
    }
}

/// Uniform draw in `[0, 1)` from a seeded linear congruential state.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1_u64 << 53) as f64
}

// ---------------------------------------------------------------------------------------------
// Temporal discovery fixtures
// ---------------------------------------------------------------------------------------------

/// Two continuous series `x`, `y` with a lag-1 link from `x` to `y` and their own noise.
fn series(n: usize, seed: u64) -> TimeSeriesData {
    let mut builder = CausalSchemaBuilder::new();
    for name in ["x", "y"] {
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = 0.4 * x[t - 1] + 0.5 * (uniform(&mut state) - 0.5);
        y[t] = 0.75 * x[t - 1] + 0.2 * y[t - 1] + 0.3 * (uniform(&mut state) - 0.5);
    }
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(id(0), Arc::from(x), ValidityBitmap::all_valid(n)).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(id(1), Arc::from(y), ValidityBitmap::all_valid(n)).unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

fn two_environments() -> MultiEnvironmentData {
    MultiEnvironmentData::try_new(vec![series(120, 1), series(120, 2)]).unwrap()
}

fn vars() -> [VariableId; 2] {
    [id(0), id(1)]
}

fn constraints(alpha: f64) -> DiscoveryConstraints {
    DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::from_raw(0) },
        max_cond_size: 1,
        alpha,
        ..DiscoveryConstraints::default()
    }
}

fn pcmci_plus(alpha: f64) -> PcmciPlus {
    PcmciPlus::new().with_fdr(false).with_constraints(constraints(alpha))
}

fn jpcmci_plus(alpha: f64) -> JpcmciPlus {
    JpcmciPlus::new().with_fdr(false).with_constraints(constraints(alpha))
}

/// The unsupported-configuration message of a discovery refusal.
fn unsupported_message(error: &DiscoveryError) -> &'static str {
    match error {
        DiscoveryError::Unsupported { message } => message,
        other => panic!("expected an unsupported-configuration refusal, got {other:?}"),
    }
}

/// PCMCI+ on a prebuilt lagged frame refuses a significance level outside the open interval
/// (0, 1) with the documented message and admits the control level.
#[test]
fn pcmci_plus_frame_run_refuses_alpha_outside_the_open_unit_interval() {
    let data = series(150, 3);
    let ctx = ctx();
    // The frame depth is twice the maximum lag of one.
    let frame = LaggedFrame::from_series(&data, &vars(), 2, &ctx.kernel_policy).unwrap();
    for alpha in [0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
        let mut workspace = DiscoveryWorkspace::default();
        let error =
            refused("alpha", pcmci_plus(alpha).run_on_frame(&frame, &vars(), &mut workspace, &ctx));
        assert!(
            unsupported_message(&error).contains("alpha must be finite and in (0, 1)"),
            "alpha {alpha}: {error}"
        );
    }
    let mut workspace = DiscoveryWorkspace::default();
    let result = admitted(
        "alpha 0.05",
        pcmci_plus(0.05).run_on_frame(&frame, &vars(), &mut workspace, &ctx),
    );
    assert_eq!(result.algorithm.id.as_ref(), "pcmci_plus");
}

/// PCMCI+ over a series refuses a variable the series does not hold, an empty variable list and
/// a lag window that is not shorter than the series, each as a data refusal.
#[test]
fn pcmci_plus_run_refuses_unknown_variable_and_series_shorter_than_the_window() {
    let ctx = ctx();
    let data = series(150, 3);
    let mut workspace = DiscoveryWorkspace::default();
    admitted("control", pcmci_plus(0.05).run(&data, &vars(), &mut workspace, &ctx));

    let error = refused(
        "unknown variable",
        pcmci_plus(0.05).run(&data, &[id(0), id(9)], &mut workspace, &ctx),
    );
    assert!(matches!(error, DiscoveryError::Data(_)), "{error:?}");
    let error = refused("no variables", pcmci_plus(0.05).run(&data, &[], &mut workspace, &ctx));
    assert!(matches!(error, DiscoveryError::Data(_)), "{error:?}");

    // Five rows against a frame of depth six: the window exceeds the series.
    let short = series(5, 3);
    let wide = constraints(0.05);
    let wide = DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag: Lag::from_raw(3), min_lag: Lag::from_raw(0) },
        ..wide
    };
    let engine = PcmciPlus::new().with_fdr(false).with_constraints(wide);
    let error = refused("short series", engine.run(&short, &vars(), &mut workspace, &ctx));
    assert!(matches!(error, DiscoveryError::Data(_)), "{error:?}");
}

/// J-PCMCI+ refuses an alpha outside (0, 1), an empty system variable list, a context variable
/// that is also a system variable and windows longer than every environment; the control is
/// admitted.
#[test]
fn jpcmci_plus_run_refuses_invalid_levels_variables_and_windows() {
    let ctx = ctx();
    let multi = two_environments();
    let mut workspace = DiscoveryWorkspace::default();
    let result = admitted("control", jpcmci_plus(0.05).run(&multi, &vars(), &mut workspace, &ctx));
    assert_eq!(result.algorithm.id.as_ref(), "jpcmci_plus");

    for alpha in [0.0, 1.0, f64::NAN, 2.0] {
        let error = refused("alpha", jpcmci_plus(alpha).run(&multi, &vars(), &mut workspace, &ctx));
        assert!(
            unsupported_message(&error).contains("alpha must be finite and in (0, 1)"),
            "alpha {alpha}: {error}"
        );
    }
    let error = refused("no variables", jpcmci_plus(0.05).run(&multi, &[], &mut workspace, &ctx));
    assert!(unsupported_message(&error).contains("needs ≥1 system variable"), "{error}");

    let overlapping = DiscoveryConstraints {
        multi_dataset: MultiDatasetConstraints {
            context_variables: Arc::from(vec![id(0)]),
            ..MultiDatasetConstraints::default()
        },
        ..constraints(0.05)
    };
    let engine = JpcmciPlus::new().with_fdr(false).with_constraints(overlapping);
    let error = refused("context as system", engine.run(&multi, &vars(), &mut workspace, &ctx));
    assert!(error.to_string().contains("must not also appear in the system variable list"));

    // Two five-row environments against a frame of depth two cannot pool a lagged frame of
    // depth six once the lag window is three.
    let short = MultiEnvironmentData::try_new(vec![series(5, 1), series(5, 2)]).unwrap();
    let wide = DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag: Lag::from_raw(3), min_lag: Lag::from_raw(0) },
        ..constraints(0.05)
    };
    let engine = JpcmciPlus::new().with_fdr(false).with_constraints(wide);
    let error = refused("short environments", engine.run(&short, &vars(), &mut workspace, &ctx));
    assert!(matches!(error, DiscoveryError::Data(_)), "{error:?}");
}

/// The facade multi-environment discovery refuses an alpha outside (0, 1) and an empty variable
/// list as discovery refusals and admits the same call with a valid level.
#[test]
fn facade_jpcmci_plus_discovery_refuses_invalid_alpha_and_empty_variables() {
    let multi = two_environments();
    let ctx = ExecutionContext::production_default(0);
    let params = |alpha: f64| DiscoverParams {
        max_lag: 1,
        alpha,
        fdr: None,
        ci: antecedent::discovery_defaults::resolve_ci("parcorr", None).unwrap(),
        multi_dataset: MultiDatasetConstraints::default(),
        max_cond_size: 1,
        knowledge: BackgroundKnowledge::default(),
    };
    admitted(
        "control",
        antecedent::discovery::discover_jpcmci_plus(&multi, &vars(), &params(0.05), &ctx),
    );
    for alpha in [0.0, 1.0, f64::NAN] {
        let error = refused(
            "alpha",
            antecedent::discovery::discover_jpcmci_plus(&multi, &vars(), &params(alpha), &ctx),
        );
        match error {
            CausalError::Discovery(DiscoveryError::Unsupported { message }) => {
                assert!(message.contains("alpha must be finite and in (0, 1)"), "{message}");
            }
            other => panic!("alpha {alpha}: expected a discovery refusal, got {other:?}"),
        }
    }
    let error = refused(
        "no variables",
        antecedent::discovery::discover_jpcmci_plus(&multi, &[], &params(0.05), &ctx),
    );
    assert!(matches!(error, CausalError::Discovery(DiscoveryError::Unsupported { .. })));
}

// ---------------------------------------------------------------------------------------------
// Validation entries
// ---------------------------------------------------------------------------------------------

fn holdout_engine() -> JpcmciPlus {
    let tuned = DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::from_raw(1) },
        max_cond_size: 1,
        alpha: 0.15,
        ..DiscoveryConstraints::default()
    };
    JpcmciPlus::new().with_fdr(false).with_constraints(tuned)
}

fn not_applicable(error: &ValidationError) -> &'static str {
    match error {
        ValidationError::NotApplicable { message } => message,
        other => panic!("expected a not-applicable refusal, got {other:?}"),
    }
}

/// An environment holdout refuses a discovery environment that is also held out, an empty
/// subset, an environment index beyond the data and a single environment that cannot be split;
/// the disjoint split of two environments is admitted and reports agreement in `[0, 1]`.
#[test]
fn environment_holdout_refuses_overlapping_empty_and_single_environment_splits() {
    let multi = two_environments();
    let ctx = ExecutionContext::for_tests(4);
    let mut workspace = DiscoveryWorkspace::default();

    let split = EnvHoldoutSplit::try_prefix(2, 1).unwrap();
    let report = admitted(
        "disjoint split",
        EnvironmentHoldout::new(holdout_engine(), split).run(&multi, &vars(), &mut workspace, &ctx),
    );
    for ratio in [report.shared_frequency, report.jaccard] {
        assert!(ratio.is_nan() || (0.0..=1.0).contains(&ratio), "{ratio}");
    }

    let run = |split: EnvHoldoutSplit, data: &MultiEnvironmentData| {
        EnvironmentHoldout::new(holdout_engine(), split).run(
            data,
            &vars(),
            &mut DiscoveryWorkspace::default(),
            &ctx,
        )
    };
    let overlapping = EnvHoldoutSplit {
        discovery_envs: Arc::from(vec![0_usize, 1]),
        estimation_envs: Arc::from(vec![1_usize]),
    };
    let error = refused("overlap", run(overlapping, &multi));
    assert!(not_applicable(&error).contains("disjoint"), "{error:?}");

    let empty = EnvHoldoutSplit {
        discovery_envs: Arc::from(vec![0_usize]),
        estimation_envs: Arc::from(Vec::<usize>::new()),
    };
    let error = refused("empty holdout", run(empty, &multi));
    assert!(not_applicable(&error).contains("subset is empty"), "{error:?}");

    let beyond = EnvHoldoutSplit {
        discovery_envs: Arc::from(vec![0_usize]),
        estimation_envs: Arc::from(vec![7_usize]),
    };
    refused("environment beyond the data", run(beyond, &multi));

    // One environment cannot be split into discovery and holdout parts.
    refused("single-environment prefix", EnvHoldoutSplit::try_prefix(1, 1));
    let single = MultiEnvironmentData::try_new(vec![series(120, 1)]).unwrap();
    let second_held_out = EnvHoldoutSplit {
        discovery_envs: Arc::from(vec![0_usize]),
        estimation_envs: Arc::from(vec![1_usize]),
    };
    refused("one environment, two required", run(second_held_out, &single));
}

fn null_calibrator(
    alpha: f64,
    n_sim: u32,
    n_obs: usize,
    n_vars: usize,
) -> SyntheticNullCalibration {
    let tuned = DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::from_raw(1) },
        max_cond_size: 1,
        alpha: 0.05,
        ..DiscoveryConstraints::default()
    };
    SyntheticNullCalibration::new(
        Pcmci::new().with_fdr(false).with_constraints(tuned),
        alpha,
        n_sim,
        n_obs,
        n_vars,
    )
}

/// Synthetic-null calibration refuses zero replicates, fewer than eight observations, fewer than
/// two variables and a level outside (0, 1]; the control run reports a whole number of hits
/// among its eight link trials and reproduces under the same seed.
#[test]
fn synthetic_null_calibration_refuses_degenerate_configurations() {
    let mut workspace = DiscoveryWorkspace::default();
    let cases = [
        ("zero replicates", null_calibrator(0.05, 0, 80, 2)),
        ("seven observations", null_calibrator(0.05, 2, 7, 2)),
        ("one variable", null_calibrator(0.05, 2, 80, 1)),
        ("alpha zero", null_calibrator(0.0, 2, 80, 2)),
        ("alpha above one", null_calibrator(1.5, 2, 80, 2)),
        ("alpha NaN", null_calibrator(f64::NAN, 2, 80, 2)),
    ];
    for (what, calibrator) in cases {
        let error = refused(what, calibrator.run(&mut workspace, &ExecutionContext::for_tests(2)));
        assert!(matches!(error, ValidationError::NotApplicable { .. }), "{what}: {error:?}");
    }
    let error =
        refused("zero replicates", null_calibrator(0.05, 0, 80, 2).run(&mut workspace, &ctx()));
    assert!(not_applicable(&error).contains("n_sim>0"), "{error:?}");

    let first = admitted(
        "control",
        null_calibrator(0.05, 2, 80, 2).run(&mut workspace, &ExecutionContext::for_tests(2)),
    );
    // Two variables at lag one give four candidate links, so two runs are eight trials.
    let hits = first.empirical_fpr * 8.0;
    assert!((hits - hits.round()).abs() < 1e-12 && (0.0..=8.0).contains(&hits), "{hits}");
    assert_eq!(first.n_sim, 2);
    let again = admitted(
        "same seed",
        null_calibrator(0.05, 2, 80, 2).run(&mut workspace, &ExecutionContext::for_tests(2)),
    );
    assert_eq!(first.empirical_fpr.to_bits(), again.empirical_fpr.to_bits());
}

// ---------------------------------------------------------------------------------------------
// Structure stability
// ---------------------------------------------------------------------------------------------

fn static_node(raw: u32) -> NodeRef {
    NodeRef::Static(id(raw))
}

/// A three-node CPDAG with the listed edges; `true` is directed `a -> b`, `false` undirected.
fn cpdag(edges: &[(usize, usize, bool)]) -> DiscoveredStructure {
    let mut graph = Cpdag::empty();
    let ids: Vec<DenseNodeId> = (0..3).map(|v| graph.add_node(static_node(v)).unwrap()).collect();
    for &(a, b, directed) in edges {
        if directed {
            graph.insert_directed(ids[a], ids[b]).unwrap();
        } else {
            graph.insert_undirected(ids[a], ids[b]).unwrap();
        }
    }
    DiscoveredStructure::from_cpdag(&graph)
}

fn compile_message(error: CausalError) -> String {
    match error {
        CausalError::Compile { message } => message,
        other => panic!("expected a compile refusal, got {other:?}"),
    }
}

/// A published stability table refuses zero requested resamples, more structures than requested
/// resamples, a resample of another class, fewer than two successes and fewer than half of the
/// requests succeeding; the control table has the frequencies derived by hand.
#[test]
fn published_stability_frequencies_refuse_degenerate_tabulations() {
    let ctx = ExecutionContext::production_default(0);
    let chain = cpdag(&[(0, 1, false), (1, 2, false)]);
    let collider = cpdag(&[(0, 1, true), (2, 1, true)]);
    let sparse = cpdag(&[(0, 1, false)]);
    let resamples =
        vec![chain.clone(), chain.clone(), chain.clone(), collider.clone(), sparse.clone()];

    let table = admitted(
        "control",
        antecedent::analysis::published_stability_frequencies(chain.clone(), &resamples, 6, &ctx),
    );
    // Six requested, five returned a structure: one failed. The chain is three of five.
    assert_eq!((table.requested, table.succeeded, table.failed), (6, 5, 1));
    assert!((table.reference_frequency - 3.0 / 5.0).abs() < 1e-12);
    let (n0, n1, n2) = (
        StructureNode::from_node_ref(static_node(0)),
        StructureNode::from_node_ref(static_node(1)),
        StructureNode::from_node_ref(static_node(2)),
    );
    // Pair 0-1 is joined in all five, pair 1-2 in four (chain three, collider one), 0-2 never.
    assert!((table.adjacency_frequency(n0, n1) - 1.0).abs() < 1e-12);
    assert!((table.adjacency_frequency(n1, n2) - 4.0 / 5.0).abs() < 1e-12);
    assert!(table.adjacency_frequency(n0, n2).abs() < 1e-12);

    let published = |reference: &DiscoveredStructure, found: &[DiscoveredStructure], asked: u32| {
        antecedent::analysis::published_stability_frequencies(reference.clone(), found, asked, &ctx)
    };
    let message = compile_message(refused("zero requested", published(&chain, &resamples, 0)));
    assert!(message.contains("at least one requested resample"), "{message}");
    let message = compile_message(refused(
        "more structures than resamples",
        published(&chain, &resamples, 4),
    ));
    assert!(message.contains("no more structures than resamples"), "{message}");

    // A DAG is read as its CPDAG, so the structure of another class is a PAG.
    let mut graph = Pag::empty();
    graph.add_node(static_node(0)).unwrap();
    let other_class = DiscoveredStructure::from_pag(&graph);
    let mixed = vec![chain.clone(), chain.clone(), other_class];
    let message = compile_message(refused("another class", published(&chain, &mixed, 3)));
    assert!(message.contains("must be of the class"), "{message}");

    let one = vec![chain.clone()];
    let message = compile_message(refused("one success", published(&chain, &one, 1)));
    assert!(message.contains("fewer than half"), "{message}");
    let two = vec![chain.clone(), chain.clone()];
    let message = compile_message(refused("two of six", published(&chain, &two, 6)));
    assert!(message.contains("fewer than half"), "{message}");
    // Exactly half of the requests is enough.
    admitted("three of six", published(&chain, &[chain.clone(), chain.clone(), chain.clone()], 6));
}

// ---------------------------------------------------------------------------------------------
// Selection uncertainty of a panel decomposition
// ---------------------------------------------------------------------------------------------

fn panel_parameters() -> PanelParameters {
    PanelParameters {
        intercept: 0.0,
        channels: Vec::new(),
        interactions: Vec::new(),
        confounder: 0.0,
        season_effects: vec![0.0],
        half_saturation: 1.0,
        rho: 0.0,
        innovation_sd: 1.0,
        group_sd: 1.0,
        family: PanelFamilyParameters::default(),
    }
}

fn temporal_draw(choice: TemporalModelChoice) -> TemporalPanelDraw {
    TemporalPanelDraw {
        baseline: PanelDraw { parameters: panel_parameters(), group_intercepts: vec![0.0] },
        parameters: vec![panel_parameters()],
        choice,
    }
}

/// Hybrid responses that are additive in the four components: `coefficients[j]` when component
/// `j` is changed, so the Shapley contribution of component `j` is exactly `coefficients[j]`.
fn additive_hybrids(coefficients: [f64; 4]) -> [f64; 16] {
    std::array::from_fn(|mask| {
        (0..4).filter(|bit| mask >> bit & 1 == 1).map(|bit| coefficients[bit]).sum()
    })
}

const ORDER: [ChangeComponent; 4] = [
    ChangeComponent::Exposure,
    ChangeComponent::Saturation,
    ChangeComponent::Population,
    ChangeComponent::Mechanism,
];

/// Two law slots whose specifications differ: slot A changes only the exposure component by one
/// under a change at period three; slot B changes it by three under no change.
fn selection_law() -> (PanelDecomposition, TemporalPanelDraw, Vec<Option<TemporalPanelDraw>>) {
    let point = additive_hybrids([2.0, 0.0, 0.0, 0.0]);
    let slots = [
        Some(additive_hybrids([1.0, 0.0, 0.0, 0.0])),
        Some(additive_hybrids([3.0, 0.0, 0.0, 0.0])),
    ];
    let decomposition = decompose_hybrid_law(point, &slots, ORDER, &ctx()).unwrap();
    let law = vec![
        Some(temporal_draw(TemporalModelChoice::Piecewise { at: 3 })),
        Some(temporal_draw(TemporalModelChoice::NoChange)),
    ];
    (decomposition, temporal_draw(TemporalModelChoice::NoChange), law)
}

fn invalid_message(error: &PanelError) -> &str {
    match error {
        PanelError::Invalid(message) => message,
        other => panic!("expected an invalid-input refusal, got {other:?}"),
    }
}

/// The selection split refuses a law whose axis does not match the decomposition, a decomposed
/// slot whose law slot failed, negative law mass and a law without any positive-mass slot; the
/// aligned law is admitted.
#[test]
fn decomposition_selection_refuses_misaligned_and_massless_laws() {
    let (decomposition, point, law) = selection_law();
    admitted(
        "aligned law",
        antecedent::estimate::joint_panel::selection_uncertainty::decomposition_selection(
            &decomposition,
            &point,
            &law,
        ),
    );
    let split = |decomposition: &PanelDecomposition, law: &[Option<TemporalPanelDraw>]| {
        antecedent::estimate::joint_panel::selection_uncertainty::decomposition_selection(
            decomposition,
            &point,
            law,
        )
    };

    let error = refused("shifted axis", split(&decomposition, &law[..1]));
    assert!(invalid_message(&error).contains("exact aligned decomposed law"), "{error:?}");

    let mut failed_slot = law.clone();
    failed_slot[0] = None;
    let error = refused("failed law slot", split(&decomposition, &failed_slot));
    assert!(invalid_message(&error).contains("no aligned temporal law"), "{error:?}");

    let mut negative = decomposition.clone();
    negative.weights = Some(vec![-1.0, 2.0]);
    let error = refused("negative mass", split(&negative, &law));
    assert!(invalid_message(&error).contains("nonnegative law mass"), "{error:?}");

    let mut massless = decomposition.clone();
    massless.weights = Some(vec![0.0, 0.0]);
    let error = refused("no positive mass", split(&massless, &law));
    assert!(invalid_message(&error).contains("positive-mass slot"), "{error:?}");

    let mut wrong_length = decomposition.clone();
    wrong_length.weights = Some(vec![1.0]);
    refused("weights of another length", split(&wrong_length, &law));
}

/// The split follows the law of total variance by hand and is unchanged by presenting the same
/// slots in another order: the specifications only reorder.
#[test]
fn decomposition_selection_totals_are_unchanged_by_slot_order() {
    let (decomposition, point, law) = selection_law();
    let split = antecedent::estimate::joint_panel::selection_uncertainty::decomposition_selection(
        &decomposition,
        &point,
        &law,
    )
    .unwrap();
    // Exposure contributions 1 and 3 with mass one half each: mean 2, no variance inside a
    // fixed specification, between variance (1 - 2)^2 / 2 + (3 - 2)^2 / 2 = 1, so all of it is
    // owed to selection. The other components never move.
    assert_eq!((split.requested, split.complete), (2, 2));
    assert_eq!(split.specifications.len(), 2);
    assert!((split.shapley_mean[0] - 2.0).abs() < 1e-12);
    assert!(split.within_variance[0].abs() < 1e-12);
    assert!((split.between_variance[0] - 1.0).abs() < 1e-12);
    assert!((split.selection_share[0] - 1.0).abs() < 1e-12);
    for component in 1..4 {
        assert!(split.between_variance[component].abs() < 1e-12);
        assert!(split.selection_share[component].abs() < 1e-12);
    }
    assert_eq!(split.change_point_mass.len(), 1);
    assert_eq!(split.change_point_mass[0].0, 3);
    assert!((split.change_point_mass[0].1 - 0.5).abs() < 1e-12);
    assert!((split.no_change_mass - 0.5).abs() < 1e-12);
    assert!(split.smooth_mass.abs() < 1e-12);

    // The same two slots, presented in the other order.
    let swapped = decompose_hybrid_law(
        additive_hybrids([2.0, 0.0, 0.0, 0.0]),
        &[
            Some(additive_hybrids([3.0, 0.0, 0.0, 0.0])),
            Some(additive_hybrids([1.0, 0.0, 0.0, 0.0])),
        ],
        ORDER,
        &ctx(),
    )
    .unwrap();
    let swapped_law = vec![law[1].clone(), law[0].clone()];
    let other = antecedent::estimate::joint_panel::selection_uncertainty::decomposition_selection(
        &swapped,
        &point,
        &swapped_law,
    )
    .unwrap();
    for component in 0..4 {
        assert!((other.shapley_mean[component] - split.shapley_mean[component]).abs() < 1e-12);
        assert!(
            (other.between_variance[component] - split.between_variance[component]).abs() < 1e-12
        );
        assert!(
            (other.within_variance[component] - split.within_variance[component]).abs() < 1e-12
        );
    }
    assert_eq!(other.change_point_mass, split.change_point_mass);
    // A meaning-changing edit moves the answer: assigning both slots one specification leaves
    // no variance owed to selection.
    let one_choice = vec![law[1].clone(), law[1].clone()];
    let merged = antecedent::estimate::joint_panel::selection_uncertainty::decomposition_selection(
        &decomposition,
        &point,
        &one_choice,
    )
    .unwrap();
    assert!(merged.between_variance[0].abs() < 1e-12);
    assert!((merged.within_variance[0] - 1.0).abs() < 1e-12);
}

// ---------------------------------------------------------------------------------------------
// Causal forest
// ---------------------------------------------------------------------------------------------

fn table(columns: &[(&str, RoleHint, Vec<f64>)]) -> TabularData {
    let n = columns[0].2.len();
    let mut builder = CausalSchemaBuilder::new();
    for (i, (name, hint, _)) in columns.iter().enumerate() {
        builder
            .add_variable(
                format!("{name}{i}"),
                ValueType::Continuous,
                SmallRoleSet::from_hint(*hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let cols = columns
        .iter()
        .enumerate()
        .map(|(i, (_, _, values))| {
            OwnedColumn::Float64(
                Float64Column::new(
                    id(u32::try_from(i).unwrap()),
                    Arc::from(values.clone()),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    TabularData::new(
        OwnedColumnarStorage::try_new(builder.build().unwrap(), cols, None, None).unwrap(),
    )
}

const FOREST_ROWS: usize = 160;

/// A confounded binary treatment: `x` raises both the treatment probability (0.3 to 0.7) and the
/// outcome, and the effect is `1 + x`.
fn forest_problem(forest: &CausalForest) -> PreparedPropensityProblem {
    let mut state = 77_u64;
    let (mut t, mut y, mut x) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..FOREST_ROWS {
        let xi = uniform(&mut state);
        let ti = if uniform(&mut state) < 0.3 + 0.4 * xi { 1.0 } else { 0.0 };
        x.push(xi);
        t.push(ti);
        y.push(xi + ti * (1.0 + xi) + 0.3 * (uniform(&mut state) - 0.5));
    }
    let data = table(&[
        ("t", RoleHint::TreatmentCandidate, t),
        ("y", RoleHint::OutcomeCandidate, y),
        ("x", RoleHint::Context, x),
    ]);
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(vec![id(2)]),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(id(0), id(1));
    forest.prepare(&data, &estimand, &query).unwrap()
}

fn small_forest() -> CausalForest {
    CausalForest::new().with_n_trees(8).with_min_leaf(8).with_max_depth(3)
}

#[test]
fn causal_forest_grouped_cate_requires_complete_groups_and_profiles() {
    let forest = small_forest().with_honesty(true);
    let problem = forest_problem(&forest);
    let ctx = ExecutionContext::for_tests(9);
    let profiles: &[&[f64]] = &[&[0.0], &[0.75]];
    let report = CausalForest::grouped_cate(&forest, &problem, profiles, 4, &ctx).unwrap();
    assert_eq!(report.groups, 2);
    assert_eq!(report.points.len(), profiles.len());
    assert!(CausalForest::grouped_cate(&forest, &problem, profiles, 3, &ctx).is_err());
    assert!(CausalForest::grouped_cate(&forest, &problem, &[&[]], 4, &ctx).is_err());
}

fn data_message(error: EstimationError) -> String {
    format!("{error:?}")
}

/// The forest fit refuses zero trees, a zero minimum leaf, a table shorter than twice the
/// minimum leaf, a treatment outside {0, 1}, a covariate column of the wrong length and a target
/// other than all observed units; the control fit reproduces under the same seed.
#[test]
fn causal_forest_fit_refuses_degenerate_settings_and_inputs() {
    let forest = small_forest();
    let problem = forest_problem(&forest);
    let fit = |forest: &CausalForest, problem: &PreparedPropensityProblem| {
        forest.fit(problem, &ExecutionContext::for_tests(9), AssumptionSet::new())
    };
    let first = admitted("control", fit(&forest, &problem));
    let second = admitted("same seed", fit(&forest, &problem));
    assert_eq!(first.ate.to_bits(), second.ate.to_bits());
    let cate = |effect: &antecedent_estimate::EffectEstimate| -> Vec<u64> {
        effect
            .heterogeneity
            .cate
            .as_deref()
            .expect("per-row effects")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    assert_eq!(cate(&first), cate(&second));
    assert_eq!(cate(&first).len(), FOREST_ROWS);

    let message =
        data_message(refused("zero trees", fit(&forest.clone().with_n_trees(0), &problem)));
    assert!(message.contains("at least one tree"), "{message}");
    let message =
        data_message(refused("zero leaf", fit(&forest.clone().with_min_leaf(0), &problem)));
    assert!(message.contains("min_leaf and max_depth must be"), "{message}");
    let message =
        data_message(refused("zero depth", fit(&forest.clone().with_max_depth(0), &problem)));
    assert!(message.contains("min_leaf and max_depth must be"), "{message}");
    // 160 rows against twice a leaf of 100.
    let message =
        data_message(refused("leaf too large", fit(&forest.clone().with_min_leaf(100), &problem)));
    assert!(message.contains("more complete-case rows than 2"), "{message}");

    let mut non_binary = problem.clone();
    let mut arms: Vec<f64> = problem.treatment.to_vec();
    arms[0] = 2.0;
    non_binary.treatment = Arc::from(arms);
    let message = data_message(refused("treatment 2", fit(&forest, &non_binary)));
    assert!(message.contains("binary treatment"), "{message}");

    let mut misaligned = problem.clone();
    let short: Arc<[f64]> = Arc::from(vec![0.0; FOREST_ROWS - 1]);
    misaligned.covariates = Arc::from(vec![short]);
    let message = data_message(refused("short covariate", fit(&forest, &misaligned)));
    assert!(message.contains("covariate column length"), "{message}");

    let mut treated = problem.clone();
    treated.target_population = TargetPopulation::Treated;
    assert!(matches!(
        refused("treated target", fit(&forest, &treated)),
        EstimationError::TargetPopulation
    ));
}

/// The factory fit refuses the same degenerate forest settings and targets before using the
/// supplied learners, and with matching linear and logistic factories the control is admitted
/// and reproduces under the same seed.
#[test]
fn causal_forest_fit_with_factories_refuses_degenerate_settings_and_targets() {
    let forest = small_forest();
    let problem = forest_problem(&forest);
    let outcome = antecedent_learn::resolve_for(
        LearnerSpec::Linear(LinearSpec::default()),
        PredictionTask::Regression,
    )
    .unwrap();
    let treatment = antecedent_learn::resolve_for(
        LearnerSpec::Logistic(LogisticSpec::default()),
        PredictionTask::BinaryProbability,
    )
    .unwrap();
    let fit = |forest: &CausalForest, problem: &PreparedPropensityProblem| {
        forest.fit_with_factories(
            problem,
            &ExecutionContext::for_tests(9),
            AssumptionSet::new(),
            outcome.as_ref(),
            treatment.as_ref(),
        )
    };
    let first = admitted("control", fit(&forest, &problem));
    let second = admitted("same seed", fit(&forest, &problem));
    assert_eq!(first.ate.to_bits(), second.ate.to_bits());

    let message =
        data_message(refused("zero trees", fit(&forest.clone().with_n_trees(0), &problem)));
    assert!(message.contains("at least one tree"), "{message}");
    let message =
        data_message(refused("zero cuts", fit(&forest.clone().with_max_cuts(Some(0)), &problem)));
    assert!(message.contains("min_leaf and max_depth must be"), "{message}");
    let mut untreated = problem.clone();
    untreated.target_population = TargetPopulation::Untreated;
    assert!(matches!(
        refused("untreated target", fit(&forest, &untreated)),
        EstimationError::TargetPopulation
    ));
    let mut non_binary = problem.clone();
    let mut arms: Vec<f64> = problem.treatment.to_vec();
    arms[3] = -1.0;
    non_binary.treatment = Arc::from(arms);
    let message = data_message(refused("treatment -1", fit(&forest, &non_binary)));
    assert!(message.contains("binary treatment"), "{message}");
}

/// The forest score table refuses a target other than all observed units and a treatment
/// outside {0, 1}; the control table has one score row per analysed row.
#[test]
fn causal_forest_score_table_refuses_other_targets_and_non_binary_treatment() {
    let forest = small_forest();
    let problem = forest_problem(&forest);
    let ctx = ExecutionContext::for_tests(9);
    let table = admitted("control", forest.score_table(&problem, &ctx))
        .expect("the marginal score of the forest is retargetable");
    assert_eq!(table.n_rows, FOREST_ROWS);
    assert_eq!(table.scores.len(), table.n_rows * table.columns.len());

    let mut treated = problem.clone();
    treated.target_population = TargetPopulation::Treated;
    assert!(matches!(
        refused("treated target", forest.score_table(&treated, &ctx)),
        EstimationError::TargetPopulation
    ));

    let mut non_binary = problem.clone();
    let mut arms: Vec<f64> = problem.treatment.to_vec();
    arms[1] = 0.5;
    non_binary.treatment = Arc::from(arms);
    refused("treatment 0.5", forest.score_table(&non_binary, &ctx));
}

// ---------------------------------------------------------------------------------------------
// Noise table
// ---------------------------------------------------------------------------------------------

fn linear(intercept: f64, coeffs: &[f64], sigma: f64) -> MechanismSlot {
    MechanismSlot::LinearGaussian { intercept, coeffs: Arc::from(coeffs.to_vec()), sigma }
}

fn chain_model(slots: Vec<MechanismSlot>) -> CompiledCausalModel {
    let n = u32::try_from(slots.len()).unwrap();
    let mut graph = Dag::with_variables(n);
    for i in 1..n {
        graph.insert_directed(DenseNodeId::from_raw(i - 1), DenseNodeId::from_raw(i)).unwrap();
    }
    CompiledCausalModel::compile(graph)
        .unwrap()
        .with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) })
}

fn fitted_chain() -> CompiledCausalModel {
    chain_model(vec![linear(1.0, &[], 1.0), linear(0.5, &[2.0], 0.5), linear(-1.0, &[3.0], 2.0)])
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A noise table refuses zero rows, an overlay that both pins and shifts a node, an overlay that
/// declares a node inactive and an unfitted mechanism that is not pinned; an unfitted pinned
/// node is admitted and marked unused.
#[test]
fn noise_table_sample_refuses_zero_rows_invalid_overlays_and_unfitted_mechanisms() {
    let model = fitted_chain();
    let view = ModelView::observational(&model);
    let table = admitted("control", NoiseTable::sample(&view, 16, &ctx()));
    assert_eq!((table.n_rows(), table.n_nodes()), (16, 3));
    assert!(table.values().iter().all(|v| v.is_finite()));

    let error = refused("zero rows", NoiseTable::sample(&view, 0, &ctx()));
    assert!(matches!(&error, ModelError::Shape { message } if message.contains("n_rows must be")));

    let mut pinned_and_shifted = InterventionOverlay::observational(3);
    pinned_and_shifted.hard_set[0] = Some(2.0);
    pinned_and_shifted.shifts[0] = 0.75;
    let conflicting = ModelView::with_overlay(&model, pinned_and_shifted);
    let error = refused("pin and shift", NoiseTable::sample(&conflicting, 16, &ctx()));
    assert!(
        matches!(&error, ModelError::Unsupported { message } if message.contains("hard set and an additive shift")),
        "{error:?}"
    );

    let mut inactive = InterventionOverlay::observational(3);
    inactive.active[1] = false;
    let inactive = ModelView::with_overlay(&model, inactive);
    let error = refused("inactive node", NoiseTable::sample(&inactive, 16, &ctx()));
    assert!(
        matches!(&error, ModelError::Unsupported { message } if message.contains("inactive")),
        "{error:?}"
    );

    let unfitted = chain_model(vec![linear(1.0, &[], 1.0), MechanismSlot::Vacant]);
    let view = ModelView::observational(&unfitted);
    refused("unfitted mechanism", NoiseTable::sample(&view, 16, &ctx()));
    let mut pinned = InterventionOverlay::observational(2);
    pinned.hard_set[1] = Some(0.0);
    let pinned = ModelView::with_overlay(&unfitted, pinned);
    let table = admitted("pinned unfitted node", NoiseTable::sample(&pinned, 16, &ctx()));
    assert_eq!(table.origin(1), Some(NoiseOrigin::Unused));
    assert_eq!(table.origin(0), Some(NoiseOrigin::Sampled { draw: 0 }));
}

/// The same seed reproduces a noise table bit for bit, another seed changes it, and a table
/// drawn for a different overlay of the same model carries the same noise: the noise does not
/// depend on the intervention.
#[test]
fn noise_table_sample_reproduces_under_a_seed_and_ignores_the_overlay() {
    let model = fitted_chain();
    let view = ModelView::observational(&model);
    let a = NoiseTable::sample(&view, 64, &ExecutionContext::for_tests(11)).unwrap();
    let b = NoiseTable::sample(&view, 64, &ExecutionContext::for_tests(11)).unwrap();
    let other = NoiseTable::sample(&view, 64, &ExecutionContext::for_tests(12)).unwrap();
    assert_eq!(bits(a.values()), bits(b.values()));
    assert_ne!(bits(a.values()), bits(other.values()), "noise follows the seed");

    let mut shifted = InterventionOverlay::observational(3);
    shifted.hard_set[0] = Some(2.0);
    shifted.shifts[1] = 0.75;
    let intervened = ModelView::with_overlay(&model, shifted);
    let under_overlay =
        NoiseTable::sample(&intervened, 64, &ExecutionContext::for_tests(11)).unwrap();
    assert_eq!(bits(a.values()), bits(under_overlay.values()));
}

// ---------------------------------------------------------------------------------------------
// Discretized linear-Gaussian bridge
// ---------------------------------------------------------------------------------------------

fn provenance(var: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{var}"),
        evidence_id: format!("data:{var}"),
    }
}

fn binding(var: &str) -> ParentBinding {
    ParentBinding {
        variable: var.into(),
        units: "u".into(),
        transform: "identity".into(),
        domain: Domain::Real,
    }
}

fn gaussian(var: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismDescriptor {
    MechanismDescriptor {
        variable: var.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        parents: parents.iter().map(|(p, _)| binding(p)).collect(),
        conditioning_set: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: "pop".into(), regime: "observational".into() },
        provenance: provenance(var),
        latents: Vec::new(),
        uncertainty: None,
    }
}

fn spec_of(mechanisms: Vec<MechanismDescriptor>) -> ComposedModelSpec {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.parents {
            edges.push((p.variable.clone(), m.variable.clone()));
        }
    }
    ComposedModelSpec {
        target: MechanismContext { population: "pop".into(), regime: "observational".into() },
        mechanisms,
        edges,
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    }
}

/// `X = 1 + 2 e_X`, `M = 0.5 + 2 X + e_M`, `Y = -1 + 0.5 X + 3 M + 0.5 e_Y`.
fn chain_mechanisms() -> Vec<MechanismDescriptor> {
    vec![
        gaussian("X", 1.0, 2.0, &[]),
        gaussian("M", 0.5, 1.0, &[("X", 2.0)]),
        gaussian("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ]
}

fn plan_for(mechanisms: &[MechanismDescriptor], levels: usize) -> DiscretizationPlan {
    DiscretizationPlan {
        method: DiscretizationMethod::EqualProbabilityQuantile,
        levels: mechanisms.iter().map(|m| (m.variable.clone(), levels)).collect(),
    }
}

fn discretized(levels: usize) -> DiscretizedLinearGaussian {
    let mechanisms = chain_mechanisms();
    let plan = plan_for(&mechanisms, levels);
    DiscretizedLinearGaussian::from_spec(&spec_of(mechanisms), &plan, &ctx()).unwrap()
}

/// Specifying the bridge refuses a cyclic composition, a negative residual scale, a zero scale,
/// an undeclared level count, a level count below two and a level count for a variable the
/// composition does not have; the acyclic control is admitted.
#[test]
fn discretized_from_spec_refuses_cycles_nonpositive_scales_and_bad_plans() {
    let mechanisms = chain_mechanisms();
    let plan = plan_for(&mechanisms, 4);
    admitted(
        "control",
        DiscretizedLinearGaussian::from_spec(&spec_of(mechanisms.clone()), &plan, &ctx()),
    );

    // X depends on Y while Y depends on X: a directed cycle.
    let cyclic =
        vec![gaussian("X", 0.0, 1.0, &[("Y", 0.5)]), gaussian("Y", 0.0, 1.0, &[("X", 0.5)])];
    let cyclic_plan = plan_for(&cyclic, 4);
    let error = refused(
        "cycle",
        DiscretizedLinearGaussian::from_spec(&spec_of(cyclic), &cyclic_plan, &ctx()),
    );
    assert_eq!(error.detail, DETAIL_COMPOSITION_INCOHERENT);
    assert_eq!(error.reason_code, "mechanism_composition_incoherent");
    assert!(!error.findings.is_empty());

    let negative = vec![gaussian("X", 1.0, -1.0, &[])];
    let negative_plan = plan_for(&negative, 4);
    let error = refused(
        "negative scale",
        DiscretizedLinearGaussian::from_spec(&spec_of(negative), &negative_plan, &ctx()),
    );
    assert_eq!(error.detail, DETAIL_COMPOSITION_INCOHERENT);

    // A variable with no spread has no grid.
    let flat = vec![gaussian("X", 1.0, 0.0, &[])];
    let flat_plan = plan_for(&flat, 4);
    let error = refused(
        "zero scale",
        DiscretizedLinearGaussian::from_spec(&spec_of(flat), &flat_plan, &ctx()),
    );
    assert_eq!(error.detail, DETAIL_DEGENERATE_MARGINAL);

    let spec = spec_of(mechanisms.clone());
    let mut undeclared = plan.clone();
    undeclared.levels.remove("M");
    let error = refused(
        "undeclared levels",
        DiscretizedLinearGaussian::from_spec(&spec, &undeclared, &ctx()),
    );
    assert_eq!(error.detail, DETAIL_LEVELS_UNDECLARED);
    assert_eq!(error.subject, "M");
    let error = refused(
        "one level",
        DiscretizedLinearGaussian::from_spec(&spec, &plan_for(&mechanisms, 1), &ctx()),
    );
    assert_eq!(error.detail, DETAIL_LEVELS_OUT_OF_RANGE);
    let mut unknown = plan.clone();
    unknown.levels.insert("Z".into(), 4);
    let error =
        refused("unknown variable", DiscretizedLinearGaussian::from_spec(&spec, &unknown, &ctx()));
    assert_eq!(error.detail, DETAIL_UNKNOWN_VARIABLE);
}

/// Discretizing an already compiled composition refuses a plan with no level for a variable, a
/// level count of zero and one for an unknown variable, and a cancelled context; the control
/// carries the number of levels the plan declared for every variable.
#[test]
fn discretized_new_refuses_plan_defects_on_a_compiled_composition() {
    let mechanisms = chain_mechanisms();
    let model = ComposedLinearGaussian::compile(&spec_of(mechanisms.clone())).unwrap();
    let plan = plan_for(&mechanisms, 4);
    let bridge = admitted("control", DiscretizedLinearGaussian::new(&model, &plan, &ctx()));
    for variable in ["X", "M", "Y"] {
        assert_eq!(bridge.level_values(variable).unwrap().len(), 4, "{variable}");
    }

    let mut missing = plan.clone();
    missing.levels.remove("Y");
    let error = refused("missing level", DiscretizedLinearGaussian::new(&model, &missing, &ctx()));
    assert_eq!(error.detail, DETAIL_LEVELS_UNDECLARED);
    assert_eq!(error.subject, "Y");
    let error = refused(
        "zero levels",
        DiscretizedLinearGaussian::new(&model, &plan_for(&mechanisms, 0), &ctx()),
    );
    assert_eq!(error.detail, DETAIL_LEVELS_OUT_OF_RANGE);
    let mut unknown = plan.clone();
    unknown.levels.insert("W".into(), 4);
    let error =
        refused("unknown variable", DiscretizedLinearGaussian::new(&model, &unknown, &ctx()));
    assert_eq!(error.detail, DETAIL_UNKNOWN_VARIABLE);

    let cancelled = ExecutionContext::for_tests(2);
    cancelled.cancellation.cancel();
    refused("cancelled", DiscretizedLinearGaussian::new(&model, &plan, &cancelled));
}

fn arm(variable: &str, level: usize, weight: f64) -> DiscreteArm {
    DiscreteArm { weight, interventions: vec![(variable.into(), level)] }
}

/// A mean contrast refuses an unknown outcome, an unknown variable, a level past the grid, a
/// variable intervened twice and a non-finite weight, each as an invalid intervention; the
/// control contrast is admitted.
#[test]
fn discretized_mean_contrast_refuses_unknown_names_levels_and_nonfinite_weights() {
    let model = discretized(4);
    let contrast =
        |outcome: &str, arms: Vec<DiscreteArm>| DiscreteContrast { outcome: outcome.into(), arms };
    admitted(
        "control",
        model.mean_contrast(&contrast("Y", vec![arm("X", 3, 1.0), arm("X", 0, -1.0)]), &ctx()),
    );
    let bad = [
        contrast("Z", vec![arm("X", 0, 1.0)]),
        contrast("Y", vec![arm("Z", 0, 1.0)]),
        contrast("Y", vec![arm("X", 4, 1.0)]),
        contrast(
            "Y",
            vec![DiscreteArm {
                weight: 1.0,
                interventions: vec![("X".into(), 0), ("X".into(), 1)],
            }],
        ),
        contrast("Y", vec![arm("X", 1, f64::NAN)]),
        contrast("Y", vec![arm("X", 1, f64::INFINITY)]),
    ];
    for request in bad {
        let error = refused("contrast", model.mean_contrast(&request, &ctx()));
        assert_eq!(error.detail, DETAIL_INTERVENTION_INVALID, "{request:?}");
        assert_eq!(error.reason_code, "invalid_argument");
    }
}

/// A contrast of two equal arms with opposite unit weights is exactly zero, in the discretized
/// value, the closed form and their difference; changing one arm's level changes the closed form
/// to the hand value `6.5 (x_hi - x_lo)`, since `E[Y | do(X = x)] = 0.5 + 6.5 x` (`M = 0.5 + 2 x`,
/// `Y = -1 + 0.5 x + 3 M`).
#[test]
fn discretized_mean_contrast_of_equal_arms_is_exactly_zero() {
    let model = discretized(4);
    let equal =
        DiscreteContrast { outcome: "Y".into(), arms: vec![arm("X", 2, 1.0), arm("X", 2, -1.0)] };
    let result = model.mean_contrast(&equal, &ctx()).unwrap();
    assert_eq!(result.value, 0.0);
    assert_eq!(result.closed_form, 0.0);
    assert_eq!(result.absolute_error, 0.0);

    let different =
        DiscreteContrast { outcome: "Y".into(), arms: vec![arm("X", 3, 1.0), arm("X", 0, -1.0)] };
    let result = model.mean_contrast(&different, &ctx()).unwrap();
    let x = model.level_values("X").unwrap();
    assert!(x[3].to_bits() != x[0].to_bits());
    assert!((result.closed_form - 6.5 * (x[3] - x[0])).abs() < 1e-9);
    assert!(result.closed_form != 0.0);
    assert!(result.absolute_error <= result.error_bound + 1e-9);
}
