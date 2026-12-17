//! Entry points refuse what their stated rules refuse: a study whose graph or query does not
//! describe its data, inconsistent or empty inputs, a query/graph-class pair the support matrix
//! refuses, and invalid values of the input types that feed the estimators.
//!
//! Every case states its rule from the documentation of the entry it exercises (a graph must
//! have one node per data variable, a coefficient prior scale must be positive, a refutation
//! target needs labelled coordinates, a candidate set's identity ignores listing order) and
//! checks it on constructed inputs; no expected value comes from an earlier output. A valid
//! control accompanies each refusal so a refusal is never read from an input that fails for
//! another reason.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::gcm::CompiledCausalModel;
use antecedent::inference::{ExternalPriorSource, ExternalPriorWeight, PriorSet};
use antecedent::{AcceptedGraph, CausalError, Study, SupportRefusal};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, TemporalEffectQuery, VariableId,
};
use antecedent_data::{DataError, PanelData, PanelUnit, TableView, TabularData, TimeSeriesData};
use antecedent_design::decision_reliability::{
    CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment,
    ReliabilityError, SourceParadigm, StreamId, StreamPurpose, WithinStreamDependence,
};
use antecedent_estimate::nested_markov_binary::{BinaryCells, FitOptions, fit_nested_markov};
use antecedent_estimate::overlap::OverlapPolicy;
use antecedent_estimate::posterior_mean::{PosteriorRequest, covariance_entry_posterior};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_validate::target_native::{RefutationTarget, TargetFamily, TargetQuadrant};

fn id(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

/// `0 -> 1 -> ... -> n - 1`.
fn chain(n: u32) -> Dag {
    let mut dag = Dag::with_variables(n);
    for i in 1..n {
        dag.insert_directed(node(i - 1), node(i)).expect("a chain edge is acyclic");
    }
    dag
}

fn ate() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(id(0), id(1))
}

fn column(rows: usize, phase: f64) -> Vec<f64> {
    (0..rows).map(|i| (i as f64 * phase).sin()).collect()
}

fn columns(names: &[&str], rows: usize) -> Vec<Vec<f64>> {
    names.iter().enumerate().map(|(k, _)| column(rows, 0.37 + k as f64)).collect()
}

fn table(names: &[&str], rows: usize) -> TabularData {
    let data = columns(names, rows);
    TabularData::from_f64_columns(names.iter().zip(&data).map(|(n, c)| (*n, c.as_slice())))
        .expect("a table of equal-length columns")
}

fn series(names: &[&str], rows: usize) -> TimeSeriesData {
    let data = columns(names, rows);
    TimeSeriesData::from_f64_columns(
        names.iter().zip(&data).map(|(n, c)| (*n, c.as_slice())),
        1_000_000_000,
    )
    .expect("a series of equal-length columns")
}

fn is_schema_mismatch<T>(result: Result<T, CausalError>) -> bool {
    matches!(result, Err(CausalError::SchemaMismatch { .. }))
}

// -- a graph or query that does not describe the data ------------------------------------------

/// A graph must have one node per data variable, and a graph bound to variable names must
/// carry the data's names in order; refused at build for tabular, series and panel data.
#[test]
fn a_graph_that_does_not_describe_the_data_is_refused_for_every_data_kind() {
    let control = Study::tabular(table(&["t", "y"], 40)).graph(chain(2)).query(ate()).build();
    assert!(control.is_ok(), "two nodes describe two columns");

    // Too many nodes for the table.
    assert!(is_schema_mismatch(
        Study::tabular(table(&["t", "y"], 40)).graph(chain(3)).query(ate()).build()
    ));
    // Too few nodes for the table.
    assert!(is_schema_mismatch(
        Study::tabular(table(&["t", "y", "z"], 40)).graph(chain(2)).query(ate()).build()
    ));

    // Same shape, other names: a graph bound to one schema does not describe another.
    let other = table(&["a", "b"], 40);
    let bound = AcceptedGraph::from(chain(2)).with_schema(other.schema());
    assert!(is_schema_mismatch(
        Study::tabular(table(&["t", "y"], 40)).graph(bound).query(ate()).build()
    ));
    let own = table(&["t", "y"], 40);
    let bound_own = AcceptedGraph::from(chain(2)).with_schema(own.schema());
    assert!(Study::tabular(own).graph(bound_own).query(ate()).build().is_ok());

    // Series data.
    assert!(
        Study::series(series(&["t", "y"], 40)).graph(chain(3)).query(ate()).build().is_err(),
        "a three-node graph over a two-variable series"
    );

    // Panel data.
    let units = |names: &[&str]| {
        vec![
            PanelUnit { unit_id: 0, series: series(names, 30) },
            PanelUnit { unit_id: 1, series: series(names, 30) },
        ]
    };
    let panel = PanelData::try_new(units(&["t", "y"])).expect("two units over one schema");
    assert!(
        Study::panel(panel).graph(chain(3)).query(ate()).build().is_err(),
        "a three-node graph over a two-variable panel"
    );
}

/// A query naming a column the table lacks is a typed error at the column read and refuses the
/// study, whichever entry reads it; it never selects another column.
#[test]
fn a_query_naming_a_missing_column_is_refused() {
    let data = table(&["t", "y"], 40);
    assert!(data.column(id(1)).is_ok());
    assert!(matches!(data.column(id(7)), Err(DataError::UnknownVariable { .. })));

    let ctx = ExecutionContext::production_default(0);
    let query = AverageEffectQuery::binary_ate(id(0), id(7));
    let outcome =
        Study::tabular(data).graph(chain(2)).query(query).build().and_then(|s| s.run(&ctx));
    assert!(outcome.is_err(), "a treatment-outcome pair over a missing column is refused");

    let ts = series(&["t", "y"], 40);
    assert!(ts.storage().column(id(7)).is_err(), "a series has the same column rule");
}

// -- inputs that cannot be data ----------------------------------------------------------------

/// No columns, no units, repeated unit ids and units over different schemas are refused with a
/// typed error rather than a panic; the consistent inputs are accepted.
#[test]
fn empty_or_inconsistent_data_inputs_are_refused() {
    let none: Vec<(&str, &[f64])> = Vec::new();
    assert_eq!(
        TabularData::from_f64_columns(none.clone()).err(),
        Some(antecedent_data::DataError::EmptyInput { what: "from_f64_columns columns" }),
        "empty_tabular_columns"
    );
    assert!(TimeSeriesData::from_f64_columns(none, 1).is_err(), "no series columns");

    let a = column(10, 0.3);
    let b = column(7, 0.3);
    assert!(
        TabularData::from_f64_columns([("x", a.as_slice()), ("y", b.as_slice())]).is_err(),
        "columns of unequal length"
    );

    assert!(PanelData::try_new(Vec::<PanelUnit>::new()).is_err(), "no units");
    let unit = |unit_id, names: &[&str]| PanelUnit { unit_id, series: series(names, 20) };
    assert_eq!(
        PanelData::try_new(vec![unit(3, &["t", "y"]), unit(3, &["t", "y"])]).err(),
        Some(antecedent_data::DataError::Duplicate { what: "panel unit id" })
    );
    assert_eq!(
        PanelData::try_new(vec![unit(0, &["t", "y"]), unit(1, &["a", "b"])]).err(),
        Some(antecedent_data::DataError::Mismatch { what: "panel unit schemas" })
    );
    assert!(PanelData::try_new(vec![unit(0, &["t", "y"]), unit(1, &["t", "y"])]).is_ok());
}

// -- a coordinate the support matrix refuses ---------------------------------------------------

/// A pulse or sustained contrast is indexed by time; a static graph has no time index, so the
/// pair is refused at build as not applicable, while the static average effect is the control.
#[test]
fn a_refused_query_and_graph_class_pair_is_refused_not_run() {
    let build = |query: CausalQuery| {
        Study::tabular(table(&["t", "y"], 40)).graph(chain(2)).query(query).build()
    };
    assert!(build(CausalQuery::AverageEffect(ate())).is_ok(), "the static control builds");
    for query in [
        CausalQuery::TemporalEffect(TemporalEffectQuery::pulse(id(0), id(1), 1.0)),
        CausalQuery::TemporalEffect(TemporalEffectQuery::sustained(id(0), id(1), 2, 1.0)),
    ] {
        let refusal = match build(query) {
            Err(CausalError::Support { id, .. }) => Some(id),
            _ => None,
        };
        assert_eq!(refusal, Some(SupportRefusal::NotApplicable));
    }
}

// -- input types -------------------------------------------------------------------------------

/// A clip or trim must lie in (0, 0.5); the undeclared default computes as the declared default
/// clip, so both name one analysis.
#[test]
fn overlap_thresholds_outside_the_open_interval_are_refused() {
    for bad in [0.0, 0.5, 0.6, -0.1, f64::NAN, f64::INFINITY] {
        let clip = OverlapPolicy::RequireDiagnostics { clip: Some(bad), trim: None };
        let trim = OverlapPolicy::RequireDiagnostics { clip: None, trim: Some(bad) };
        assert_eq!(
            OverlapPolicy::validate(clip).err(),
            Some(antecedent_estimate::EstimationError::data_msg(format!(
                "overlap clip must lie in (0, 0.5), got {bad}"
            )))
        );
        assert_eq!(
            OverlapPolicy::validate(trim).err(),
            Some(antecedent_estimate::EstimationError::data_msg(format!(
                "overlap trim must lie in (0, 0.5), got {bad}"
            )))
        );
    }
    let good = OverlapPolicy::RequireDiagnostics { clip: Some(0.05), trim: Some(0.1) };
    assert!(OverlapPolicy::validate(good).is_ok());
    assert!(OverlapPolicy::validate(OverlapPolicy::ExplicitOverride).is_ok());
    assert!(OverlapPolicy::validate(OverlapPolicy::Default).is_ok());

    assert_eq!(
        OverlapPolicy::canonical(OverlapPolicy::Default),
        OverlapPolicy::RequireDiagnostics { clip: Some(0.01), trim: None },
        "the undeclared default is the declared default clip"
    );
    assert_eq!(OverlapPolicy::bounds(OverlapPolicy::Default), Some((Some(0.01), None)));
    assert_eq!(OverlapPolicy::bounds(OverlapPolicy::ExplicitOverride), None);
}

/// A refutation target needs coordinates, a scalar target has exactly one, labels are
/// non-empty; its identity separates family, quadrant, label order and defining source.
#[test]
fn a_refutation_target_is_refused_without_labelled_coordinates_and_binds_its_parts() {
    let source = [3_u8; 32];
    let new = |family, quadrant, labels: &[&str], source| {
        RefutationTarget::new(family, quadrant, labels.iter().copied(), source)
    };
    let quad = TargetQuadrant::STATIC_FREQUENTIST;
    for (family, labels, message) in [
        (
            TargetFamily::ScalarAverageEffect,
            &[][..],
            "a refutation target needs at least one coordinate",
        ),
        (
            TargetFamily::ScalarAverageEffect,
            &["a", "b"][..],
            "a scalar average-effect target has exactly one coordinate",
        ),
        (
            TargetFamily::ConditionalEffect,
            &["a", ""][..],
            "a refutation-target coordinate label is empty",
        ),
    ] {
        assert_eq!(
            new(family, quad, labels, source).err(),
            Some(antecedent_validate::ValidationError::NotApplicable { message })
        );
    }

    let base = new(TargetFamily::ConditionalEffect, quad, &["a", "b"], source).expect("target");
    let same = new(TargetFamily::ConditionalEffect, quad, &["a", "b"], source).expect("target");
    assert_eq!(base.identity_hex(), same.identity_hex());
    let others = [
        new(TargetFamily::ConditionalEffect, quad, &["b", "a"], source),
        new(TargetFamily::ConditionalEffect, TargetQuadrant::STATIC_BAYESIAN, &["a", "b"], source),
        new(TargetFamily::ConditionalEffect, quad, &["a", "b"], [4_u8; 32]),
        new(TargetFamily::JointContrast, quad, &["a", "b"], source),
    ];
    for other in others {
        let other = other.expect("target");
        assert_ne!(base.identity_hex(), other.identity_hex());
    }
    let scalar = RefutationTarget::scalar_average_effect(quad, source);
    assert_eq!(scalar.dimension(), 1);
}

/// An independent-normal prior scale must be finite and positive; a mapped, external-power or
/// credible-band request is refused by the route that constructs none of them.
#[test]
fn a_posterior_request_with_an_invalid_scale_or_an_unconstructed_kind_is_refused() {
    let entries = [0.4, -0.2, 0.9];
    let variances = [0.01, 0.04, 0.09];
    let run = |request| covariance_entry_posterior(&entries, &variances, request);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            run(PosteriorRequest::IndependentNormal { scale: bad }).err(),
            Some(antecedent_estimate::EstimationError::refused_detail(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::scenario_covariance_posterior::NON_POSITIVE_SCALE,
                "posterior mean only"
            )),
            "scale {bad}"
        );
    }
    assert!(run(PosteriorRequest::MappedCoefficient).is_err());
    assert!(run(PosteriorRequest::ExternalPower).is_err());
    assert!(run(PosteriorRequest::CredibleBand).is_err());
    let Ok(posterior) = run(PosteriorRequest::IndependentNormal { scale: 1.0 }) else {
        panic!("a positive finite scale is accepted");
    };
    assert_eq!(posterior.len(), entries.len());
}

/// The fit options of the nested-Markov fit are checked before any table is read: a zero sweep
/// bound, a sweep bound the fit work limit does not admit, a non-positive or non-finite tolerance, a negative residual threshold.
#[test]
fn invalid_fit_options_are_refused_before_the_fit() {
    let counts = BinaryCells::new(&[2.0; 16]).expect("a positive table");
    let ctx = ExecutionContext::production_default(0);
    let refusal = |options: FitOptions| {
        fit_nested_markov(&counts, &options, &ctx).err().map(|refusal| refusal.error.to_string())
    };
    let default = FitOptions::default();
    let bounded = |text: Option<String>, detail: &str| text.is_some_and(|t| t.contains(detail));
    assert!(bounded(
        refusal(FitOptions { max_iterations: 0, ..default }),
        antecedent_core::reason_details::nested_markov::ITERATION_BOUND
    ));
    // A sweep bound is admitted against the context's fit work limit: a bound whose quoted
    // work exceeds a small limit is refused as a resource limit, the same bound under a
    // sufficient limit is not.
    let resource = antecedent_core::reason_details::nested_markov::FIT_RESOURCE_LIMIT;
    let large = FitOptions { max_iterations: 1_000_001, ..default };
    let small = ExecutionContext::production_default(0).with_fit_work_limit(10_000);
    let limited =
        fit_nested_markov(&counts, &large, &small).err().map(|refusal| refusal.error.to_string());
    assert!(bounded(limited, resource));
    let roomy = ExecutionContext::production_default(0).with_fit_work_limit(u64::MAX);
    let admitted =
        fit_nested_markov(&counts, &large, &roomy).err().map(|refusal| refusal.error.to_string());
    assert!(!bounded(admitted, resource));
    for tolerance in [0.0, -1e-9, f64::NAN, f64::INFINITY] {
        let error = fit_nested_markov(&counts, &FitOptions { tolerance, ..default }, &ctx)
            .err()
            .map(|refusal| refusal.error.clone());
        assert_eq!(
            error,
            Some(antecedent_estimate::EstimationError::refused_detail(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::nested_markov::INVALID_OPTIONS,
                "tolerance must be finite and positive"
            )),
            "tolerance {tolerance}"
        );
    }
    assert!(bounded(
        refusal(FitOptions { refuse_constraint_residual_above: Some(-1.0), ..default }),
        antecedent_core::reason_details::nested_markov::INVALID_OPTIONS
    ));
    assert!(BinaryCells::new(&[2.0; 15]).is_err(), "not the binary cell table");
    let mut negative = [2.0; 16];
    negative[3] = -1.0;
    assert!(BinaryCells::new(&negative).is_err(), "a negative count");
    negative[3] = f64::NAN;
    assert!(BinaryCells::new(&negative).is_err(), "a non-finite count");
}

fn draws(ids: &[&str]) -> DecisionDraws {
    let stream = StreamId::new(7, StreamPurpose::Selection, 0, "shared");
    DecisionDraws {
        utility_unit: "utility".into(),
        producer: "adversarial".into(),
        source: SourceParadigm::Posterior,
        coupling: CandidateCoupling::SharedSimulation,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: ids
            .iter()
            .enumerate()
            .map(|(k, name)| CandidateDraws {
                id: (*name).into(),
                utilities: (0..8).map(|i| f64::from(i) * (k as f64 + 1.0)).collect(),
                segment: DrawSegment::whole(stream.clone(), 8),
            })
            .collect(),
    }
}

/// A candidate set's identity ignores the order the producer listed it in and changes with any
/// utility; non-finite utilities, repeated ids and undeclared dependence are refused.
#[test]
fn decision_draws_keep_identity_under_reordering_and_refuse_invalid_carriers() {
    let forward = draws(&["a", "b", "c"]);
    let mut reversed = forward.clone();
    reversed.candidates.reverse();
    assert_eq!(forward.digest_hex(), reversed.digest_hex());
    assert_eq!(forward.candidate_set_digest(), reversed.candidate_set_digest());
    assert_eq!(forward.canonical_order().len(), 3);

    let mut changed = forward.clone();
    changed.candidates[1].utilities[2] += 1.0;
    assert_ne!(forward.digest_hex(), changed.digest_hex());

    assert!(forward.validate().is_ok());
    let mut non_finite = forward.clone();
    non_finite.candidates[0].utilities[0] = f64::NAN;
    assert_eq!(
        non_finite.validate().err(),
        Some(ReliabilityError::InvalidInput {
            slot: "non_finite_utility",
            message: "utilities must be finite".into(),
        })
    );
    non_finite.candidates[0].utilities[0] = f64::INFINITY;
    assert_eq!(
        non_finite.validate().err(),
        Some(ReliabilityError::InvalidInput {
            slot: "non_finite_utility",
            message: "utilities must be finite".into(),
        })
    );
    for ids in [&["a", "a"][..], &["a", ""][..]] {
        assert_eq!(
            draws(ids).validate().err(),
            Some(ReliabilityError::InvalidInput {
                slot: "candidate_id",
                message: "candidate ids must be non-blank and unique".into(),
            })
        );
    }
    assert!(draws(&["a", "b"]).validate().is_ok(), "two distinct ids");
    let mut unknown = forward.clone();
    unknown.coupling = CandidateCoupling::Unknown;
    assert!(unknown.validate().is_err(), "undeclared candidate coupling");
    let mut serial = forward;
    serial.within_stream = WithinStreamDependence::Unknown;
    assert!(serial.validate().is_err(), "undeclared serial dependence");
}

fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn distribution_metadata(alignment: DrawAlignment, rng: &str, rows: usize) -> DistributionMetadata {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &[quantity("x"), quantity("y")],
        alignment,
        DistributionProvenance {
            source_id: "study".into(),
            provider_id: "provider".into(),
            rng_id: rng.into(),
            snapshot_id: "snapshot".into(),
            causal_contract_id: "contract".into(),
        },
    )
    .expect("a distribution identity");
    DistributionMetadata {
        version: 1,
        identity,
        axes: ["draw".into(), "quantity".into()],
        shape: [rows, 2],
        weights: None,
        supported: None,
        calibration: DistributionCalibration::Exact,
        trust: DistributionTrust::Unverified,
        legacy_posterior: None,
        legacy_bindings: None,
    }
}

fn values(rows: usize) -> Vec<f64> {
    (0..rows * 2).map(|i| i as f64).collect()
}

/// A distribution artifact holds only finite draws of the declared shape with non-negative
/// weights; its pairing identity separates random streams and draw counts, and independent
/// marginals have none.
#[test]
fn a_distribution_artifact_refuses_invalid_draws_and_separates_pairing_identities() {
    let metadata = |alignment, rng: &str, rows| distribution_metadata(alignment, rng, rows);
    let valid = DistributionArtifact::new(metadata(DrawAlignment::Joint, "stream-a", 4), values(4));
    assert!(valid.is_ok());

    let mut nan = values(4);
    nan[2] = f64::NAN;
    assert!(DistributionArtifact::new(metadata(DrawAlignment::Joint, "stream-a", 4), nan).is_err());
    let mut inf = values(4);
    inf[5] = f64::INFINITY;
    assert!(DistributionArtifact::new(metadata(DrawAlignment::Joint, "stream-a", 4), inf).is_err());
    assert!(
        DistributionArtifact::new(metadata(DrawAlignment::Joint, "stream-a", 4), values(3))
            .is_err(),
        "draws shorter than the declared shape"
    );
    let mut weighted = metadata(DrawAlignment::Joint, "stream-a", 4);
    weighted.weights = Some(vec![1.0, -1.0, 1.0, 1.0]);
    assert!(DistributionArtifact::new(weighted, values(4)).is_err(), "a negative weight");

    let pairing = |rng: &str, rows| {
        DistributionArtifact::new(metadata(DrawAlignment::Joint, rng, rows), values(rows))
            .expect("artifact")
            .alignment_identity()
            .expect("a joint artifact has a pairing identity")
    };
    assert_eq!(pairing("stream-a", 4), pairing("stream-a", 4));
    assert_ne!(pairing("stream-a", 4), pairing("stream-b", 4));
    assert_ne!(pairing("stream-a", 4), pairing("stream-a", 5));
    let marginals = DistributionArtifact::new(
        metadata(DrawAlignment::IndependentMarginals, "stream-a", 4),
        values(4),
    )
    .expect("artifact");
    assert!(marginals.alignment_identity().is_err());
}

/// A source's trust weight is a probability-like exponent in [0, 1] with a non-negative mixture
/// weight, and its declared prior-strength ESS is finite and non-negative.
#[test]
fn an_external_prior_source_refuses_invalid_weights_and_strengths() {
    for alpha in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert_eq!(
            ExternalPriorWeight::new(alpha, None).err(),
            Some(antecedent_prob::ProbError::InvalidPrior {
                message: "external prior alpha must be finite and in [0, 1]",
            }),
            "alpha {alpha}"
        );
    }
    assert!(ExternalPriorWeight::new(0.5, Some(-0.5)).is_err(), "a negative mixture weight");
    assert!(ExternalPriorWeight::new(0.5, Some(f64::NAN)).is_err(), "a NaN mixture weight");
    let weight = ExternalPriorWeight::new(0.5, None).expect("an in-range weight");

    let source =
        |ess| ExternalPriorSource { id: Arc::from("source"), prior: PriorSet::new(), weight, ess };
    for ess in [None, Some(0.0), Some(250.0)] {
        assert!(source(ess).validate().is_ok(), "ess {ess:?}");
    }
    for ess in [Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
        assert_eq!(
            source(ess).validate().err(),
            Some(antecedent_prob::ProbError::InvalidPrior {
                message: "external prior source ess must be finite and >= 0",
            }),
            "ess {ess:?}"
        );
    }
}

/// A compiled model orders every node after its parents and hands each node the gather plan of
/// its own parents; a variable the graph lacks has no dense id.
#[test]
fn a_compiled_model_orders_nodes_after_their_parents() {
    let mut dag = Dag::with_variables(4);
    for (from, to) in [(0, 1), (0, 2), (1, 3), (2, 3)] {
        dag.insert_directed(node(from), node(to)).expect("acyclic edge");
    }
    let model = CompiledCausalModel::compile(dag).expect("an acyclic graph compiles");
    assert_eq!(model.n_nodes(), 4);
    assert_eq!(model.node_order.len(), 4);
    for (position, &child) in model.node_order.iter().enumerate() {
        for parent in model.graph.parents(child) {
            let at = model.node_order.iter().position(|node| node == parent).expect("listed");
            assert_eq!(at.cmp(&position), std::cmp::Ordering::Less, "edge {parent:?} -> {child:?}");
        }
        let plan = model.gather_for(child).expect("every node has a gather plan");
        assert_eq!(plan.n_parents(), model.graph.parents(child).len());
    }
    assert!(model.dense_of(id(3)).is_some());
    assert!(model.dense_of(id(9)).is_none());
}
