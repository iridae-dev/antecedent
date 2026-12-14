//! Fuzz the decision, planning, limit and estimator-input types that the compiled and prepared
//! handles are built from. The first byte picks one type; the remainder is decoded as JSON for
//! the wire types and as bounded numeric fields for the structs, then handed to the constructor
//! or consumer that takes it.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]
#![allow(deprecated)]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::analysis::categorical_posterior_candidate::{
    CategoricalPosteriorCandidateRequest, CategoricalSamplingPremise, prepare,
};
use antecedent::analysis::cross_world_execution::{
    CrossWorldExecution, ExogenousInference, ExogenousVariable, FactualUnit,
    FiniteExecutionRequest, FiniteQuantity, FiniteScm, FiniteVariable, FiniteWorld, NoiseCoupling,
};
use antecedent::analysis::events::MarkedReleaseComparisonRequest;
use antecedent::analysis::transported_cohort::TargetCohort;
use antecedent::analysis::trial_ipw_transport_decision::{
    TrialIpwRows, TrialIpwTransportDecisionRequest, compile_trial_ipw_transport_decision,
};
use antecedent::gcm::{ExogenousPosterior, NoiseInferenceKind};
use antecedent::inference::measurement_error::FalsePositiveRate;
use antecedent::strategy_table::StaticEstimateWorkspaces;
use antecedent_contract::{
    PropagationOperation, QuantityRole, RequestedReading, ScientificQuantity,
};
use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, Intervention, MeasurementSpec,
    ResponseFunctional, ResponseQuery, RoleHint, SmallRoleSet, TransportQuery, ValueType,
    VariableId,
};
use antecedent_data::{
    Float64Column, MultiEnvironmentData, OwnedColumn, OwnedColumnarStorage, SamplingRegularity,
    TabularData, TimeIndex, TimeSeriesData, ValidityBitmap,
};
use antecedent_design::adaptive_policy::{AdaptivePolicyFamily, PolicyFeature, PolicyRule};
use antecedent_design::adaptive_trial_transport::{
    AdaptiveTransportRequest, transport_adaptive_trial,
};
use antecedent_design::inverse_query::{Comparison, finite_enumeration_baseline};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_model::{Attribute, PreferenceExpr, PreferenceSet, ValueModel};
use antecedent_design::{ActionKind, DecisionContract, DecisionCriterion, StructuralPolicy};
use antecedent_discovery::selective::DiscoveredStructure;
use antecedent_estimate::dose_grid_functional::{
    ClaimSet, DoseDesign, DoseFunctional, DoseGridRequest, estimate_dose_grid_functional,
};
use antecedent_estimate::joint_design::compiled::JointDesignInference;
use antecedent_estimate::joint_panel::decomposition::{
    ChangeComponent, PanelDecomposition, decompose_hybrid_law,
};
use antecedent_estimate::{
    CausalForest, ObservationPattern, ObservationRow, SampledObservationInput,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::{Admg, SelectionDiagram, TemporalDag};
use antecedent_io::categorical_treatment_artifact::{
    CategoricalPosteriorDeclaration, CategoricalSpecWire, CategoricalTreatmentRequest,
};
use antecedent_io::temporal_interval_artifact::{
    TemporalIntervalArtifactWire, TemporalIntervalConsumeLimits,
};
use antecedent_io_core::PropagationChainRecordWire;
use antecedent_io_core::propagation_chain_record::PropagationChainLimits;
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use libfuzzer_sys::fuzz_target;

/// Bounded decoder over the fuzz bytes. Reads past the end yield zeros.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn u8(&mut self) -> u8 {
        let b = self.bytes.get(self.at).copied().unwrap_or(0);
        self.at += 1;
        b
    }

    fn bool(&mut self) -> bool {
        self.u8() & 1 == 1
    }

    fn len(&mut self, max: usize) -> usize {
        usize::from(self.u8()) % (max + 1)
    }

    fn f64(&mut self) -> f64 {
        let tag = self.u8();
        let raw = i16::from_le_bytes([self.u8(), self.u8()]);
        match tag % 24 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            _ => f64::from(raw) / 64.0,
        }
    }

    fn unit(&mut self) -> f64 {
        match self.u8() % 16 {
            0 => 0.0,
            1 => 1.0,
            _ => f64::from(self.u8()) / 255.0,
        }
    }

    fn f64s(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.f64()).collect()
    }

    fn units(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.unit()).collect()
    }

    fn bools(&mut self, n: usize) -> Vec<bool> {
        (0..n).map(|_| self.bool()).collect()
    }

    fn labels(&mut self, n: usize) -> Vec<String> {
        (0..n).map(|_| format!("g{}", self.u8() % 6)).collect()
    }

    fn indices(&mut self, n: usize, below: usize) -> Vec<usize> {
        (0..n).map(|_| usize::from(self.u8()) % below.max(1)).collect()
    }
}

/// A regular time series of `vars` float columns and `rows` rows.
fn series(r: &mut Reader<'_>, vars: usize, rows: usize) -> Option<TimeSeriesData> {
    let mut builder = CausalSchemaBuilder::new();
    for i in 0..vars {
        builder
            .add_variable(
                format!("v{i}"),
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .ok()?;
    }
    let schema = builder.build().ok()?;
    let mut cols = Vec::with_capacity(vars);
    for i in 0..vars {
        let col = Float64Column::new(
            VariableId::from_raw(u32::try_from(i).ok()?),
            Arc::from(r.f64s(rows)),
            ValidityBitmap::all_valid(rows),
        )
        .ok()?;
        cols.push(OwnedColumn::Float64(col));
    }
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).ok()?;
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: rows },
    )
    .ok()
}

fn grouped_forest(r: &mut Reader<'_>, ctx: &ExecutionContext) {
    const ROWS: usize = 96;
    let roles = [RoleHint::TreatmentCandidate, RoleHint::OutcomeCandidate, RoleHint::Context];
    let mut schema = CausalSchemaBuilder::new();
    let mut columns = Vec::new();
    for (column, role) in roles.into_iter().enumerate() {
        let name = format!("v{column}");
        schema
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(role),
                None,
                None,
                MeasurementSpec::default(),
            )
            .expect("fixed schema");
        let variable = VariableId::from_raw(column as u32);
        let values = (0..ROWS)
            .map(|row| {
                let arm = f64::from((row % 2) as u8);
                let x = f64::from((row % 23) as u8) / 22.0;
                [arm, x + arm * (1.0 + x), x][column]
            })
            .collect::<Vec<_>>();
        let values =
            Float64Column::new(variable, Arc::from(values), ValidityBitmap::all_valid(ROWS))
                .expect("fixed column length");
        columns.push(OwnedColumn::Float64(values));
    }
    let storage = OwnedColumnarStorage::try_new(schema.build().unwrap(), columns, None, None)
        .expect("fixed table shape");
    let data = TabularData::new(storage);
    let id = VariableId::from_raw;
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from([id(2)]),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(id(0), id(1));
    let forest =
        CausalForest::new().with_honesty(true).with_n_trees(8).with_min_leaf(4).with_max_depth(3);
    let problem = forest.prepare(&data, &estimand, &query).expect("fixed binary training data");
    let profile = [r.f64()];
    let trees_per_group = if r.bool() { 4 } else { r.len(8) };
    if let Ok(result) =
        CausalForest::grouped_cate(&forest, &problem, &[&profile], trees_per_group, ctx)
    {
        assert_eq!(result.points.len(), 1);
        assert_eq!(result.groups * trees_per_group, 8);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&which, rest)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    let mut r = Reader::new(rest);
    match which % 24 {
        0 => {
            let variable_count = 1 + r.len(2);
            let variables: Vec<FiniteVariable> = (0..variable_count)
                .map(|i| FiniteVariable {
                    exogenous: 0,
                    levels: 2,
                    name: format!("x{i}"),
                    parents: if i == 0 { Vec::new() } else { vec![i - 1] },
                    table: (0..(if i == 0 { 2 } else { 4 })).map(|_| r.u8() % 2).collect(),
                })
                .collect();
            let scm = FiniteScm {
                exogenous: vec![ExogenousVariable {
                    name: "u".to_owned(),
                    pmf: vec![r.unit(), r.unit()],
                }],
                history: "history".to_owned(),
                population: "population".to_owned(),
                variables,
            };
            let request = FiniteExecutionRequest {
                coupling: match r.u8() % 3 {
                    0 => NoiseCoupling::IndependentWorldNoise,
                    1 => NoiseCoupling::SharedAbducedExogenous,
                    _ => NoiseCoupling::Undeclared,
                },
                evidence_history: "history".to_owned(),
                exogenous: if r.bool() {
                    ExogenousInference::ExactEnumeration
                } else {
                    ExogenousInference::PosteriorSampling
                },
                quantity: FiniteQuantity::MeanContrast { plus: (1, 0), minus: (0, 0) },
                reading: RequestedReading::from_name("point").unwrap_or(RequestedReading::Point),
                scm,
                target_population: if r.bool() { Some("population".to_owned()) } else { None },
                units: (0..r.len(3))
                    .map(|i| FactualUnit {
                        unit: format!("u{i}"),
                        observed: vec![(usize::from(r.u8() % 3), r.u8() % 2)],
                    })
                    .collect(),
                worlds: (0..1 + r.len(2))
                    .map(|i| FiniteWorld {
                        interventions: vec![(0, r.u8() % 2)],
                        name: format!("w{i}"),
                        routes: Vec::new(),
                    })
                    .collect(),
            };
            let _ = CrossWorldExecution::seal(&request, &ctx);
        }
        1 => {
            let n = 1 + r.len(24);
            let diagram =
                SelectionDiagram::try_new(Admg::with_variables(2), Arc::<[VariableId]>::from([]));
            let Ok(diagram) = diagram else {
                return;
            };
            let query = TransportQuery::new(
                ResponseQuery::new(ResponseFunctional::InterventionResponse {
                    outcome: VariableId::from_raw(1),
                    interventions: Arc::<[Intervention]>::from([]),
                }),
                "source",
                "target",
                Arc::<[VariableId]>::from([]),
            );
            let quantity = ScientificQuantity {
                conditioning: Vec::new(),
                functional_id: "mean".to_owned(),
                horizon: 0,
                population_id: "target".to_owned(),
                regime_id: "regime".to_owned(),
                role: QuantityRole::Outcome,
                transform_id: "identity".to_owned(),
                units: "unit".to_owned(),
                variable_id: "y".to_owned(),
                variable_name: "y".to_owned(),
            };
            let decision = DecisionContract {
                actions: Vec::new(),
                constraints: Vec::new(),
                criterion: DecisionCriterion::ExpectedRegret,
                horizon: 0,
                structural_policy: StructuralPolicy::ReportOnly,
                target_population: "target".to_owned(),
                utility_units: "unit".to_owned(),
            };
            let rows = TrialIpwRows {
                draws: r.len(32),
                outcomes: r.f64s(n),
                seed: u64::from(r.u8()),
                selection_probability: r.units(n),
                treatment: r.bools(n),
                treatment_probability: r.units(n),
                trial: r.bools(n),
                unit_ids: (0..n).map(|i| format!("u{i}")).collect(),
            };
            let request =
                TrialIpwTransportDecisionRequest { diagram, query, rows, quantity, decision };
            let _ = compile_trial_ipw_transport_decision(request);
        }
        2 => {
            let _ = serde_json::from_slice::<JointDesignInference>(rest);
        }
        3 => {
            let _ = serde_json::from_slice::<ScientificQuantityWire>(rest);
        }
        4 => {
            let Ok(spec) = serde_json::from_slice::<CategoricalSpecWire>(rest) else {
                return;
            };
            let n = r.len(24);
            let data = CategoricalTreatmentRequest {
                adjustment: Vec::new(),
                levels: r.labels(n),
                outcome: r.f64s(n),
                row_snapshot: "snapshot".to_owned(),
                spec,
            };
            let posterior = CategoricalPosteriorDeclaration {
                credible_level: r.unit(),
                level_precision: r.f64(),
                nuisance_precision: r.f64(),
                variance_scale: r.f64(),
                variance_shape: r.f64(),
            };
            let sampling = CategoricalSamplingPremise {
                design: antecedent_core::DeclaredSamplingDesign::IndependentSubjectTrajectories,
                subject_ids: (0..n).map(|i| format!("s{i}")).collect(),
            };
            let request = CategoricalPosteriorCandidateRequest { data, posterior, sampling };
            let _ = prepare(request, &ctx);
        }
        5 => {
            let mut forest = CausalForest::new()
                .with_honesty(r.bool())
                .with_max_depth(r.len(8))
                .with_max_cuts(if r.bool() { Some(r.len(16)) } else { None });
            forest.n_trees = r.len(16);
            forest.min_leaf = r.len(8);
            let _ = forest;
            grouped_forest(&mut r, &ctx);
        }
        6 => {
            let _ = serde_json::from_slice::<MarkedReleaseComparisonRequest>(rest);
        }
        7 => {
            let n = r.len(48);
            let (dose, outcome) = (r.f64s(n), r.f64s(n));
            let grid = {
                let n = r.len(8);
                r.f64s(n)
            };
            let request = DoseGridRequest {
                bandwidth: r.f64(),
                bandwidth_range: (r.f64(), r.f64()),
                claims: ClaimSet {
                    derivative: r.bool(),
                    pointwise_level: r.bool(),
                    simultaneous_band: r.bool(),
                },
                design: if r.bool() {
                    DoseDesign::Observational
                } else {
                    DoseDesign::RandomizedDose
                },
                dose: &dose,
                functional: match r.u8() % 3 {
                    0 => DoseFunctional::Level,
                    1 => DoseFunctional::Derivative,
                    _ => DoseFunctional::Contrast { from: r.f64(), to: r.f64() },
                },
                grid: &grid,
                minimum_local_ess: r.f64(),
                outcome: &outcome,
            };
            let _ = estimate_dose_grid_functional(&request);
        }
        8 => {
            let limits = PropagationChainLimits {
                max_bytes: r.len(1 << 16),
                max_changes: r.len(64),
                max_stage_values: r.len(64),
                max_text_bytes: r.len(1024),
            };
            let _ = PropagationChainRecordWire::decode_within(rest, &limits);
        }
        9 => {
            let units = r.len(8);
            let nodes = r.len(4);
            let posterior = ExogenousPosterior {
                assumed_columns: Arc::from(r.bools(nodes)),
                kind: match r.u8() % 3 {
                    0 => NoiseInferenceKind::AssumedNoise,
                    1 => NoiseInferenceKind::Invertible,
                    _ => NoiseInferenceKind::PosteriorNoise,
                },
                n_nodes: nodes,
                n_units: units,
                noise: Arc::from(r.f64s(units * nodes)),
            };
            let _ = &posterior;
        }
        10 => {
            let mut point = [0.0_f64; 16];
            for slot in &mut point {
                *slot = r.unit();
            }
            let draws: Vec<Option<[f64; 16]>> = (0..r.len(4))
                .map(|_| {
                    if r.bool() {
                        let mut draw = [0.0_f64; 16];
                        for slot in &mut draw {
                            *slot = r.unit();
                        }
                        Some(draw)
                    } else {
                        None
                    }
                })
                .collect();
            let order = [
                ChangeComponent::Exposure,
                ChangeComponent::Mechanism,
                ChangeComponent::Population,
                ChangeComponent::Saturation,
            ];
            if let Ok(decomposition) = decompose_hybrid_law(point, &draws, order, &ctx) {
                let _ = PanelDecomposition::admitted_bytes(&decomposition);
                let _ = PanelDecomposition::joint_uncertainty(&decomposition);
            }
        }
        11 => {
            let limits = TemporalIntervalConsumeLimits {
                max_histories: r.len(256),
                max_replicates: r.len(256),
                max_units: r.len(64),
            };
            invariants::checked(
                TemporalIntervalArtifactWire::consume(rest, &limits, &ctx).map(|t| t.1),
            );
        }
        12 => {
            let rows = r.len(8);
            let width = r.len(3);
            let cohort = TargetCohort {
                columns: (0..width).map(|_| r.f64s(rows)).collect(),
                features: r.labels(width),
                population_id: "target".to_owned(),
                row_ids: (0..rows).map(|i| format!("r{i}")).collect(),
                weights: r.units(rows),
            };
            let _ = TargetCohort::validate(&cohort);
        }
        13 => {
            let dag = TemporalDag::empty();
            let _ = DiscoveredStructure::from_temporal_dag(&dag);
        }
        14 => {
            let mut comparisons = Vec::<Comparison>::new();
            for _ in 0..r.len(4) {
                comparisons.push(if r.bool() { Comparison::AtLeast } else { Comparison::AtMost });
            }
            for comparison in comparisons {
                let _ = Comparison::as_str(comparison);
                let _ = finite_enumeration_baseline(&[], r.f64(), comparison, r.f64());
            }
        }
        15 => {
            let feature_count = r.len(3);
            let features: Vec<PolicyFeature> = (0..feature_count)
                .map(|i| PolicyFeature::Current(VariableId::from_raw(i as u32)))
                .collect();
            let ranges: Vec<(f64, f64)> = (0..feature_count).map(|_| (r.f64(), r.f64())).collect();
            let rule = match r.u8() % 3 {
                0 => {
                    let n = r.len(3);
                    PolicyRule::LinearFeedback { features: r.indices(n, feature_count) }
                }
                1 => PolicyRule::Threshold { feature: usize::from(r.u8() % 4) },
                _ => PolicyRule::Schedule { steps: r.len(8) },
            };
            let _ = AdaptivePolicyFamily::new(
                "policy",
                features,
                &ranges,
                rule,
                (r.f64(), r.f64()),
                (r.f64(), r.f64()),
            );
        }
        16 => {
            let name = String::from_utf8_lossy(rest);
            let _ = PropagationOperation::from_name(&name);
        }
        17 => {
            let environments: Vec<TimeSeriesData> = (0..r.len(3))
                .filter_map(|_| {
                    let (vars, rows) = (1 + r.len(2), 4 + r.len(20));
                    series(&mut r, vars, rows)
                })
                .collect();
            let _ = MultiEnvironmentData::try_new(environments);
        }
        18 => {
            let units = r.len(24);
            let label_count = 1 + r.len(4);
            let labels: Vec<String> = r.labels(label_count);
            let strata = r.indices(units, labels.len());
            let law = r.units(labels.len());
            let request = AdaptiveTransportRequest {
                contract: None,
                control_arm: r.len(3),
                diagram: None,
                stratum_labels: &labels,
                target_stratum_law: if r.bool() { Some(&law) } else { None },
                treatment_arm: r.len(3),
                trial_population: "trial",
                unit_strata: &strata,
            };
            let _ = transport_adaptive_trial(&request);
        }
        19 => {
            let mut declared = Vec::<antecedent_contract::DependenceDeclaration>::new();
            declared.push(match r.u8() % 4 {
                0 => antecedent_contract::DependenceDeclaration::CrossCovariance,
                1 => antecedent_contract::DependenceDeclaration::Unknown,
                2 => antecedent_contract::DependenceDeclaration::AlignedJointLaw {
                    law_id: format!("law{}", r.u8()),
                },
                _ => antecedent_contract::DependenceDeclaration::IndependentByDesign {
                    justification: format!("design{}", r.u8()),
                },
            });
            let _ = declared;
        }
        20 => {
            let input = SampledObservationInput {
                rows: (0..r.len(16))
                    .map(|i| ObservationRow {
                        id: i as u64,
                        pattern: ObservationPattern {
                            fully: r.u8() % 2,
                            proxies: r.u8() % 4,
                            responses: r.u8() % 4,
                        },
                    })
                    .collect(),
                snapshot_id: format!("snapshot{}", r.u8()),
            };
            let _ = input;
        }
        21 => {
            let rate = FalsePositiveRate { rate: r.unit(), variance: r.f64() };
            let _ = rate;
        }
        22 => {
            let workspaces = StaticEstimateWorkspaces::default();
            let _ = workspaces;
        }
        _ => {
            let model = ValueModel {
                attributes: vec![Attribute { id: "a".to_owned(), units: "unit".to_owned() }],
                preferences: PreferenceSet::new(Vec::new(), Vec::new()),
                utility_units: "unit".to_owned(),
                value: PreferenceExpr::sum(
                    PreferenceExpr::Attribute(0),
                    PreferenceExpr::Const(r.f64()),
                ),
            };
            let contract = PreferenceContract {
                actions: (0..r.len(3))
                    .map(|i| PreferenceAction {
                        id: format!("act{i}"),
                        inputs: vec![ActionInput::Fixed {
                            value: r.f64(),
                            units: "unit".to_owned(),
                        }],
                        kind: ActionKind::Policy,
                    })
                    .collect(),
                constraints: Vec::new(),
                criterion: DecisionCriterion::ExpectedRegret,
                horizon: u32::from(r.u8() % 4),
                model,
                preference_policy: PreferencePolicy::ReportOnly,
                structural_policy: StructuralPolicy::ReportOnly,
                target_population: "target".to_owned(),
            };
            let parameters = {
                let n = r.len(3);
                r.f64s(n)
            };
            let _ = PreferenceContract::bind(&contract, &parameters);
        }
    }
});
