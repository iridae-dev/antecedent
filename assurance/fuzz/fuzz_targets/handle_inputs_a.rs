//! Fuzz the request, limit and data types that the compiled and prepared handles are built from.
//! The first byte picks one type; the remainder is decoded as JSON or CBOR for the wire types
//! and as bounded numeric fields for the structs, then handed to the constructor or consumer that
//! takes it.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]
#![allow(deprecated)]

use std::sync::Arc;

use antecedent::analysis::count_fitted_observation::CountFittedObservation;
use antecedent::analysis::design_planning_programs::compile_structure_identification;
use antecedent::analysis::events::EventBelief;
use antecedent::analysis::events::{ExcitationChallenge, MarkedExcitationChallenge};
use antecedent::analysis::structure_members::DeclaredStructure;
use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    VariableId,
};
use antecedent_data::{
    Float64Column, GlobalId, NetworkData, NetworkEdge, OwnedColumn, OwnedColumnarStorage,
    TabularData, ValidityBitmap,
};
use antecedent_design::{
    GraphPosteriorSample, ZTransportFailureSnapshot, ZTransportFailureSnapshotWire,
};
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
use antecedent_estimate::cohort_linear_effect::NativeFitRows;
use antecedent_estimate::measurement_transport_pooled::{
    PooledDifferentialRequest, PopulationValidation, transport_pooled_differential_prevalence,
};
use antecedent_estimate::policy_value::MultiActionLimits;
use antecedent_estimate::temporal_dependent_interval::{
    SequenceHistory, TemporalUnitPanel, UnitHistories,
};
use antecedent_graph::Admg;
use antecedent_identify::{RecoveryLimits, SidLimits};
use antecedent_io::measured_inference::count_fitted_interval::CountFittedIntervalArtifactWire;
use antecedent_io::sampled_counterfactual_transport_artifact::SampledCounterfactualTransportConsumeLimits;
use antecedent_io::sampled_recovery_artifact::SampledRecoveryConsumeLimits;
use antecedent_io::scenario_covariance_artifact::ScenarioCovarianceArtifactWire;
use antecedent_io_core::cohort_decision::CohortBinding;
use antecedent_io_core::compact_export::ExportQuery;
use antecedent_io_core::pag_identification::PagIdentificationProblem;
use antecedent_io_core::temporal_counterfactual_general_artifact::{
    GeneralTemporalCounterfactualArtifact, GeneralTemporalRequestWire,
};
use antecedent_model::GraphFalsificationConfig;
use antecedent_model::local_cyclic::LocalCyclicPolicy;
use antecedent_validate::predictive_assessment::{
    DependenceDeclaration, EnsembleCrpsForm, ForecastLaw, Horizon, ObservationKey, Outcome,
    PredictiveAssessmentSpec, PredictiveTarget, RealizedObservations, ScoreKind, ValidationDesign,
    score_case,
};
use antecedent_validate::target_native::{
    DerivativeCheckPoint, PosteriorPredictiveTarget, PriorSensitivityTarget,
    finite_difference_consistency, posterior_predictive_target_check,
    prior_sensitivity_target_check,
};
use antecedent_validate::{RefutationTarget, TargetQuadrant};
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

    fn labels(&mut self, n: usize) -> Vec<String> {
        (0..n).map(|_| format!("v{}", self.u8() % 6)).collect()
    }

    fn small(&mut self, below: u32) -> u32 {
        u32::from(self.u8()) % below.max(1)
    }
}

/// Columnar storage of `vars` float columns and `rows` rows.
fn storage(r: &mut Reader<'_>, vars: usize, rows: usize) -> Option<OwnedColumnarStorage> {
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
        let values = r.f64s(rows);
        let col = Float64Column::new(
            VariableId::from_raw(u32::try_from(i).ok()?),
            Arc::from(values),
            ValidityBitmap::all_valid(rows),
        )
        .ok()?;
        cols.push(OwnedColumn::Float64(col));
    }
    OwnedColumnarStorage::try_new(schema, cols, None, None).ok()
}

fuzz_target!(|data: &[u8]| {
    let Some((&which, rest)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    let mut r = Reader::new(rest);
    match which % 27 {
        0 => {
            let vars = 1 + r.len(3);
            let rows = 1 + r.len(24);
            let Some(units) = storage(&mut r, vars, rows) else {
                return;
            };
            let edge_count = r.len(12);
            let edges: Vec<NetworkEdge> = (0..edge_count)
                .map(|_| NetworkEdge {
                    from: GlobalId::new(u64::from(r.u8())),
                    to: GlobalId::new(u64::from(r.u8())),
                    weight: r.f64(),
                })
                .collect();
            let _ = NetworkData::try_new(TabularData::new(units), edges);
        }
        1 => {
            if let Ok(wire) = serde_json::from_slice::<CountFittedIntervalArtifactWire>(rest) {
                let _ = CountFittedObservation::from_source(wire);
            }
        }
        2 => {
            let width = r.len(4);
            let n = r.len(24);
            let rows = NativeFitRows {
                feature_ids: r.labels(width),
                features: (0..width).map(|_| r.f64s(n)).collect(),
                outcome: r.f64s(n),
                treatment: r.f64s(n),
            };
            let _ = NativeFitRows::training_identity(&rows);
        }
        3 => {
            let count = r.len(6);
            let histories: Vec<SequenceHistory> = (0..count)
                .map(|_| {
                    SequenceHistory::two_step(
                        u64::from(r.u8()),
                        r.small(3),
                        r.small(2),
                        r.small(3),
                        r.small(2),
                        r.f64(),
                    )
                })
                .collect();
            let units = vec![UnitHistories { histories, unit_id: u64::from(r.u8()) }];
            let _ = TemporalUnitPanel::new("snapshot", Some(units));
        }
        4 => {
            if let Ok(wire) = serde_json::from_slice::<ZTransportFailureSnapshotWire>(rest) {
                let _ = ZTransportFailureSnapshot::from_wire(&wire, SidLimits::default(), &ctx);
            }
        }
        5 => {
            let count = r.len(6);
            let names = r.labels(count);
            let n_directed = r.len(8);
            let directed: Vec<(String, String)> = (0..n_directed)
                .map(|_| (format!("v{}", r.u8() % 6), format!("v{}", r.u8() % 6)))
                .collect();
            let n_bidirected = r.len(4);
            let bidirected: Vec<(String, String)> = (0..n_bidirected)
                .map(|_| (format!("v{}", r.u8() % 6), format!("v{}", r.u8() % 6)))
                .collect();
            let (io_scm, scc) = (r.bool(), r.bool());
            let _ = DeclaredStructure::cyclic_named(names, &directed, &bidirected, io_scm, scc);
            let weights = if r.bool() {
                let n = r.len(4);
                Some(r.units(n))
            } else {
                None
            };
            let _ = DeclaredStructure::candidates(Vec::new(), weights);
        }
        6 => {
            if let Ok(request) = serde_json::from_slice::<GeneralTemporalRequestWire>(rest) {
                let _ = GeneralTemporalCounterfactualArtifact::seal(&request, &ctx);
            }
        }
        7 => {
            let points: Vec<DerivativeCheckPoint> = (0..r.len(8))
                .map(|_| DerivativeCheckPoint { reported: r.f64(), x: r.f64() })
                .collect();
            let (a, b) = (r.f64(), r.f64());
            let (step, tolerance) = (r.f64(), r.f64());
            let _ = finite_difference_consistency(|x| Ok(a * x * x + b), &points, step, tolerance);
        }
        8 => {
            let query =
                ExportQuery::new().with_number("budget", r.f64()).with_level("arm", "treated");
            let _ = query;
        }
        9 => {
            let sources: Vec<PopulationValidation> = (0..r.len(4))
                .map(|i| PopulationValidation {
                    population: format!("p{i}"),
                    true_positive: u64::from(r.u8()),
                    false_positive: u64::from(r.u8()),
                    true_negative: u64::from(r.u8()),
                    false_negative: u64::from(r.u8()),
                })
                .collect();
            let target = PopulationValidation {
                population: "target".to_owned(),
                true_positive: u64::from(r.u8()),
                false_positive: u64::from(r.u8()),
                true_negative: u64::from(r.u8()),
                false_negative: u64::from(r.u8()),
            };
            let request = PooledDifferentialRequest {
                draws: r.len(64),
                observed_positive: u64::from(r.u8()),
                observed_total: u64::from(r.u8()),
                sources: &sources,
                target_population: "target",
                target_validation: if r.bool() { Some(&target) } else { None },
            };
            let _ = transport_pooled_differential_prevalence(request, &ctx);
        }
        10 => {
            let n = 1 + r.len(4);
            let variables: Vec<VariableId> =
                (0..n).map(|i| VariableId::from_raw(i as u32)).collect();
            let algorithm = if r.bool() { StaticAlgorithm::Pc } else { StaticAlgorithm::Fci };
            let mut contract = StaticDiscoveryContract::new(
                algorithm,
                variables,
                CiTestSpec::named("fisher_z"),
                u64::from(r.u8()),
            );
            contract.possible_d_sep_max_nodes = if r.bool() { Some(r.len(16)) } else { None };
            let _ = StaticDiscoveryContract::validate(&contract);
            let _ = StaticDiscoveryContract::identity(&contract);
        }
        11 => {
            let capacities: Vec<usize> = (0..r.len(4)).map(|_| r.len(32)).collect();
            let reference: Vec<usize> = (0..r.len(4)).map(|_| r.len(32)).collect();
            let limits = MultiActionLimits {
                budget: if r.bool() { Some(r.f64()) } else { None },
                capacities: if r.bool() { Some(&capacities) } else { None },
                reference_budget: if r.bool() { Some(r.f64()) } else { None },
                reference_capacities: if r.bool() { Some(&reference) } else { None },
            };
            let _ = limits;
        }
        12 => {
            let n = 2 + r.len(4);
            let mut graph = Admg::with_variables(n as u32);
            for _ in 0..r.len(6) {
                let _ = graph.insert_directed(
                    antecedent_graph::DenseNodeId::from_raw(u32::from(r.u8()) % n as u32),
                    antecedent_graph::DenseNodeId::from_raw(u32::from(r.u8()) % n as u32),
                );
            }
            let samples =
                vec![GraphPosteriorSample { graph, key: u64::from(r.u8()), weight: r.unit() }];
            let _ = compile_structure_identification(
                samples,
                VariableId::from_raw(0),
                VariableId::from_raw(1),
                None,
                &ctx,
            );
        }
        13 => {
            let limits = SampledRecoveryConsumeLimits {
                decision: RecoveryLimits {
                    memory_bytes: u64::from(r.u8()) * 1024,
                    search: antecedent_core::SearchLimits {
                        depth: r.len(64),
                        operations: r.len(4096),
                    },
                },
                max_replay_work: u64::from(r.u8()) * 1024,
                max_rows: r.len(256),
            };
            let _ = limits;
        }
        14 => {
            if let Ok(binding) = serde_json::from_slice::<CohortBinding>(rest) {
                let _ = binding.digest();
            }
            let n = r.len(16);
            let raw = r.f64s(n);
            let _ = CohortBinding::normalize_weights(&raw);
            let _ = CohortBinding::uniform_weights(r.len(64));
        }
        15 => {
            let mut executor = if r.bool() {
                antecedent::analysis::cross_world_execution::TemporalExecutor::new()
            } else {
                antecedent::analysis::cross_world_execution::TemporalExecutor::with_max_retained(
                    r.len(8),
                )
            };
            let _ = &mut executor;
        }
        16 => {
            let _ = serde_json::from_slice::<MarkedExcitationChallenge>(rest);
        }
        17 => {
            let _ = serde_json::from_slice::<EventBelief>(rest);
        }
        18 => {
            let _ = ScenarioCovarianceArtifactWire::decode(rest);
        }
        19 => {
            let policy = LocalCyclicPolicy {
                max_evaluations: r.len(512),
                max_iterations: r.len(64),
                tolerance: r.f64(),
            };
            let _ = policy;
            let _ = serde_json::from_slice::<LocalCyclicPolicy>(rest);
        }
        20 => {
            let limits = SampledCounterfactualTransportConsumeLimits {
                evaluation: antecedent_expr::ExactEvaluationLimits {
                    operations: r.len(4096),
                    depth: r.len(64),
                },
                max_table_cells: if r.bool() { Some(r.len(1024)) } else { None },
                max_tables: if r.bool() { Some(r.len(16)) } else { None },
                search_operations: if r.bool() { Some(r.len(4096)) } else { None },
                search_depth: if r.bool() { Some(r.len(64)) } else { None },
                search_memory_bytes: if r.bool() { Some(u64::from(r.u8()) * 1024) } else { None },
            };
            let _ = limits;
        }
        21 => {
            let n = r.len(24);
            let (draws, observed, replicated) = (r.f64s(n), r.f64s(n), r.f64s(n));
            let target = RefutationTarget::scalar_average_effect(
                TargetQuadrant { bayesian: true, temporal: false },
                [0; 32],
            );
            let input = PosteriorPredictiveTarget {
                alpha: r.unit(),
                draws: &draws,
                observed: &observed,
                replicated: &replicated,
                target: &target,
            };
            let _ = posterior_predictive_target_check(&input);
        }
        22 => {
            let mut outcomes = Vec::<Outcome>::new();
            for _ in 0..r.len(8) {
                outcomes.push(match r.u8() % 3 {
                    0 => Outcome::Real(r.f64()),
                    1 => Outcome::Category(r.small(4)),
                    _ => {
                        let n = r.len(3);
                        Outcome::Vector(r.f64s(n))
                    }
                });
            }
            let ids: Vec<ObservationKey> =
                (0..outcomes.len()).map(|i| ObservationKey::from_key("row", &[i as u8])).collect();
            let observations = RealizedObservations {
                ids,
                outcomes: outcomes.clone(),
                target: PredictiveTarget::new("y", Horizon::Steps(1), "population", "unit"),
            };
            let mut declared = Vec::<DependenceDeclaration>::new();
            declared.push(match r.u8() % 3 {
                0 => DependenceDeclaration::Iid,
                1 => {
                    DependenceDeclaration::Cluster { labels: (0..outcomes.len() as u32).collect() }
                }
                _ => DependenceDeclaration::Serial {
                    time_index: (0..outcomes.len() as u64).collect(),
                    truncation_lag: r.small(4),
                },
            });
            let mut spec = PredictiveAssessmentSpec::new(
                observations,
                Vec::new(),
                ValidationDesign::HeldOutSplit,
                vec![ScoreKind::Crps, ScoreKind::Log],
            );
            spec.dependence = declared.pop();
            spec.pit_bins = r.len(16);
            spec.reliability_bins = r.len(16);
            let levels = r.len(3);
            spec.interval_levels = r.units(levels);
            let _ =
                antecedent_io::predictive_assessment_artifact::PredictiveAssessmentArtifact::seal(
                    &spec, &ctx,
                );
            let law = ForecastLaw::gaussian(r.f64(), r.f64());
            for outcome in &outcomes {
                let _ = score_case(ScoreKind::Crps, EnsembleCrpsForm::Fair, &law, outcome);
            }
        }
        23 => {
            let config = GraphFalsificationConfig {
                alpha: r.unit(),
                ci_replicates: u32::from(r.u8() % 8),
                ci_test: Arc::from("fisher_z"),
                max_ci_tests: r.len(64),
                max_equivalent_share: if r.bool() { Some(r.unit()) } else { None },
                min_permutations: r.len(32),
                n_permutations: r.len(64),
                seed: if r.bool() { Some(u64::from(r.u8())) } else { None },
                significance: r.unit(),
            };
            let _ = config;
            let _ = GraphFalsificationConfig::default();
        }
        24 => {
            let n = r.len(24);
            let baseline = r.f64s(n);
            let alternatives: Vec<(Arc<str>, Vec<f64>)> =
                (0..r.len(3)).map(|i| (Arc::<str>::from(format!("alt{i}")), r.f64s(n))).collect();
            let target = RefutationTarget::scalar_average_effect(
                TargetQuadrant { bayesian: true, temporal: false },
                [1; 32],
            );
            let input = PriorSensitivityTarget {
                alternatives: &alternatives,
                baseline: &baseline,
                target: &target,
                tolerance: r.f64(),
            };
            let _ = prior_sensitivity_target_check(&input);
        }
        25 => {
            let _ = serde_json::from_slice::<PagIdentificationProblem>(rest);
        }
        _ => {
            let _ = serde_json::from_slice::<ExcitationChallenge>(rest);
        }
    }
});
